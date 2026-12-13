"""Unit tests for src/core/config.py (Phase 5 Step 5.1 & Phase 6 Step 6.1)."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import Settings, get_settings, settings


class TestConfigSettings(unittest.TestCase):
    def test_backward_compatible_defaults_and_singleton(self):
        self.assertIs(get_settings(), settings)
        self.assertEqual(settings.CONFIDENCE_THRESHOLD, 0.65)
        self.assertEqual(settings.APPROACHING_SLA_RATIO, 0.75)
        self.assertEqual(settings.API_TITLE, "Customer Support Intelligence Platform API")
        self.assertEqual(settings.API_VERSION, "1.0.0")
        self.assertEqual(settings.API_PREFIX, "/api/v1")
        self.assertEqual(settings.API_BASE_URL, "http://127.0.0.1:8000")
        self.assertEqual(settings.API_TIMEOUT, 10.0)
        self.assertEqual(settings.OPENAI_MODEL, "gpt-4o-mini")
        self.assertEqual(settings.SAVED_MODELS_DIR.name, "saved_models")

        clean = Settings(_env_file=None)
        self.assertIsNone(clean.OPENAI_API_KEY)
        self.assertIsNone(clean.AGENT_API_KEY)
        self.assertIsNone(clean.SUPERVISOR_API_KEY)
        self.assertFalse(clean.has_llm_configured)
        self.assertFalse(clean.has_auth_configured)
        self.assertEqual(clean.CORS_ORIGINS, ["http://localhost:8501", "http://127.0.0.1:8501"])

    def test_cors_origins_parsing_from_env_comma_json_and_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / "test.env"

            env_file.write_text(
                "CORS_ORIGINS=http://localhost:8501, http://127.0.0.1:8501 , https://support.example.com\n",
                encoding="utf-8",
            )
            s_comma = Settings(_env_file=env_file)
            self.assertEqual(
                s_comma.CORS_ORIGINS,
                [
                    "http://localhost:8501",
                    "http://127.0.0.1:8501",
                    "https://support.example.com",
                ],
            )

            env_file.write_text(
                'CORS_ORIGINS=["http://localhost:8501", "http://localhost:3000"]\n',
                encoding="utf-8",
            )
            s_json = Settings(_env_file=env_file)
            self.assertEqual(
                s_json.CORS_ORIGINS,
                ["http://localhost:8501", "http://localhost:3000"],
            )

            env_file.write_text("CORS_ORIGINS=\n", encoding="utf-8")
            s_empty = Settings(_env_file=env_file)
            self.assertEqual(s_empty.CORS_ORIGINS, [])

        s_direct = Settings(_env_file=None, CORS_ORIGINS=["*"])
        self.assertEqual(s_direct.CORS_ORIGINS, ["*"])

        with patch.dict(os.environ, {"CORS_ORIGINS": "http://localhost:8000,http://localhost:8501"}):
            s_env = Settings(_env_file=None)
            self.assertEqual(s_env.CORS_ORIGINS, ["http://localhost:8000", "http://localhost:8501"])

    def test_validation_rules_for_api_llm_and_thresholds(self):
        s_norm = Settings(
            _env_file=None,
            API_TITLE="  Support API  ",
            API_VERSION=" 2.0.0 ",
            API_PREFIX="/api/v1/",
            API_BASE_URL=" HTTPS://api.example.com/subpath/// ",
            OPENAI_API_KEY="   ",
            OPENAI_MODEL=" gpt-4o-mini ",
            AGENT_API_KEY="  ",
            SUPERVISOR_API_KEY="\t",
        )
        self.assertEqual(s_norm.API_TITLE, "Support API")
        self.assertEqual(s_norm.API_VERSION, "2.0.0")
        self.assertEqual(s_norm.API_PREFIX, "/api/v1")
        self.assertEqual(s_norm.API_BASE_URL, "https://api.example.com/subpath")
        self.assertEqual(s_norm.OPENAI_MODEL, "gpt-4o-mini")
        self.assertIsNone(s_norm.OPENAI_API_KEY)
        self.assertIsNone(s_norm.AGENT_API_KEY)
        self.assertIsNone(s_norm.SUPERVISOR_API_KEY)
        self.assertFalse(s_norm.has_llm_configured)
        self.assertFalse(s_norm.has_auth_configured)

        bad_cases = [
            {"DATABASE_URL": "mysql://user:pass@localhost/db"},
            {"CONFIDENCE_THRESHOLD": 1.2},
            {"APPROACHING_SLA_RATIO": 0.0},
            {"APPROACHING_SLA_RATIO": 1.0},
            {"API_TITLE": "   "},
            {"API_VERSION": ""},
            {"API_PREFIX": "api/v1"},
            {"API_PREFIX": "/"},
            {"API_BASE_URL": ""},
            {"API_BASE_URL": "   "},
            {"API_BASE_URL": "ftp://127.0.0.1:8000"},
            {"API_BASE_URL": "http://"},
            {"API_BASE_URL": "127.0.0.1:8000"},
            {"API_BASE_URL": "http://127.0.0.1:8000?debug=1"},
            {"API_BASE_URL": "http://127.0.0.1:8000#frag"},
            {"CORS_ORIGINS": "ftp://invalid.origin"},
            {"CORS_ORIGINS": "[not valid json"},
            {"OPENAI_MODEL": "   "},
            {"API_TIMEOUT": 0},
            {"API_TIMEOUT": -5},
            {"API_TIMEOUT": 65.0},
            {"API_TIMEOUT": float("nan")},
            {"API_TIMEOUT": True},
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValidationError):
                    Settings(_env_file=None, **kwargs)

    def test_secret_masking_in_helpers_and_repr(self):
        s_masked = Settings(
            _env_file=None,
            DATABASE_URL="postgresql+psycopg2://postgres:supersecret99@localhost:5432/testdb",
            OPENAI_API_KEY="sk-live-abcdef1234",
            AGENT_API_KEY="agent-secret-token-7788",
            SUPERVISOR_API_KEY="sup-secret-token-9900",
        )
        self.assertTrue(s_masked.has_llm_configured)
        self.assertTrue(s_masked.has_auth_configured)
        self.assertEqual(
            s_masked.masked_database_url(),
            "postgresql+psycopg2://postgres:***@localhost:5432/testdb",
        )
        self.assertEqual(s_masked.masked_openai_api_key(), "***1234")
        self.assertEqual(s_masked.masked_agent_api_key(), "***7788")
        self.assertEqual(s_masked.masked_supervisor_api_key(), "***9900")
        rendered = repr(s_masked)
        self.assertNotIn("supersecret99", rendered)
        self.assertNotIn("sk-live-abcdef1234", rendered)
        self.assertNotIn("agent-secret-token-7788", rendered)
        self.assertNotIn("sup-secret-token-9900", rendered)
        self.assertIn("***1234", rendered)
        self.assertIn("***7788", rendered)
        self.assertIn("***9900", rendered)

        s_short = Settings(
            _env_file=None,
            OPENAI_API_KEY="short",
            AGENT_API_KEY="ag1",
            SUPERVISOR_API_KEY="sup2",
        )
        self.assertEqual(s_short.masked_openai_api_key(), "***")
        self.assertEqual(s_short.masked_agent_api_key(), "***")
        self.assertEqual(s_short.masked_supervisor_api_key(), "***")
        self.assertNotIn("short", repr(s_short))
        self.assertNotIn("ag1", repr(s_short))
        self.assertNotIn("sup2", repr(s_short))


if __name__ == "__main__":
    unittest.main(verbosity=2)
