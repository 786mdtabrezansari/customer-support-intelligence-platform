"""Tests for Alembic migrations and idempotent ModelEvaluation seeding (Phase 5 Step 5.4)."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, select
from sqlalchemy.orm import Session, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database import seed as seed_module
from src.database.models import ModelEvaluation
from src.database.seed import main as seed_main, seed_model_evaluations
from src.database.session import create_db_engine


class TestDatabaseMigrationsAndSeed(unittest.TestCase):
    def _make_alembic_config(self, db_url: str, stdout_buf: io.StringIO | None = None) -> Config:
        cfg = Config(str(ROOT / "alembic.ini"), stdout=stdout_buf or sys.stdout)
        cfg.set_main_option("script_location", str(ROOT / "alembic"))
        cfg.set_main_option("sqlalchemy.url", db_url)
        return cfg

    def test_alembic_upgrade_downgrade_and_reupgrade_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "alembic_cycle.db"
            db_url = f"sqlite:///{db_path}"
            cfg = self._make_alembic_config(db_url)

            command.upgrade(cfg, "head")

            eng = create_db_engine(db_url)
            try:
                inspector = inspect(eng)
                tables = set(inspector.get_table_names())
                expected = {"customers", "tickets", "ticket_messages", "ticket_events", "model_evaluations"}
                self.assertTrue(expected.issubset(tables))

                ticket_cols = {col["name"] for col in inspector.get_columns("tickets")}
                self.assertNotIn("predicted_sentiment", ticket_cols)
                self.assertIn("priority_override", ticket_cols)
                self.assertIn("response_sla_status", ticket_cols)
            finally:
                eng.dispose()

            # Downgrade cleanly back to base
            command.downgrade(cfg, "base")

            eng_after_down = create_db_engine(db_url)
            try:
                remaining = set(inspect(eng_after_down).get_table_names())
                self.assertEqual(remaining - {"alembic_version"}, set())
            finally:
                eng_after_down.dispose()

            # Re-upgrade cleanly back to head
            command.upgrade(cfg, "head")
            eng_after_reup = create_db_engine(db_url)
            try:
                reup_tables = set(inspect(eng_after_reup).get_table_names())
                self.assertTrue(
                    {"customers", "tickets", "ticket_messages", "ticket_events", "model_evaluations"}.issubset(
                        reup_tables
                    )
                )
            finally:
                eng_after_reup.dispose()

    def test_alembic_offline_postgresql_sql_generation(self):
        sql_out = io.StringIO()
        cfg = self._make_alembic_config(
            "postgresql+psycopg2://postgres:placeholder@localhost:5432/support_intelligence",
            stdout_buf=sql_out,
        )
        with contextlib.redirect_stdout(sql_out):
            command.upgrade(cfg, "head", sql=True)
        ddl = sql_out.getvalue()

        self.assertIn("CREATE TABLE customers", ddl)
        self.assertIn("CREATE TABLE tickets", ddl)
        self.assertIn("CREATE TABLE ticket_events", ddl)
        self.assertIn("CREATE TABLE model_evaluations", ddl)
        self.assertIn("JSONB", ddl.upper())
        self.assertIn("ON DELETE RESTRICT", ddl.upper())
        self.assertIn("default false", ddl.lower())
        self.assertNotIn("predicted_sentiment", ddl.lower())

    def test_idempotent_seed_from_real_model_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "seed_test.db"
            db_url = f"sqlite:///{db_path}"
            cfg = self._make_alembic_config(db_url)
            command.upgrade(cfg, "head")

            eng = create_db_engine(db_url)
            TestSession = sessionmaker(bind=eng, autocommit=False, autoflush=False, class_=Session)
            try:
                with TestSession() as db:
                    first = seed_model_evaluations(db)
                    db.commit()
                    self.assertEqual(first, {"inserted": 8, "updated": 0, "total": 8})

                # Second run must update in place without inserting duplicates
                with TestSession() as db:
                    second = seed_model_evaluations(db)
                    db.commit()
                    self.assertEqual(second, {"inserted": 0, "updated": 8, "total": 8})

                with TestSession() as db:
                    rows = db.scalars(select(ModelEvaluation)).all()
                    self.assertEqual(len(rows), 8)
                    tasks = {r.task_name for r in rows}
                    self.assertEqual(tasks, {"category", "priority"})

                    best_cat = [r for r in rows if r.task_name == "category" and r.is_best_model]
                    best_prio = [r for r in rows if r.task_name == "priority" and r.is_best_model]
                    self.assertEqual([r.model_name for r in best_cat], ["LogisticRegression"])
                    self.assertEqual([r.model_name for r in best_prio], ["LogisticRegression"])
                    self.assertIsInstance(best_cat[0].confusion_matrix, dict)
                    self.assertEqual(len(best_cat[0].confusion_matrix["labels"]), 6)
                    self.assertEqual(len(best_cat[0].confusion_matrix["matrix"]), 6)
                    self.assertEqual(len(best_prio[0].confusion_matrix["labels"]), 4)
                    self.assertEqual(len(best_prio[0].confusion_matrix["matrix"]), 4)
            finally:
                eng.dispose()

    def test_seed_missing_or_invalid_metadata_rolls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "seed_fail.db"
            db_url = f"sqlite:///{db_path}"
            cfg = self._make_alembic_config(db_url)
            command.upgrade(cfg, "head")

            eng = create_db_engine(db_url)
            TestSession = sessionmaker(bind=eng, autocommit=False, autoflush=False, class_=Session)
            try:
                with patch.object(seed_module, "SessionLocal", TestSession):
                    with self.assertRaises(FileNotFoundError):
                        seed_main(metadata_path=tmp_dir / "nonexistent.json")

                    bad_json = tmp_dir / "bad_meta.json"
                    bad_json.write_text('{"benchmarks": {"category": {"LR": {"accuracy": 1.5}}}}', encoding="utf-8")
                    with self.assertRaises(ValueError):
                        seed_main(metadata_path=bad_json)

                with TestSession() as db:
                    self.assertEqual(len(db.scalars(select(ModelEvaluation)).all()), 0)
            finally:
                eng.dispose()


if __name__ == "__main__":
    unittest.main(verbosity=2)
