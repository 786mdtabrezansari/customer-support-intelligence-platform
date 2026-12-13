"""Unit tests for src/database/session.py (Phase 5 Step 5.2)."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from sqlalchemy import ForeignKey, Integer, MetaData, String, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import settings
from src.database import session as session_module
from src.database.session import (
    NAMING_CONVENTION,
    Base,
    SessionLocal,
    check_db_connection,
    create_db_engine,
    engine,
    get_db,
)


class _TestBase(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class _ParentItem(_TestBase):
    __tablename__ = "test_parents"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(50), nullable=False)


class _ChildItem(_TestBase):
    __tablename__ = "test_children"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    parent_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("test_parents.id", ondelete="CASCADE"), nullable=False
    )


class TestDatabaseSession(unittest.TestCase):
    def test_module_engine_and_session_factory_use_step_5_1_settings(self):
        self.assertEqual(engine.echo, settings.SQLALCHEMY_ECHO)
        self.assertEqual(engine.url.render_as_string(hide_password=True), settings.masked_database_url())
        self.assertTrue(issubclass(Base, DeclarativeBase))
        self.assertEqual(Base.metadata.naming_convention, NAMING_CONVENTION)
        self.assertFalse(SessionLocal.kw.get("autocommit"))
        self.assertFalse(SessionLocal.kw.get("autoflush"))
        self.assertFalse(SessionLocal.kw.get("expire_on_commit"))

        for bad_url in ["", "   ", None]:
            with self.subTest(bad_url=bad_url):
                with patch.object(session_module.settings, "DATABASE_URL", bad_url):
                    with self.assertRaises(ValueError):
                        create_db_engine(database_url=bad_url)

    def test_sqlite_engine_enables_foreign_keys_and_check_connection(self):
        sqlite_engine = create_db_engine("sqlite:///:memory:")
        try:
            self.assertTrue(check_db_connection(sqlite_engine))
            _TestBase.metadata.create_all(bind=sqlite_engine)

            with sqlite_engine.connect() as conn:
                fk_status = conn.execute(text("PRAGMA foreign_keys")).scalar_one()
                self.assertEqual(fk_status, 1)

            TestSession = sessionmaker(bind=sqlite_engine, autocommit=False, autoflush=False)
            with TestSession() as db:
                db.add(_ChildItem(parent_id=9999))
                with self.assertRaises(IntegrityError):
                    db.commit()
                db.rollback()
        finally:
            sqlite_engine.dispose()

    def test_get_db_commits_on_success_and_closes_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "commit_test.db"
            test_engine = create_db_engine(f"sqlite:///{db_path}")
            _TestBase.metadata.create_all(bind=test_engine)
            TestSession = sessionmaker(
                bind=test_engine,
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
                class_=Session,
            )

            closed = {"value": False}
            original_session = TestSession()
            orig_close = original_session.close

            def tracked_close():
                closed["value"] = True
                orig_close()

            original_session.close = tracked_close  # type: ignore[method-assign]

            try:
                with patch.object(session_module, "SessionLocal", return_value=original_session):
                    gen = get_db()
                    db = next(gen)
                    db.add(_ParentItem(name="Persisted Ticket"))
                    with self.assertRaises(StopIteration):
                        next(gen)

                self.assertTrue(closed["value"])
                with TestSession() as verify_db:
                    names = verify_db.scalars(select(_ParentItem.name)).all()
                    self.assertEqual(names, ["Persisted Ticket"])
            finally:
                test_engine.dispose()

    def test_get_db_rolls_back_on_error_and_closes_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "rollback_test.db"
            test_engine = create_db_engine(f"sqlite:///{db_path}")
            _TestBase.metadata.create_all(bind=test_engine)
            TestSession = sessionmaker(
                bind=test_engine,
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
                class_=Session,
            )

            closed = {"value": False}
            original_session = TestSession()
            orig_close = original_session.close

            def tracked_close():
                closed["value"] = True
                orig_close()

            original_session.close = tracked_close  # type: ignore[method-assign]

            try:
                with patch.object(session_module, "SessionLocal", return_value=original_session):
                    gen = get_db()
                    db = next(gen)
                    db.add(_ParentItem(name="Should Roll Back"))
                    db.flush()
                    with self.assertRaises(RuntimeError):
                        gen.throw(RuntimeError("Simulated failure mid-transaction"))

                self.assertTrue(closed["value"])
                with TestSession() as verify_db:
                    names = verify_db.scalars(select(_ParentItem.name)).all()
                    self.assertEqual(names, [])
            finally:
                test_engine.dispose()

    def test_check_db_connection_returns_false_on_unreachable_engine(self):
        bad_engine = create_db_engine(
            "postgresql+psycopg2://postgres:bad@127.0.0.1:59999/unreachable?connect_timeout=1"
        )
        try:
            self.assertFalse(check_db_connection(bad_engine))
        finally:
            bad_engine.dispose()


if __name__ == "__main__":
    unittest.main(verbosity=2)
