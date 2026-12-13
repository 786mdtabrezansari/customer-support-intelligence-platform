"""
Database Engine & Session Module
Customer Support Intelligence Platform

Provides centralized SQLAlchemy 2.0 Engine creation, connection pooling,
Declarative Base metadata, transactional SessionLocal/get_db() lifecycle,
and health-check connectivity verification.
"""

from typing import Generator, Optional

from sqlalchemy import Engine, MetaData, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.core.config import settings

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """SQLAlchemy 2.0 Declarative Base shared by all ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def create_db_engine(
    database_url: Optional[str] = None,
    echo: Optional[bool] = None,
) -> Engine:
    """
    Create a configured SQLAlchemy Engine for PostgreSQL or SQLite.

    PostgreSQL engines configure pre-ping and bounded connection pooling;
    SQLite engines skip queue-pool kwargs and enforce PRAGMA foreign_keys=ON.
    """
    url = database_url if database_url is not None else settings.DATABASE_URL
    if not isinstance(url, str) or not url.strip():
        raise ValueError("database_url must be a non-empty connection string.")
    url = url.strip()

    sql_echo = settings.SQLALCHEMY_ECHO if echo is None else bool(echo)

    if url.startswith("sqlite"):
        db_engine = create_engine(
            url,
            echo=sql_echo,
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(db_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return db_engine

    return create_engine(
        url,
        echo=sql_echo,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


engine: Engine = create_db_engine()

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
    class_=Session,
)


def get_db() -> Generator[Session, None, None]:
    """
    Yield a transactional SQLAlchemy Session.
    Commits on clean completion, rolls back on exception, and always closes.
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_db_connection(db_engine: Optional[Engine] = None) -> bool:
    """Verify database reachability by executing a lightweight SELECT 1 probe."""
    target_engine = db_engine if db_engine is not None else engine
    try:
        with target_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
