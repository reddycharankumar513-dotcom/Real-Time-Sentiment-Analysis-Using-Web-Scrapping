import os
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from app.config.settings import settings
from app.database.models import Base
from app.utils.logger import get_logger

logger = get_logger("db_connection")

engine = None
SessionLocal = None


def _get_sqlite_fallback_url() -> str:
    """Uses ./sentiment_demo.db locally when writable, otherwise /tmp/sentiment_demo.db (e.g. on Vercel)."""
    if os.getenv("VERCEL") or not os.access(Path.cwd(), os.W_OK):
        return "sqlite:////tmp/sentiment_demo.db"
    return "sqlite:///./sentiment_demo.db"


def _normalize_db_url(db_url: str) -> str:
    """Normalizes postgres:// URLs and selects psycopg2 if psycopg v3 is absent."""
    if db_url.startswith("postgres://"):
        db_url = "postgresql://" + db_url[len("postgres://"):]
    if db_url.startswith("postgresql://"):
        try:
            import psycopg  # noqa: F401
        except ImportError:
            try:
                import psycopg2  # noqa: F401
                db_url = "postgresql+psycopg2://" + db_url[len("postgresql://"):]
            except ImportError:
                pass
    return db_url


def init_db():
    global engine, SessionLocal
    db_url = _normalize_db_url(settings.DATABASE_URL)
    is_vercel_default_pg = bool(os.getenv("VERCEL")) and "localhost" in db_url

    if not is_vercel_default_pg:
        try:
            connect_args = {"connect_timeout": 2} if db_url.startswith("postgres") else {}
            engine = create_engine(db_url, pool_pre_ping=True, connect_args=connect_args)
            Base.metadata.create_all(bind=engine)
            SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
            logger.info(f"Successfully connected to database at {db_url.split('@')[-1] if '@' in db_url else db_url}")
            return
        except Exception as e:
            logger.warning(f"Failed to connect to primary database ({e}). Falling back to SQLite database.")

    sqlite_url = _get_sqlite_fallback_url()
    try:
        engine = create_engine(sqlite_url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
    except Exception as sqlite_err:
        logger.warning(f"SQLite init failed at {sqlite_url} ({sqlite_err}). Retrying in /tmp.")
        sqlite_url = "sqlite:////tmp/sentiment_demo.db"
        engine = create_engine(sqlite_url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    logger.info(f"SQLite database initialized at {sqlite_url} for DEMO/fallback execution.")


init_db()


def get_db() -> Session:
    """FastAPI Dependency for database session management."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
