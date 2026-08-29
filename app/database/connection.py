from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from app.config.settings import settings
from app.database.models import Base
from app.utils.logger import get_logger

logger = get_logger("db_connection")

engine = None
SessionLocal = None

def init_db():
    global engine, SessionLocal
    db_url = settings.DATABASE_URL
    try:
        engine = create_engine(db_url, pool_pre_ping=True)
        Base.metadata.create_all(bind=engine)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        logger.info(f"Successfully connected to PostgreSQL at {db_url.split('@')[-1] if '@' in db_url else db_url}")
    except Exception as e:
        logger.warning(f"Failed to connect to primary database ({e}). Falling back to local SQLite database.")
        sqlite_url = "sqlite:///./sentiment_demo.db"
        engine = create_engine(sqlite_url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        logger.info("Local SQLite database initialized for DEMO/fallback execution.")

init_db()

def get_db() -> Session:
    """FastAPI Dependency for database session management."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
