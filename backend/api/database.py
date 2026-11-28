import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator
from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Boolean,
    Float,
    DateTime,
    ForeignKey,
    JSON,
    Index
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session, relationship

BASE_DIR = Path(__file__).resolve().parent.parent

# Read DATABASE_URL or default to local SQLite database in data/users.db
RAW_DB_URL = os.getenv("DATABASE_URL", "").strip()

if not RAW_DB_URL:
    db_file = BASE_DIR / "data" / "users.db"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    DATABASE_URL = f"sqlite:///{db_file}"
elif RAW_DB_URL.startswith("sqlite:///./") or RAW_DB_URL.startswith("sqlite:///") and not Path(RAW_DB_URL.replace("sqlite:///", "")).is_absolute():
    # Resolve relative sqlite paths relative to BASE_DIR
    rel_path = RAW_DB_URL.replace("sqlite:///./", "").replace("sqlite:///", "")
    abs_file = BASE_DIR / rel_path
    abs_file.parent.mkdir(parents=True, exist_ok=True)
    DATABASE_URL = f"sqlite:///{abs_file}"
else:
    DATABASE_URL = RAW_DB_URL

if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False}
    )
else:
    engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username = Column(String(64), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)

    incidents = relationship("Incident", back_populates="user", cascade="all, delete-orphan")


class Incident(Base):
    __tablename__ = "incidents"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    incident_id = Column(String(36), unique=True, index=True, nullable=False, default=lambda: str(uuid.uuid4()))
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    predicted_class = Column(String(64), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    class_probabilities = Column(JSON, nullable=False)
    anomaly_score = Column(Float, nullable=False)
    anomaly_detected = Column(Boolean, nullable=False, index=True)
    predictive_entropy = Column(Float, nullable=False)
    mutual_information = Column(Float, nullable=False)
    attack_probability = Column(Float, nullable=False)
    risk_score = Column(Float, nullable=False)
    risk_level = Column(String(32), nullable=False, index=True)
    alert = Column(Boolean, nullable=False, index=True)
    source = Column(String(32), nullable=False, default="single", index=True)
    flow_features = Column(JSON, nullable=True)
    shap_explanation = Column(JSON, nullable=True)
    security_analysis = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False, index=True)

    user = relationship("User", back_populates="incidents")

    __table_args__ = (
        Index("ix_incidents_user_created", "user_id", "created_at"),
        Index("ix_incidents_user_risk", "user_id", "risk_level"),
    )


def init_db():
    """Initializes database schema if tables do not exist."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI database session dependency."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
