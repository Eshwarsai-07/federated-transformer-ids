import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, InvalidHash
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from database import User, get_db

logger = logging.getLogger("auth")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

# Ensure .env is read if present (check backend/.env first, then repository root .env)
_env_files = [BASE_DIR / ".env", BASE_DIR.parent / ".env"]
for _env_file in _env_files:
    if _env_file.is_file():
        try:
            with open(_env_file, "r", encoding="utf-8") as _f:
                for _line in _f:
                    _line = _line.strip()
                    if _line and not _line.startswith("#") and "=" in _line:
                        _k, _v = _line.split("=", 1)
                        _k, _v = _k.strip(), _v.strip()
                        if _k not in os.environ:
                            os.environ[_k] = _v
        except Exception:
            pass

JWT_SECRET_KEY = os.getenv(
    "JWT_SECRET_KEY",
    "a2d99d8b339e3b4a5474505ba98d2912f4a178a59d4e80b8c9276f9796a48d28"
).strip()

JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256").strip()

try:
    ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
except ValueError:
    ACCESS_TOKEN_EXPIRE_MINUTES = 60

# ---------------------------------------------------------------------------
# Password Hashing (Argon2id)
# ---------------------------------------------------------------------------

_hasher = PasswordHasher(
    time_cost=2,
    memory_cost=19456,
    parallelism=1,
    hash_len=32,
    salt_len=16
)


def hash_password(password: str) -> str:
    """Hashes a plaintext password securely using Argon2id."""
    return _hasher.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a plaintext password against a stored Argon2 hash."""
    try:
        return _hasher.verify(hashed_password, plain_password)
    except (VerifyMismatchError, InvalidHash):
        return False


# ---------------------------------------------------------------------------
# JWT Token Generation & Verification
# ---------------------------------------------------------------------------

def create_access_token(
    subject: str | int,
    extra_claims: dict[str, Any] | None = None,
    expires_delta: timedelta | None = None
) -> tuple[str, int]:
    """
    Generates a signed JWT access token.
    
    Args:
        subject: Unique identifier of the user (e.g. user ID as string)
        extra_claims: Optional dictionary of additional token claims
        expires_delta: Custom token lifetime duration
        
    Returns:
        tuple[str, int]: (encoded_jwt_token, expires_in_seconds)
    """
    now = datetime.now(timezone.utc)
    delta = expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    expire = now + delta
    expires_in = int(delta.total_seconds())

    to_encode: dict[str, Any] = {
        "sub": str(subject),
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp())
    }

    if extra_claims:
        # Prevent overriding critical standard claims
        for k, v in extra_claims.items():
            if k not in ("sub", "iat", "exp"):
                to_encode[k] = v

    token = jwt.encode(to_encode, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return token, expires_in


def decode_access_token(token: str) -> dict[str, Any]:
    """
    Decodes and validates a signed JWT token.
    Raises HTTPException(401) on expiration, tampering, or invalid format.
    """
    try:
        payload = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "iat", "sub"]}
        )
        return payload
    except jwt.ExpiredSignatureError:
        logger.warning("Rejected expired JWT token.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired. Please log in again.",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token", error_description="Token expired"'}
        )
    except jwt.InvalidTokenError as e:
        logger.warning(f"Rejected invalid JWT token: {e}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'}
        )


# ---------------------------------------------------------------------------
# FastAPI Authentication Dependency
# ---------------------------------------------------------------------------

bearer_security = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_security),
    db: Session = Depends(get_db)
) -> User:
    """
    FastAPI dependency that extracts, verifies and resolves the authenticated user.
    Protects endpoints by enforcing valid JWT tokens and active user accounts.
    """
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    token = credentials.credentials.strip()
    payload = decode_access_token(token)

    sub = payload.get("sub")
    if not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token missing subject claim.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    try:
        user_id = int(sub)
    except ValueError:
        # Fallback if email was stored as subject
        user = db.query(User).filter(User.email == str(sub)).first()
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account associated with token does not exist.",
                headers={"WWW-Authenticate": "Bearer"}
            )
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account is deactivated.",
                headers={"WWW-Authenticate": "Bearer"}
            )
        return user

    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account associated with token does not exist.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is deactivated.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    return user
