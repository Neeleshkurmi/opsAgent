"""Signed tokens that say who the user is. Their role is always looked up on the server.

This stands in for the company's real sign-in. To get a token for a demo user, run:
    python -m iops_agent.auth emp-03
"""

import sys
from datetime import UTC, datetime, timedelta

import jwt

from .config import Settings

ALGORITHM = "HS256"


def _secret(settings: Settings) -> str:
    secret = settings.jwt_secret.get_secret_value() if settings.jwt_secret else ""
    if len(secret) < 32:
        raise RuntimeError("JWT_SECRET must be set in .env and have at least 32 characters.")
    return secret


def create_token(settings: Settings, user_id: str, hours: float = 8) -> str:
    expires = datetime.now(UTC) + timedelta(hours=hours)
    return jwt.encode({"sub": user_id, "exp": expires}, _secret(settings), algorithm=ALGORITHM)


def read_token(settings: Settings, token: str) -> str | None:
    """The user id, or None when the token is forged, expired or malformed."""
    try:
        claims = jwt.decode(
            token,
            _secret(settings),
            algorithms=[ALGORITHM],
            options={"require": ["sub", "exp"]},
        )
    except jwt.InvalidTokenError:
        return None
    return claims["sub"]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m iops_agent.auth <employee id, such as emp-03>")
    print(create_token(Settings(), sys.argv[1]))
