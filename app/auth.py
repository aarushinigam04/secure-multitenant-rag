"""Authentication and Role-Based Access Control (RBAC) layer.

Enforces:
1. Constant-time token verification using hmac.compare_digest.
2. Tenant derivation from verified server-side key credentials (never request body).
3. Role authorization (Admin vs. Reader).
"""

import hmac
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import ApiKeyEntry, Role, Settings, get_settings

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class CallerIdentity:
    """Immutable identity derived from authenticated API key."""

    tenant: str
    role: Role
    key_preview: str


def authenticate_key(provided_key: str, api_keys: list[ApiKeyEntry]) -> CallerIdentity | None:
    """Verify provided API key using constant-time comparison against configured keys.

    Evaluates all entries to avoid early-exit timing leaks.
    """
    matched: CallerIdentity | None = None
    for entry in api_keys:
        if hmac.compare_digest(entry.key, provided_key):
            matched = CallerIdentity(
                tenant=entry.tenant,
                role=entry.role,
                key_preview=entry.key[:6] + "..." if len(entry.key) >= 6 else "***",
            )
    return matched


def get_current_identity(
    credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> CallerIdentity:
    """Extract and validate Bearer token from request Authorization header."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header with Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    identity = authenticate_key(credentials.credentials, settings.api_keys)
    if identity is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return identity


def require_admin(identity: CallerIdentity = Depends(get_current_identity)) -> CallerIdentity:
    """Authorize callers with admin role only (writes, deletes)."""
    if identity.role != Role.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: admin role required for this operation",
        )
    return identity


def require_reader_or_admin(
    identity: CallerIdentity = Depends(get_current_identity),
) -> CallerIdentity:
    """Authorize callers with reader or admin role (queries)."""
    if identity.role not in (Role.READER, Role.ADMIN):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: reader or admin role required for this operation",
        )
    return identity
