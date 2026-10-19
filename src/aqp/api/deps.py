"""Dependencies: lazily-built Platform and caller identity.

SECURITY: this API has no authentication of its own. Real deployments MUST put
authentication (OIDC / authenticating proxy) in front of it and have the proxy set
``X-AQP-User`` from the authenticated identity. When that header is present the
approver in the request body must equal ``human:<header>`` (403 otherwise), so a
caller cannot approve under someone else's name.
"""

from __future__ import annotations

from threading import Lock
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request

from aqp.orchestration.platform import Platform, build_platform

_lock = Lock()


def get_platform(request: Request) -> Platform:
    """One Platform per process, built on first use (override in tests)."""
    state = request.app.state
    plat: Platform | None = getattr(state, "platform", None)
    if plat is None:
        with _lock:
            plat = getattr(state, "platform", None)
            if plat is None:
                plat = build_platform()
                state.platform = plat
    return plat


PlatformDep = Annotated[Platform, Depends(get_platform)]


def get_user(x_aqp_user: Annotated[str | None, Header()] = None) -> str | None:
    return x_aqp_user.strip() if x_aqp_user and x_aqp_user.strip() else None


UserDep = Annotated[str | None, Depends(get_user)]


def check_identity(approver: str, user: str | None) -> str:
    """Return the approver after enforcing the optional authenticated-identity binding."""
    if user is not None and approver != f"human:{user}":
        raise HTTPException(403, f"approver must be 'human:{user}' for the authenticated user")
    return approver


def require_dev_env(platform: Platform) -> None:
    if platform.settings.env not in ("dev", "test"):
        raise HTTPException(
            409, "synchronous runs are disabled outside dev/test; use the CLI / CronJob"
        )
