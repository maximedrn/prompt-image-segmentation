"""Transport types exposed by the Infisical Python SDK."""

from requests import Session

class InfisicalError(Exception): ...

class InfisicalRequests:
    """HTTP transport used by the SDK."""

    session: Session

__all__ = ["InfisicalError", "InfisicalRequests"]
