"""Subset of infisicalsdk 1.4.1 used for startup secret reads."""

from types import TracebackType
from typing import Self

from infisical_sdk.api_types import ListSecretsResponse
from infisical_sdk.infisical_requests import InfisicalRequests

class _UniversalAuth:
    def login(self, client_id: str, client_secret: str) -> object:
        """Authenticate a machine identity."""

class _Auth:
    universal_auth: _UniversalAuth

class _Secrets:
    def list_secrets(
        self,
        *,
        environment_slug: str,
        secret_path: str,
        project_id: str,
        expand_secret_references: bool,
        recursive: bool,
        include_imports: bool,
    ) -> ListSecretsResponse:
        """Retrieve the secrets from the requested scope."""

class InfisicalSDKClient:
    """Client for authentication and secret retrieval."""

    auth: _Auth
    api: InfisicalRequests
    secrets: _Secrets
    def __init__(
        self, host: str, token: str | None = None, cache_ttl: int = 60
    ) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

__all__ = ["InfisicalSDKClient"]
