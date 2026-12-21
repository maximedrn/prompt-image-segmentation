"""Read the segmentation vault scope once, before the service starts."""

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Final, Self, override

from infisical_sdk import InfisicalSDKClient
from infisical_sdk.api_types import ListSecretsResponse
from infisical_sdk.infisical_requests import InfisicalError
from pydantic import (
    AnyHttpUrl,
    Field,
    SecretStr,
    StrictStr,
    TypeAdapter,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict
from requests import PreparedRequest, Response, Session
from requests.adapters import HTTPAdapter

from app.settings.constants import SettingsFile
from app.settings.source_constants import (
    MANAGED_CREDENTIALS,
    BootstrapKey,
    BootstrapText,
    Infisical,
)


class InfisicalIdentity(BaseSettings):
    """Startup machine identity and deployment scope."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=SettingsFile.path,
        env_file_encoding=SettingsFile.encoding,
        extra=SettingsFile.extra,
        hide_input_in_errors=True,
    )

    site_url: AnyHttpUrl = Field(alias=BootstrapKey.SITE_URL)
    project_id: str = Field(alias=BootstrapKey.PROJECT_ID, min_length=1)
    environment: str = Field(alias=BootstrapKey.ENVIRONMENT, min_length=1)
    client_id: str = Field(alias=BootstrapKey.CLIENT_ID, min_length=1)
    client_secret: SecretStr = Field(
        alias=BootstrapKey.CLIENT_SECRET, min_length=1
    )
    ca_file: Path | None = Field(default=None, alias=BootstrapKey.CA_FILE)

    @model_validator(mode="after")
    def _require_https_origin(self) -> Self:
        url: AnyHttpUrl = self.site_url
        if (
            url.scheme != Infisical.HTTPS
            or any((url.username, url.password, url.query, url.fragment))
            or url.path != Infisical.ROOT
        ):
            raise ValueError(BootstrapText.INVALID_ORIGIN)
        return self


class _VaultAdapter(HTTPAdapter):
    """Bound the underlying SDK requests at startup."""

    @override
    # Keep the Requests adapter signature, including positional parameters.
    # pylint: disable-next=too-many-positional-arguments
    def send(
        self,
        request: PreparedRequest,
        stream: bool = False,
        timeout: (
            float | tuple[float, float] | tuple[float, None] | None
        ) = None,
        verify: bool | str = True,
        cert: bytes | str | tuple[bytes | str, bytes | str] | None = None,
        proxies: Mapping[str, str] | None = None,
    ) -> Response:
        """Apply a timeout when the SDK leaves it unspecified.

        :param request: Prepared HTTPS request.
        :param stream: Whether to stream the response.
        :param timeout: A timeout supplied by the caller, if any.
        :param verify: TLS verification or the PEM CA file.
        :param cert: Optional client certificate.
        :param proxies: Optional proxy configuration.
        :returns: The complete or streaming response.
        :rtype: requests.Response
        """
        return super().send(
            request,
            stream=stream,
            timeout=Infisical.TIMEOUT if timeout is None else timeout,
            verify=verify,
            cert=cert,
            proxies=proxies,
        )


_ALLOWED_KEYS: Final[frozenset[str]] = MANAGED_CREDENTIALS | {
    BootstrapKey.CONFIG_YAML
}
_SECRET_VALUE: Final[TypeAdapter[str]] = TypeAdapter(StrictStr)


def _select_secrets(snapshot: ListSecretsResponse) -> dict[str, str]:
    values: dict[str, str] = {}
    for secret in snapshot.secrets:
        if secret.secretKey not in _ALLOWED_KEYS:
            continue
        if secret.secretKey in values:
            raise ValueError(BootstrapText.DUPLICATE_SECRET)
        values[secret.secretKey] = _SECRET_VALUE.validate_python(
            secret.secretValue
        )
    return values


def _read_scope(
    client: InfisicalSDKClient, identity: InfisicalIdentity
) -> ListSecretsResponse:
    client.auth.universal_auth.login(
        identity.client_id, identity.client_secret.get_secret_value()
    )
    return client.secrets.list_secrets(
        environment_slug=identity.environment,
        expand_secret_references=False,
        include_imports=False,
        project_id=identity.project_id,
        recursive=False,
        secret_path=Infisical.SCOPE,
    )


def _request_snapshot() -> dict[str, str]:
    identity: InfisicalIdentity = InfisicalIdentity.model_validate({})
    with (
        InfisicalSDKClient(
            host=str(identity.site_url), cache_ttl=Infisical.DISABLE_CACHE
        ) as client,
        client.api.session as session,
    ):
        _configure_session(session, identity)
        return _select_secrets(_read_scope(client, identity))


def _configure_session(session: Session, identity: InfisicalIdentity) -> None:
    session.trust_env = False
    session.max_redirects = Infisical.REJECT_REDIRECTS
    session.verify = (
        True if identity.ca_file is None else str(identity.ca_file)
    )
    session.mount(Infisical.HTTPS_PREFIX, _VaultAdapter())


def read_infisical() -> dict[str, str]:
    """Fetch managed credentials and optional YAML using the machine identity.

    :returns: The supported entries from the segmentation scope.
    :rtype: dict[str, str]
    :raises RuntimeError: If the vault snapshot cannot be read or validated.
    """
    try:
        return _request_snapshot()
    except (
        InfisicalError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
    ):
        raise RuntimeError(BootstrapText.VAULT_FAILED) from None


__all__: list[str] = ["read_infisical"]
