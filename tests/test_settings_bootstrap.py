"""Check both credential sources and isolation from local credentials."""

from http import HTTPStatus
from io import BytesIO
from json import dumps
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, urlsplit

import pytest
from requests import PreparedRequest, Response

from app.application.policies import CompilationMode, JobBackend
from app.settings import Settings
from app.settings.constants import AuthMode, Defaults, EnvVar
from app.settings.loader import load_settings
from app.settings.source_constants import (
    DEFAULT_CONFIG,
    BootstrapKey,
    BootstrapText,
)
from app.settings.sources.infisical import read_infisical

_YAML: Final[str] = (
    "security: { auth: basic }\nqueue: { backend: memory, max_depth: 23 }\n"
    "models: { detector_compilation: auto, refiner_compilation: dynamic }\n"
)
_USERNAME: Final[str] = "fixture-vault-username"
_PASSWORD: Final[str] = "fixture-vault-password"
_SIGNING: Final[str] = "fixture-signing-value-with-enough-bytes"
_QUEUE_DEPTH: Final[int] = 23
_REQUEST_COUNT: Final[int] = 2
_LOGIN_METHOD: Final[str] = "POST"
_EXPECTED_SCOPE: Final[str] = "/services/segmentation"
_EXPECTED_AUTH: Final[str] = "Bearer fake-token"

_LOGIN_RESULT: Final[dict[str, object]] = {
    "accessToken": "fake-token",
    "expiresIn": 30,
    "accessTokenMaxTTL": 30,
    "tokenType": "Bearer",
}
_SECRET_METADATA: Final[dict[str, object]] = {
    "id": "fixture",
    "_id": "fixture",
    "workspace": "fixture-project",
    "environment": "test",
    "version": 1,
    "type": "shared",
    "secretComment": "",
    "createdAt": "2026-01-01T00:00:00Z",
    "updatedAt": "2026-01-01T00:00:00Z",
}


def _secret_payload() -> list[dict[str, object]]:
    return [
        {**_SECRET_METADATA, "secretKey": key, "secretValue": value}
        for key, value in {
            EnvVar.SEGMENTATION_USERNAME: _USERNAME,
            EnvVar.SEGMENTATION_PASSWORD: _PASSWORD,
            EnvVar.WEBHOOK_SIGNING_SECRET: _SIGNING,
            BootstrapKey.CONFIG_YAML: _YAML,
            "IGNORED_SECRET": "fake-ignored-value",
        }.items()
    ]


def test_local_uses_yaml_and_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use public YAML settings with credentials from the dotenv."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(BootstrapKey.MODE, raising=False)
    monkeypatch.delenv(BootstrapKey.CONFIG_FILE, raising=False)
    monkeypatch.delenv(BootstrapKey.CONFIG_YAML, raising=False)
    monkeypatch.setenv(EnvVar.JOB_MAX_QUEUE_DEPTH, "2")
    monkeypatch.setenv(EnvVar.DILATION_PERCENTAGE, "17")
    monkeypatch.delenv(EnvVar.SEGMENTATION_USERNAME, raising=False)
    monkeypatch.delenv(EnvVar.SEGMENTATION_PASSWORD, raising=False)
    config_path: Path = tmp_path / DEFAULT_CONFIG
    config_path.parent.mkdir()
    config_path.write_text(_YAML, encoding="utf-8")
    (tmp_path / ".env").write_text(
        f"{EnvVar.SEGMENTATION_USERNAME}={_USERNAME}\n"
        f"{EnvVar.SEGMENTATION_PASSWORD}={_PASSWORD}\n",
        encoding="utf-8",
    )
    settings: Settings = load_settings()
    assert settings.job_max_queue_depth == _QUEUE_DEPTH
    assert settings.dilation_percentage == Defaults.DILATION_PERCENTAGE
    assert settings.detector_compilation is CompilationMode.AUTO
    assert settings.refiner_compilation is CompilationMode.DYNAMIC
    assert settings.segmentation_username == _USERNAME
    assert settings.segmentation_password == _PASSWORD


def test_local_accepts_inline_yaml_without_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the public YAML supplied through the startup environment."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(BootstrapKey.MODE, "local")
    monkeypatch.setenv(BootstrapKey.CONFIG_FILE, str(tmp_path / "absent.yaml"))
    monkeypatch.setenv(BootstrapKey.CONFIG_YAML, _YAML)
    monkeypatch.setenv(EnvVar.SEGMENTATION_USERNAME, _USERNAME)
    monkeypatch.setenv(EnvVar.SEGMENTATION_PASSWORD, _PASSWORD)
    settings = load_settings()
    assert settings.job_max_queue_depth == _QUEUE_DEPTH
    assert settings.detector_compilation is CompilationMode.AUTO
    assert settings.segmentation_password == _PASSWORD


def test_missing_yaml_explains_how_to_select_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explain how to supply a configuration when the file is absent."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(BootstrapKey.MODE, "local")
    monkeypatch.delenv(BootstrapKey.CONFIG_FILE, raising=False)
    monkeypatch.delenv(BootstrapKey.CONFIG_YAML, raising=False)
    with pytest.raises(RuntimeError, match=BootstrapText.MISSING_CONFIG):
        load_settings()


def test_space_configuration_can_start_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate the bundled public demo with no local configuration file."""
    config_path = (
        Path(__file__).resolve().parents[1] / "config/config.huggingface.yaml"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(BootstrapKey.MODE, "local")
    monkeypatch.setenv(BootstrapKey.CONFIG_FILE, str(config_path))
    monkeypatch.delenv(BootstrapKey.CONFIG_YAML, raising=False)
    monkeypatch.delenv(EnvVar.SEGMENTATION_USERNAME, raising=False)
    monkeypatch.delenv(EnvVar.SEGMENTATION_PASSWORD, raising=False)
    settings = load_settings()
    assert settings.auth_mode is AuthMode.NONE
    assert settings.enable_ui
    assert settings.job_backend is JobBackend.MEMORY
    assert settings.detector_compilation is CompilationMode.EAGER


def test_vault_loads_one_scope_and_uses_its_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load one snapshot with its exact scope and optional settings text."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(BootstrapKey.MODE, "infisical")
    monkeypatch.setenv(BootstrapKey.CONFIG_YAML, "invalid local settings")
    for name, value in {
        BootstrapKey.SITE_URL: "https://vault.example.test",
        BootstrapKey.PROJECT_ID: "fixture-project",
        BootstrapKey.ENVIRONMENT: "test",
        BootstrapKey.CLIENT_ID: "fake-machine-id",
        BootstrapKey.CLIENT_SECRET: "fake-machine-secret",
    }.items():
        monkeypatch.setenv(name, value)

    requests: list[PreparedRequest] = []

    def respond(
        _adapter: object, request: PreparedRequest, **_options: object
    ) -> Response:
        requests.append(request)
        payload: dict[str, object] = (
            _LOGIN_RESULT
            if request.method == _LOGIN_METHOD
            else {"secrets": _secret_payload()}
        )
        response: Response = Response()
        response.status_code = HTTPStatus.OK
        response.raw = BytesIO(dumps(payload).encode())
        response.headers = {"Content-Type": "application/json"}
        response.encoding = "utf-8"
        response.url = request.url
        response.request = request
        return response

    monkeypatch.setattr(
        "app.settings.sources.infisical._VaultAdapter.send", respond
    )
    settings: Settings = load_settings()
    assert settings.job_max_queue_depth == _QUEUE_DEPTH
    assert settings.detector_compilation is CompilationMode.AUTO
    assert settings.refiner_compilation is CompilationMode.DYNAMIC
    assert settings.segmentation_password == _PASSWORD
    assert settings.webhook_signing_secret == _SIGNING
    assert len(requests) == _REQUEST_COUNT
    query: dict[str, list[str]] = parse_qs(
        urlsplit(str(requests[1].url)).query
    )
    assert query["secretPath"] == [_EXPECTED_SCOPE]
    assert requests[1].headers["Authorization"] == _EXPECTED_AUTH


def test_vault_failure_keeps_local_credentials_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing vault identity fails even when the local dotenv is valid."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(BootstrapKey.MODE, "infisical")
    monkeypatch.setenv(BootstrapKey.SITE_URL, "http://vault.example.test")
    (tmp_path / ".env").write_text(
        f"{EnvVar.SEGMENTATION_USERNAME}={_USERNAME}\n"
        f"{EnvVar.SEGMENTATION_PASSWORD}={_PASSWORD}\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=BootstrapText.VAULT_FAILED):
        read_infisical()
    with pytest.raises(RuntimeError, match=BootstrapText.VAULT_FAILED):
        load_settings()


@pytest.mark.parametrize(
    "document",
    [
        f"{EnvVar.SEGMENTATION_PASSWORD}: fake-private-value\n",
        "AUTH_MODE: none\n",
    ],
)
def test_yaml_rejects_private_or_flat_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, document: str
) -> None:
    """Require the structured public file and reject credentials in it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(BootstrapKey.MODE, "local")
    monkeypatch.delenv(BootstrapKey.CONFIG_FILE, raising=False)
    monkeypatch.delenv(BootstrapKey.CONFIG_YAML, raising=False)
    config_path: Path = tmp_path / DEFAULT_CONFIG
    config_path.parent.mkdir()
    config_path.write_text(document, encoding="utf-8")
    with pytest.raises(RuntimeError, match=BootstrapText.INVALID_YAML):
        load_settings()


__all__: list[str] = [
    "test_local_accepts_inline_yaml_without_file",
    "test_local_uses_yaml_and_dotenv",
    "test_missing_yaml_explains_how_to_select_configuration",
    "test_space_configuration_can_start_without_credentials",
    "test_vault_failure_keeps_local_credentials_out",
    "test_vault_loads_one_scope_and_uses_its_yaml",
    "test_yaml_rejects_private_or_flat_settings",
]
