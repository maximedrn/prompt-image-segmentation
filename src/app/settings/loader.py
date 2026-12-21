"""Assemble public YAML settings and credentials before opening resources."""

from pathlib import Path
from typing import Final

from pydantic import TypeAdapter
from yaml import YAMLError, safe_load

from app.application.policies import JobBackend
from app.settings.constants import SettingsFile
from app.settings.environment import (
    LocalCredentials,
    StartupInputs,
)
from app.settings.runtime import Settings
from app.settings.source_constants import (
    DEFAULT_CONFIG,
    MANAGED_CREDENTIALS,
    PUBLIC_SECTIONS,
    BootstrapKey,
    BootstrapText,
    Infisical,
    SecretsMode,
)
from app.settings.sources.infisical import read_infisical

_YAML_OBJECT: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(
    dict[str, object]
)


def _read_local_yaml(inputs: StartupInputs) -> str:
    if inputs.config_yaml is not None:
        return inputs.config_yaml
    path: Path = inputs.config_path or Path(DEFAULT_CONFIG)
    try:
        return path.read_text(encoding=SettingsFile.encoding)
    except FileNotFoundError:
        raise RuntimeError(BootstrapText.MISSING_CONFIG) from None


def _public_settings(document: str) -> dict[str, object]:
    sections: dict[str, object] = _YAML_OBJECT.validate_python(
        safe_load(document)
    )
    if not sections.keys() <= PUBLIC_SECTIONS.keys():
        raise ValueError(BootstrapText.INVALID_SETTING)
    settings: dict[str, object] = {}
    for section, section_value in sections.items():
        fields: dict[str, object] = _YAML_OBJECT.validate_python(section_value)
        aliases: dict[str, str] = PUBLIC_SECTIONS[section]
        if not fields.keys() <= aliases.keys():
            raise ValueError(BootstrapText.INVALID_SETTING)
        settings.update({aliases[key]: value for key, value in fields.items()})
    return settings


def _resolve_settings() -> Settings:
    inputs: StartupInputs = StartupInputs()
    if inputs.mode is SecretsMode.LOCAL:
        values: dict[str, object] = _public_settings(_read_local_yaml(inputs))
        values.update(LocalCredentials().model_dump(by_alias=True))
        return Settings.model_validate(values)
    snapshot: dict[str, str] = read_infisical()
    if (document := snapshot.pop(BootstrapKey.CONFIG_YAML, None)) is None:
        document = _read_local_yaml(inputs)
    values = _public_settings(document)
    for key in MANAGED_CREDENTIALS:
        values[key] = snapshot.get(key, Infisical.MISSING_CREDENTIAL)
    settings: Settings = Settings.model_validate(values)
    if settings.job_backend is JobBackend.REDIS and not settings.redis_url:
        raise RuntimeError(BootstrapText.MISSING_REDIS)
    return settings


def load_settings() -> Settings:
    """Load public YAML and resolve the selected secret source once.

    :returns: Validated settings shared by all components of the service.
    :rtype: Settings
    :raises RuntimeError: If startup configuration is unreadable or invalid.
    """
    try:
        return _resolve_settings()
    except (OSError, ValueError, YAMLError):
        raise RuntimeError(BootstrapText.INVALID_YAML) from None


__all__: list[str] = ["load_settings"]
