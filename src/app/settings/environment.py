"""Inputs read from the process environment and local dotenv."""

from pathlib import Path
from typing import ClassVar

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.settings.constants import Defaults, EnvVar, SettingsFile
from app.settings.source_constants import BootstrapKey, SecretsMode


class StartupInputs(BaseSettings):
    """Select the settings document and credential source."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=SettingsFile.path,
        env_file_encoding=SettingsFile.encoding,
        extra=SettingsFile.extra,
        hide_input_in_errors=True,
    )

    mode: SecretsMode = Field(
        default=SecretsMode.LOCAL, alias=BootstrapKey.MODE
    )
    config_path: Path | None = Field(
        default=None, alias=BootstrapKey.CONFIG_FILE
    )
    config_yaml: str | None = Field(
        default=None, alias=BootstrapKey.CONFIG_YAML
    )


class LocalCredentials(BaseSettings):
    """Read only credentials from the environment and local dotenv."""

    model_config: ClassVar[SettingsConfigDict] = StartupInputs.model_config

    username: str | None = Field(
        default=None, alias=EnvVar.SEGMENTATION_USERNAME
    )
    password: str | None = Field(
        default=None, alias=EnvVar.SEGMENTATION_PASSWORD
    )
    redis_url: str = Field(default=Defaults.REDIS_URL, alias=EnvVar.REDIS_URL)
    signing_secret: str = Field(
        default=Defaults.WEBHOOK_SIGNING_SECRET,
        alias=EnvVar.WEBHOOK_SIGNING_SECRET,
    )


__all__: list[str] = ["LocalCredentials", "SecretsMode", "StartupInputs"]
