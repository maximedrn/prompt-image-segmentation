"""Names and bounds for selecting and loading the startup settings."""

from enum import StrEnum, unique
from typing import ClassVar, Final, final

from app.settings.constants import EnvVar


@unique
class SecretsMode(StrEnum):
    """Credential source used for one process lifetime."""

    LOCAL = "local"
    INFISICAL = "infisical"


@final
class BootstrapKey:
    """Inputs that select the credential source and settings document."""

    MODE: ClassVar[str] = "SECRETS_MODE"
    CONFIG_FILE: ClassVar[str] = "SEGMENTATION_CONFIG"
    CONFIG_YAML: ClassVar[str] = "SEGMENTATION_CONFIG_YAML"
    SITE_URL: ClassVar[str] = "INFISICAL_SITE_URL"
    PROJECT_ID: ClassVar[str] = "INFISICAL_PROJECT_ID"
    ENVIRONMENT: ClassVar[str] = "INFISICAL_ENVIRONMENT"
    CLIENT_ID: ClassVar[str] = "INFISICAL_CLIENT_ID"
    CLIENT_SECRET: ClassVar[str] = "INFISICAL_CLIENT_SECRET"
    CA_FILE: ClassVar[str] = "INFISICAL_CA_CERT_FILE"


@final
class Infisical:
    """Endpoints and request bounds for one startup snapshot."""

    SCOPE: ClassVar[str] = "/services/segmentation"
    TIMEOUT: ClassVar[float] = 10.0
    HTTPS: ClassVar[str] = "https"
    HTTPS_PREFIX: ClassVar[str] = "https://"
    REJECT_REDIRECTS: ClassVar[int] = 0
    DISABLE_CACHE: ClassVar[int] = 0
    ROOT: ClassVar[str] = "/"
    MISSING_CREDENTIAL: ClassVar[str] = ""


@final
class BootstrapText:
    """Failure messages that can safely be emitted to startup logs."""

    VAULT_FAILED: ClassVar[str] = (
        "Unable to load segmentation secrets from Infisical"
    )
    INVALID_ORIGIN: ClassVar[str] = "Infisical must use an HTTPS origin"
    DUPLICATE_SECRET: ClassVar[str] = "Infisical returned a duplicate setting"
    INVALID_YAML: ClassVar[str] = "Invalid segmentation YAML configuration"
    MISSING_CONFIG: ClassVar[str] = (
        "Segmentation YAML configuration file not found. "
        "Set SEGMENTATION_CONFIG or SEGMENTATION_CONFIG_YAML."
    )
    INVALID_SETTING: ClassVar[str] = (
        "YAML must contain supported public settings"
    )
    MISSING_REDIS: ClassVar[str] = "Infisical did not supply REDIS_URL"


DEFAULT_CONFIG: str = "config/config.yaml"
PUBLIC_SECTIONS: Final[dict[str, dict[str, str]]] = {
    "security": {"auth": EnvVar.AUTH_MODE},
    "ui": {"enabled": EnvVar.ENABLE_UI, "path": EnvVar.UI_MOUNT_PATH},
    "models": {
        "segmenter": EnvVar.SEGMENTER,
        "detector_compilation": EnvVar.DETECTOR_COMPILATION,
        "refiner_compilation": EnvVar.REFINER_COMPILATION,
        "detection_score_threshold": EnvVar.DETECTION_SCORE_THRESHOLD,
        "text_score_threshold": EnvVar.TEXT_SCORE_THRESHOLD,
        "face_score_threshold": EnvVar.FACE_SCORE_THRESHOLD,
        "reliability_threshold": EnvVar.RELIABILITY_THRESHOLD,
        "minimum_confidence": EnvVar.MINIMUM_CONFIDENCE,
    },
    "mask": {
        "padding_percentage": EnvVar.MASK_PADDING_PERCENTAGE,
        "dilation_percentage": EnvVar.DILATION_PERCENTAGE,
    },
    "queue": {
        "backend": EnvVar.JOB_BACKEND,
        "retention_seconds": EnvVar.JOB_RETENTION_SECONDS,
        "max_depth": EnvVar.JOB_MAX_QUEUE_DEPTH,
    },
    "callbacks": {
        "timeout_seconds": EnvVar.WEBHOOK_TIMEOUT_SECONDS,
        "max_attempts": EnvVar.WEBHOOK_MAX_ATTEMPTS,
        "initial_backoff_seconds": EnvVar.WEBHOOK_INITIAL_BACKOFF_SECONDS,
        "allow_insecure": EnvVar.WEBHOOK_ALLOW_INSECURE,
        "allow_private_hosts": EnvVar.WEBHOOK_ALLOW_PRIVATE_HOSTS,
    },
    "limits": {
        "max_upload_bytes": EnvVar.MAX_UPLOAD_BYTES,
        "max_image_pixels": EnvVar.MAX_IMAGE_PIXELS,
    },
    "rate_limit": {
        "requests": EnvVar.RATE_LIMIT_REQUESTS,
        "window_seconds": EnvVar.RATE_LIMIT_WINDOW_SECONDS,
        "max_tracked_clients": EnvVar.MAX_TRACKED_CLIENTS,
    },
}
MANAGED_CREDENTIALS: frozenset[str] = frozenset((
    EnvVar.SEGMENTATION_USERNAME,
    EnvVar.SEGMENTATION_PASSWORD,
    EnvVar.WEBHOOK_SIGNING_SECRET,
    EnvVar.REDIS_URL,
))


__all__: list[str] = [
    "BootstrapKey",
    "BootstrapText",
    "DEFAULT_CONFIG",
    "Infisical",
    "MANAGED_CREDENTIALS",
    "PUBLIC_SECTIONS",
    "SecretsMode",
]
