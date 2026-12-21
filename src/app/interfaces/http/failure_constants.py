"""Failure codes, caller messages and transport log messages."""

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import ClassVar, final


@unique
class ErrorCode(StrEnum):
    """Machine-readable code every failure body carries.

    Clients branch on this and never parse ``message``.
    """

    UNAUTHORIZED = "unauthorized"
    INVALID_PROMPT = "invalid_prompt"
    NO_DETECTION = "no_detection"
    AGE_RESTRICTED = "age_restricted"
    UNKNOWN_BACKEND = "unknown_backend"
    UNKNOWN_JOB = "unknown_job"
    QUEUE_FULL = "queue_full"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"
    IDEMPOTENCY_KEY_TOO_LONG = "idempotency_key_too_long"
    ALREADY_STARTED = "already_started"
    INVALID_CALLBACK = "invalid_callback"
    INVALID_IMAGE = "invalid_image"
    UPLOAD_TOO_LARGE = "upload_too_large"
    RATE_LIMITED = "rate_limited"
    OUT_OF_MEMORY = "out_of_memory"
    UNAVAILABLE_FEATURE = "unavailable_feature"
    STORE_UNAVAILABLE = "store_unavailable"
    NOT_READY = "not_ready"
    INTERNAL = "internal"


@final
@dataclass(frozen=True, slots=True)
class Message:
    """Caller-facing text. Deliberately free of internal detail."""

    authentication_required: ClassVar[str] = "Authentication required."
    invalid_credentials: ClassVar[str] = "Invalid credentials."
    rate_limited: ClassVar[str] = "Rate limit exceeded."
    empty_upload: ClassVar[str] = "Empty upload."
    models_loading: ClassVar[str] = "Models are still loading."
    internal: ClassVar[str] = "Internal server error."
    feature_unavailable: ClassVar[str] = (
        "This feature is not installed on the server."
    )
    ui_unavailable: ClassVar[str] = (
        "ENABLE_UI is on, but gradio is not installed. Install the "
        "'ui' extra, or rebuild the image with ENABLE_UI=true."
    )
    out_of_memory: ClassVar[str] = (
        "Not enough device memory for this image. Retry with a smaller one."
    )


@final
@dataclass(frozen=True, slots=True)
class FailureText:
    """Templates for the caller-facing half of a typed failure.

    Formatted at the boundary rather than spelled inline, so the wording
    a caller reads lives beside every other string this layer emits.
    """

    unknown_segmenter: ClassVar[str] = (
        "Unknown segmenter {requested!r}. Available: {available}."
    )
    invalid_image: ClassVar[str] = "Invalid image: {detail}"
    upload_too_large: ClassVar[str] = "Upload exceeds {limit} bytes."
    no_detection: ClassVar[str] = "No detection for prompt {prompt!r}."


@final
@dataclass(frozen=True, slots=True)
class LogMessage:
    """Format strings the transport logs with.

    ``%s`` placeholders rather than f-strings: logging interpolates
    lazily, so a suppressed record costs nothing to not format.
    """

    device_exhausted: ClassVar[str] = "Device exhausted: %s"
    face_unavailable: ClassVar[str] = "Face analysis unavailable: %s"
    model_unavailable: ClassVar[str] = "Model %s unavailable: %s"
    store_unavailable: ClassVar[str] = "Job store unavailable: %s"
    unhandled: ClassVar[str] = "Unhandled defect: %s"
    startup_failed: ClassVar[str] = "Startup failed, staying unready"


@final
@dataclass(frozen=True, slots=True)
class JobMessage:
    """Caller-facing text the queue and its deliveries produce."""

    unknown: ClassVar[str] = "No such job, or it has expired."
    queue_full: ClassVar[str] = "The queue is full. Retry shortly."
    idempotency_key_too_long: ClassVar[str] = (
        "Idempotency-Key is longer than the service accepts."
    )
    idempotency_conflict: ClassVar[str] = (
        "This Idempotency-Key was already used for a different request. "
        "Reuse the key only to retry the identical submission."
    )
    store_unavailable: ClassVar[str] = (
        "The job store is unreachable. This is an outage, not your "
        "request: retry shortly."
    )
    callback_disabled: ClassVar[str] = (
        "Webhooks are not configured on this server: set "
        "WEBHOOK_SIGNING_SECRET, or use the job WebSocket."
    )
    callback_refused: ClassVar[str] = (
        "callback_url must be an https address that resolves to a public host."
    )
    already_started: ClassVar[str] = (
        "This job has already started; only a queued job can be cancelled."
    )


__all__: list[str] = [
    "ErrorCode",
    "FailureText",
    "JobMessage",
    "LogMessage",
    "Message",
]
