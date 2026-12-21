"""HTTP paths, transport headers and protocol settings."""

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import ClassVar, Literal, final


@unique
class HealthState(StrEnum):
    """Values the two probes report."""

    OK = "ok"
    READY = "ready"


@final
@dataclass(frozen=True, slots=True)
class HttpRoute:
    """Every public path, in one place."""

    health: ClassVar[str] = "/healthz"
    ready: ClassVar[str] = "/readyz"
    segmenters: ClassVar[str] = "/segmenters"
    jobs: ClassVar[str] = "/jobs"
    job: ClassVar[str] = "/jobs/{identifier}"
    job_events: ClassVar[str] = "/jobs/{identifier}/events"
    #: FastAPI's own, at their default locations.
    docs: ClassVar[str] = "/docs"
    redoc: ClassVar[str] = "/redoc"
    openapi: ClassVar[str] = "/openapi.json"


@final
@dataclass(frozen=True, slots=True)
class HttpVerb:
    """Methods, lowercased the way the generated document spells them."""

    get: ClassVar[str] = "get"
    post: ClassVar[str] = "post"
    delete: ClassVar[str] = "delete"


@final
@dataclass(frozen=True, slots=True)
class SocketRules:
    """How the event socket behaves, and how it says goodbye.

    Close codes are the RFC 6455 ones: 1000 for a clean end, 1008 for a
    policy violation, which covers both a refused credential and a job
    that does not exist.
    """

    normal_close: ClassVar[int] = 1000
    policy_violation: ClassVar[int] = 1008
    #: RFC 6455 has no "too many requests", and 1013 is the registered
    #: way to say the same thing to a socket.
    try_again_later: ClassVar[int] = 1013


@final
@dataclass(frozen=True, slots=True)
class RetryAfter:
    """How long a refused caller is told to wait, in seconds."""

    #: The queue drains at the pace of one accelerator, so a short
    #: retry is honest: a full queue is not full for long.
    queue_full: ClassVar[int] = 5
    #: An outage is not measured in seconds the way a full queue is, so
    #: this is a hint to back off rather than a promise.
    store_unavailable: ClassVar[int] = 10


@final
@dataclass(frozen=True, slots=True)
class HeaderName:
    """Response headers this service sets."""

    retry_after: ClassVar[str] = "Retry-After"
    authenticate: ClassVar[str] = "WWW-Authenticate"
    #: Read from the request, not set on the response. Named here with
    #: the others because it is part of the same published contract.
    idempotency_key: ClassVar[str] = "Idempotency-Key"


@final
class AuthRules:
    """Facts about who a caller is, beyond whether they are allowed in."""

    #: Names a caller who presented nothing, which only happens when
    #: authentication is off. A word rather than an empty string, so a
    #: scope is never blank.
    anonymous_principal: ClassVar[str] = "anonymous"

    #: Longest idempotency key the service will store. Room for a UUID,
    #: a ULID or a caller's own composite key; bounded here rather than
    #: left to whatever header limit a deployment happens to run with,
    #: because the key becomes part of a stored key.
    idempotency_key_max: ClassVar[int] = 255


@final
@dataclass(frozen=True, slots=True)
class BasicScheme:
    """How Basic credentials arrive, and how they are taken apart."""

    header: ClassVar[str] = "authorization"
    prefix: ClassVar[str] = "Basic "
    separator: ClassVar[str] = ":"
    missing_credential: ClassVar[str] = ""


@final
@dataclass(frozen=True, slots=True)
class Decoding:
    """How far Pillow is allowed to go with a malformed upload."""

    #: Pillow refuses a truncated file by default. Accepting one is
    #: deliberate - a browser upload cut short is the caller's accident,
    #: not an attack - and only holds because the pixel ceiling caps
    #: what a malformed file can allocate.
    load_truncated: ClassVar[bool] = True
    #: Turns Pillow's decompression-bomb warning into the exception the
    #: decoder already treats as the client's problem. Typed as the
    #: literal ``warnings.filterwarnings`` accepts, not as ``str``.
    bomb_action: ClassVar[Literal["error"]] = "error"


@final
@dataclass(frozen=True, slots=True)
class RateLimitValues:
    """What the limiter answers with when nothing is refused."""

    #: A client whose address the transport could not determine. They
    #: share one budget, which is the safe direction to err in.
    unknown_client: ClassVar[str] = "unknown"
    no_wait: ClassVar[float] = 0.0
    empty_window: ClassVar[tuple[int, float]] = (0, 0.0)


@final
@dataclass(frozen=True, slots=True)
class AuthScheme:
    """Authentication scheme presented in a challenge."""

    basic: ClassVar[str] = "Basic"


@final
@dataclass(frozen=True, slots=True)
class FormField:
    """Multipart field names of ``POST /jobs``."""

    image: ClassVar[str] = "image"
    prompt: ClassVar[str] = "prompt"
    person_mode: ClassVar[str] = "person_mode"
    segmenter: ClassVar[str] = "segmenter"


@final
@dataclass(frozen=True, slots=True)
class StateKey:
    """Names of what the factory hangs off ``app.state``.

    ``getattr`` needs the name as text, which is exactly the kind of
    string that goes stale silently when the attribute is renamed.
    """

    application: ClassVar[str] = "application"


@final
@dataclass(frozen=True, slots=True)
class Serialisation:
    """How a Pydantic model is dumped for the wire.

    ``json`` rather than ``python``: the transport sends JSON, so enums
    and floats have to be resolved before they reach a response.
    """

    json_mode: ClassVar[Literal["json"]] = "json"


__all__: list[str] = [
    "AuthRules",
    "AuthScheme",
    "BasicScheme",
    "Decoding",
    "FormField",
    "HeaderName",
    "HealthState",
    "HttpRoute",
    "HttpVerb",
    "RateLimitValues",
    "RetryAfter",
    "Serialisation",
    "SocketRules",
    "StateKey",
]
