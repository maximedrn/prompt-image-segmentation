"""Literals of the Redis job store."""

from dataclasses import dataclass
from typing import ClassVar, final


@final
@dataclass(frozen=True, slots=True)
class JobKeys:
    """Redis key prefixes, and the one list that orders the work."""

    job: ClassVar[str] = "job:"
    payload: ClassVar[str] = "job:payload:"
    image: ClassVar[str] = "job:image:"
    result: ClassVar[str] = "job:result:"
    #: One per idempotency key, holding the request hash and the job the
    #: first submission created. Carries the same TTL as the job it
    #: names: a record outliving its job would answer a replay with an
    #: identifier that no longer resolves.
    idempotency: ClassVar[str] = "job:idempotency:"
    scope_separator: ClassVar[str] = ":"
    queue: ClassVar[str] = "jobs:queue"


@final
@dataclass(frozen=True, slots=True)
class Claiming:
    """How a worker waits on an empty queue."""

    #: How long ``claim`` waits before answering ``None``, which is what
    #: lets a shutdown interrupt the worker promptly.
    timeout_seconds: ClassVar[int] = 5
    #: ``BLPOP`` answers ``(key, value)``; only the value is of interest.
    popped_value: ClassVar[int] = 1


@final
@dataclass(frozen=True, slots=True)
class JobEvents:
    """Redis notification channel and recovery interval."""

    channel_prefix: ClassVar[str] = "job:events:"
    wakeup: ClassVar[str] = "changed"
    recheck_seconds: ClassVar[float] = 1.0


@final
class HashRules:
    """How the digest is built, named so the contract is readable."""

    #: Preserve the separator between the image digest and settings JSON.
    separator: ClassVar[bytes] = b"\x00"
    #: Canonical JSON uses stable key order and omits whitespace.
    sort_keys: ClassVar[bool] = True
    separators: ClassVar[tuple[str, str]] = (",", ":")
    prompt: ClassVar[str] = "prompt"
    backend: ClassVar[str] = "backend"
    person_mode: ClassVar[str] = "person_mode"
    options: ClassVar[str] = "options"


__all__: list[str] = ["Claiming", "JobEvents", "JobKeys", "HashRules"]
