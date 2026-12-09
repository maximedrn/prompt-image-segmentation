"""Redis-backed job store.

Implements :class:`~app.application.capabilities.JobStore`. The only
module that knows Redis exists.

Four keys per job, not one: the state changes on every transition, the
metadata is written once and read once, the image is megabytes that
nothing else wants dragged along, and the result is more of the same.
Splitting them means a poll reads a small document instead of the
pixels with it.

The image is stored as the bytes that arrived, so the client speaks
binary and the JSON documents are parsed straight from bytes. That is
what keeps a base64 round trip - and the third of a copy it adds - out
of the hot path.

A sorted set tracks lease deadlines using the Redis clock. The scripts
move work from the queue to a lease and fence every subsequent write.
An abandoned lease can be acquired again while its documents are kept.

coredis rather than redis-py: every command is typed exactly, so no
reply arrives as ``Awaitable[T] | T`` and nothing here needs a cast to
be read. Its connection pool has a lifetime, which is what :meth:`open`
and :meth:`close` exist to give it.

Pending and terminal documents keep the configured TTL. Claims and
renewals retain active documents through the lease and the recovery
window.
"""

from asyncio import Event
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from time import monotonic
from typing import Final, Self, final

from anyio import create_task_group, move_on_after
from coredis import Redis
from coredis.commands import Script
from coredis.exceptions import RedisError
from pydantic import BaseModel, ConfigDict, Field

from app.application.capabilities.jobs import JobChangeWaiter
from app.application.jobs import (
    IdempotentRequest,
    JobClaim,
    JobFailure,
    JobPayload,
    JobResult,
)
from app.application.jobs.results import SegmentSchema
from app.application.policies import JobPolicy, SegmentOptions
from app.domain import (
    Admission,
    Job,
    JobMilestone,
    JobStage,
    JobState,
    JobStoreUnavailable,
)
from app.infrastructure.jobs.constants import (
    Claiming,
    JobEvents,
    JobKeys,
    JobScripts,
)

_ADMIT: Final[Script[bytes]] = Script(script=JobScripts.admit)
_CLAIM: Final[Script[bytes]] = Script(script=JobScripts.claim)
_RENEW: Final[Script[bytes]] = Script(script=JobScripts.renew)
_WRITE: Final[Script[bytes]] = Script(script=JobScripts.write)


@asynccontextmanager
async def _reachable() -> AsyncGenerator[None]:
    """Translate a Redis outage into something the transport knows.

    This module is the only one allowed to know Redis exists, so it is
    also the only one that can stop a ``RedisError`` from reaching the
    catch-all handler and being reported as an internal defect. An
    unreachable dependency is a 503, not a 500.

    :returns: A context manager guarding one exchange with the server.
    :rtype: collections.abc.AsyncGenerator[None]
    :raises app.domain.errors.JobStoreUnavailable: If Redis fails.
    """
    try:
        yield
    except (RedisError, OSError) as error:
        raise JobStoreUnavailable(detail=str(error)) from error


@final
class _PayloadDocument(BaseModel):
    """How a payload's metadata is written to and read from the store.

    Pydantic here for the same reason as at the HTTP boundary: what
    comes back out of a store is untrusted text until something has
    checked its shape. The image travels beside this, as bytes.
    """

    model_config = ConfigDict(frozen=True)

    prompt: str
    backend: str
    person_mode: bool
    options: SegmentOptions
    callback_url: str | None = None
    negative_prompt: str | None = Field(
        default=None, exclude_if=lambda prompt: prompt is None
    )

    @classmethod
    def of(cls, payload: JobPayload) -> Self:
        """Project a payload onto its stored form, image excepted.

        :param payload: What the worker will need.
        :type payload: app.application.jobs.JobPayload
        :returns: The storable document.
        :rtype: _PayloadDocument
        """
        return cls(
            prompt=payload.prompt,
            backend=payload.backend,
            person_mode=payload.person_mode,
            options=payload.options,
            callback_url=payload.callback_url,
            negative_prompt=payload.negative_prompt,
        )

    def payload(self, image: bytes) -> JobPayload:
        """Rebuild the payload as it was accepted.

        :param image: The bytes stored alongside this document.
        :type image: bytes
        :returns: The payload.
        :rtype: app.application.jobs.JobPayload
        """
        return JobPayload(
            image=image,
            prompt=self.prompt,
            backend=self.backend,
            person_mode=self.person_mode,
            options=self.options,
            callback_url=self.callback_url,
            negative_prompt=self.negative_prompt,
        )


@final
class _IdempotencyDocument(BaseModel):
    """What one spent idempotency key remembers.

    The hash is what tells a replay from a conflict: the same key with
    the same request is the client retrying, and with a different one it
    is a client reusing a key it should not have. Only the hash is kept,
    never the request -- comparing digests answers the question, and
    storing the payload twice would double what an abandoned key costs.
    """

    model_config = ConfigDict(frozen=True)

    request_hash: str
    identifier: str


@final
class _JobDocument(BaseModel):
    """How a job's state is written to and read from the store."""

    model_config = ConfigDict(frozen=True)

    identifier: str
    state: JobState
    created_at: float
    updated_at: float
    error: str | None = None
    milestones: tuple[JobMilestone, ...] = Field(
        default=(), max_length=len(JobStage)
    )

    @classmethod
    def of(cls, job: Job) -> Self:
        """Project a job onto its stored form.

        :param job: The job to record.
        :type job: app.domain.Job
        :returns: The storable document.
        :rtype: _JobDocument
        """
        return cls(
            identifier=job.identifier,
            state=job.state,
            created_at=job.created_at,
            updated_at=job.updated_at,
            error=job.error,
            milestones=job.milestones,
        )

    def job(self) -> Job:
        """Rebuild the recorded job.

        :returns: The job.
        :rtype: app.domain.Job
        """
        return Job(
            identifier=self.identifier,
            state=self.state,
            created_at=self.created_at,
            updated_at=self.updated_at,
            error=self.error,
            milestones=self.milestones,
        )


@final
class _ResultDocument(BaseModel):
    """How a finished job's answer is stored.

    ``body`` is the model, so what comes back out of Redis is validated
    against the schema before anything reads a field of it - which is
    the whole reason a document sits between the store and the wire.
    """

    model_config = ConfigDict(frozen=True)

    body: SegmentSchema | None = None
    error: str | None = None


async def _wait_for_change(changed: Event) -> None:
    with move_on_after(JobEvents.recheck_seconds):
        await changed.wait()
    changed.clear()


@final
class RedisJobStore:
    """Stores jobs, payloads and results in Redis."""

    def __init__(self, client: Redis[bytes], policy: JobPolicy) -> None:
        """Bind a client to its retention policy.

        :param client: Redis client, speaking bytes.
        :type client: coredis.Redis[bytes]
        :param policy: Retention and queue bounds.
        :type policy: app.application.policies.JobPolicy
        """
        self._client: Redis[bytes] = client
        self._policy: JobPolicy = policy
        self._pool: AsyncExitStack = AsyncExitStack()
        self._opened: bool = False

    async def open(self) -> None:
        """Enter the client's connection pool.

        coredis binds a pool to a scope rather than connecting lazily,
        so the store has to hold that scope for as long as it serves.
        """
        await self._pool.enter_async_context(self._client)
        self._opened = True

    async def close(self) -> None:
        """Release the connection pool."""
        self._opened = False
        await self._pool.aclose()

    # A method for symmetry with the rest of the store, which the
    # instance-free form would break for no gain.
    # pylint: disable-next=no-self-use
    def _keys(self, identifier: str) -> tuple[str, str, str, str]:
        """Return the four keys one job occupies.

        :param identifier: Job identity.
        :type identifier: str
        :returns: ``(job, payload, image, result)`` key names.
        :rtype: tuple[str, str, str, str]
        """
        return (
            JobKeys.job + identifier,
            JobKeys.payload + identifier,
            JobKeys.image + identifier,
            JobKeys.result + identifier,
        )

    async def ready(self) -> bool:
        """Report whether the server answers.

        Swallows the failure rather than raising: a probe asking "can
        you serve?" wants an answer, and "no" is one of them.

        :returns: ``True`` when Redis replies to a ping.
        :rtype: bool
        """
        # Before the pool is entered there is nothing to ask, and
        # coredis says so with a bare ``RuntimeError``. Answering from
        # the flag keeps that out of the probe, which wants a verdict
        # rather than a traceback.
        if not self._opened:
            return False
        try:
            await self._client.ping()
        # Anything from a refused connection to a failed auth means the
        # same thing to a caller: this store cannot take work now.
        except (RedisError, OSError):
            return False
        return True

    @property
    def _lease_ms(self) -> int:
        return round(self._policy.lease_seconds * Claiming.milliseconds)

    async def enqueue(
        self,
        job: Job,
        payload: JobPayload,
        idempotency: IdempotentRequest | None = None,
    ) -> Admission:
        """Atomically store an admissible job and signal the worker.

        :param job: The freshly queued job.
        :type job: app.domain.Job
        :param payload: Everything the worker will need.
        :type payload: app.application.jobs.JobPayload
        :param idempotency: The caller's key and request hash, when supplied.
        :type idempotency: app.application.jobs.IdempotentRequest | None
        :returns: What became of the submission.
        :rtype: app.domain.Admission
        """
        job_key, payload_key, image_key, _ = self._keys(job.identifier)
        claim_key: str = JobKeys.queue
        claim: str = str()
        if idempotency is not None:
            claim_key = (
                JobKeys.idempotency
                + idempotency.scope
                + JobKeys.scope_separator
                + idempotency.key
            )
            claim = _IdempotencyDocument(
                request_hash=idempotency.request_hash,
                identifier=job.identifier,
            ).model_dump_json()
        async with _reachable():
            reply: object = await _ADMIT(
                client=self._client,
                keys=[
                    JobKeys.queue,
                    JobKeys.wake,
                    job_key,
                    payload_key,
                    image_key,
                    claim_key,
                ],
                args=[
                    job.identifier,
                    claim,
                    self._policy.max_queue_depth,
                    self._policy.retention_seconds,
                    _JobDocument.of(job).model_dump_json(),
                    _PayloadDocument.of(payload).model_dump_json(),
                    payload.image,
                    JobEvents.wakeup,
                ],
            )
        if isinstance(reply, int):
            return Admission.accepted(reply - 1) if reply else Admission.full()
        if isinstance(reply, bytes) and idempotency is not None:
            record = _IdempotencyDocument.model_validate_json(reply)
            if record.request_hash == idempotency.request_hash:
                return Admission.replay(record.identifier)
            return Admission.conflict()
        raise TypeError(Claiming.invalid_reply)

    async def _claim_once(self) -> JobClaim | None:
        async with _reachable():
            reply: object = await _CLAIM(
                client=self._client,
                keys=[JobKeys.queue, JobKeys.leases, JobKeys.attempts],
                args=[
                    Claiming.batch_size,
                    self._lease_ms,
                    self._policy.retention_seconds,
                    self._policy.max_attempts,
                    JobKeys.job,
                    JobKeys.payload,
                    JobKeys.image,
                    JobKeys.result,
                    JobEvents.channel_prefix,
                    JobEvents.wakeup,
                    JobState.QUEUED,
                    JobState.RUNNING,
                    JobState.FAILED,
                    JobFailure.defect,
                    _ResultDocument(error=JobFailure.defect).model_dump_json(),
                ],
            )
        match reply:
            case None | False:
                return None
            case [
                int() as attempt,
                bytes() as state,
                bytes() as metadata,
                bytes() as image,
            ]:
                return JobClaim(
                    _JobDocument.model_validate_json(state).job(),
                    _PayloadDocument.model_validate_json(metadata).payload(
                        image
                    ),
                    attempt,
                    self._policy.renew_every,
                )
            case _:
                raise TypeError(Claiming.invalid_reply)

    async def claim(self) -> JobClaim | None:
        """Wait for an admissible job or for an expired lease.

        The wake list carries only a signal. Losing it between a pop
        and a claim leaves the job in the durable list.

        :returns: The claimed job or ``None`` when the wait elapsed.
        :rtype: app.application.jobs.JobClaim | None
        """
        deadline: float = monotonic() + Claiming.timeout_seconds
        while True:  # pylint: disable=while-used
            if (claimed := await self._claim_once()) is not None:
                return claimed
            if (remaining := deadline - monotonic()) <= 0:
                return None
            async with _reachable():
                await self._client.blpop(
                    [JobKeys.wake],
                    timeout=min(remaining, Claiming.recheck_seconds),
                )

    async def renew(self, identifier: str, attempt: int) -> bool:
        """Extend the live lease for exactly one attempt.

        :param identifier: The job identity.
        :type identifier: str
        :param attempt: The claim's fencing token.
        :type attempt: int
        :returns: Whether the attempt still owns the job.
        :rtype: bool
        """
        job_key, payload_key, image_key, _ = self._keys(identifier)
        async with _reachable():
            return (
                await _RENEW(
                    client=self._client,
                    keys=[
                        JobKeys.leases,
                        JobKeys.attempts,
                        job_key,
                        payload_key,
                        image_key,
                    ],
                    args=[
                        identifier,
                        attempt,
                        self._lease_ms,
                        self._policy.retention_seconds,
                    ],
                )
                == 1
            )

    async def read(
        self, identifier: str
    ) -> tuple[Job, JobResult | None] | None:
        """Look a job up by identity.

        Both keys are fetched together: the result is absent until the
        job is terminal, and an absent key costs nothing to ask for.

        :param identifier: What the caller was handed at acceptance.
        :type identifier: str
        :returns: The job and its result when finished, or ``None`` when
            no such job exists or it has expired.
        :rtype: tuple[app.domain.Job, app.application.jobs.JobResult
            | None] | None
        """
        job_key, _, _, result_key = self._keys(identifier)
        async with _reachable():
            stored: tuple[bytes | None, ...] = await self._client.mget(
                [job_key, result_key]
            )
        document, stored_result = stored
        if document is None:
            return None
        job: Job = _JobDocument.model_validate_json(document).job()
        if not job.terminal or stored_result is None:
            return job, None
        result: _ResultDocument = _ResultDocument.model_validate_json(
            stored_result
        )
        return job, JobResult(body=result.body, error=result.error)

    async def _listen(
        self, identifier: str, subscribed: Event, changed: Event
    ) -> None:
        channel: str = JobEvents.channel_prefix + identifier
        try:
            async with self._client.pubsub(
                channels=[channel], ignore_subscribe_messages=True
            ) as subscription:
                subscribed.set()
                async for _ in subscription:
                    changed.set()
        except* (RedisError, OSError):
            # The watcher still reads the saved state after a timeout.
            pass
        finally:
            subscribed.set()

    @asynccontextmanager
    async def watch(self, identifier: str) -> AsyncGenerator[JobChangeWaiter]:
        """Wait for job changes, with a timed check if a message is lost.

        :param identifier: Job whose changes the caller wants.
        :type identifier: str
        :yields: A waiter that wakes up on a notification or timeout.
        :rtype: collections.abc.AsyncGenerator[JobChangeWaiter]
        """
        subscribed: Event = Event()
        changed: Event = Event()
        async with create_task_group() as tasks:
            tasks.start_soon(self._listen, identifier, subscribed, changed)
            with move_on_after(JobEvents.recheck_seconds):
                await subscribed.wait()
            try:
                yield partial(_wait_for_change, changed)
            finally:
                tasks.cancel_scope.cancel()

    async def write(
        self,
        job: Job,
        result: JobResult | None = None,
        *,
        attempt: int | None = None,
    ) -> bool:
        """Publish the next state while the attempt still owns the job.

        :param job: The moved job.
        :type job: app.domain.Job
        :param result: What it produced, when it produced anything.
        :type result: app.application.jobs.JobResult | None
        :param attempt: The claim's fencing token, omitted for cancellation.
        :type attempt: int | None
        :returns: Whether the transition was committed.
        :rtype: bool
        """
        if attempt is None and job.state is not JobState.CANCELLED:
            return False
        job_key, payload_key, image_key, result_key = self._keys(
            job.identifier
        )
        async with _reachable():
            return (
                await _WRITE(
                    client=self._client,
                    keys=[
                        JobKeys.leases,
                        JobKeys.attempts,
                        job_key,
                        payload_key,
                        image_key,
                        result_key,
                        JobEvents.channel_prefix + job.identifier,
                    ],
                    args=[
                        job.identifier,
                        str() if attempt is None else attempt,
                        self._policy.retention_seconds,
                        _JobDocument.of(job).model_dump_json(),
                        (
                            str()
                            if result is None
                            else _ResultDocument(
                                body=result.body, error=result.error
                            ).model_dump_json()
                        ),
                        int(job.terminal),
                        JobEvents.wakeup,
                        JobState.QUEUED,
                    ],
                )
                == 1
            )

    async def depth(self) -> int:
        """Report how many jobs are waiting.

        Advisory: :meth:`enqueue` is what actually enforces the ceiling.
        This exists so a caller can be turned away before it pays for an
        upload, and so a poll can be told its place in line.

        :returns: Length of the queue, ignoring work already claimed.
        :rtype: int
        """
        async with _reachable():
            waiting: int = await self._client.llen(JobKeys.queue)
        return waiting


def connect(policy: JobPolicy) -> Redis[bytes]:
    """Open the Redis connection the store will use.

    Built, not connected: the pool opens when the store is opened, so
    an unreachable Redis surfaces on the readiness probe rather than
    preventing the process from starting and answering one.

    :param policy: Where Redis lives and how long it keeps things.
    :type policy: app.application.policies.JobPolicy
    :returns: A client speaking bytes, because one of the four values a
        job occupies is an image.
    :rtype: coredis.Redis[bytes]
    """
    return Redis.from_url(policy.url)


__all__: list[str] = ["RedisJobStore", "connect"]
