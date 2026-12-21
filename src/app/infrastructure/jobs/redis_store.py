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
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
)
from functools import partial
from math import ceil
from time import monotonic
from typing import Final, final

from anyio import create_task_group, move_on_after
from coredis import Redis
from coredis.commands import Script
from coredis.exceptions import RedisError
from coredis.response.types import StreamEntry

from app.application.capabilities.jobs import JobChangeWaiter
from app.application.jobs import (
    IdempotentRequest,
    JobClaim,
    JobFailure,
    JobPayload,
    JobResult,
)
from app.application.policies import JobPolicy
from app.domain import (
    Admission,
    Job,
    JobState,
    JobStoreUnavailable,
)
from app.infrastructure.jobs.constants import (
    Claiming,
    JobEvents,
    JobKeys,
    JobScripts,
)
from app.infrastructure.jobs.redis_documents import (
    IdempotencyDocument,
    JobDocument,
    PayloadDocument,
    ResultDocument,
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


async def _wait_for_change(changed: Event, disconnected: Event) -> None:
    await changed.wait()
    if disconnected.is_set():
        raise JobStoreUnavailable(JobEvents.subscription_lost)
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
            claim = IdempotencyDocument(
                request_hash=idempotency.request_hash,
                identifier=job.identifier,
            ).model_dump_json()
        async with _reachable():
            reply: object = await _ADMIT(
                client=self._client,
                keys=[
                    JobKeys.queue,
                    job_key,
                    payload_key,
                    image_key,
                    claim_key,
                    Claiming.wake_stream,
                ],
                args=[
                    job.identifier,
                    claim,
                    self._policy.max_queue_depth,
                    self._policy.retention_seconds,
                    JobDocument.of(job).model_dump_json(),
                    PayloadDocument.of(payload).model_dump_json(),
                    payload.image,
                    JobEvents.wakeup,
                    Claiming.wake_history,
                ],
            )
        if isinstance(reply, int):
            return Admission.accepted(reply - 1) if reply else Admission.full()
        if isinstance(reply, bytes) and idempotency is not None:
            record = IdempotencyDocument.model_validate_json(reply)
            if record.request_hash == idempotency.request_hash:
                return Admission.replay(record.identifier)
            return Admission.conflict()
        raise TypeError(Claiming.invalid_reply)

    async def _claim_once(self) -> JobClaim | int:
        async with _reachable():
            reply: object = await _CLAIM(
                client=self._client,
                keys=[
                    JobKeys.queue,
                    JobKeys.leases,
                    JobKeys.attempts,
                    Claiming.wake_stream,
                ],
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
                    ResultDocument(error=JobFailure.defect).model_dump_json(),
                    Claiming.wake_history,
                ],
            )
        match reply:
            case int() as wait_ms:
                return wait_ms
            case [
                int() as attempt,
                bytes() as state,
                bytes() as metadata,
                bytes() as image,
            ]:
                return JobClaim(
                    JobDocument.model_validate_json(state).job(),
                    PayloadDocument.model_validate_json(metadata).payload(
                        image
                    ),
                    attempt,
                    self._policy.renew_every,
                )
            case _:
                raise TypeError(Claiming.invalid_reply)

    async def claim(
        self, *, timeout: float | None = Claiming.timeout_seconds
    ) -> JobClaim | None:
        """Wait for an admissible job or for an expired lease.

        :param timeout: Optional caller deadline in seconds.
        :type timeout: float | None
        :returns: The claimed job or ``None`` when the wait elapsed.
        :rtype: app.application.jobs.JobClaim | None
        """
        deadline: float | None = (
            None if timeout is None else monotonic() + timeout
        )
        async with _reachable():
            latest = await self._client.xrevrange(
                Claiming.wake_stream, count=Claiming.wake_count
            )
        cursor: bytes | str = (
            latest[0].identifier if latest else Claiming.from_beginning
        )
        while True:  # pylint: disable=while-used
            outcome: JobClaim | int = await self._claim_once()
            if isinstance(outcome, JobClaim):
                return outcome
            remaining: int = Claiming.block_forever
            if deadline is not None:
                remaining = ceil(
                    (deadline - monotonic()) * Claiming.milliseconds
                )
                if remaining <= 0:
                    return None
            if outcome == Claiming.retry_immediately:
                continue
            if outcome != Claiming.no_lease:
                remaining = min(outcome, remaining) if remaining else outcome
            async with _reachable():
                changed: dict[bytes, tuple[StreamEntry, ...]] | None = (
                    await self._client.xread(
                        {Claiming.wake_stream: cursor},
                        count=Claiming.wake_count,
                        block=remaining,
                    )
                )
            if changed:
                cursor = changed[Claiming.wake_stream][-1].identifier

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
        job: Job = JobDocument.model_validate_json(document).job()
        if not job.terminal or stored_result is None:
            return job, None
        result: ResultDocument = ResultDocument.model_validate_json(
            stored_result
        )
        return job, JobResult(body=result.body, error=result.error)

    async def _listen(
        self,
        channel: str,
        subscribed: Event,
        changed: Event,
        disconnected: Event,
    ) -> None:
        try:
            async with self._client.pubsub(
                channels=[channel], ignore_subscribe_messages=False
            ) as subscription:
                subscribed.set()
                async for _ in subscription:
                    changed.set()
        except* (RedisError, OSError):
            disconnected.set()
        finally:
            disconnected.set()
            changed.set()
            subscribed.set()

    def watch(
        self, identifier: str
    ) -> AbstractAsyncContextManager[JobChangeWaiter]:
        """Wait for notifications from the active Redis subscription.

        :param identifier: Job whose changes the caller wants.
        :type identifier: str
        :returns: The scoped waiter for changes and disconnections.
        :rtype: contextlib.AbstractAsyncContextManager[JobChangeWaiter]
        """
        return self._watch_channel(JobEvents.channel_prefix + identifier)

    @asynccontextmanager
    async def _watch_channel(
        self, channel: str
    ) -> AsyncGenerator[JobChangeWaiter]:
        subscribed: Event = Event()
        changed: Event = Event()
        disconnected: Event = Event()
        async with create_task_group() as tasks:
            tasks.start_soon(
                self._listen, channel, subscribed, changed, disconnected
            )
            with move_on_after(JobEvents.subscribe_timeout_seconds):
                await subscribed.wait()
            if not subscribed.is_set():
                disconnected.set()
                changed.set()
            try:
                yield partial(_wait_for_change, changed, disconnected)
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
                        JobDocument.of(job).model_dump_json(),
                        (
                            str()
                            if result is None
                            else ResultDocument(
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
