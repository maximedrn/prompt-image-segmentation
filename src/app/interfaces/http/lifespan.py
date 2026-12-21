"""Run model startup and the job consumer for the HTTP process."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from logging import Logger, getLogger

from anyio import create_task_group
from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from app.application.capabilities import JobStore
from app.application.use_cases.process_job import consume
from app.bootstrap import Application, build
from app.infrastructure.inference.execution import maintain_idle_device_cache
from app.interfaces.http.failure_constants import LogMessage
from app.interfaces.http.job_segmenter import build_job_segmenter
from app.settings import Settings

_logger: Logger = getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
    """Build the wired application off the event loop.

    A failure is logged rather than fatal: the process stays up and the
    readiness probe keeps answering 503, which is a recoverable state
    instead of a restart loop.

    :param application: The FastAPI application being started.
    :type application: fastapi.FastAPI
    :returns: An async iterator yielding once.
    :rtype: collections.abc.AsyncGenerator[None]
    """
    settings: Settings = application.state.settings
    store: JobStore = application.state.store
    # Before the models: the store is what a probe and a poll need, and
    # neither should wait on several hundred megabytes of weights.
    await store.open()
    try:
        wired: Application = await run_in_threadpool(build, settings)
    # Model loading touches network, disk and driver: none of those may
    # take the process down at boot.
    except Exception:  # pylint: disable=broad-except
        _logger.exception(LogMessage.startup_failed)
        yield
        await store.close()
        return

    application.state.application = wired
    # One consumer per process, which is what the device lock already
    # implies: a second would only queue behind the first.
    async with create_task_group() as workers:
        workers.start_soon(maintain_idle_device_cache)
        workers.start_soon(
            consume,
            store,
            build_job_segmenter(wired),
            application.state.notifier,
        )
        yield
        workers.cancel_scope.cancel()
    await store.close()


__all__: list[str] = ["lifespan"]
