"""The event socket: one job's transitions, pushed as they happen.

A router of its own: the job router's dependencies expect a ``Request``,
which a WebSocket upgrade does not carry. Its credentials are checked in
the handler instead, and a refusal closes the socket rather than
answering a status a socket cannot carry.
"""

from asyncio import sleep
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from functools import partial

from anyio import create_task_group
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from app.application.capabilities import JobStore
from app.application.capabilities.jobs import JobChangeWaiter, JobUpdates
from app.domain import Job
from app.interfaces.http.auth import socket_authorised
from app.interfaces.http.constants import (
    HttpRoute,
    OpenApiTag,
    Serialisation,
    SocketRules,
)
from app.interfaces.http.rate_limit import within_rate_limit
from app.interfaces.http.routes.dependencies import body_of
from app.interfaces.http.schemas import JobSchema
from app.settings import Settings

events_router: APIRouter = APIRouter(tags=[OpenApiTag.segmentation])


@asynccontextmanager
async def _watch(
    store: JobStore, identifier: str
) -> AsyncGenerator[JobChangeWaiter]:
    if isinstance(store, JobUpdates):
        async with store.watch(identifier) as wait:
            yield wait
    else:
        yield partial(sleep, SocketRules.poll_seconds)


async def _stream(
    websocket: WebSocket,
    store: JobStore,
    identifier: str,
    wait: JobChangeWaiter,
) -> None:
    """Push a job's state and milestones until it stops moving.

    :param websocket: The accepted connection.
    :type websocket: fastapi.WebSocket
    :param store: Where the job's state lives.
    :type store: app.application.capabilities.JobStore
    :param identifier: Job to follow.
    :type identifier: str
    :param wait: Waiter for the next update.
    :type wait: app.application.capabilities.jobs.JobChangeWaiter
    """
    reported: Job | None = None
    while True:  # pylint: disable=while-used
        if (found := await store.read(identifier)) is None:
            await websocket.close(code=SocketRules.policy_violation)
            return
        job, result = found
        if reported is not None:
            end: int = len(job.milestones) - int(not job.terminal)
            for index in range(len(reported.milestones), end):
                await websocket.send_json(
                    JobSchema.of(job.at_milestone(index)).model_dump(
                        mode=Serialisation.json_mode
                    )
                )
        if (
            reported is None
            or job.state is not reported.state
            or job.milestones != reported.milestones
        ):
            await websocket.send_json(
                JobSchema.of(job, result=body_of(result)).model_dump(
                    mode=Serialisation.json_mode
                )
            )
            reported = job
        if job.terminal:
            await websocket.close(code=SocketRules.normal_close)
            return
        await wait()


@events_router.websocket(HttpRoute.job_events)
async def job_events(websocket: WebSocket, identifier: str) -> None:
    """Stream one job's transitions until it stops moving.

    Exists so a caller does not have to poll: the same states, pushed
    as they happen, and the socket closes itself on a terminal one.
    Polling remains for anything that cannot hold a connection.

    :param websocket: The upgraded connection.
    :type websocket: fastapi.WebSocket
    :param identifier: What acceptance handed back.
    :type identifier: str
    """
    settings: Settings = websocket.app.state.settings
    if not socket_authorised(websocket.headers, settings):
        await websocket.close(code=SocketRules.policy_violation)
        return
    # Budget subscriptions like other requests.
    if not within_rate_limit(websocket):
        await websocket.close(code=SocketRules.try_again_later)
        return
    await websocket.accept()
    store: JobStore = websocket.app.state.store
    async with create_task_group() as tasks:

        async def forward() -> None:
            """Release the connection when the job or socket closes."""
            with suppress(WebSocketDisconnect):
                async with _watch(store, identifier) as wait:
                    await _stream(websocket, store, identifier, wait)
            tasks.cancel_scope.cancel()

        tasks.start_soon(forward)
        # Receive disconnects even while no stage is being published.
        while (  # pylint: disable=while-used
            websocket.client_state is WebSocketState.CONNECTED
        ):
            await websocket.receive()
        tasks.cancel_scope.cancel()


__all__: list[str] = ["events_router", "job_events"]
