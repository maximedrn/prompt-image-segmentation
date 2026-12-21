"""Assemble the FastAPI application, its dependencies and public routes."""

from http import HTTPStatus
from warnings import filterwarnings

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image as PilImage
from PIL import ImageFile

from app import __version__
from app.application.policies import WebhookPolicy
from app.infrastructure.jobs import build_store
from app.infrastructure.webhooks.notifier import (
    SignedWebhookNotifier,
)
from app.infrastructure.webhooks.notifier import client as webhook_client
from app.interfaces.http.auth import Unauthorized
from app.interfaces.http.errors import (
    failure_response,
    register_error_handlers,
    register_transport_failure,
)
from app.interfaces.http.failure_constants import ErrorCode, Message
from app.interfaces.http.lifespan import lifespan
from app.interfaces.http.openapi_constants import ApiMetadata, OpenApiTag
from app.interfaces.http.protocol_constants import (
    AuthScheme,
    Decoding,
    HeaderName,
)
from app.interfaces.http.rate_limit import FixedWindowLimiter
from app.interfaces.http.routes import (
    events_router,
    meta_router,
    segmentation_router,
)
from app.settings import Settings
from app.settings.loader import load_settings


def _unauthorized(failure: Unauthorized) -> JSONResponse:
    return failure_response(
        HTTPStatus.UNAUTHORIZED,
        ErrorCode.UNAUTHORIZED,
        failure.message,
        headers={HeaderName.authenticate: AuthScheme.basic},
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Compose the transport.

    :param settings: Configuration to run with. Loaded from the
        environment when omitted.
    :type settings: app.settings.Settings | None
    :returns: A ready-to-serve application.
    :rtype: fastapi.FastAPI
    :raises RuntimeError: If the UI is enabled but its optional extra is
        not installed.
    """
    resolved: Settings = settings if settings is not None else load_settings()
    ImageFile.LOAD_TRUNCATED_IMAGES = Decoding.load_truncated
    PilImage.MAX_IMAGE_PIXELS = resolved.max_image_pixels
    # Pillow only raises past *twice* the ceiling; between one and two
    # times it emits a warning and decodes anyway. Promoting that
    # warning is what makes the configured number the actual limit
    # rather than half of it.
    filterwarnings(
        Decoding.bomb_action, category=PilImage.DecompressionBombWarning
    )

    application: FastAPI = FastAPI(
        title=ApiMetadata.title,
        version=__version__,
        description=ApiMetadata.description,
        openapi_tags=list(OpenApiTag.descriptions),
        lifespan=lifespan,
    )
    application.state.settings = resolved
    application.state.application = None
    application.state.store = build_store(resolved.job_policy())
    webhooks: WebhookPolicy = resolved.webhook_policy()
    application.state.notifier = (
        SignedWebhookNotifier(webhook_client(), webhooks)
        if webhooks.enabled
        else None
    )
    application.state.limiter = FixedWindowLimiter(
        resolved.rate_limit_policy()
    )

    register_error_handlers(application)
    register_transport_failure(application, Unauthorized, _unauthorized)

    application.include_router(meta_router)
    application.include_router(segmentation_router)
    application.include_router(events_router)

    if resolved.enable_ui:
        # Imported here so an API-only deployment never pays for gradio:
        # a heavy import and an extra slice of attack surface. It is an
        # optional extra, hence absent from the published images, so the
        # failure has to name the flag that asked for it.
        # pylint: disable=import-outside-toplevel
        try:
            from app.interfaces.ui import mount_ui
        except ImportError as error:
            raise RuntimeError(Message.ui_unavailable) from error

        mount_ui(application, resolved)

    return application


__all__: list[str] = ["create_app"]
