"""Published OpenAPI descriptions, status declarations and examples."""

from dataclasses import dataclass
from http import HTTPStatus
from typing import ClassVar, final


@final
@dataclass(frozen=True, slots=True)
class Documented:
    """Statuses each job route declares in its OpenAPI responses.

    One tuple per route rather than one shared list: a caller reading
    the document should not say that reading a snapshot can answer ``413``, or
    that acceptance can answer ``409``. Neither can.
    """

    #: Shared by all three: the credentials, the budget, and the catch
    #: of last resort apply wherever the router does.
    common: ClassVar[tuple[HTTPStatus, ...]] = (
        HTTPStatus.UNAUTHORIZED,
        HTTPStatus.TOO_MANY_REQUESTS,
        HTTPStatus.INTERNAL_SERVER_ERROR,
    )
    #: ``POST /jobs``: everything the upload itself can be wrong about,
    #: plus the 503 a caller meets while the models are still loading.
    acceptance: ClassVar[tuple[HTTPStatus, ...]] = common + (
        HTTPStatus.BAD_REQUEST,
        HTTPStatus.CONTENT_TOO_LARGE,
        HTTPStatus.UNPROCESSABLE_CONTENT,
        HTTPStatus.SERVICE_UNAVAILABLE,
    )
    #: ``GET /jobs/{identifier}``: it exists or it does not.
    snapshot: ClassVar[tuple[HTTPStatus, ...]] = common + (
        HTTPStatus.NOT_FOUND,
    )
    #: ``DELETE /jobs/{identifier}``: and it may be too late.
    withdrawal: ClassVar[tuple[HTTPStatus, ...]] = common + (
        HTTPStatus.NOT_FOUND,
        HTTPStatus.CONFLICT,
    )


@final
@dataclass(frozen=True, slots=True)
class OpenApiKey:
    """Keys FastAPI and Pydantic expect in the mappings handed to them."""

    model: ClassVar[str] = "model"
    name: ClassVar[str] = "name"
    description: ClassVar[str] = "description"
    examples: ClassVar[str] = "examples"
    #: Read back out of the generated document rather than put into it.
    paths: ClassVar[str] = "paths"
    info: ClassVar[str] = "info"
    tags: ClassVar[str] = "tags"
    components: ClassVar[str] = "components"
    responses: ClassVar[str] = "responses"
    security: ClassVar[str] = "security"
    security_schemes: ClassVar[str] = "securitySchemes"


@final
@dataclass(frozen=True, slots=True)
class JobField:
    """Field names of the job body, where they have to be spelled.

    A schema names its own fields in code; these exist for the places
    that cannot, such as the example the document advertises.
    """

    identifier: ClassVar[str] = "identifier"
    state: ClassVar[str] = "state"
    created_at: ClassVar[str] = "created_at"
    updated_at: ClassVar[str] = "updated_at"
    queue_position: ClassVar[str] = "queue_position"


@final
@dataclass(frozen=True, slots=True)
class OpenApiTag:
    """Groups the routes are documented under."""

    meta: ClassVar[str] = "meta"
    segmentation: ClassVar[str] = "segmentation"

    #: Handed to FastAPI so each group carries a sentence in the docs
    #: rather than a bare heading.
    descriptions: ClassVar[tuple[dict[str, str], ...]] = (
        {
            OpenApiKey.name: meta,
            OpenApiKey.description: (
                "Probes and the backend listing. Open: a probe has to "
                "answer before any secret is configured, and none of "
                "these exposes image data."
            ),
        },
        {
            OpenApiKey.name: segmentation,
            OpenApiKey.description: (
                "Accept work, report on it, withdraw it. HTTP Basic, "
                "and rate limited per client address."
            ),
        },
    )


@final
@dataclass(frozen=True, slots=True)
class RouteDoc:
    """One route's summary and prose, as the documents render them.

    Kept out of the docstrings on purpose: those are written for the
    codebase, in the Sphinx field syntax the rest of the project uses,
    and FastAPI would otherwise publish ``:param request:`` to every
    reader of ``/docs``.
    """

    summary: str
    description: str


@final
@dataclass(frozen=True, slots=True)
class RouteDocs:
    """What ``/docs`` says about each route."""

    liveness: ClassVar[RouteDoc] = RouteDoc(
        summary="Liveness probe",
        description=(
            "Answers as soon as the process is up, before the models "
            "finish loading. A container runtime uses this to tell a "
            "cold start from a wedged process."
        ),
    )
    readiness: ClassVar[RouteDoc] = RouteDoc(
        summary="Readiness probe",
        description=(
            "`503` until the segmentation models and face detector are "
            "ready. Face classifiers load on first use. Segmentation is "
            "refused until this answers `200`."
        ),
    )
    segmenters: ClassVar[RouteDoc] = RouteDoc(
        summary="List the wired backends",
        description=(
            "The names `POST /jobs` accepts in its `segmenter` field. "
            "Omitting that field uses the configured default."
        ),
    )
    create_job: ClassVar[RouteDoc] = RouteDoc(
        summary="Queue a segmentation",
        description=(
            "Answers `202` with a job identifier. Segmentation "
            "runs on a single accelerator, so the work is queued "
            "rather than held on an open connection.\n\n"
            "What can be judged while the caller still holds the "
            "connection is judged here: an oversized upload, an image "
            "Pillow cannot open, an empty prompt, an unknown backend, "
            "a callback URL pointing somewhere internal, and a queue "
            "already at its ceiling.\n\n"
            "`queue_position` in the response is how many jobs are "
            "ahead of this one."
        ),
    )
    read_job: ClassVar[RouteDoc] = RouteDoc(
        summary="Poll a job",
        description=(
            "The same body acceptance returned, with `state` moving to "
            "`running` and then to one of `succeeded`, `failed` or "
            "`cancelled`. A succeeded job carries `result`.\n\n"
            "Jobs expire: an identifier older than the retention "
            "window answers `404`."
        ),
    )
    cancel_job: ClassVar[RouteDoc] = RouteDoc(
        summary="Withdraw a queued job",
        description=(
            "Withdraws a job that has not started. A running one "
            "answers `409`: the accelerator is already busy with it, "
            "and there is no way out of `running` but to finish."
        ),
    )


@final
@dataclass(frozen=True, slots=True)
class ApiMetadata:
    """What the generated OpenAPI document announces."""

    title: ClassVar[str] = "Prompt image segmentation"
    #: Markdown, rendered at the top of ``/docs`` and ``/redoc``. It
    #: carries the two things the generated document cannot: how to
    #: authenticate in the browser, and the event socket, which OpenAPI
    #: has no way to describe.
    description: ClassVar[str] = (
        "Prompt-driven segmentation via GroundingDINO + SAM 2.1.\n\n"
        "Give it an image and any text prompt, get back a binary mask, "
        "the cropped region, and a score telling you whether to trust "
        "them.\n\n"
        "### Trying it here\n\n"
        "The `/jobs` routes use HTTP Basic. Press **Authorize** and "
        "enter `SEGMENTATION_USERNAME` / `SEGMENTATION_PASSWORD`, then "
        "**Try it out** on any route below. Running with "
        "`AUTH_MODE=none` skips this entirely.\n\n"
        "Work is queued: `POST /jobs` answers `202` and the result "
        "arrives later. Subscribe to the socket below or pass a "
        "`callback_url`.\n\n"
        "### `GET /jobs/{identifier}/events` (WebSocket)\n\n"
        "Not listed below because OpenAPI cannot describe a socket. It "
        "pushes a `JobSchema` snapshot on connect and each change until "
        "a terminal state. Send credentials on the upgrade request. "
        "Reconnecting after a disconnect replays the latest state.\n\n"
        "```bash\n"
        "websocat -H \"Authorization: Basic $(printf 'user:pass' | "
        'base64)" \\\n'
        "    ws://localhost:7860/jobs/<identifier>/events\n"
        "```\n\n"
        "### Webhooks\n\n"
        "Pass `callback_url` and the outcome is delivered there once, "
        'signed with `X-Signature` over `"<timestamp>." + body`. '
        "Deliveries go only to public `https` addresses and are never "
        "redirected. Unset `WEBHOOK_SIGNING_SECRET` refuses a "
        "`callback_url` rather than sending it unsigned."
    )


@final
@dataclass(frozen=True, slots=True)
class FormDescription:
    """Descriptions of the multipart request fields."""

    image: ClassVar[str] = "Image to segment."
    prompt: ClassVar[str] = "Text prompt (comma or dot separated)."
    negative_prompt: ClassVar[str] = (
        "Period-separated categories subtracted before dilation."
    )
    person_mode: ClassVar[str] = "Enable face analysis."
    require_adult: ClassVar[str] = (
        "Check every detected face before segmentation. Refuse when"
        " adulthood cannot be confirmed."
    )
    segmenter: ClassVar[str] = "Backend name."
    callback_url: ClassVar[str] = (
        "Where to POST the outcome once the job is terminal. Signed with"
        " X-Signature; https and a public address only."
    )
    minimum_confidence: ClassVar[str] = (
        "Drop detections whose combined confidence falls below this. Defaults"
        " to the configured minimum."
    )
    dilation_percentage: ClassVar[str] = (
        "Expand the remaining mask by this percentage of the source width"
        " and height in total. The margin can overlap excluded pixels."
    )
    padding_percentage: ClassVar[str] = (
        "Margin around the final mask bounds before optional cropping."
    )
    split_masks: ClassVar[str] = (
        "Return one mask per detection instead of one union."
    )
    crop: ClassVar[str] = (
        "Crop the mask and image to the subject. When false, masks keep the"
        " source dimensions and no image is returned."
    )


@final
@dataclass(frozen=True, slots=True)
class JobDescription:
    """Descriptions of the job status fields."""

    identifier: ClassVar[str] = "Poll this back on /jobs."
    state: ClassVar[str] = (
        "queued, running, succeeded, failed or cancelled. Only the last three"
        " are terminal."
    )
    progress: ClassVar[str] = (
        "Latest work stage and completed stage count, when known."
    )
    error: ClassVar[str] = "Failure code, when the state is failed."
    result: ClassVar[str] = "The segmentation, once it succeeded."
    queue_position: ClassVar[str] = (
        "Jobs ahead of this one, while it is still queued."
    )


@final
@dataclass(frozen=True, slots=True)
class JobExample:
    """Values used to document a queued job."""

    identifier: ClassVar[str] = "0d9a1c1e-3f4b-4e2a-9c8d-7b6a5e4f3d2c"
    accepted_at: ClassVar[float] = 1755600000.0
    queue_position: ClassVar[int] = 3


__all__: list[str] = [
    "ApiMetadata",
    "Documented",
    "FormDescription",
    "JobDescription",
    "JobExample",
    "JobField",
    "OpenApiKey",
    "OpenApiTag",
    "RouteDoc",
    "RouteDocs",
]
