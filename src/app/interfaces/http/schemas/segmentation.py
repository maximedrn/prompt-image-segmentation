"""Schema of what one segmentation asks for.

The result models live in :mod:`app.application.jobs.results`, because
a job produces them; this module keeps what is genuinely HTTP, which is
the multipart body.
"""

from typing import final

from fastapi import UploadFile
from pydantic import BaseModel, ConfigDict, Field

from app.application.policies import SegmentOptions
from app.domain import PercentageBounds, ScoreBounds
from app.interfaces.http.openapi_constants import FormDescription


@final
class SegmentForm(BaseModel):
    """Everything ``POST /jobs`` reads from its multipart body.

    One model rather than a dozen parameters: FastAPI only flattens a
    form model when it is the sole body parameter, so splitting the
    request between a model and loose fields would silently ignore the
    model. It also gives the request one documented schema.

    Every numeric field is optional and falls back to the operator's
    configuration; the flags shape the response and carry their own
    defaults.
    """

    model_config = ConfigDict(frozen=True)

    image: UploadFile = Field(..., description=FormDescription.image)
    prompt: str = Field(..., description=FormDescription.prompt)
    negative_prompt: str | None = Field(
        default=None, description=FormDescription.negative_prompt
    )
    person_mode: bool = Field(
        default=False, description=FormDescription.person_mode
    )
    require_adult: bool = Field(
        default=False, description=FormDescription.require_adult
    )
    segmenter: str | None = Field(
        default=None, description=FormDescription.segmenter
    )
    callback_url: str | None = Field(
        default=None,
        description=FormDescription.callback_url,
    )
    minimum_confidence: float | None = Field(
        default=None,
        ge=ScoreBounds.minimum,
        le=ScoreBounds.maximum,
        description=FormDescription.minimum_confidence,
    )
    dilation_percentage: float | None = Field(
        default=None,
        ge=PercentageBounds.minimum,
        le=PercentageBounds.maximum,
        description=FormDescription.dilation_percentage,
    )
    padding_percentage: float | None = Field(
        default=None,
        ge=PercentageBounds.minimum,
        le=PercentageBounds.maximum,
        description=FormDescription.padding_percentage,
    )
    split_masks: bool = Field(
        default=False,
        description=FormDescription.split_masks,
    )
    crop: bool = Field(
        default=True,
        description=FormDescription.crop,
    )

    def to_options(self) -> SegmentOptions:
        """Hand the request's wishes to the application layer.

        :returns: The application-level options.
        :rtype: app.application.policies.SegmentOptions
        """
        return SegmentOptions(
            minimum_confidence=self.minimum_confidence,
            dilation_percentage=self.dilation_percentage,
            padding_percentage=self.padding_percentage,
            split_masks=self.split_masks,
            crop=self.crop,
        )


__all__: list[str] = ["SegmentForm"]
