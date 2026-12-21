"""Face-analysis adapter: YuNet detection plus two small classifiers.

Implements :class:`~app.application.capabilities.FaceAnalyser`.

Replaces the ``facelib`` fork, which dragged scikit-image, scikit-learn,
scipy and tqdm into the tree for one optional feature. What runs here
instead:

* **detection** - YuNet through ``cv2.FaceDetectorYN``. OpenCV is already
  a dependency, and the model is a 232 KB ONNX file under the MIT
  licence, so this costs no new runtime and almost no memory.
* **age and gender** - two ViT/SigLIP classifiers, ~86M and ~93M
  parameters, both Apache-2.0, both served through ``transformers`` in
  half precision like every other model here.

One deliberate behaviour change is recorded in
:func:`app.domain.certainly_adult`: the age estimator classifies
into bands rather than years, and the adult threshold falls inside one
of them. That band never certifies adulthood, which is stricter than the
numeric comparison it replaced.
"""

from dataclasses import dataclass
from typing import final

from cv2 import COLOR_RGB2BGR, FaceDetectorYN, cvtColor
from cv2.typing import MatLike
from huggingface_hub import hf_hub_download
from numpy import uint8
from numpy.typing import NDArray
from torch import device as TorchDevice
from torch import dtype as TorchDtype
from transformers import (
    BatchFeature,
    SiglipForImageClassification,
    SiglipImageProcessor,
    ViTForImageClassification,
    ViTImageProcessor,
)
from transformers.modeling_outputs import ImageClassifierOutput

from app.application.policies import FacePolicy
from app.domain import (
    AgeBand,
    Gender,
    ModelUnavailable,
    PersonPayload,
    SourceImage,
    certainly_adult,
)
from app.infrastructure.inference.constants import (
    Checkpoints,
    FaceDetectorDefaults,
    InferenceText,
    Labels,
)
from app.infrastructure.inference.device import get_device, get_model_dtype
from app.infrastructure.inference.execution import (
    exclusive_device,
    fetching,
    place,
)
from app.infrastructure.inference.types import TensorFormat

type Preprocessor = ViTImageProcessor | SiglipImageProcessor
type Classifier = ViTForImageClassification | SiglipForImageClassification


@final
@dataclass(frozen=True, slots=True)
class _Classifiers:
    """The two device-resident classifiers and matching processors."""

    age_processor: ViTImageProcessor
    age_model: ViTForImageClassification
    gender_processor: SiglipImageProcessor
    gender_model: SiglipForImageClassification


def _winning_label(
    processor: Preprocessor, model: Classifier, crop: NDArray[uint8]
) -> str:
    """Return the label one classifier scores highest for a crop.

    :param processor: Matching preprocessor.
    :type processor: Preprocessor
    :param model: The classifier.
    :type model: Classifier
    :param crop: Face pixels.
    :type crop: numpy.typing.NDArray[numpy.uint8]
    :returns: The winning label.
    :rtype: str
    :raises app.domain.errors.ModelUnavailable: If the checkpoint
        answers without logits or carries no label mapping, which makes
        its output meaningless.
    """
    features: BatchFeature = processor(
        images=crop, return_tensors=TensorFormat.PYTORCH
    )
    device: TorchDevice = get_device()
    dtype: TorchDtype = get_model_dtype()
    outputs: ImageClassifierOutput = model(**features.to(device, dtype))
    if (logits := outputs.logits) is None:
        raise ModelUnavailable(
            model=type(model).__name__,
            detail=InferenceText.missing_logits,
        )
    index: int = int(
        logits.float().argmax(-1)[FaceDetectorDefaults.first_result]
    )
    if (labels := model.config.id2label) is None:
        raise ModelUnavailable(
            model=type(model).__name__,
            detail=InferenceText.missing_labels,
        )
    # Checkpoints key this mapping by the index or by its string
    # form; normalising once removes the ambiguity for good.
    by_index: dict[str, str] = {
        str(key): value for key, value in labels.items()
    }
    if (found := by_index.get(str(index))) is None:
        raise ModelUnavailable(
            model=type(model).__name__,
            detail=InferenceText.unknown_class.format(index=index),
        )
    return found


@final
class YuNetFaceAnalyser:
    """Detects faces, then classifies each crop's age band and gender."""

    def __init__(
        self,
        *,
        detector: FaceDetectorYN,
        policy: FacePolicy,
    ) -> None:
        """Bind the host detector and defer classifier loading.

        :param detector: Configured YuNet detector.
        :type detector: cv2.FaceDetectorYN
        :param policy: Detection tuning.
        :type policy: app.application.policies.FacePolicy
        """
        self._detector: FaceDetectorYN = detector
        self._classifiers: _Classifiers | None = None
        self._policy: FacePolicy = policy

    def _crops(self, image: SourceImage) -> list[NDArray[uint8]]:
        """Return one pixel crop per detected face.

        :param image: Source image.
        :type image: app.domain.SourceImage
        :returns: Crops large enough to classify, possibly empty.
        :rtype: list[numpy.typing.NDArray[numpy.uint8]]
        """
        bgr: MatLike = cvtColor(image.pixels, COLOR_RGB2BGR)
        self._detector.setScoreThreshold(self._policy.score_threshold)
        self._detector.setInputSize((image.width, image.height))
        _, detections = self._detector.detect(bgr)
        # YuNet answers with ``None`` rather than an empty array when
        # it finds nothing - measured, not assumed. The OpenCV stubs
        # declare the return non-optional, hence the unreachable ignore:
        # dropping the guard would crash on every face-free image.
        if detections is None:  # pyright: ignore[reportUnnecessaryComparison]
            return []  # type: ignore[unreachable]
        crops: list[NDArray[uint8]] = []
        for row in detections:
            left, top, width, height = (int(value) for value in row[:4])
            if min(width, height) < FaceDetectorDefaults.minimum_crop_pixels:
                continue
            left, top = max(0, left), max(0, top)
            crops.append(image.pixels[top : top + height, left : left + width])
        return crops

    def analyse(self, image: SourceImage) -> PersonPayload:
        """Summarise every face found in the image.

        An image with no face yields an empty payload with an unverified age.

        :param image: Source image.
        :type image: app.domain.SourceImage
        :returns: Gender codes, age bands and adulthood across all faces.
        :rtype: app.domain.PersonPayload
        :raises app.domain.errors.DeviceExhausted: On accelerator
            out-of-memory.
        """
        # Detection is OpenCV on the host, but the two classifiers are
        # device work like any other, so the whole pass takes the lock.
        with exclusive_device(FaceDetectorDefaults.operation):
            genders: list[Gender] = []
            bands: list[AgeBand] = []
            for crop in self._crops(image):
                if self._classifiers is None:
                    self._classifiers = _load_classifiers()
                age_label: str = _winning_label(
                    self._classifiers.age_processor,
                    self._classifiers.age_model,
                    crop,
                )
                gender_label: str = _winning_label(
                    self._classifiers.gender_processor,
                    self._classifiers.gender_model,
                    crop,
                )
                bands.append(Labels.age_bands.get(age_label, AgeBand.TEEN))
                genders.append(
                    Gender.MALE
                    if gender_label == Labels.male
                    else Gender.FEMALE
                )
        # ``certainly_adult`` is the domain's call, not the adapter's.
        return PersonPayload(
            genders=tuple(genders),
            age_bands=tuple(bands),
            is_adult=certainly_adult(tuple(bands)),
        )


def load_face_analyser(policy: FacePolicy) -> YuNetFaceAnalyser:
    """Build the host detector, with classifiers loaded on the first face.

    :param policy: Detection tuning.
    :type policy: app.application.policies.FacePolicy
    :returns: A ready analyser.
    :rtype: YuNetFaceAnalyser
    :raises app.domain.errors.ModelUnavailable: If the detector cannot
        be fetched or built.
    """
    weights: str = fetching(
        Checkpoints.face_detector.repository,
        lambda: hf_hub_download(
            Checkpoints.face_detector.repository,
            Checkpoints.face_detector.filename,
            revision=Checkpoints.face_detector.revision,
        ),
    )
    try:
        detector: FaceDetectorYN = FaceDetectorYN.create(
            weights,
            FaceDetectorDefaults.external_config,
            FaceDetectorDefaults.initial_size,
            score_threshold=policy.score_threshold,
            nms_threshold=FaceDetectorDefaults.nms_threshold,
            top_k=FaceDetectorDefaults.top_k,
        )
    except Exception as error:
        raise ModelUnavailable(
            model=Checkpoints.face_detector.repository, detail=str(error)
        ) from error

    return YuNetFaceAnalyser(detector=detector, policy=policy)


def _load_classifiers() -> _Classifiers:
    """Load both classifiers under the device lock on first use."""
    age_processor: ViTImageProcessor = fetching(
        Checkpoints.age_estimator.repository,
        lambda: ViTImageProcessor.from_pretrained(
            Checkpoints.age_estimator.repository,
            revision=Checkpoints.age_estimator.revision,
        ),
    )
    age_model: ViTForImageClassification = fetching(
        Checkpoints.age_estimator.repository,
        lambda: ViTForImageClassification.from_pretrained(
            Checkpoints.age_estimator.repository,
            revision=Checkpoints.age_estimator.revision,
            dtype=get_model_dtype(),
        ),
    )
    gender_processor: SiglipImageProcessor = fetching(
        Checkpoints.gender_estimator.repository,
        lambda: SiglipImageProcessor.from_pretrained(
            Checkpoints.gender_estimator.repository,
            revision=Checkpoints.gender_estimator.revision,
        ),
    )
    gender_model: SiglipForImageClassification = fetching(
        Checkpoints.gender_estimator.repository,
        lambda: SiglipForImageClassification.from_pretrained(
            Checkpoints.gender_estimator.repository,
            revision=Checkpoints.gender_estimator.revision,
            dtype=get_model_dtype(),
        ),
    )
    return _Classifiers(
        age_processor=age_processor,
        age_model=place(age_model),
        gender_processor=gender_processor,
        gender_model=place(gender_model),
    )


__all__: list[str] = ["YuNetFaceAnalyser", "load_face_analyser"]
