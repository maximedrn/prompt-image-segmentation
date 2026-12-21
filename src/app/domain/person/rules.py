"""Pure rules over a face analysis."""

from app.domain.person.constants import AgeBands, AgeScreenStatus, PersonRules
from app.domain.person.models import PersonPayload
from app.domain.types import AgeBand, AgeRange


def age_range(band: AgeBand) -> AgeRange:
    """Return the youngest and oldest age a band can contain.

    Bounds rather than a single number: the estimators classify into
    ranges, and collapsing that to one age would invent a precision the
    model does not have.

    :param band: Band an estimator reported.
    :type band: app.domain.types.AgeBand
    :returns: The band's bounds, both inclusive.
    :rtype: app.domain.types.AgeRange
    """
    return AgeBands.ranges[band]


def certainly_adult(bands: tuple[AgeBand, ...]) -> bool:
    """Decide whether every detected face is certainly an adult.

    A band certifies adulthood only when its *youngest* possible age
    already clears the threshold. The band spanning the threshold
    therefore never certifies, which makes the answer fail-safe rather
    than merely likely - a deliberate tightening over the numeric
    estimate this replaced.

    An image with no detected face cannot establish adulthood.

    :param bands: One band per detected face.
    :type bands: tuple[app.domain.types.AgeBand, ...]
    :returns: ``True`` when each detected face clears the age threshold.
    :rtype: bool
    """
    return bool(bands) and all(
        age_range(band).youngest >= PersonRules.adult_age for band in bands
    )


def classify_age(person: PersonPayload | None) -> AgeScreenStatus:
    """Classify the available face estimate independently of segmentation.

    :param person: Face summary, if one is available.
    :type person: PersonPayload | None
    :returns: The classification of the supplied face estimate.
    :rtype: AgeScreenStatus
    """
    if person is None or not person.age_bands:
        return AgeScreenStatus.AGE_UNVERIFIED
    if person.is_adult and certainly_adult(person.age_bands):
        return AgeScreenStatus.ADULT_ESTIMATE
    if any(
        age_range(band).oldest < PersonRules.adult_age
        for band in person.age_bands
    ):
        return AgeScreenStatus.AGE_RESTRICTED
    return AgeScreenStatus.AGE_UNVERIFIED


__all__: list[str] = ["age_range", "certainly_adult", "classify_age"]
