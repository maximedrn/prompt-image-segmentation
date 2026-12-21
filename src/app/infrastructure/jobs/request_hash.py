"""What makes two submissions the same request.

An idempotency key on its own cannot tell a retry from a mistake: the
caller controls it, and reusing one for different work is a thing that
happens. The hash is what distinguishes them, so what goes into it is
the whole decision.

Included: the image bytes, the prompt, the backend, the person mode,
the segmentation options and the normalized negative prompt when set.
Omitting an unset negative prompt preserves existing request hashes.

Excluded: the callback URL. It is the only field a caller can honestly
change between attempts -- a first try aimed at a receiver that has
since moved, a retry aimed at the new one -- and treating that as a
conflict would refuse the retry it exists to allow. The consequence is
deliberate and worth naming: a replay answers with the first job, so the
*first* callback URL is the one that gets the result.

The image is hashed as the bytes that arrived rather than as a decoded
array. Decoding is lossy across library versions in ways that would make
the same upload hash differently after an upgrade, and the bytes are
what the caller actually sent.
"""

from dataclasses import asdict
from hashlib import sha256
from json import dumps

from app.application.jobs import JobPayload
from app.infrastructure.imaging.types import TextEncoding
from app.infrastructure.jobs.constants import HashRules


def _settings_of(payload: JobPayload) -> str:
    """Render everything about a request except its image.

    :param payload: The accepted request.
    :type payload: app.application.jobs.JobPayload
    :returns: A canonical JSON document.
    :rtype: str
    """
    settings: dict[str, object] = {
        HashRules.prompt: payload.prompt,
        HashRules.backend: payload.backend,
        HashRules.person_mode: payload.person_mode,
        HashRules.options: asdict(payload.options),
    }
    if payload.negative_prompt is not None:
        settings[HashRules.negative_prompt] = payload.negative_prompt
    if payload.require_adult:
        settings[HashRules.require_adult] = payload.require_adult
    return dumps(
        settings,
        sort_keys=HashRules.sort_keys,
        separators=HashRules.separators,
    )


def request_hash(payload: JobPayload) -> str:
    """Digest the parts of a request that make it the request it is.

    :param payload: The accepted request.
    :type payload: app.application.jobs.JobPayload
    :returns: A hex SHA-256 digest.
    :rtype: str
    """
    digest = sha256()
    digest.update(sha256(payload.image).digest())
    digest.update(HashRules.separator)
    digest.update(_settings_of(payload).encode(TextEncoding.UTF8))
    return digest.hexdigest()


__all__: list[str] = ["HashRules", "request_hash"]
