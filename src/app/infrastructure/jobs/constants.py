"""Literals of the Redis job store."""

from dataclasses import dataclass
from typing import ClassVar, final


@final
@dataclass(frozen=True, slots=True)
class JobKeys:
    """Redis key prefixes, and the one list that orders the work."""

    job: ClassVar[str] = "job:"
    payload: ClassVar[str] = "job:payload:"
    image: ClassVar[str] = "job:image:"
    result: ClassVar[str] = "job:result:"
    #: One per idempotency key, holding the request hash and the job the
    #: first submission created. Carries the same TTL as the job it
    #: names: a record outliving its job would answer a replay with an
    #: identifier that no longer resolves.
    idempotency: ClassVar[str] = "job:idempotency:"
    scope_separator: ClassVar[str] = ":"
    queue: ClassVar[str] = "jobs:queue"
    leases: ClassVar[str] = "jobs:leases"
    attempts: ClassVar[str] = "jobs:attempts"


@final
@dataclass(frozen=True, slots=True)
class Claiming:
    """How a worker waits on an empty queue."""

    #: How long ``claim`` waits before answering ``None``, which is what
    #: lets a shutdown interrupt the worker promptly.
    timeout_seconds: ClassVar[int] = 5
    retry_immediately: ClassVar[int] = 0
    no_lease: ClassVar[int] = -1
    wake_history: ClassVar[int] = 128
    wake_stream: ClassVar[bytes] = b"jobs:queue:events"
    from_beginning: ClassVar[bytes] = b"0-0"
    wake_count: ClassVar[int] = 1
    block_forever: ClassVar[int] = 0
    batch_size: ClassVar[int] = 32
    milliseconds: ClassVar[int] = 1000
    invalid_reply: ClassVar[str] = "Unexpected Redis job script response"


@final
class JobScripts:
    """Atomic Redis operations over the queue, documents and lease index."""

    admit: ClassVar[str] = """
local queue, state, payload, image, idempotency, events = unpack(KEYS)
local id, claim, limit, ttl, document, metadata, pixels, signal, history = unpack(ARGV)
if claim ~= '' then
    local spent = redis.call('GET', idempotency)
    if spent then return spent end
end
local length = redis.call('LLEN', queue)
if length >= tonumber(limit) then return 0 end
redis.call('SET', state, document, 'EX', ttl)
redis.call('SET', payload, metadata, 'EX', ttl)
redis.call('SET', image, pixels, 'EX', ttl)
if claim ~= '' then redis.call('SET', idempotency, claim, 'EX', ttl) end
redis.call('RPUSH', queue, id)
redis.call('XADD', events, 'MAXLEN', history, '*', 'event', signal)
return length + 1
"""

    clock: ClassVar[str] = """
local clock = redis.call('TIME')
local now = clock[1] * 1000 + math.floor(clock[2] / 1000)
"""

    claim: ClassVar[str] = clock + """
local queue, leases, attempts, events = unpack(KEYS)
local batch, lease, retention, max_attempts = unpack(ARGV)
local job_prefix, payload_prefix, image_prefix = ARGV[5], ARGV[6], ARGV[7]
local result_prefix, channel_prefix, signal = ARGV[8], ARGV[9], ARGV[10]
local queued, running, failed = ARGV[11], ARGV[12], ARGV[13]
local error_code, error_result = ARGV[14], ARGV[15]
local history = ARGV[16]
for _ = 1, tonumber(batch) do
    local expired = redis.call(
        'ZRANGEBYSCORE', leases, '-inf', now, 'LIMIT', 0, 1
    )[1]
    local id = expired or redis.call('LINDEX', queue, 0)
    if not id then break end
    local state, payload, image = job_prefix .. id,
        payload_prefix .. id, image_prefix .. id
    local attempt = tonumber(redis.call('HGET', attempts, id) or '0')
    local document = redis.call('GET', state)
    local job = document and cjson.decode(document)
    if not expired then redis.call('LPOP', queue) end
    if job and (job.state == queued or (expired and job.state == running))
        and (expired or attempt == 0)
        and redis.call('EXISTS', payload, image) == 2 then
        local metadata, pixels = unpack(redis.call('MGET', payload, image))
        if attempt >= tonumber(max_attempts) then
            job.state, job.error, job.updated_at = failed, error_code,
                now / 1000
            -- Redis encodes an empty Lua table as a JSON object.
            if job.milestones and #job.milestones == 0 then
                job.milestones = nil
            end
            document = cjson.encode(job)
            redis.call('SET', state, document, 'EX', retention)
            redis.call('SET', result_prefix .. id, error_result, 'EX', retention)
            redis.call('DEL', payload, image)
            redis.call('ZREM', leases, id)
            redis.call('HDEL', attempts, id)
            redis.pcall('PUBLISH', channel_prefix .. id, signal)
        else
            attempt = redis.call('HINCRBY', attempts, id, 1)
            redis.call('ZADD', leases, now + lease, id)
            local ttl = retention * 1000 + lease
            redis.call('PEXPIRE', state, ttl)
            redis.call('PEXPIRE', payload, ttl)
            redis.call('PEXPIRE', image, ttl)
            redis.call('XADD', events, 'MAXLEN', history, '*', 'event', signal)
        end
        return {attempt, document, metadata, pixels}
    end
    if expired then
        redis.call('ZREM', leases, id)
        redis.call('HDEL', attempts, id)
    end
end
if redis.call('LLEN', queue) > 0 then return 0 end
local next_lease = redis.call('ZRANGE', leases, 0, 0, 'WITHSCORES')[2]
if not next_lease then return -1 end
return math.max(0, tonumber(next_lease) - now)
"""

    ownership: ClassVar[str] = clock + """
local leases, attempts, state, payload, image = unpack(KEYS)
local id, attempt = ARGV[1], ARGV[2]
local owner = redis.call('HGET', attempts, id)
local function owns()
    local deadline = redis.call('ZSCORE', leases, id)
    return owner == attempt and deadline and tonumber(deadline) > now
end
"""

    renew: ClassVar[str] = ownership + """
local lease, retention = ARGV[3], ARGV[4]
if not owns() or redis.call('EXISTS', state, payload, image) ~= 3 then
    return 0
end
redis.call('ZADD', leases, now + lease, id)
local ttl = retention * 1000 + lease
redis.call('PEXPIRE', state, ttl)
redis.call('PEXPIRE', payload, ttl)
redis.call('PEXPIRE', image, ttl)
return 1
"""

    write: ClassVar[str] = ownership + """
local result, channel = KEYS[6], KEYS[7]
local retention, document, answer, terminal = ARGV[3], ARGV[4], ARGV[5],
    ARGV[6]
local signal, queued = ARGV[7], ARGV[8]
if attempt == '' then
    local previous = redis.call('GET', state)
    if owner or not previous or cjson.decode(previous).state ~= queued then
        return 0
    end
elseif not owns() or redis.call('EXISTS', state) == 0 then
    return 0
end
if answer ~= '' then redis.call('SET', result, answer, 'EX', retention) end
if terminal == '1' then
    redis.call('SET', state, document, 'EX', retention)
    redis.call('DEL', payload, image)
    redis.call('ZREM', leases, id)
    redis.call('HDEL', attempts, id)
else
    redis.call('SET', state, document, 'KEEPTTL')
end
redis.pcall('PUBLISH', channel, signal)
return 1
"""


@final
@dataclass(frozen=True, slots=True)
class JobEvents:
    """Redis channel and subscription establishment limit."""

    channel_prefix: ClassVar[str] = "job:events:"
    wakeup: ClassVar[str] = "changed"
    subscribe_timeout_seconds: ClassVar[float] = 5.0
    subscription_lost: ClassVar[str] = "Job update subscription disconnected."


@final
class HashRules:
    """How the digest is built, named so the contract is readable."""

    #: Preserve the separator between the image digest and settings JSON.
    separator: ClassVar[bytes] = b"\x00"
    #: Canonical JSON uses stable key order and omits whitespace.
    sort_keys: ClassVar[bool] = True
    separators: ClassVar[tuple[str, str]] = (",", ":")
    prompt: ClassVar[str] = "prompt"
    negative_prompt: ClassVar[str] = "negative_prompt"
    backend: ClassVar[str] = "backend"
    person_mode: ClassVar[str] = "person_mode"
    require_adult: ClassVar[str] = "require_adult"
    options: ClassVar[str] = "options"


__all__: list[str] = [
    "Claiming",
    "JobEvents",
    "JobKeys",
    "JobScripts",
    "HashRules",
]
