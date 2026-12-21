---
title: Prompt Image Segmentation
emoji: 🎨
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
python_version : "3.15"
---

# Prompt Image Segmentation

Prompt-driven image segmentation. Give it an image and any text prompt - get back a binary mask, the cropped region, and a score telling you whether to trust them.

*Powered by GroundingDINO (open-set detection) + SAM 2.1 Hiera-Tiny (mask refinement), with YuNet and two small classifiers behind the optional face analysis - all permissively licensed. Effect-style architecture: explicit capabilities, typed recoverable failures, one composition root.*

## Example

| Original Image                           | Output Mask                      | Cropped Image                          | Prompt              |
| ---------------------------------------- | -------------------------------- | -------------------------------------- | ------------------- |
| ![Original](examples/dog-original.png)   | ![Mask](examples/dog-mask.png)   | ![Cropped](examples/dog-cropped.png)   | dog.                |
| ![Original](examples/cat-original.png)   | ![Mask](examples/cat-mask.png)   | ![Cropped](examples/cat-cropped.png)   | cat.                |
| ![Original](examples/human-original.png) | ![Mask](examples/human-mask.png) | ![Cropped](examples/human-cropped.png) | human.              |

## Compatibility

| Backend     | Linux  | Windows     | macOS  |
| ----------- | ------ | ----------- | ------ |
| CPU         | ✅     | ✅          | ✅     |
| NVIDIA CUDA | ✅     | ✅ via WSL2 | ❌     |
| AMD ROCm    | ✅     | ✅ via WSL2 | ❌     |

## Quickstart

### Production

```bash
cp .env.template .env
cp config/config.example.yaml config/config.yaml

docker compose --profile [cuda|rocm|cpu] up --build -d
# API: http://localhost:7860
# Documentation: http://localhost:7860/docs
```

CUDA and ROCm can compile the model forwards during startup. Set the desired
mode for each model in `config/config.yaml`:

```yaml
models:
  detector_compilation: auto
  refiner_compilation: auto
```

`eager` disables compilation, `auto` lets PyTorch generalize shapes after a
guard failure, and `dynamic` requests `dynamic=True` from the start. The
service warms the selected models with several input shapes before readiness.
The named `torch-cache` volume retains Inductor and Triton artifacts across
container recreations. A cold compile can take several minutes, and new input
shapes may still require compilation. A compiler failure restores eager
inference for the affected model.

### Hugging Face Space

| Variable              | Value                                  |
| ----------------------| -------------------------------------- |
| `SECRETS_MODE`        | `local`                                |
| `SEGMENTATION_CONFIG` | `/app/config/config.huggingface.yaml`  |
| `ENABLE_UI`           | `true`                                 |
| `TORCH_INDEX_URL`     | `https://download.pytorch.org/whl/cpu` |

### Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first.

```bash
cp .env.template .env
cp config/config.example.yaml config/config.yaml

uv sync --locked --extra ui
uv run --locked --extra ui uvicorn app.interfaces.http:create_app \
    --factory \
    --reload
```

## API

The `/jobs` routes require HTTP Basic credentials and are rate limited per client address. The three read-only routes below them are open: they expose no image data, and a probe has to reach them before any secret is configured.

### `GET /healthz`

Liveness. Answers as soon as the process is up, before the models finish loading.

```json
{
  "status": "ok"
}
```

### `GET /readyz`

Readiness. `503` until the segmentation models are resident. The face classifiers load when a detected face requires analysis.

```json
{
  "status": "ready"
}
```

### `GET /segmenters`

```json
{
  "available": ["sam_dino"]
}
```

### `POST /jobs` (multipart form-data)

#### Request

| field                 | type   | required | notes                                                                            |
| --------------------- | ------ | -------- |--------------------------------------------------------------------------------- |
| `image`               | file   | yes      | Any format Pillow can open, up to `MAX_UPLOAD_BYTES`.                            |
| `prompt`              | string | yes      | `"cat.dog"` or `"cat. dog."` - separators tolerated.                             |
| `negative_prompt`     | string | no       | Subtract these categories before dilation, e.g. `"grass.wood"`.                  |
| `person_mode`         | bool   | no       | Default `false`.                                                                 |
| `require_adult`       | bool   | no       | Default `false`. Refuses when adulthood cannot be confirmed.                     |
| `segmenter`           | string | no       | Backend name. See `GET /segmenters`.                                             |
| `minimum_confidence`  | float  | no       | Drop detections below this. Defaults to `MINIMUM_CONFIDENCE`.                    |
| `split_masks`         | bool   | no       | One mask per detection instead of one union. Default `false`.                    |
| `crop`                | bool   | no       | Crop to the subject. Default `true`.                                             |
| `dilation_percentage` | float  | no       | Grow the remaining mask before cropping. The margin can overlap excluded pixels. |
| `padding_percentage`  | float  | no       | Crop margin. Defaults to `MASK_PADDING_PERCENTAGE`.                              |

#### Response

`202 Accepted` with an identifier to poll. Segmentation runs on a single accelerator, so the work is queued rather than held on an open connection:

```json
{
  "identifier": "0d9a1c1e-...",
  "state": "queued",
  "queue_position": 3,
  "created_at": 1755600000.0,
  "updated_at": 1755600000.0
}
```

### `GET /jobs/{identifier}`

The same body, with `state` moving to `running`, then to one of `succeeded`, `failed` or `cancelled`. A succeeded job carries `result`:

One region when the masks were merged, one per retained detection when `split_masks=true`. `image` is null when `crop=false`, since an uncropped image is the one the caller already holds.

```json
{
  "prompt": "dog",
  "regions": [
    {
      "bbox":  { "x": 120, "y": 340, "width": 512, "height": 780 },
      "mask":  "<base64 PNG grayscale>",
      "image": "<base64 PNG original, cropped>",
      "detection": {
        "detection_score": 0.95, "mask_score": 0.99, "confidence": 0.94
      }
    }
  ],
  "detections": [
    { "detection_score": 0.95, "mask_score": 0.99, "confidence": 0.94 }
  ],
  "confidence": 0.94,
  "reliable": true,
  "segmenter": "sam_dino"
}
```

### `GET /jobs/{identifier}/events` (WebSocket)

Pushes the current job snapshot on connection and each changed state until a terminal result. Send Basic credentials on the upgrade request when authentication is enabled. Reconnect after a transport failure to recover the latest snapshot. Signed callbacks can deliver terminal results without an open socket.

Both the WebSocket and `GET /jobs/{identifier}` expose `progress` once work starts. The stages are `preparing`, `detecting` (Grounding DINO), `refining` (SAM 2 and mask post-processing) and `encoding`. When refinement starts, `progress` has this shape.

```json
{
  "stage": "refining",
  "sequence": 3,
  "completed": 2,
  "total": 4
}
```

`completed` counts finished stages. It reaches `total` when the result is stored successfully. A new connection receives the current snapshot, then any later milestones in order, including stages that pass between two server reads.

```bash
websocat -H "Authorization: Basic $(printf 'user:pass' | base64)" \
    ws://localhost:7860/jobs/<identifier>/events
```

### Webhooks

Pass `callback_url` to `POST /jobs` and the outcome is delivered there once, signed:

```http
X-Signature: sha256=<hmac of "<timestamp>." + body, keyed by WEBHOOK_SIGNING_SECRET>
X-Timestamp: 1755600000
```

Verify by recomputing the HMAC over the same material - the timestamp is inside it, so a captured delivery cannot be replayed under a fresh header. Deliveries go only to `https` addresses resolving to a public host - re-checked at delivery, since a name the caller controls can start answering with a loopback address while the job is queued - are never redirected, and are retried a bounded number of times. Without `WEBHOOK_SIGNING_SECRET` set, a `callback_url` is refused rather than sent unsigned; set, it must be at least 32 characters.

### `DELETE /jobs/{identifier}`

Withdraws a job that has not started. A running one answers `409`: the accelerator is already busy with it.

### Face analysis

```json
{
  "person": {
    "genders": [0],
    "age_bands": ["sixties"],
    "age_bands_digits": [[60, 69]],
    "is_adult": true
  }
}
```

## Commands

The static string rule uses uv and the locked environment in `tools/lint`.

| Command                                | Description                       |
| -------------------------------------- | --------------------------------- |
| `uv run --locked poe lint`             | mypy, pylint and ast-grep rules   |
| `uv run --locked poe strings`          | ast-grep rules and their fixtures |
| `uv run --locked pyright`              | Second-opinion type check         |
| `uv run --locked poe format`           | black                             |
| `uv run --locked poe test`             | Full suite                        |
| `uv run --locked pytest -m "not slow"` | Fast suite, no model loading      |
| `uv run --locked poe audit`            | `pip-audit`                       |
| `uv run --locked poe spell`            | cspell over the tree              |
