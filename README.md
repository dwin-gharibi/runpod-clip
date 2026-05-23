# Runpod OpenCLIP (Image · Text Embeddings)

[![Runpod](https://api.runpod.io/badge/your-handle/runpod-clip)](https://console.runpod.io/hub/your-handle/runpod-clip)

Serverless GPU encoder for **image and text embeddings** using [OpenCLIP](https://github.com/mlfoundations/open_clip) — the open-source CLIP / SigLIP family trained on LAION and other public datasets. One unified endpoint can:

- Embed images (L2-normalized vectors).
- Embed texts (same shared latent space).
- Compute cosine similarity matrices (images × texts).
- Run zero-shot image classification with softmax-temperature top-K.
- Rank images for free-form text queries (image search).
- Compute parallel diagonal similarity for pairwise (image[i], text[i]) data.

Inputs accept public image URLs **or** images embedded as base64. Texts are passed as a plain list of strings. The handler auto-infers a sensible default task from what you provide.

## Models

The `model` and `pretrained` parameters select the OpenCLIP checkpoint. Common combinations:

| Model name      | Pretrained tag         | Params | Embedding dim | Notes                                   |
|-----------------|------------------------|--------|---------------|-----------------------------------------|
| `ViT-B-32`      | `laion2b_s34b_b79k`    | ~151M  | 512           | Fast and small. Default.                |
| `ViT-B-16`      | `laion2b_s34b_b88k`    | ~150M  | 512           | Slightly better quality.                |
| `ViT-L-14`      | `laion2b_s32b_b82k`    | ~428M  | 768           | Strong balanced model. LAION-2B.        |
| `ViT-H-14`      | `laion2b_s32b_b79k`    | ~986M  | 1024          | Higher quality, heavier compute.        |
| `ViT-g-14`      | `laion2b_s12b_b42k`    | ~1.4B  | 1024          | Very strong.                            |
| `ViT-bigG-14`   | `laion2b_s39b_b160k`   | ~2.5B  | 1280          | Best public OpenCLIP (very heavy).      |
| `EVA02-L-14`    | `merged2b_s4b_b131k`   | ~430M  | 768           | EVA02 family — strong feature quality.  |
| `ViT-SO400M-14-SigLIP-384` | `webli` | ~877M | 1152 | SigLIP family (requires `precision=fp16` recommended). |

The full list (and other valid `pretrained` tags) is what `open_clip.list_pretrained()` reports. To use a model not listed in the presets, just set the `model` and `pretrained` fields in your request.

Default model is set via the `CLIP_MODEL` / `CLIP_PRETRAINED` environment variables (defaults: `ViT-B-32` / `laion2b_s34b_b79k`).

## Input schema

Provide images, texts, or both. Provide `tasks` to control what the endpoint computes — or omit it and let the handler pick from the inputs.

### Image inputs (any one of, or several)
- `image_url` (string) — single image URL.
- `image_urls` (string[]) — list of image URLs.
- `images` — list of items:
  - Object form: `{"type": "url", "data": "https://..."}` or `{"type": "b64", "data": "<base64>"}`.
  - String form: a raw URL `"https://..."` or a data URI `"data:image/png;base64,..."`.

### Text inputs
- `text` (string) — single text.
- `texts` (string[]) — list of texts (queries, captions, etc.).
- `labels` (string[]) — used by `zero_shot` (recommended) as candidate captions, e.g. `"a photo of a cat"`.

### Tasks
- `tasks` (string[]) — any subset of:
  - `embed_images` — encode each image into an L2-normalized vector.
  - `embed_texts` — encode each text.
  - `similarity` — cosine similarity matrix (images × texts).
  - `zero_shot` — softmax classification over `labels` per image; returns top-K.
  - `rank` — rank images by similarity to each text query; returns top-K.
  - `pairs` — diagonal cosine similarity for parallel `image[i]` vs `text[i]`.

If `tasks` is omitted, defaults are:
- images + texts → `similarity`
- images only → `embed_images`
- texts only → `embed_texts`

### Optional knobs
| Field             | Type    | Default                    | Meaning                                                                                |
|-------------------|---------|----------------------------|----------------------------------------------------------------------------------------|
| `model`           | string  | env `CLIP_MODEL`           | OpenCLIP architecture name.                                                            |
| `pretrained`      | string  | env `CLIP_PRETRAINED`      | OpenCLIP pretrained tag.                                                               |
| `device`          | string  | auto (`cuda` if available) | `"cuda"`, `"cuda:0"`, or `"cpu"`.                                                       |
| `precision`       | string  | `"fp32"`                   | `"fp32"`, `"fp16"`, or `"bf16"` (fp16/bf16 only honored on CUDA).                       |
| `normalize`       | bool    | `true`                     | L2-normalize embeddings (cosine ↔ dot-product).                                         |
| `temperature`     | float   | `100.0`                    | Multiplied into cosine scores before softmax in `zero_shot`.                            |
| `top_k`           | int     | `5`                        | Number of top entries to return for `zero_shot` and `rank`.                             |
| `return_embeddings` | bool  | `true` if only embed tasks | Attach `image_embeddings` / `text_embeddings` to the result even if not explicitly asked. |

## Example payloads

### 1) Embed images
```json
{
  "input": {
    "images": [
      {"type": "url", "data": "https://ultralytics.com/images/bus.jpg"},
      {"type": "url", "data": "https://ultralytics.com/images/zidane.jpg"}
    ],
    "tasks": ["embed_images"]
  }
}
```

### 2) Embed texts
```json
{
  "input": {
    "texts": [
      "a photo of a city bus",
      "two soccer players on a field",
      "a tabby cat sitting on a couch"
    ],
    "tasks": ["embed_texts"]
  }
}
```

### 3) Cosine similarity matrix (images × texts)
```json
{
  "input": {
    "images": [
      {"type": "url", "data": "https://ultralytics.com/images/bus.jpg"},
      {"type": "url", "data": "https://ultralytics.com/images/zidane.jpg"}
    ],
    "texts": [
      "a photo of a bus",
      "a photo of soccer players",
      "a photo of a cat"
    ],
    "tasks": ["similarity"]
  }
}
```

### 4) Zero-shot classification
```json
{
  "input": {
    "images": [
      {"type": "url", "data": "https://upload.wikimedia.org/wikipedia/commons/4/4d/Cat_November_2010-1a.jpg"}
    ],
    "labels": [
      "a photo of a cat",
      "a photo of a dog",
      "a photo of a car"
    ],
    "tasks": ["zero_shot"],
    "temperature": 100.0,
    "top_k": 3
  }
}
```

### 5) Rank images by a text query (image search)
```json
{
  "input": {
    "images": [
      {"type": "url", "data": "https://ultralytics.com/images/bus.jpg"},
      {"type": "url", "data": "https://ultralytics.com/images/zidane.jpg"},
      {"type": "url", "data": "https://upload.wikimedia.org/wikipedia/commons/4/4d/Cat_November_2010-1a.jpg"}
    ],
    "texts": ["a vehicle on a road"],
    "tasks": ["rank"],
    "top_k": 2
  }
}
```

### 6) Parallel diagonal similarity (`pairs`)
```json
{
  "input": {
    "images": [
      {"type": "url", "data": "https://ultralytics.com/images/bus.jpg"},
      {"type": "url", "data": "https://upload.wikimedia.org/wikipedia/commons/4/4d/Cat_November_2010-1a.jpg"}
    ],
    "texts": [
      "a city bus on a road",
      "a cat sitting"
    ],
    "tasks": ["pairs"]
  }
}
```

### 7) Multi-task: similarity + zero_shot, ViT-L-14
```json
{
  "input": {
    "images": [
      {"type": "url", "data": "https://ultralytics.com/images/bus.jpg"}
    ],
    "texts": ["a photo of a bus", "a photo of a building"],
    "labels": ["a photo of a bus", "a photo of a building", "a photo of a forest"],
    "tasks": ["similarity", "zero_shot"],
    "model": "ViT-L-14",
    "pretrained": "laion2b_s32b_b82k",
    "top_k": 3
  }
}
```

## Output shape

```json
{
  "results": {
    "image_embeddings": [[0.012, -0.043, ...], [0.071, 0.001, ...]],
    "image_embedding_dim": 512,
    "text_embeddings": [[0.022, 0.011, ...]],
    "text_embedding_dim": 512,
    "similarity": {
      "shape": [2, 3],
      "matrix": [[0.31, 0.18, 0.05], [0.09, 0.27, 0.06]]
    },
    "zero_shot": [
      {
        "image_index": 0,
        "top_k": [
          {"label": "a photo of a cat", "label_index": 0, "prob": 0.92},
          {"label": "a photo of a dog", "label_index": 1, "prob": 0.06}
        ],
        "probs": [0.92, 0.06, 0.02]
      }
    ],
    "rank": [
      {
        "text_index": 0,
        "text": "a vehicle on a road",
        "top_k": [
          {"image_index": 0, "score": 0.32},
          {"image_index": 2, "score": 0.07}
        ]
      }
    ],
    "pairs": [
      {"index": 0, "score": 0.31},
      {"index": 1, "score": 0.27}
    ]
  },
  "tasks": ["similarity"],
  "model": "ViT-B-32",
  "pretrained": "laion2b_s34b_b79k",
  "device": "cuda",
  "precision": "fp32",
  "normalize": true,
  "temperature": 100.0,
  "top_k": 5,
  "n_images": 2,
  "n_texts": 3,
  "images": [
    {"index": 0, "kind": "image_url", "url": "https://..."},
    {"index": 1, "kind": "image_b64"}
  ],
  "texts": ["a photo of a bus", "a photo of soccer players", "a photo of a cat"]
}
```

Notes:
- Embeddings are L2-normalized float32 vectors flattened to nested Python lists (one row per image / text).
- For images that failed to download or decode, the corresponding `images[i]` entry has an `error` field and that row of `image_embeddings` is `null`. Other items still process.
- `image_embeddings` is padded to the original input length — `null` entries mark failed items so caller-side indexing is stable.
- Cosine similarity values are in `[-1, 1]`.
- Probabilities from `zero_shot` always sum to 1 along the rows (per image).
- `rank` always returns top-K sorted descending by score.
- If both image and text encoding fail, an `error` field is returned and the model details are echoed.

## Use cases

- **Image search / retrieval**: pre-embed your image corpus, then at query time embed a free-form text and rank by cosine similarity.
- **Zero-shot classification / tagging**: define a list of candidate captions and let CLIP pick the best match per image — no fine-tuning required.
- **Content moderation**: define safety captions (e.g. `"a screenshot of a webpage"` vs `"a violent scene"`) and use `zero_shot` thresholds.
- **RAG retrieval over images**: embed both screenshots/diagrams and queries for image-aware retrieval pipelines.
- **Near-duplicate detection / dedup**: embed and cluster by cosine similarity; pairs with score > 0.95 are typically near-duplicates.
- **Image–caption alignment scoring**: use `pairs` to score how well a given caption describes a given image.
- **Embedding store backfills**: batch-call `embed_images` to populate a vector database with consistent OpenCLIP embeddings.

## Local testing

The included `test_handler.py` runs end-to-end on CPU with no model weights downloaded — it injects a thin mock of `open_clip` so the same handler code is exercised against deterministic hash-based encodings:

```
python3 test_handler.py
```

Expected: `ALL TESTS PASSED`.

## Deployment

1. Build: `docker build -t runpod-clip .`
2. Push to your registry (or connect the repo to Runpod Hub).
3. Create a release on GitHub to trigger Hub ingestion.

The first request after cold start will download the OpenCLIP weights for the requested model and cache them in the container's HuggingFace / open_clip cache. Subsequent calls reuse the cached model from `_MODEL_CACHE` — different `(model, pretrained, device, precision)` keys load separately.

## Performance notes

- For maximum throughput on a single GPU: pick `precision: "fp16"` on `ViT-L-14` or larger. Embedding quality is essentially identical and forward passes are ~2x faster.
- `ViT-B-32` is the fastest and a great default for retrieval at scale. Embedding dim 512.
- `ViT-bigG-14` is the highest-quality public OpenCLIP model but is ~17x bigger than ViT-B-32 — only use it when you really need the extra recall.
- The container caches loaded models in-process — keep workers warm to avoid repeated cold-starts.
- Batch as many images as fit in GPU memory per request to amortize transfer/setup overhead.
