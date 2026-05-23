"""Runpod serverless handler for OpenCLIP / SigLIP image + text embeddings.

Supports embedding images and texts, computing cosine similarity matrices,
zero-shot classification, and image search ranking. One unified handler
with a `tasks` array selecting which outputs to compute.
"""
from __future__ import annotations

import base64
import io
import os
import re
import math
from typing import Any, Dict, List, Optional, Tuple

try:
    import runpod
except Exception:
    runpod = None

try:
    import requests
except Exception as e:
    raise RuntimeError("requests is required.") from e

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required.") from e

try:
    from PIL import Image
except Exception as e:
    raise RuntimeError("Pillow is required.") from e

try:
    import torch
except Exception as e:
    raise RuntimeError("torch is required.") from e

try:
    import open_clip
except Exception as e:
    raise RuntimeError("open_clip_torch is required.") from e




def _to_py_scalar(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, bytes):
        return base64.b64encode(obj).decode("ascii")
    return _to_py_scalar(obj)




_MODEL_CACHE: Dict[Tuple[str, str, str, str], Tuple[Any, Any, Any, str]] = {}


def _resolve_device(requested: Optional[str] = None) -> str:
    """Pick a torch device string."""
    if requested:
        req = requested.lower()
        if req == "cpu":
            return "cpu"
        if req.startswith("cuda"):
            if torch.cuda.is_available():
                return requested
            return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_dtype(precision: str, device: str):
    """Map precision string to torch dtype.

    fp16/bf16 are only honored on CUDA; CPU always uses fp32.
    """
    p = (precision or "fp32").lower()
    if device.startswith("cpu") or p == "fp32":
        return torch.float32
    if p == "fp16":
        return torch.float16
    if p == "bf16":
        return torch.bfloat16
    return torch.float32


def _set_inference_mode(model) -> None:
    """Put the model in inference (no-dropout) mode."""
    fn = getattr(model, "eval", None)
    if callable(fn):
        try:
            fn()
        except Exception:
            pass


def get_model(
    model_name: str,
    pretrained: str,
    device: Optional[str] = None,
    precision: str = "fp32",
):
    """Load (or fetch from cache) an open_clip model + preprocess + tokenizer.

    Returns (model, preprocess, tokenizer, device_str).
    """
    dev = _resolve_device(device)
    key = (model_name, pretrained, dev, (precision or "fp32").lower())
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        device=dev,
        precision=(precision or "fp32").lower() if dev != "cpu" else "fp32",
    )
    _set_inference_mode(model)
    tokenizer = open_clip.get_tokenizer(model_name)
    _MODEL_CACHE[key] = (model, preprocess, tokenizer, dev)
    return _MODEL_CACHE[key]




_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def download_bytes(url: str, timeout: int = 60) -> bytes:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def decode_image_b64(s: str) -> bytes:
    if not isinstance(s, str) or not s:
        raise ValueError("image base64 data must be a non-empty string")
    m = _DATA_URI_RE.match(s.strip())
    payload = m.group(2) if m else s
    payload = "".join(payload.split())
    try:
        return base64.b64decode(payload, validate=False)
    except Exception as e:
        raise ValueError(f"invalid base64 image data: {e}") from e


def collect_image_inputs(inp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize images input into list of {'kind': 'image_url'|'image_b64', ...}.

    Accepted forms:
      - images: [{"type":"url","data":"..."}, {"type":"b64","data":"..."}]
      - images: ["http://...", "data:image/png;base64,..."]  (string form)
      - image_urls: [list of urls]
      - image_url: single url
    """
    items: List[Dict[str, Any]] = []

    image_url = inp.get("image_url")
    if isinstance(image_url, str) and image_url:
        items.append({"kind": "image_url", "url": image_url})

    image_urls = inp.get("image_urls") or []
    if isinstance(image_urls, str):
        image_urls = [image_urls]
    for u in image_urls:
        if isinstance(u, str) and u:
            items.append({"kind": "image_url", "url": u})

    images = inp.get("images") or []
    if isinstance(images, dict):
        images = [images]
    if isinstance(images, str):
        images = [images]
    for i, img in enumerate(images):
        if isinstance(img, str) and img:
            s = img.strip()
            if s.startswith(("http://", "https://")):
                items.append({"kind": "image_url", "url": s})
            else:
                try:
                    b = decode_image_b64(s)
                    items.append({"kind": "image_b64", "bytes": b})
                except Exception as e:
                    items.append({"kind": "image_b64", "error": str(e)})
            continue
        if not isinstance(img, dict):
            items.append({"kind": "image_b64", "error": f"images[{i}] is not an object/string"})
            continue
        t = img.get("type")
        data = img.get("data")
        if t == "url":
            if not isinstance(data, str) or not data:
                items.append({"kind": "image_url", "error": f"images[{i}].data missing"})
            else:
                items.append({"kind": "image_url", "url": data})
        elif t == "b64":
            try:
                b = decode_image_b64(data)
                items.append({"kind": "image_b64", "bytes": b})
            except Exception as e:
                items.append({"kind": "image_b64", "error": str(e)})
        else:
            items.append({"kind": "image_b64", "error": f"images[{i}].type must be 'url' or 'b64'"})

    return items


def collect_text_inputs(inp: Dict[str, Any]) -> List[str]:
    """Normalize text input."""
    texts: List[str] = []
    t = inp.get("text")
    if isinstance(t, str):
        texts.append(t)
    elif isinstance(t, list):
        texts.extend([str(x) for x in t])
    ts = inp.get("texts")
    if isinstance(ts, str):
        texts.append(ts)
    elif isinstance(ts, list):
        texts.extend([str(x) for x in ts])
    labels = inp.get("labels")
    if not texts and isinstance(labels, list):
        texts.extend([str(x) for x in labels])
    return texts


def load_pil_image(item: Dict[str, Any]) -> Image.Image:
    """Fetch and decode a PIL Image (RGB) from an item dict."""
    if "error" in item:
        raise ValueError(item["error"])
    if item["kind"] == "image_url":
        data = download_bytes(item["url"])
    else:
        data = item["bytes"]
    im = Image.open(io.BytesIO(data))
    return im.convert("RGB")




def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize the last axis of x."""
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity. Inputs are normalized inside; safe on raw embeddings."""
    if a.ndim == 1:
        a = a[None, :]
    if b.ndim == 1:
        b = b[None, :]
    a_n = l2_normalize(a)
    b_n = l2_normalize(b)
    return a_n @ b_n.T


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def top_k(scores: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (indices, values) for the top-K along the last axis."""
    k = max(1, min(int(k), scores.shape[-1]))
    idx_part = np.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]
    if scores.ndim == 1:
        vals_part = scores[idx_part]
        order = np.argsort(-vals_part)
        return idx_part[order], vals_part[order]
    rows = np.arange(scores.shape[0])[:, None]
    vals_part = scores[rows, idx_part]
    order = np.argsort(-vals_part, axis=-1)
    sorted_idx = np.take_along_axis(idx_part, order, axis=-1)
    sorted_vals = np.take_along_axis(vals_part, order, axis=-1)
    return sorted_idx, sorted_vals




def _to_numpy(t) -> np.ndarray:
    """Convert a torch tensor (or array-like) to a numpy float32 array."""
    if hasattr(t, "detach"):
        try:
            t = t.detach()
        except Exception:
            pass
    if hasattr(t, "cpu"):
        try:
            t = t.cpu()
        except Exception:
            pass
    if hasattr(t, "to"):
        try:
            t = t.to(torch.float32)
        except Exception:
            pass
    if hasattr(t, "numpy"):
        try:
            return np.asarray(t.numpy(), dtype=np.float32)
        except Exception:
            pass
    return np.asarray(t, dtype=np.float32)


def encode_images(
    pil_images: List[Image.Image],
    model,
    preprocess,
    device: str,
    normalize: bool = True,
) -> np.ndarray:
    """Encode a list of PIL images into a (N, D) embedding matrix."""
    if not pil_images:
        return np.zeros((0, 0), dtype=np.float32)
    tensors = [preprocess(img) for img in pil_images]
    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        feats = model.encode_image(batch)
    arr = _to_numpy(feats)
    if normalize:
        arr = l2_normalize(arr)
    return arr.astype(np.float32, copy=False)


def encode_texts(
    texts: List[str],
    model,
    tokenizer,
    device: str,
    normalize: bool = True,
) -> np.ndarray:
    """Encode a list of strings into a (N, D) embedding matrix."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    tokens = tokenizer(texts)
    if hasattr(tokens, "to"):
        tokens = tokens.to(device)
    with torch.no_grad():
        feats = model.encode_text(tokens)
    arr = _to_numpy(feats)
    if normalize:
        arr = l2_normalize(arr)
    return arr.astype(np.float32, copy=False)




_VALID_TASKS = {"embed_images", "embed_texts", "similarity", "zero_shot", "rank", "pairs"}


def task_similarity(image_emb: np.ndarray, text_emb: np.ndarray) -> Dict[str, Any]:
    """Cosine similarity matrix images × texts."""
    if image_emb.size == 0 or text_emb.size == 0:
        return {"shape": [int(image_emb.shape[0]), int(text_emb.shape[0])], "matrix": []}
    m = cosine_similarity_matrix(image_emb, text_emb)
    return {"shape": [int(m.shape[0]), int(m.shape[1])], "matrix": m.tolist()}


def task_zero_shot(
    image_emb: np.ndarray,
    text_emb: np.ndarray,
    labels: List[str],
    temperature: float = 100.0,
    top_k_val: int = 5,
) -> List[Dict[str, Any]]:
    """For each image, return softmax probabilities and top-K labels."""
    if image_emb.size == 0 or text_emb.size == 0:
        return []
    sim = cosine_similarity_matrix(image_emb, text_emb)
    logits = sim * float(temperature)
    probs = softmax(logits, axis=-1)
    out: List[Dict[str, Any]] = []
    k = min(int(top_k_val), len(labels))
    idx, vals = top_k(probs, k)
    for i in range(image_emb.shape[0]):
        row_idx = idx[i].tolist() if probs.ndim == 2 else idx.tolist()
        row_vals = vals[i].tolist() if probs.ndim == 2 else vals.tolist()
        out.append(
            {
                "image_index": i,
                "top_k": [
                    {"label": labels[j] if 0 <= j < len(labels) else str(j),
                     "label_index": int(j),
                     "prob": float(v)}
                    for j, v in zip(row_idx, row_vals)
                ],
                "probs": probs[i].tolist() if probs.ndim == 2 else probs.tolist(),
            }
        )
    return out


def task_rank(
    image_emb: np.ndarray,
    text_emb: np.ndarray,
    texts: List[str],
    top_k_val: int = 5,
) -> List[Dict[str, Any]]:
    """For each text query, rank the images by similarity (descending)."""
    if image_emb.size == 0 or text_emb.size == 0:
        return []
    sim = cosine_similarity_matrix(text_emb, image_emb)
    k = min(int(top_k_val), image_emb.shape[0])
    idx, vals = top_k(sim, k)
    out: List[Dict[str, Any]] = []
    for t in range(text_emb.shape[0]):
        row_idx = idx[t].tolist() if sim.ndim == 2 else idx.tolist()
        row_vals = vals[t].tolist() if sim.ndim == 2 else vals.tolist()
        out.append(
            {
                "text_index": t,
                "text": texts[t] if t < len(texts) else "",
                "top_k": [
                    {"image_index": int(j), "score": float(v)}
                    for j, v in zip(row_idx, row_vals)
                ],
            }
        )
    return out


def task_pairs(image_emb: np.ndarray, text_emb: np.ndarray) -> List[Dict[str, Any]]:
    """Diagonal cosine similarity for parallel image[i] vs text[i]."""
    if image_emb.size == 0 or text_emb.size == 0:
        return []
    n = min(image_emb.shape[0], text_emb.shape[0])
    a = l2_normalize(image_emb[:n])
    b = l2_normalize(text_emb[:n])
    sims = np.sum(a * b, axis=-1)
    return [
        {"index": int(i), "score": float(sims[i])}
        for i in range(n)
    ]




def _infer_default_tasks(has_images: bool, has_texts: bool) -> List[str]:
    """If user didn't specify tasks, choose sensible defaults from inputs."""
    if has_images and has_texts:
        return ["similarity"]
    if has_images:
        return ["embed_images"]
    if has_texts:
        return ["embed_texts"]
    return []


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    image_items = collect_image_inputs(inp)
    texts = collect_text_inputs(inp)
    labels: List[str] = []
    raw_labels = inp.get("labels")
    if isinstance(raw_labels, list):
        labels = [str(x) for x in raw_labels]
    elif isinstance(raw_labels, str):
        labels = [raw_labels]

    has_images = len(image_items) > 0
    has_texts = len(texts) > 0
    has_labels = len(labels) > 0

    if not has_images and not has_texts and not has_labels:
        return {"error": "Missing inputs. Provide 'images'/'image_url'/'image_urls' and/or 'texts'/'text'/'labels'."}

    tasks = inp.get("tasks")
    if isinstance(tasks, str):
        tasks = [tasks]
    if not tasks:
        tasks = _infer_default_tasks(has_images, has_texts or has_labels)
    bad = [t for t in tasks if t not in _VALID_TASKS]
    if bad:
        return {"error": f"Unknown task(s): {bad}. Valid: {sorted(_VALID_TASKS)}"}

    if "zero_shot" in tasks and not has_labels and not has_texts:
        return {"error": "Task 'zero_shot' requires 'labels' (or 'texts') as candidate captions."}
    if "zero_shot" in tasks and not has_images:
        return {"error": "Task 'zero_shot' requires images."}
    if "similarity" in tasks and not (has_images and (has_texts or has_labels)):
        return {"error": "Task 'similarity' requires both images and texts."}
    if "rank" in tasks and not (has_images and (has_texts or has_labels)):
        return {"error": "Task 'rank' requires both images and texts."}
    if "pairs" in tasks and not (has_images and (has_texts or has_labels)):
        return {"error": "Task 'pairs' requires both images and texts."}

    model_name = inp.get("model") or os.getenv("CLIP_MODEL", "ViT-B-32")
    pretrained = inp.get("pretrained") or os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")
    device_req = inp.get("device")
    precision = inp.get("precision", "fp32")
    normalize = bool(inp.get("normalize", True))
    temperature = float(inp.get("temperature", 100.0))
    top_k_val = int(inp.get("top_k", 5))

    effective_texts: List[str] = []
    if "zero_shot" in tasks:
        effective_texts = labels if has_labels else texts
    else:
        effective_texts = texts if has_texts else labels

    try:
        model, preprocess, tokenizer, device = get_model(
            model_name, pretrained, device=device_req, precision=precision
        )
    except Exception as e:
        return {
            "error": f"model load failed: {e}",
            "model": model_name,
            "pretrained": pretrained,
        }

    pil_images: List[Optional[Image.Image]] = []
    image_errors: List[Optional[str]] = []
    for item in image_items:
        try:
            pil_images.append(load_pil_image(item))
            image_errors.append(None)
        except Exception as e:
            pil_images.append(None)
            image_errors.append(str(e))

    image_emb = np.zeros((0, 0), dtype=np.float32)
    text_emb = np.zeros((0, 0), dtype=np.float32)
    embed_err: Optional[str] = None

    valid_images = [im for im in pil_images if im is not None]
    valid_indices = [i for i, im in enumerate(pil_images) if im is not None]
    needs_image_emb = has_images and (
        "embed_images" in tasks
        or "similarity" in tasks
        or "zero_shot" in tasks
        or "rank" in tasks
        or "pairs" in tasks
    )
    needs_text_emb = (has_texts or has_labels) and (
        "embed_texts" in tasks
        or "similarity" in tasks
        or "zero_shot" in tasks
        or "rank" in tasks
        or "pairs" in tasks
    )

    if needs_image_emb and valid_images:
        try:
            image_emb = encode_images(valid_images, model, preprocess, device, normalize=normalize)
        except Exception as e:
            embed_err = f"image encoding failed: {e}"

    if needs_text_emb and effective_texts:
        try:
            text_emb = encode_texts(effective_texts, model, tokenizer, device, normalize=normalize)
        except Exception as e:
            embed_err = (embed_err + "; " if embed_err else "") + f"text encoding failed: {e}"

    results: Dict[str, Any] = {}

    if "return_embeddings" in inp:
        return_embeddings = bool(inp.get("return_embeddings"))
    else:
        only_embed_tasks = set(tasks) <= {"embed_images", "embed_texts"}
        return_embeddings = only_embed_tasks

    if "embed_images" in tasks or return_embeddings:
        if image_emb.size > 0:
            padded: List[Optional[List[float]]] = [None] * len(image_items)
            for emb_row, orig_idx in zip(image_emb, valid_indices):
                padded[orig_idx] = emb_row.tolist()
            results["image_embeddings"] = padded
            results["image_embedding_dim"] = int(image_emb.shape[1])
        else:
            results["image_embeddings"] = [None] * len(image_items)
            results["image_embedding_dim"] = 0

    if "embed_texts" in tasks or return_embeddings:
        if text_emb.size > 0:
            results["text_embeddings"] = text_emb.tolist()
            results["text_embedding_dim"] = int(text_emb.shape[1])
        else:
            results["text_embeddings"] = []
            results["text_embedding_dim"] = 0

    if "similarity" in tasks:
        results["similarity"] = task_similarity(image_emb, text_emb)

    if "zero_shot" in tasks:
        zs_labels = labels if has_labels else texts
        results["zero_shot"] = task_zero_shot(
            image_emb, text_emb, zs_labels, temperature=temperature, top_k_val=top_k_val
        )

    if "rank" in tasks:
        results["rank"] = task_rank(image_emb, text_emb, effective_texts, top_k_val=top_k_val)

    if "pairs" in tasks:
        results["pairs"] = task_pairs(image_emb, text_emb)

    images_meta = []
    for i, item in enumerate(image_items):
        m: Dict[str, Any] = {"index": i, "kind": item["kind"]}
        if item["kind"] == "image_url":
            m["url"] = item.get("url")
        if image_errors[i]:
            m["error"] = image_errors[i]
        images_meta.append(m)

    response: Dict[str, Any] = {
        "results": results,
        "tasks": tasks,
        "model": model_name,
        "pretrained": pretrained,
        "device": device,
        "precision": precision,
        "normalize": normalize,
        "temperature": temperature,
        "top_k": top_k_val,
        "n_images": len(image_items),
        "n_texts": len(effective_texts),
        "images": images_meta,
        "texts": effective_texts,
    }
    if embed_err:
        response["warnings"] = [embed_err]
    return json_safe(response)


if runpod is not None:
    runpod.serverless.start({"handler": handler})
