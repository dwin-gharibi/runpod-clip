"""CPU-runnable smoke tests for handler.py.

We mock `open_clip` (and provide a passthrough no-op preprocess and a
deterministic hash-based encoder) so the handler can be exercised end-to-end
without downloading any CLIP weights. Torch and Pillow are used for real.

Run:
    python3 test_handler.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import socket
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image




_EMB_DIM = 64
_TOK_LEN = 16


def _hash_to_vec(s, dim: int = _EMB_DIM) -> np.ndarray:
    """Deterministic float32 vector derived from a SHA-256 of `s`."""
    if isinstance(s, str):
        s = s.encode("utf-8")
    h = hashlib.sha256(s).digest()
    needed = dim * 4
    buf = (h * ((needed // len(h)) + 1))[:needed]
    arr = np.frombuffer(buf, dtype=np.uint32).astype(np.float32)
    arr = (arr / np.float32(2**32)) * 2.0 - 1.0
    return arr[:dim]


class _FakePreprocess:
    """A passthrough preprocess that returns a 3x8x8 tensor whose values
    are a deterministic function of the image bytes."""

    def __call__(self, img):
        buf = io.BytesIO()
        try:
            img.save(buf, format="PNG")
            key = buf.getvalue()
        except Exception:
            key = str(img.size).encode("utf-8")
        vec = _hash_to_vec(key, dim=_EMB_DIM)
        flat = np.tile(vec, 4)[:192].astype(np.float32)
        t = torch.from_numpy(flat.reshape(3, 8, 8))
        return t


class _FakeTokenizer:
    """Returns a (N, 16) int tensor whose entries encode SHA-256 prefix."""

    def __call__(self, texts):
        rows = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            arr = np.frombuffer(h[:_TOK_LEN], dtype=np.uint8).astype(np.int64)
            rows.append(arr)
        return torch.from_numpy(np.stack(rows, axis=0))


def _make_fake_model():
    """Construct a fake CLIP-like module via a plain class (no torch.nn needed
    by callers) — handler treats the model as a black box."""

    class _FakeCLIPModel:
        def encode_image(self, batch):
            outs = []
            for i in range(batch.shape[0]):
                t = batch[i]
                data = t.detach().cpu().numpy().tobytes()
                vec = _hash_to_vec(data, dim=_EMB_DIM)
                outs.append(torch.from_numpy(vec))
            return torch.stack(outs, dim=0)

        def encode_text(self, tokens):
            outs = []
            for i in range(tokens.shape[0]):
                data = tokens[i].detach().cpu().numpy().tobytes()
                vec = _hash_to_vec(data, dim=_EMB_DIM)
                outs.append(torch.from_numpy(vec))
            return torch.stack(outs, dim=0)

        def set_inference_mode(self):
            return self

        def to(self, *args, **kwargs):
            return self

    m = _FakeCLIPModel()
    setattr(m, "eval", m.set_inference_mode)
    return m


class _FakeOpenCLIP:
    @staticmethod
    def create_model_and_transforms(model_name, pretrained=None, device="cpu", precision="fp32"):
        return _make_fake_model(), _FakePreprocess(), _FakePreprocess()

    @staticmethod
    def get_tokenizer(model_name):
        return _FakeTokenizer()


sys.modules["open_clip"] = _FakeOpenCLIP()

import handler as H




_FAILURES: List[str] = []


def _check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  PASS  {name}")
    else:
        msg = f"  FAIL  {name}: {detail}" if detail else f"  FAIL  {name}"
        print(msg)
        _FAILURES.append(name)


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def _make_solid_image(rgb: Tuple[int, int, int], size: Tuple[int, int] = (64, 64)) -> bytes:
    img = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()




class _BlobHandler(BaseHTTPRequestHandler):
    routes: Dict[str, Tuple[bytes, str]] = {}

    def do_GET(self):
        item = self.routes.get(self.path)
        if item is None:
            self.send_response(404)
            self.end_headers()
            return
        body, ctype = item
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args, **kwargs):
        return


def _start_blob_server(blobs: Dict[str, Tuple[bytes, str]]):
    _BlobHandler.routes = blobs
    httpd = HTTPServer(("127.0.0.1", 0), _BlobHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port




def test_l2_normalize():
    _section("l2_normalize")
    v = np.array([3.0, 4.0])
    n = H.l2_normalize(v)
    _check("unit norm 2-vec", abs(np.linalg.norm(n) - 1.0) < 1e-6, f"norm={np.linalg.norm(n)}")
    m = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
    nm = H.l2_normalize(m)
    norms = np.linalg.norm(nm, axis=-1)
    _check("rows unit norm", np.allclose(norms, 1.0), str(norms))


def test_cosine_similarity_matrix():
    _section("cosine_similarity_matrix")
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    sim = H.cosine_similarity_matrix(a, b)
    _check("shape (2,3)", sim.shape == (2, 3), str(sim.shape))
    _check("diag is 1.0", abs(sim[0, 0] - 1.0) < 1e-6 and abs(sim[1, 1] - 1.0) < 1e-6, str(sim))
    _check("orthogonal is 0", abs(sim[0, 1]) < 1e-6, str(sim))
    _check("(1,0) vs (1,1) cos ~ 0.707", abs(sim[0, 2] - (1 / np.sqrt(2))) < 1e-5, str(sim))


def test_softmax_topk():
    _section("softmax + top_k")
    logits = np.array([1.0, 2.0, 3.0, 0.5])
    p = H.softmax(logits)
    _check("softmax sums to 1", abs(np.sum(p) - 1.0) < 1e-6, f"sum={np.sum(p)}")
    _check("argmax preserved", int(np.argmax(p)) == 2, str(p))

    scores = np.array([[0.1, 0.9, 0.4, 0.6], [0.5, 0.5, 0.7, 0.1]])
    idx, vals = H.top_k(scores, 2)
    _check("top_k shape (2,2)", idx.shape == (2, 2) and vals.shape == (2, 2), f"{idx.shape}/{vals.shape}")
    _check("row0 top is index 1 (0.9)", int(idx[0, 0]) == 1, str(idx))
    _check("row0 vals descending", vals[0, 0] >= vals[0, 1], str(vals))
    _check("row1 top is index 2 (0.7)", int(idx[1, 0]) == 2, str(idx))


def test_collect_image_inputs():
    _section("collect_image_inputs")
    img_bytes = _make_solid_image((255, 0, 0))
    b64 = base64.b64encode(img_bytes).decode("ascii")
    items = H.collect_image_inputs(
        {
            "image_url": "https://example.com/a.png",
            "image_urls": ["https://example.com/b.png"],
            "images": [
                {"type": "url", "data": "https://example.com/c.png"},
                {"type": "b64", "data": b64},
                "https://example.com/d.png",
                "data:image/png;base64," + b64,
            ],
        }
    )
    _check("six items", len(items) == 6, f"got {len(items)}")
    kinds = [i["kind"] for i in items]
    _check("first three are urls", kinds[0] == "image_url" and kinds[1] == "image_url" and kinds[2] == "image_url", str(kinds))
    _check("fourth is b64 with bytes", kinds[3] == "image_b64" and "bytes" in items[3], str(items[3]))
    _check("fifth (string http) is url", kinds[4] == "image_url" and items[4]["url"].startswith("http"), str(items[4]))
    _check("sixth (data uri) is b64 decoded", kinds[5] == "image_b64" and "bytes" in items[5], str(items[5]))


def test_collect_text_inputs():
    _section("collect_text_inputs")
    texts = H.collect_text_inputs({"text": "hello"})
    _check("single text", texts == ["hello"], str(texts))
    texts = H.collect_text_inputs({"texts": ["a", "b"]})
    _check("list texts", texts == ["a", "b"], str(texts))
    texts = H.collect_text_inputs({"labels": ["c", "d"]})
    _check("labels-as-texts fallback", texts == ["c", "d"], str(texts))


def test_decode_image_b64():
    _section("decode_image_b64")
    raw = base64.b64encode(b"hi").decode("ascii")
    _check("raw decodes", H.decode_image_b64(raw) == b"hi")
    _check("data uri decodes", H.decode_image_b64("data:image/png;base64," + raw) == b"hi")
    raised = False
    try:
        H.decode_image_b64("")
    except ValueError:
        raised = True
    _check("empty raises", raised)




def test_handler_missing_input():
    _section("handler -- missing input")
    out = H.handler({"input": {}})
    _check("error returned", "error" in out, str(out))


def test_handler_unknown_task():
    _section("handler -- unknown task")
    out = H.handler({"input": {"texts": ["hello"], "tasks": ["bogus"]}})
    _check("error returned", "error" in out, str(out))


def test_embed_images():
    _section("embed_images task")
    red = _make_solid_image((255, 0, 0))
    blue = _make_solid_image((0, 0, 255))
    out = H.handler(
        {
            "input": {
                "images": [
                    {"type": "b64", "data": base64.b64encode(red).decode("ascii")},
                    {"type": "b64", "data": base64.b64encode(blue).decode("ascii")},
                ],
                "tasks": ["embed_images"],
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    r = out["results"]
    _check("image_embeddings present", "image_embeddings" in r, str(r.keys()))
    _check("2 image embeddings", len(r["image_embeddings"]) == 2, str(r["image_embeddings"]))
    _check("dim recorded", r["image_embedding_dim"] == _EMB_DIM, str(r["image_embedding_dim"]))
    e0 = np.array(r["image_embeddings"][0])
    e1 = np.array(r["image_embeddings"][1])
    _check("embedding length matches dim", len(e0) == _EMB_DIM, str(len(e0)))
    _check("red != blue (deterministic hashing)", not np.allclose(e0, e1), "expected distinct vectors")
    _check("normalized to unit length", abs(np.linalg.norm(e0) - 1.0) < 1e-5, f"norm={np.linalg.norm(e0)}")


def test_embed_texts():
    _section("embed_texts task")
    out = H.handler(
        {
            "input": {
                "texts": ["a photo of a cat", "a photo of a dog", "a photo of a car"],
                "tasks": ["embed_texts"],
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    r = out["results"]
    _check("text_embeddings present", "text_embeddings" in r)
    _check("3 text embeddings", len(r["text_embeddings"]) == 3, str(len(r["text_embeddings"])))
    _check("dim recorded", r["text_embedding_dim"] == _EMB_DIM, str(r["text_embedding_dim"]))
    e = np.array(r["text_embeddings"])
    _check("shape (3, D)", e.shape == (3, _EMB_DIM), str(e.shape))
    norms = np.linalg.norm(e, axis=-1)
    _check("each row is unit norm", np.allclose(norms, 1.0, atol=1e-5), str(norms))
    _check("rows distinct", not np.allclose(e[0], e[1]) and not np.allclose(e[1], e[2]), "")


def test_similarity():
    _section("similarity task")
    red = _make_solid_image((255, 0, 0))
    green = _make_solid_image((0, 255, 0))
    out = H.handler(
        {
            "input": {
                "images": [
                    {"type": "b64", "data": base64.b64encode(red).decode("ascii")},
                    {"type": "b64", "data": base64.b64encode(green).decode("ascii")},
                ],
                "texts": ["red square", "green square", "blue square"],
                "tasks": ["similarity"],
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    sim = out["results"]["similarity"]
    _check("shape recorded as [2,3]", sim["shape"] == [2, 3], str(sim["shape"]))
    matrix = np.array(sim["matrix"])
    _check("matrix shape (2,3)", matrix.shape == (2, 3), str(matrix.shape))
    _check("values in [-1, 1]", np.all((matrix >= -1.0001) & (matrix <= 1.0001)), str(matrix))


def test_zero_shot():
    _section("zero_shot task")
    red = _make_solid_image((255, 0, 0))
    blue = _make_solid_image((0, 0, 255))
    out = H.handler(
        {
            "input": {
                "images": [
                    {"type": "b64", "data": base64.b64encode(red).decode("ascii")},
                    {"type": "b64", "data": base64.b64encode(blue).decode("ascii")},
                ],
                "labels": ["a photo of a cat", "a photo of a dog", "a photo of a car"],
                "tasks": ["zero_shot"],
                "top_k": 2,
                "temperature": 50.0,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    zs = out["results"]["zero_shot"]
    _check("2 results (one per image)", len(zs) == 2, str(len(zs)))
    first = zs[0]
    _check("top_k length 2", len(first["top_k"]) == 2, str(first))
    _check("probs sum to ~1", abs(sum(first["probs"]) - 1.0) < 1e-4, str(sum(first["probs"])))
    _check("top label string present", isinstance(first["top_k"][0]["label"], str))
    _check("top prob >= second prob (sorted)", first["top_k"][0]["prob"] >= first["top_k"][1]["prob"], str(first["top_k"]))


def test_rank():
    _section("rank task")
    a = _make_solid_image((10, 20, 30))
    b = _make_solid_image((100, 100, 100))
    c = _make_solid_image((250, 5, 5))
    out = H.handler(
        {
            "input": {
                "images": [
                    {"type": "b64", "data": base64.b64encode(a).decode("ascii")},
                    {"type": "b64", "data": base64.b64encode(b).decode("ascii")},
                    {"type": "b64", "data": base64.b64encode(c).decode("ascii")},
                ],
                "texts": ["dark", "red"],
                "tasks": ["rank"],
                "top_k": 2,
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    rank = out["results"]["rank"]
    _check("2 query results", len(rank) == 2, str(len(rank)))
    _check("each result has top_k=2", all(len(r["top_k"]) == 2 for r in rank), str(rank))
    for r in rank:
        idxs = [x["image_index"] for x in r["top_k"]]
        _check("indices in [0,2]", all(0 <= i < 3 for i in idxs), str(idxs))
        sc = [x["score"] for x in r["top_k"]]
        _check("scores descending", sc[0] >= sc[1], str(sc))


def test_pairs():
    _section("pairs task")
    red = _make_solid_image((200, 10, 10))
    blue = _make_solid_image((10, 10, 200))
    out = H.handler(
        {
            "input": {
                "images": [
                    {"type": "b64", "data": base64.b64encode(red).decode("ascii")},
                    {"type": "b64", "data": base64.b64encode(blue).decode("ascii")},
                ],
                "texts": ["red", "blue"],
                "tasks": ["pairs"],
            }
        }
    )
    _check("no error", "error" not in out, str(out)[:300])
    pairs = out["results"]["pairs"]
    _check("2 diagonal entries", len(pairs) == 2, str(pairs))
    for p in pairs:
        _check(f"pair[{p['index']}] score in [-1,1]", -1.0001 <= p["score"] <= 1.0001, str(p))


def test_default_task_inference():
    _section("default task inference (no tasks given)")
    out = H.handler({"input": {"texts": ["hello world"]}})
    _check("no error", "error" not in out, str(out)[:300])
    _check("inferred embed_texts", out["tasks"] == ["embed_texts"], str(out["tasks"]))

    red = _make_solid_image((255, 0, 0))
    out2 = H.handler(
        {
            "input": {
                "images": [{"type": "b64", "data": base64.b64encode(red).decode("ascii")}],
                "texts": ["red"],
            }
        }
    )
    _check("inferred similarity when both present", out2["tasks"] == ["similarity"], str(out2["tasks"]))


def test_return_embeddings_flag():
    _section("return_embeddings flag")
    red = _make_solid_image((255, 0, 0))
    out = H.handler(
        {
            "input": {
                "images": [{"type": "b64", "data": base64.b64encode(red).decode("ascii")}],
                "texts": ["red"],
                "tasks": ["similarity"],
                "return_embeddings": True,
            }
        }
    )
    r = out["results"]
    _check("similarity present", "similarity" in r)
    _check("image_embeddings present (returned)", "image_embeddings" in r, str(r.keys()))
    _check("text_embeddings present (returned)", "text_embeddings" in r, str(r.keys()))




def main():
    suites = [
        test_l2_normalize,
        test_cosine_similarity_matrix,
        test_softmax_topk,
        test_collect_image_inputs,
        test_collect_text_inputs,
        test_decode_image_b64,
        test_handler_missing_input,
        test_handler_unknown_task,
        test_embed_images,
        test_embed_texts,
        test_similarity,
        test_zero_shot,
        test_rank,
        test_pairs,
        test_default_task_inference,
        test_return_embeddings_flag,
    ]
    for fn in suites:
        try:
            fn()
        except Exception:
            print(f"  ERROR  {fn.__name__} raised:")
            traceback.print_exc()
            _FAILURES.append(fn.__name__)

    print(f"\n--- {len(_FAILURES)} failure(s) ---")
    if _FAILURES:
        for f in _FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
