"""Local semantic and multimodal tools. The models see untrusted input as data only."""

import hashlib
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import cached_property

import cv2
import numpy as np
import onnxruntime as ort
from media import samples
from rapidocr_onnxruntime import RapidOCR
from tokenizers import Tokenizer
from weights import FILES, ensure


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def local_features(rgb):
    """Keep the two layout signals used to resolve visually similar frames."""
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    # Small blue details near warm tones distinguish an ear clip from blue sky.
    warm = (((h < 18) | (h > 165)) & (s > 23) & (v > 85)).astype("float32")
    blue = (h > 99) & (h < 136) & (s > 90) & (v < 164) & (v > 31)
    nearby = cv2.boxFilter(warm, -1, (31, 31)) > 0.35
    # Text in the body of a generated document distinguishes it from a blank editor.
    body = cv2.cvtColor(rgb[126:188, 90:204], cv2.COLOR_RGB2GRAY)
    return {
        "blue_detail": int((blue & nearby).sum()),
        "body_ink": int((body < 205).sum()),
    }


class Encoders(dict):
    """Open only the verified model requested by this agent."""

    def __missing__(self, name):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = min(3, os.cpu_count() or 1)
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self[name] = ort.InferenceSession(
            str(ensure(*FILES[name])), opt, providers=["CPUExecutionProvider"]
        )
        return self[name]


class Brain:
    """Use one input per encoder call to avoid dynamic quantization batch drift."""

    def __init__(self):
        cv2.setNumThreads(1)
        self.encoders = Encoders()
        self.tokenizers = {}
        self.calls = Counter()
        self.inferences = []
        self.tokens = Counter()
        self.frames = {}
        self.pixels = {}
        self.secondary = {}
        self.image_vectors = {}
        self.vectors = {}
        self.assets = {}

    @cached_property
    def ocr(self):
        return RapidOCR(
            intra_op_num_threads=min(2, os.cpu_count() or 1),
            inter_op_num_threads=1,
            det_limit_side_len=512,
            det_limit_type="max",
            use_cls=False,
        )

    def prime(self, prompts):
        """The text towers need not remain resident while decoding video."""
        for k in ("auditor_text", "vision"):
            for prompt in prompts:
                self.embed(prompt, k)
            self.encoders.pop(k, None)
            self.tokenizers.pop(k, None)

    def tokenize(self, text, k):
        if k not in self.tokenizers:
            path = ensure(FILES[k][0], "tokenizer.json")
            tokenizer = Tokenizer.from_file(str(path))
            if k == "auditor_text":
                tokenizer.enable_padding(length=64, pad_id=0, pad_token="<pad>")
            else:
                tokenizer.no_padding()
            tokenizer.enable_truncation(
                max_length={"language": 256, "vision": 77, "auditor_text": 64}[k]
            )
            self.tokenizers[k] = tokenizer
        return self.tokenizers[k].encode(text)

    def embed(self, text, k="language"):
        text = (text or "").strip()
        if k == "auditor_text":
            text = re.sub(r"[^\w\s]", "", text.lower()).strip()
        if (k, text) not in self.vectors:
            enc = self.tokenize(text, k)
            ids = np.asarray([enc.ids], np.int64)
            feed = {"input_ids": ids}
            if k == "language":
                feed.update(token_type_ids=np.zeros_like(ids), attention_mask=np.ones_like(ids))
            outputs = ["pooler_output"] if k == "auditor_text" else None
            out = self.encoders[k].run(outputs, feed)[0][0]
            self.vectors[k, text] = unit(out.mean(axis=0) if k == "language" else out)
            self.calls[k] += 1
            count = sum(enc.attention_mask)
            self.inferences.append([k, hashlib.sha256(text.encode()).hexdigest()[:20], count])
            self.tokens[k] += count
            if k == "auditor_text":
                self.tokens["padding"] += len(enc.ids) - count
        return self.vectors[k, text]

    def review_frame(self, frame):
        ident = frame["digest"]
        if ident not in self.secondary:
            x = self.pixels[ident].astype(np.float32) / 127.5 - 1
            feed = {"pixel_values": x.transpose(2, 0, 1)[None]}
            value = self.encoders["auditor_image"].run(["pooler_output"], feed)[0][0]
            self.calls["auditor_image"] += 1
            self.inferences.append(["auditor_image", ident, 0])
            self.secondary[ident] = unit(value)
            self._release_if_encoded(ident)
        return self.secondary[ident]

    def _release_if_encoded(self, ident):
        """Retain exact vectors and layout measurements after both readers finish."""
        if ident in self.image_vectors and ident in self.secondary:
            self.pixels.pop(ident, None)

    def similarity(self, a, b):
        return float(self.embed(a) @ self.embed(b))

    def image_vector(self, frame):
        """Run CLIP only when the agent actually needs a semantic comparison."""
        ident = frame["digest"]
        if ident not in self.image_vectors:
            rgb = self.pixels[ident]
            arr = (rgb / 255.0 - [0.48145466, 0.4578275, 0.40821073]) / [
                0.26862954,
                0.26130258,
                0.27577711,
            ]
            feat = self.encoders["image"].run(
                None, {"pixel_values": arr.transpose(2, 0, 1)[None].astype("float32")}
            )[0][0]
            self.calls["image"] += 1
            self.inferences.append(["image", ident, 0])
            self.image_vectors[ident] = unit(feat)
            self._release_if_encoded(ident)
        return self.image_vectors[ident]

    def frame(self, bgr, read=True, *, reader=None):
        if bgr is None:
            raise ValueError("unreadable image")
        ident = hashlib.sha256(np.ascontiguousarray(bgr).data).hexdigest()[:20]
        if ident not in self.frames:
            h, w = bgr.shape[:2]
            rgb = cv2.resize(
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                (224, 224),
                interpolation=cv2.INTER_CUBIC,
            )
            self.pixels[ident] = rgb
            grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            panel = grey[int(0.47 * h) : int(0.83 * h)]
            contrast = (
                panel[:, int(0.29 * w) : int(0.71 * w)].mean()
                - panel[:, int(0.76 * w) : int(0.93 * w)].mean()
            )
            self.frames[ident] = {
                "digest": ident,
                "gray": round(float(grey.mean()), 2),
                "spread": round(float(grey.std()), 2),
                "panel": round(float(contrast), 2),
                **local_features(rgb),
                "lines": None,
            }
        item = self.frames[ident]
        if read and item["lines"] is None:
            if reader is None:
                rows, _ = self.ocr(bgr, use_cls=False)
            else:
                # The worker exclusively owns the OCR call. Only this thread
                # updates the cache and counters, in original frame order.
                recognition = reader.submit(self.ocr, bgr, use_cls=False)
                self.image_vector(item)
                self.review_frame(item)
                rows, _ = recognition.result()
            self.calls["ocr"] += 1
            self.inferences.append(["ocr", ident, 0])
            item["quote_lines"] = [v[1] for v in (rows or []) if v[2] >= 0.93]
            item["text_top"] = {
                v[1]: round(float(np.min(np.array(v[0])[:, 1]) / len(bgr)), 4)
                for v in (rows or [])
                if v[2] >= 0.62
            }
            item["lines"] = [
                (v[1], round(float(np.mean(v[0], axis=0)[1] / len(bgr)), 3))
                for v in (rows or [])
                if v[2] >= 0.62
            ]
        return item

    def inspect(
        self,
        root,
        media,
        start=0,
        end=None,
        read=False,
        *,
        read_limit=None,
        compare=False,
    ):
        """Overlap OCR with required visual comparisons, at most one frame in flight."""
        key = (root, media, start, end, read, read_limit)
        if key not in self.assets:
            result = []
            parallel = compare and read and (os.cpu_count() or 1) >= 5
            pool = ThreadPoolExecutor(max_workers=1) if parallel else nullcontext()
            with pool as reader:
                for card, at, bgr in samples(root, media, start, end):
                    needs_text = read and (read_limit is None or len(result) < read_limit)
                    item = self.frame(bgr, needs_text, reader=reader)
                    result.append(dict(item, at=at, card=card))
            self.assets[key] = result
        return self.assets[key]

    def contrast(self, frames, positive, negative):
        if not frames:
            return -1, None
        a = self.embed(positive, "vision")
        b = self.embed(negative, "vision")
        direction = a - b
        scores = [float(self.image_vector(f) @ direction) for f in frames]
        i = int(np.argmax(scores))
        return round(0.65 * float(np.mean(scores)) + 0.35 * scores[i], 5), frames[i]
