"""Fetch only pinned model files. No remote model code."""

import hashlib
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

MODELS = {
    "auditor": (
        "onnx-community/siglip2-base-patch16-224-ONNX",
        "dedd1e35000301332db9d8d769b3c0f9d5af72ad",
        {
            "auditor_text": "onnx/text_model_int8.onnx",
            "auditor_image": "onnx/vision_model_int8.onnx",
        },
    ),
    "language": (
        "Xenova/all-MiniLM-L6-v2",
        "751bff37182d3f1213fa05d7196b954e230abad9",
        {"language": "onnx/model_quantized.onnx"},
    ),
    "vision": (
        "Xenova/clip-vit-base-patch32",
        "6b7c523703ae26e39be4b03774966f8571c7f523",
        {
            "vision": "onnx/text_model_quantized.onnx",
            "image": "onnx/vision_model_quantized.onnx",
        },
    ),
}
CACHE = Path(os.getenv("CAMPAIGN_MODELS", str(Path(__file__).resolve().parents[1] / ".models")))


def ensure(key, filename):
    repo, revision, _ = MODELS[key]
    target = CACHE / revision / Path(filename).name
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = Path(__file__).with_name("weights.sha256").read_text(encoding="ascii")
    matches = [s.split()[0] for s in manifest.splitlines() if s.endswith(f"  {key}/{target.name}")]
    if len(matches) != 1:
        raise ValueError(f"missing or ambiguous digest for {key}/{target.name}")
    expected = matches[0]
    if target.exists():
        with target.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                raise ValueError(f"checksum mismatch for {key}/{target.name}")
    else:
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        for retry in range(3):
            temp = None
            try:
                with (
                    urllib.request.urlopen(url, timeout=60) as response,
                    NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as out,
                ):
                    temp = Path(out.name)
                    digest = hashlib.sha256()
                    while data := response.read(1024 * 1024):
                        out.write(data)
                        digest.update(data)
                    size = response.headers.get("Content-Length")
                    if size and int(size) != out.tell():
                        raise OSError("incomplete download")
                    if out.tell() < 50000:
                        raise OSError("unexpected payload size")
                if digest.hexdigest() != expected:
                    raise ValueError(f"untrusted download for {key}/{target.name}")
                temp.replace(target)
                break
            except OSError:
                if retry == 2:
                    raise
                time.sleep(2 + retry)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
    return target


FILES = {role: (key, file) for key, (_, _, files) in MODELS.items() for role, file in files.items()}


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=5) as pool:
        files = [*FILES.values(), *((key, "tokenizer.json") for key in MODELS)]
        for job in [pool.submit(ensure, *file) for file in files]:
            print(job.result().name)
