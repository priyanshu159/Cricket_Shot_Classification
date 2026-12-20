"""Cloud-only startup: fetch the published classifier and verify its bytes."""
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_URL = ("https://github.com/priyanshu159/Cricket_Shot_Classification/"
             "releases/download/v2.0.0/best_model.pth")
MAX_BYTES = 64 * 1024 * 1024


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare_cloud_model():
    import cv2
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    config = json.loads((ROOT / "configs/deployment_config.json").read_text(encoding="utf-8"))
    path = (ROOT / config["checkpoint"]).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Invalid checkpoint path.")
    expected = config["checkpoint_sha256"]
    if path.exists():
        if sha256(path) != expected:
            raise ValueError("Local checkpoint checksum mismatch; remove the incorrect file and retry.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "CricketShotClassification/2.0"})
        with urllib.request.urlopen(req, timeout=60) as response:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".download-", suffix=".tmp", delete=False) as out:
                temp = Path(out.name)
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise ValueError("Checkpoint download exceeds size limit.")
                    out.write(chunk)
        if sha256(temp) != expected:
            raise ValueError("Downloaded checkpoint SHA-256 does not match the frozen model.")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
