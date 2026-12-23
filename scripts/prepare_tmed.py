"""Fetch the published TMED release once and extract inference tensors only."""

import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1] / "data/tmed"
FILES = {
    "last.ckpt": (
        "https://drive.usercontent.google.com/download?id=1V6GnOzNcXaybWz_armNMvhzywXjPCScd&export=download&confirm=t",
        "9048329f9309ff4aaea71366760f1925750055a27b7c21a52c142d701ccbf62e",
    ),
    "statistics_motionfix.npy": (
        "https://raw.githubusercontent.com/athn-nik/motionfix/e6b437e6a17f26b2066f9c142600146f035da6bf/deps/stats/statistics_motionfix.npy",
        "dee69fd95d6bda36218e81cf36671a3e61988a358afce8338e771bcd3f14cef1",
    ),
    "tokenizer.json": (
        "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer.json",
        "a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4",
    ),
}


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = ROOT / name
        if not path.exists():
            print("Downloading", name, flush=True)
            partial = path.with_suffix(".partial")
            urlretrieve(url, partial)
            partial.replace(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected file at {path}. Remove it and retry.")
    # Legacy pickle formats are read only after checking all release digests.
    checkpoint = torch.load(
        ROOT / "last.ckpt", map_location="cpu", mmap=True, weights_only=False
    )
    stats = np.load(ROOT / "statistics_motionfix.npy", allow_pickle=True).item()
    tensors = {
        k: v
        for k, v in checkpoint["state_dict"].items()
        if k.startswith(("denoiser.", "text_encoder.text_model.text_model."))
        and not k.endswith("position_ids")
    }
    for field in ("mean", "std"):
        tensors[field] = torch.tensor(
            np.concatenate(
                [stats[k][field] for k in checkpoint["hyper_parameters"]["input_feats"]]
            ),
            dtype=torch.float32,
        )
    save_file(tensors, ROOT / "model.tmp")
    (ROOT / "model.tmp").replace(ROOT / "model.safetensors")
    print("TMED ready in", ROOT)


if __name__ == "__main__":
    prepare()
