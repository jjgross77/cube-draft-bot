"""Cube Cobra's production draft model, loaded from its public TF.js export.

Source: s3://cubecobra-public/model/ (trained by https://github.com/dekkerglen/CubeCobraML).
Each head is a TF.js graph model (model.json + group1-shard*.bin) that is just a
stack of fused MatMul+BiasAdd(+Relu) layers:

    encoder:        multi-hot pool [V] -> 512 relu -> 256 relu -> 128
    draft_decoder:  128 -> 256 relu -> 512 relu -> V logits
    pick = argmax over the pack of the logits (softmax masked to pack cards)

``V`` (37,238) is the model's own card index space, given by the
``indexToOracleMap.json`` shipped next to the heads. It is NOT the same as the
export's current index map, so always translate through oracle ids.

We run it with PyTorch (CUDA when available). The first encoder layer is done
as a gather-sum over pool indices (identical to multi-hot @ W).
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

DTYPES = {"float32": np.float32, "int32": np.int32, "float16": np.float16}


@dataclass
class Dense:
    kernel: np.ndarray  # [in, out]
    bias: np.ndarray | None
    relu: bool


def _decode(s: str) -> str:
    try:
        return base64.b64decode(s).decode()
    except Exception:
        return s


def load_head(model_dir: Path) -> list[Dense]:
    """Parse a TF.js graph-model directory into its Dense layers, in graph order."""
    model_dir = Path(model_dir)
    spec = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    weights: dict[str, np.ndarray] = {}
    for group in spec["weightsManifest"]:
        raw = b"".join((model_dir / p).read_bytes() for p in group["paths"])
        off = 0
        for w in group["weights"]:
            dt = np.dtype(DTYPES[w["dtype"]])
            n = int(np.prod(w["shape"])) if w["shape"] else 1
            weights[w["name"]] = np.frombuffer(raw, dt, n, off).reshape(w["shape"]).copy()
            off += n * dt.itemsize
    layers = []
    for node in spec["modelTopology"]["node"]:
        if node.get("op") not in ("_FusedMatMul", "MatMul"):
            continue
        ins = node.get("input", [])
        fused = [_decode(s) for s in node.get("attr", {}).get("fused_ops", {}).get("list", {}).get("s", [])]
        relu = "Relu" in fused or node["name"].endswith("/Relu")
        bias = weights.get(ins[2]) if len(ins) > 2 else None
        layers.append(Dense(weights[ins[1]], bias, relu))
    if not layers:
        raise ValueError(f"no dense layers in {model_dir}")
    return layers


class DraftModel:
    """Scores pack cards given the drafter's pool. Indices are in the model's space."""

    def __init__(self, model_dir: Path, device: str | None = None):
        import torch

        self.torch = torch
        model_dir = Path(model_dir)
        raw = json.loads((model_dir / "indexToOracleMap.json").read_text(encoding="utf-8"))
        self.oracles: list[str] = [raw[str(i)] for i in range(len(raw))]
        self.index_of = {o: i for i, o in enumerate(self.oracles)}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        t = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        enc = load_head(model_dir / "encoder")
        dec = load_head(model_dir / "draft_decoder")
        self.vocab = enc[0].kernel.shape[0]
        if len(self.oracles) != self.vocab or dec[-1].kernel.shape[1] != self.vocab:
            raise ValueError("model heads and indexToOracleMap disagree on vocabulary size")
        self.enc = [(t(l.kernel), t(l.bias), l.relu) for l in enc]
        self.dec = [(t(l.kernel), t(l.bias), l.relu) for l in dec]

    def embed_pools(self, pools: Sequence[Sequence[int]]):
        torch = self.torch
        k0, b0, _ = self.enc[0]
        flat = torch.tensor([i for p in pools for i in p], dtype=torch.long, device=self.device)
        offsets = torch.tensor(np.cumsum([0] + [len(p) for p in pools[:-1]]), dtype=torch.long, device=self.device)
        h = torch.nn.functional.embedding_bag(flat, k0, offsets, mode="sum") if len(flat) else \
            torch.zeros((len(pools), k0.shape[1]), device=self.device)
        h = torch.relu(h + b0)
        for k, b, relu in self.enc[1:]:
            h = h @ k + b
            if relu:
                h = torch.relu(h)
        return h

    def logits(self, pools: Sequence[Sequence[int]]):
        """Full-vocabulary draft logits for each pool, shape [n, V]."""
        h = self.embed_pools(pools)
        for k, b, relu in self.dec:
            h = h @ k + b
            if relu:
                h = self.torch.relu(h)
        return h

    def score_packs(self, pools: Sequence[Sequence[int]], packs: Sequence[Sequence[int]],
                    batch: int = 2048) -> list[np.ndarray]:
        """Logit for each card of each pack (same order as ``packs[i]``)."""
        out: list[np.ndarray] = []
        torch = self.torch
        with torch.no_grad():
            for s in range(0, len(pools), batch):
                chunk = packs[s:s + batch]
                width = max((len(p) for p in chunk), default=1) or 1
                pad = np.zeros((len(chunk), width), dtype=np.int64)
                for i, p in enumerate(chunk):
                    pad[i, :len(p)] = p
                lg = self.logits(pools[s:s + batch])
                got = torch.gather(lg, 1, torch.from_numpy(pad).to(self.device)).cpu().numpy()
                out.extend(got[i, :len(p)] for i, p in enumerate(chunk))
        return out
