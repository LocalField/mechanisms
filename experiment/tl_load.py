"""Rebuild an exported Tracr model as a TransformerLens bridge (runs in .venv/tl).

TransformerLens's Tracr helpers are duck-typed: they read model_config, params, residual_labels and the encoders.
This module supplies those from tracr_export's files, then builds the model with TransformerLens's own converter.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.utilities.tracr import (
    make_tracr_transformer_bridge_config,
    make_tracr_transformer_bridge_state_dict,
)


def _key(s: str):
    return ast.literal_eval(s)


def shim(stem: str | Path) -> SimpleNamespace:
    stem = Path(stem)
    meta = json.loads(stem.with_suffix(".meta.json").read_text())
    flat = np.load(stem.with_suffix(".params.npz"))
    params: dict[str, dict[str, np.ndarray]] = {}
    for k in flat.files:
        mod, name = k.split("|")
        params.setdefault(mod, {})[name] = flat[k]
    return SimpleNamespace(
        model_config=SimpleNamespace(**meta["model_config"]),
        params=params,
        residual_labels=meta["residual_labels"],
        input_encoder=SimpleNamespace(
            encoding_map={_key(k): v for k, v in meta["input_encoding_map"].items()}, bos_token=meta["bos"]
        ),
        output_encoder=SimpleNamespace(encoding_map={_key(k): v for k, v in meta["output_encoding_map"].items()}),
        meta=meta,
    )


def build(stem: str | Path) -> tuple[TransformerBridge, SimpleNamespace]:
    m = shim(stem)
    tl = TransformerBridge.boot_native(make_tracr_transformer_bridge_config(m))
    missing, unexpected = tl.load_state_dict(make_tracr_transformer_bridge_state_dict(m, m.meta["output_label"]), strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected state-dict keys: {unexpected}")
    tl.eval()
    return tl, m


def encode(m: SimpleNamespace, x: list) -> torch.Tensor:
    return torch.tensor([[m.input_encoder.encoding_map[t] for t in x]])


def decode(m: SimpleNamespace, logits: torch.Tensor) -> list:
    inv = {v: k for k, v in m.output_encoder.encoding_map.items()}
    return [inv[i] for i in logits[0].argmax(-1).tolist()]
