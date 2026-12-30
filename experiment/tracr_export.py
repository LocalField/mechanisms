"""Export a compiled Tracr model to files the TransformerLens environment can read (runs in .venv/tracr).

JAX 0.4.23 needs NumPy 1.x; TransformerLens 4.4.0 pulls in pyarrow, which needs NumPy 2.x. The two cannot share one
environment, so the model crosses as files:

  <stem>.params.npz   every Haiku parameter, keyed "<module>|<param>"
  <stem>.meta.json    model_config fields, encoders, and the residual labels (the labels are the answer key: only
                      the converter and the scorer read them, never the instrument)
  <stem>.ref.npz      Tracr's own outputs on each input: decoded answers and every layer output, for equality checks
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def export(model, output_label: str, inputs: list[list], stem: str | Path) -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)

    flat = {f"{mod}|{name}": np.asarray(arr) for mod, params in model.params.items() for name, arr in params.items()}
    np.savez(stem.with_suffix(".params.npz"), **flat)

    cfg = model.model_config
    meta = {
        "model_config": {
            "num_layers": int(cfg.num_layers),
            "num_heads": int(cfg.num_heads),
            "key_size": int(cfg.key_size),
            "mlp_hidden_size": int(cfg.mlp_hidden_size),
            "layer_norm": bool(cfg.layer_norm),
            "causal": bool(cfg.causal),
        },
        "residual_labels": [str(x) for x in model.residual_labels],
        "output_label": output_label,
        "input_encoding_map": {repr(k): int(v) for k, v in model.input_encoder.encoding_map.items()},
        "output_encoding_map": {repr(k): int(v) for k, v in model.output_encoder.encoding_map.items()},
        "bos": model.input_encoder.bos_token,
        "inputs": [[repr(t) for t in x] for x in inputs],
    }
    stem.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))

    ref = {}
    for i, x in enumerate(inputs):
        out = model.apply(x)
        ref[f"decoded_{i}"] = np.array([repr(t) for t in out.decoded])
        for j, lo in enumerate(out.layer_outputs):
            ref[f"layer_{i}_{j}"] = np.asarray(lo)[0]
    np.savez(stem.with_suffix(".ref.npz"), **ref)
