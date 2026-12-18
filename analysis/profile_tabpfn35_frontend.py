"""Local architectural diagnostic, not a reproduction of recorded GPU timings.

Uses cached v3.5 weights and a small hiva_agnostic subset. No downloads or
database writes. Times the unchanged frontend separately from the ICL blocks.
"""
from __future__ import annotations

import dataclasses
import argparse
import json
import os
from pathlib import Path
import struct
import sys
import time

os.environ.setdefault("SKB_DATA_DIRECTORY", str(Path(__file__).resolve().parents[1] / ".test-cache/skrub"))

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from tabpfn.architectures.tabpfn_v3_5 import TabPFNV3p5, parse_config


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, default=768,
                        help="Raw feature count; checkpoint preprocessors cap each estimator at 768.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[1]
    checkpoint = Path.home() / "AppData/Roaming/tabpfn/tabpfn-v3.5-20260909.safetensors"
    with checkpoint.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
    config, _ = parse_config(json.loads(header["__metadata__"]["config"]))
    with torch.device("meta"):
        model = TabPFNV3p5(config=config)
    model.load_state_dict(load_file(str(checkpoint)), assign=True)
    model.eval()
    data = pd.read_parquet(root / "openml/datasets/openml_46933/data.parquet")
    # Use 48 rows to bound CPU diagnostic costs. This bypasses sklearn
    # preprocessing and is not the original split, ensemble, or GPU benchmark.
    codes = data.CompoundActivity.astype("category").cat.codes
    train = np.concatenate([np.flatnonzero(codes.to_numpy() == label)[:8] for label in range(3)])
    test = np.concatenate([np.flatnonzero(codes.to_numpy() == label)[8:16] for label in range(3)])
    x = torch.tensor(data.drop(columns="CompoundActivity").iloc[np.r_[train, test], :args.features].to_numpy(dtype=np.float32))[:, None, :]
    y = torch.tensor(codes.iloc[train].to_numpy(dtype=np.float32))[:, None]
    options = dataclasses.replace(model.get_default_performance_options(), enable_torch_compile=False)
    timings: dict[str, float] = {}
    starts: dict[int, float] = {}

    def pre(module, _):
        starts[id(module)] = time.perf_counter()

    def post(module, _, __):
        timings["icl_s"] = timings.get("icl_s", 0.0) + time.perf_counter() - starts[id(module)]
        timings["icl_calls"] = timings.get("icl_calls", 0) + 1

    for block in model.icl_blocks:
        block.register_forward_pre_hook(pre)
        block.register_forward_hook(post)
    original_frontend = model._stages_0_to_2

    def frontend(*args, **kwargs):
        start = time.perf_counter()
        result = original_frontend(*args, **kwargs)
        timings["frontend_s"] = time.perf_counter() - start
        return result

    model._stages_0_to_2 = frontend

    class Bypass(torch.nn.Module):
        def forward(self, hidden, *args, **kwargs):
            return hidden, None

    results = []
    print(json.dumps({"device": "cpu", "train_rows": len(train), "test_rows": len(test), "features": x.shape[-1]}), flush=True)
    with torch.inference_mode():
        for condition in ["base", "20_blocks_removed"]:
            if condition != "base":
                # Same number of removed blocks as the median recorded hiva run.
                for index in range(1, 21):
                    model.icl_blocks[index] = Bypass()
            for repetition in range(3):
                timings.clear()
                start = time.perf_counter()
                output = model(x.clone(), y.clone(), task_type="multiclass", performance_options=options)
                row = {"condition": condition, "features": x.shape[-1], "repetition": repetition, "warmup": repetition == 0,
                       "total_s": time.perf_counter() - start, **timings, "finite_output": bool(torch.isfinite(output).all())}
                results.append(row)
                print(json.dumps(row), flush=True)
    destination = root / "artifacts/runtime_audit_20261207"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"cpu_architecture_diagnostic_{x.shape[-1]}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
