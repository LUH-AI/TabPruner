"""Count the local TabPFN 3.5 backbone using the pruning table's definitions.

Total Params includes every model parameter, including biases and both task heads.
MLP Params counts weights (without biases) of the two MLP projections in each
ICL block. TB counts those prunable ICL blocks, excluding feature encoders.
No fitting, inference, or downloading is needed.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch.nn as nn
from tabpfn.model_loading import load_model


def count_checkpoint(checkpoint: Path) -> list[dict]:
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    results = []
    for task in ("classifier", "regressor"):
        model, criterion, config, inference_config = load_model(
            path=checkpoint, estimator_type=task)
        blocks = model.icl_blocks
        projections = [block.mlp[index] for block in blocks for index in (0, 2)]
        if not all(isinstance(layer, nn.Linear) for layer in projections):
            raise TypeError("The checkpoint does not have the expected ICL MLP layout.")
        results.append({
            "Model": "TabPFN-3.5",
            "Task": "Class." if task == "classifier" else "Reg.",
            "Total Params": sum(p.numel() for p in model.parameters()),
            "MLP Params": sum(layer.weight.numel() for layer in projections),
            "TB": len(blocks),
            "checkpoint": str(checkpoint.resolve()),
            "MLP weight shapes per block": [list(layer.weight.shape) for layer in projections[:2]],
        })
        del model, criterion, config, inference_config, blocks, projections
        gc.collect()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=(
        Path.home() / "AppData/Roaming/tabpfn/tabpfn-v3.5-20260909.safetensors"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = count_checkpoint(args.checkpoint)
    result = json.dumps(rows, indent=2)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
