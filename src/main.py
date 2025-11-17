import time
import torch

from cli_config import parse_args_to_config
from tabpfn_runtime import init_tabpfn, compute_quality
from transformer_pruning import prune_transformer_blocks

from unstructured_pruner import UnstructuredPruner
from structured_pruner import StructuredPruner
from pruner_pipeline import PrunerPipeline


def main():
    cfg = parse_args_to_config()

    ctx = init_tabpfn(
        openml_id=cfg.openml_id,
        target_col=cfg.target_col,
        test_size=0.2,
        random_state=42,
        device=None,
        n_passes=None,
        verbose=True,
    )

    # Baseline-Qualität auf dem unpruned Modell berechnen
    t0 = time.perf_counter()
    base = compute_quality(ctx, metric=cfg.metric, average="macro", verbose=True)
    base_time = time.perf_counter() - t0
    
    qt_abs = base.metric_value * (1.0 - cfg.qt_pct / 100.0)
    print(
        f"{base.metric_name.upper()}0={base.metric_value:.4f} | "
        f"{base.metric_name.upper()}_abs={qt_abs:.4f} | "
        f"t_infer_base={base_time:.3f}s"
    )

    # Block-Pruning (dein bestehender Schritt)
    report = prune_transformer_blocks(
        ctx=ctx,
        qt_abs=qt_abs,
        metric=cfg.metric,
        average="macro",
        verbose=True,
    )
    print(
        f"Entfernte Blöcke: {report.removed_indices} / {report.block_count} | "
        f"final {report.metric_name.upper()}={report.final_metric_value:.4f} | "
        f"t_infer_pruned={report.infer_time_s:.3f}s | "
        f"nonzero_params={report.nonzero_params}"
    )

    unstructured_pruner = UnstructuredPruner(
        step_pct=10.0,
        max_steps=100,
        verbose=True,
    )

    structured_pruner = StructuredPruner(
        criterion="L1",
        epsilon=cfg.epsilon,
        start_n=1.0,
        max_pct=99.0,
        verbose=True,
    )

    pipeline_runner = PrunerPipeline(
        pruners=[unstructured_pruner, structured_pruner]
    )

    pipeline = pipeline_runner.run(
        ctx=ctx,
        qt_abs=qt_abs,
        epsilon=cfg.epsilon,
        metric=cfg.metric,
        average="macro",
        max_outer_loops=5,
        verbose=True,
    )

    print(f"\nPipeline beendet nach {pipeline.iterations} Iterationen.")
    print("Pfad:", " -> ".join(pipeline.path))
    print(
        f"Final {base.metric_name.upper()}={pipeline.final_Q:.4f} | "
        f"t_infer_final={pipeline.final_infer_time_s:.3f}s"
    )

    # alle Checkpoints speichern
    for i, cp in enumerate(pipeline.checkpoints):
        fname = f"checkpoint_{i}_{cp['label'].replace('(', '').replace(')', '').replace(' ', '_')}.pt"
        torch.save(cp["state"], fname)
        print(
            f"Checkpoint gespeichert: {fname} | "
            f"{base.metric_name.upper()}={cp['Q']:.4f} | "
            f"t_infer={cp['t_infer']:.3f}s | "
            f"nonzero={cp['nonzero']}"
        )

    # optional: final nochmal extra
    torch.save(pipeline.final_state, "pruned_tab_pfn_final.pt")
    print("Final gespeichert: pruned_tab_pfn_final.pt")


if __name__ == "__main__":
    main()
