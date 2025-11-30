from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set, Any, Dict, List
import argparse
import json
import os

from enums import UPMode

SUPPORTED_METRICS: Set[str] = {"ac", "f1", "auc"}
SUPPORTED_UP_MODES: Set[str] = {"l1", "random_fixed", "random_intervals"}
SUPPORTED_QT_AVG: Set[str] = {"micro", "macro"}


@dataclass
class PrunedTransformerBlocks:
    removed_indices: List[int]
    block_count: int


@dataclass
class UpSpStep:
    step: int
    kind: str
    mode: Optional[str]
    seed: int
    intervals: List[str]


@dataclass
class RunConfig:
    openml_id: int
    metric: str
    qt_pct: float
    target_col: Optional[str]
    epsilon: float = 0.001

    up_mode: UPMode = UPMode.RANDOM_INTERVALS
    up_l1_step_pct: float = 10.0
    up_interval_width_pct: float = 10.0
    up_num_seeds: int = 5

    sp_interval_width_pct: float = 10.0
    sp_num_seeds: int = 5

    qt_avg: str = "macro"
    test_size: float = 0.2

    runner: Optional[str] = None

    pruned_transformer_blocks: Optional[PrunedTransformerBlocks] = None
    up_sp_pipeline: Optional[List[UpSpStep]] = None

    @property
    def has_explicit_pipeline(self) -> bool:
        return self.up_sp_pipeline is not None


def _parse_metric(raw: str) -> str:
    m = raw.strip().lower()
    if m not in SUPPORTED_METRICS:
        raise argparse.ArgumentTypeError(
            f"Unbekannte Metrik: {m}. Erlaubt: {sorted(SUPPORTED_METRICS)}"
        )
    return m


def _parse_up_mode(raw: str) -> UPMode:
    m = raw.strip().lower()
    if m not in SUPPORTED_UP_MODES:
        raise argparse.ArgumentTypeError(
            f"Unbekannter up_mode: {m}. Erlaubt: {sorted(SUPPORTED_UP_MODES)}"
        )

    if m == "l1":
        return UPMode.L1
    if m == "random_fixed":
        return UPMode.RANDOM_FIXED
    if m == "random_intervals":
        return UPMode.RANDOM_INTERVALS

    raise argparse.ArgumentTypeError(f"Unbekannter up_mode: {m}")


def _parse_qt_avg(raw: str) -> str:
    m = raw.strip().lower()
    if m not in SUPPORTED_QT_AVG:
        raise argparse.ArgumentTypeError(
            f"Unbekannter qt_avg: {m}. Erlaubt: {sorted(SUPPORTED_QT_AVG)}"
        )
    return m


def _parse_qt_pct(raw: str) -> float:
    try:
        v = float(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"qt-pct muss float sein: {raw}") from e
    if not (0.0 <= v < 100.0):
        raise argparse.ArgumentTypeError("qt-pct muss im Intervall [0, 100) liegen.")
    return v


def _parse_test_size(raw: str) -> float:
    try:
        v = float(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"test-size muss float sein: {raw}") from e
    if not (0.0 < v < 1.0):
        raise argparse.ArgumentTypeError("test-size muss im Intervall (0, 1) liegen.")
    return v


def _parse_epsilon(raw: str) -> float:
    try:
        v = float(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"epsilon muss float sein: {raw}") from e
    if v <= 0.0:
        raise argparse.ArgumentTypeError("epsilon muss > 0 sein.")
    return v


def _parse_interval_width_pct(raw: str, flag_name: str) -> float:
    try:
        v = float(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"{flag_name} muss float sein: {raw}"
        ) from e
    if not (0.0 < v <= 100.0):
        raise argparse.ArgumentTypeError(
            f"{flag_name} muss im Intervall (0, 100] liegen."
        )
    return v


def _parse_num_seeds(raw: str, flag_name: str) -> int:
    try:
        v = int(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"{flag_name} muss int sein: {raw}"
        ) from e
    if v <= 0:
        raise argparse.ArgumentTypeError(f"{flag_name} muss >= 1 sein.")
    return v


def _build_config_from_runner(runner_path: str) -> RunConfig:
    abs_path = os.path.abspath(runner_path)
    if not os.path.isfile(abs_path):
        raise ValueError(f"Runner-Datei nicht gefunden: {abs_path}")

    with open(abs_path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    params: Dict[str, Any] = data.get("parameters", data)

    def get_opt(name: str, default: Any) -> Any:
        return params.get(name, default)

    try:
        openml_id = int(params["openml_id"])
    except KeyError as e:
        raise ValueError("Runner-JSON benötigt das Feld 'openml_id'.") from e

    try:
        qt_pct = _parse_qt_pct(str(params["qt_pct"]))
    except KeyError as e:
        raise ValueError("Runner-JSON benötigt das Feld 'qt_pct'.") from e

    metric_raw = get_opt("metric", "ac")
    metric = _parse_metric(str(metric_raw))

    target_col = params.get("target_col", None)
    epsilon = _parse_epsilon(str(get_opt("epsilon", 0.001)))

    up_mode_raw = get_opt("up_mode", "random_intervals")
    if isinstance(up_mode_raw, UPMode):
        up_mode = up_mode_raw
    else:
        up_mode = _parse_up_mode(str(up_mode_raw))

    up_l1_step_pct = float(get_opt("up_l1_step_pct", 10.0))
    up_interval_width_pct = _parse_interval_width_pct(
        str(get_opt("up_interval_width_pct", 10.0)), "up_interval_width_pct"
    )
    up_num_seeds = _parse_num_seeds(
        str(get_opt("up_num_seeds", 5)), "up_num_seeds"
    )

    sp_interval_width_pct = _parse_interval_width_pct(
        str(get_opt("sp_interval_width_pct", 10.0)), "sp_interval_width_pct"
    )
    sp_num_seeds = _parse_num_seeds(
        str(get_opt("sp_num_seeds", 5)), "sp_num_seeds"
    )

    qt_avg_raw = get_opt("qt_avg", "macro")
    qt_avg = _parse_qt_avg(str(qt_avg_raw))

    test_size = _parse_test_size(str(get_opt("test_size", 0.2)))

    pruned_blocks_cfg: Optional[PrunedTransformerBlocks] = None
    if "pruned_transformer_blocks" in data and data["pruned_transformer_blocks"] is not None:
        ptb_raw = data["pruned_transformer_blocks"]
        removed_indices = [int(i) for i in ptb_raw.get("removed_indices", [])]
        block_count = int(ptb_raw.get("block_count", 0))
        pruned_blocks_cfg = PrunedTransformerBlocks(
            removed_indices=removed_indices,
            block_count=block_count,
        )

    up_sp_pipeline_cfg: Optional[List[UpSpStep]] = None
    if "up_sp_pipeline" in data and data["up_sp_pipeline"] is not None:
        steps_raw = data["up_sp_pipeline"]
        steps: List[UpSpStep] = []
        for entry in steps_raw:
            step = int(entry.get("step", len(steps) + 1))
            kind = str(entry.get("kind", "")).lower()
            mode = entry.get("mode")

            raw_seed = entry.get("seed", None)
            if raw_seed is None:
                seed: Optional[int] = None
            else:
                seed = int(raw_seed)

            intervals = [str(x) for x in entry.get("intervals", [])]
            steps.append(
                UpSpStep(
                    step=step,
                    kind=kind,
                    mode=mode,
                    seed=seed,
                    intervals=intervals,
                )
            )
        up_sp_pipeline_cfg = steps

    cfg = RunConfig(
        openml_id=openml_id,
        metric=metric,
        qt_pct=qt_pct,
        target_col=target_col,
        epsilon=epsilon,
        up_mode=up_mode,
        up_l1_step_pct=up_l1_step_pct,
        up_interval_width_pct=up_interval_width_pct,
        up_num_seeds=up_num_seeds,
        sp_interval_width_pct=sp_interval_width_pct,
        sp_num_seeds=sp_num_seeds,
        qt_avg=qt_avg,
        test_size=test_size,
        runner=abs_path,
        pruned_transformer_blocks=pruned_blocks_cfg,
        up_sp_pipeline=up_sp_pipeline_cfg,
    )
    return cfg


def parse_args_to_config(argv: Optional[List[str]] = None) -> RunConfig:
    runner_parser = argparse.ArgumentParser(add_help=False)
    runner_parser.add_argument(
        "--runner",
        type=str,
        default=None,
        help=(
            "Pfad zu einer Runner-JSON-Datei. "
            "Wenn gesetzt, werden alle anderen Flags ignoriert und die "
            "Konfiguration ausschließlich aus dieser Datei gelesen."
        ),
    )

    runner_args, remaining_argv = runner_parser.parse_known_args(argv)

    if runner_args.runner is not None:
        if remaining_argv:
            print("Hinweis: Zusätzliche Parameter werden bei der Angabe von --runner ignoriert.")

        return _build_config_from_runner(runner_args.runner)

    parser = argparse.ArgumentParser(
        description="Pruning-Experimente für TabPFN (Unstructured + Structured)."
    )

    parser.add_argument(
        "--runner",
        type=str,
        default=None,
        help=(
            "Pfad zu einer Runner-JSON-Datei. "
            "Wenn gesetzt, werden alle anderen Flags ignoriert und die "
            "Konfiguration ausschließlich aus dieser Datei gelesen."
        ),
    )

    parser.add_argument(
        "--openml-id",
        type=int,
        required=True,
        help="OpenML-Dataset-ID.",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default=None,
        help="Name der Zielspalte (optional, sonst wird die von TabPFN gewählte benutzt).",
    )
    parser.add_argument(
        "--metric",
        type=_parse_metric,
        default="ac",
        help="Qualitätsmetrik: ac, f1 oder auc (Standard: ac).",
    )
    parser.add_argument(
        "--qt-pct",
        type=_parse_qt_pct,
        required=True,
        help="Erlaubter Qualitätsverlust in Prozent (0 <= qt-pct < 100).",
    )
    parser.add_argument(
        "--epsilon",
        type=_parse_epsilon,
        default=0.001,
        help="Toleranz für |Q - QT_abs| (Standard: 0.001).",
    )

    parser.add_argument(
        "--up-mode",
        default=UPMode.RANDOM_INTERVALS,
        type=_parse_up_mode,
        help=(
            "Unstructured-Pruning-Modus: "
            "l1, random_fixed oder random_intervals "
            "(Standard: random_intervals)."
        ),
    )
    parser.add_argument(
        "--up-l1-step-pct",
        type=float,
        default=10.0,
        help="Schrittweite in Prozent für L1-UP (Teiler von 100, Standard: 10.0).",
    )
    parser.add_argument(
        "--up-interval-width-pct",
        type=lambda s: _parse_interval_width_pct(s, "--up-interval-width-pct"),
        default=10.0,
        help="Intervallbreite in Prozent für RANDOM_INTERVALS (Standard: 10.0).",
    )
    parser.add_argument(
        "--up-num-seeds",
        type=lambda s: _parse_num_seeds(s, "--up-num-seeds"),
        default=5,
        help="Anzahl Seeds für RANDOM_FIXED / RANDOM_INTERVALS (Standard: 5).",
    )

    parser.add_argument(
        "--sp-interval-width-pct",
        type=lambda s: _parse_interval_width_pct(s, "--sp-interval-width-pct"),
        default=10.0,
        help="Intervallbreite in Prozent für SP-RAND (Standard: 10.0).",
    )
    parser.add_argument(
        "--sp-num-seeds",
        type=lambda s: _parse_num_seeds(s, "--sp-num-seeds"),
        default=5,
        help="Anzahl der Seeds für SP-RAND (Standard: 5).",
    )

    parser.add_argument(
        "--qt-avg",
        type=_parse_qt_avg,
        default="macro",
        help="Averaging für Metriken: micro oder macro (Standard: macro).",
    )
    parser.add_argument(
        "--test-size",
        type=_parse_test_size,
        default=0.2,
        help="Testset-Anteil für den Train/Test-Split (Standard: 0.2).",
    )

    args = parser.parse_args(remaining_argv)

    cfg = RunConfig(
        openml_id=args.openml_id,
        metric=args.metric,
        qt_pct=args.qt_pct,
        target_col=args.target_col,
        epsilon=args.epsilon,
        up_mode=args.up_mode,
        up_l1_step_pct=float(args.up_l1_step_pct),
        up_interval_width_pct=float(args.up_interval_width_pct),
        up_num_seeds=int(args.up_num_seeds),
        sp_interval_width_pct=float(args.sp_interval_width_pct),
        sp_num_seeds=int(args.sp_num_seeds),
        qt_avg=args.qt_avg,
        test_size=args.test_size,
        runner=None,
        pruned_transformer_blocks=None,
        up_sp_pipeline=None,
    )
    return cfg


__all__ = [
    "RunConfig",
    "PrunedTransformerBlocks",
    "UpSpStep",
    "parse_args_to_config",
    "SUPPORTED_METRICS",
    "SUPPORTED_UP_MODES",
    "SUPPORTED_QT_AVG",
]
