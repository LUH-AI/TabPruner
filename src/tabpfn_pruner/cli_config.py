from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Set, Any, Dict, List
import argparse
import json
import os

from enums import UPMode

SUPPORTED_METRICS: Set[str] = {"ac", "f1", "auc"}
SUPPORTED_UP_MODES: Set[str] = {"l1", "random_fixed", "random_intervals"}
SUPPORTED_QT_AVG: Set[str] = {"micro", "macro"}

SUPPORTED_PRUNERS: Set[str] = {"tbp", "up", "sp"}
DEFAULT_PRUNERS: List[str] = ["tbp", "up", "sp"]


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

    iterations: Optional[int] = None

    up_mode: UPMode = UPMode.RANDOM_INTERVALS
    up_l1_step_pct: float = 10.0
    up_num_intervals: int = 10
    up_num_seeds: int = 5
    up_attempts_per_width: int = 5

    sp_num_intervals: int = 10
    sp_num_seeds: int = 5
    sp_attempts_per_width: int = 5

    qt_avg: str = "macro"
    test_size: float = 0.2

    runner: Optional[str] = None

    pruned_transformer_blocks: Optional[PrunedTransformerBlocks] = None
    up_sp_pipeline: Optional[List[UpSpStep]] = None

    pruners: List[str] = field(default_factory=lambda: DEFAULT_PRUNERS.copy())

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


def _parse_iterations(raw: str) -> int:
    try:
        v = int(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"--iterations muss int sein: {raw}"
        ) from e
    if v <= 0:
        raise argparse.ArgumentTypeError("--iterations muss >= 1 sein.")
    return v


def _parse_pruners(raw: str) -> List[str]:
    """
    Erwartet eine kommaseparierte Liste wie "tbp,up,sp" und gibt
    eine Liste ohne Duplikate zurück, z. B. ["tbp", "up", "sp"].
    """
    if raw is None:
        raise argparse.ArgumentTypeError("pruner darf nicht None sein.")

    parts = [p.strip().lower() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError(
            "pruner darf nicht leer sein. Erlaubt: tbp, up, sp (z. B. 'tbp,up,sp')."
        )

    seen = set()
    result: List[str] = []
    for p in parts:
        if p not in SUPPORTED_PRUNERS:
            raise argparse.ArgumentTypeError(
                f"Unbekannter pruner: {p}. Erlaubt: {sorted(SUPPORTED_PRUNERS)}"
            )
        if p not in seen:
            seen.add(p)
            result.append(p)

    return result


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

    iterations_raw = get_opt("iterations", None)
    if iterations_raw is None:
        iterations: Optional[int] = None
    else:
        iterations = _parse_iterations(str(iterations_raw))

    up_mode_raw = get_opt("up_mode", "random_intervals")
    if isinstance(up_mode_raw, UPMode):
        up_mode = up_mode_raw
    else:
        up_mode = _parse_up_mode(str(up_mode_raw))

    up_l1_step_pct = float(get_opt("up_l1_step_pct", 10.0))

    up_num_intervals = _parse_num_seeds(
        str(get_opt("up_num_intervals", 10)), "up_num_intervals"
    )
    up_num_seeds = _parse_num_seeds(
        str(get_opt("up_num_seeds", 5)), "up_num_seeds"
    )
    up_attempts_per_width = _parse_num_seeds(
        str(get_opt("up_attempts_per_width", 5)), "up_attempts_per_width"
    )

    sp_num_intervals = _parse_num_seeds(
        str(get_opt("sp_num_intervals", 10)), "sp_num_intervals"
    )
    sp_num_seeds = _parse_num_seeds(
        str(get_opt("sp_num_seeds", 5)), "sp_num_seeds"
    )
    sp_attempts_per_width = _parse_num_seeds(
        str(get_opt("sp_attempts_per_width", 5)), "sp_attempts_per_width"
    )

    qt_avg_raw = get_opt("qt_avg", "macro")
    qt_avg = _parse_qt_avg(str(qt_avg_raw))

    test_size = _parse_test_size(str(get_opt("test_size", 0.2)))

    pruners_raw = get_opt("pruners", None)
    if pruners_raw is None:
        pruners_cfg = DEFAULT_PRUNERS.copy()
    elif isinstance(pruners_raw, str):
        pruners_cfg = _parse_pruners(pruners_raw)
    else:
        pruners_cfg = _parse_pruners(",".join(map(str, pruners_raw)))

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
        iterations=iterations,
        up_mode=up_mode,
        up_l1_step_pct=up_l1_step_pct,
        up_num_intervals=up_num_intervals,
        up_num_seeds=up_num_seeds,
        up_attempts_per_width=up_attempts_per_width,
        sp_num_intervals=sp_num_intervals,
        sp_num_seeds=sp_num_seeds,
        sp_attempts_per_width=sp_attempts_per_width,
        qt_avg=qt_avg,
        test_size=test_size,
        runner=abs_path,
        pruned_transformer_blocks=pruned_blocks_cfg,
        up_sp_pipeline=up_sp_pipeline_cfg,
        pruners=pruners_cfg,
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
        description="Pruning-Experimente für TabPFN (TransformerBlock, Unstructured, Structured)."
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
        "--pruner",
        type=_parse_pruners,
        default="tbp,up,sp",
        help=(
            "Kommaseparierte Liste der zu verwendenden Pruning-Mechanismen: "
            "tbp (TransformerBlock-Pruning), up (Unstructured), sp (Structured). "
            "Beispiel: --pruner \"tbp,up\". Standard: tbp,up,sp"
        ),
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
        "--up-num-intervals",
        type=lambda s: _parse_num_seeds(s, "--up-num-intervals"),
        default=10,
        help=(
            "Anzahl der Intervalle für UP-RANDOM_INTERVALS auf [0,100]%. "
            "Beispiel: 10 => Startbreite 10%%. (Standard: 10)."
        ),
    )
    parser.add_argument(
        "--up-num-seeds",
        type=lambda s: _parse_num_seeds(s, "--up-num-seeds"),
        default=5,
        help="Anzahl Seeds für RANDOM_FIXED / RANDOM_INTERVALS (Standard: 5).",
    )
    parser.add_argument(
        "--up-attempts-per-width",
        type=lambda s: _parse_num_seeds(s, "--up-attempts-per-width"),
        default=5,
        help=(
            "Anzahl der Versuche pro Intervallbreite für UP-RANDOM_INTERVALS. "
            "Wenn alle Versuche verbraucht sind, wird die Intervallbreite "
            "halbiert (Anzahl Intervalle verdoppelt) und die Versuchsanzahl "
            "zurückgesetzt (Standard: 5)."
        ),
    )

    parser.add_argument(
        "--sp-num-intervals",
        type=lambda s: _parse_num_seeds(s, "--sp-num-intervals"),
        default=10,
        help=(
            "Anzahl der Intervalle für SP-RAND auf [0,100]%. "
            "Beispiel: 10 => Startbreite 10%%. (Standard: 10)."
        ),
    )
    parser.add_argument(
        "--sp-num-seeds",
        type=lambda s: _parse_num_seeds(s, "--sp-num-seeds"),
        default=5,
        help="Anzahl der Seeds für SP-RAND (Standard: 5).",
    )
    parser.add_argument(
        "--sp-attempts-per-width",
        type=lambda s: _parse_num_seeds(s, "--sp-attempts-per-width"),
        default=5,
        help=(
            "Anzahl der Versuche pro Intervallbreite für SP-RAND. "
            "Wenn alle Versuche verbraucht sind, wird die Intervallbreite "
            "halbiert (Anzahl Intervalle verdoppelt) und die Versuchsanzahl "
            "zurückgesetzt (Standard: 5)."
        ),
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

    parser.add_argument(
        "--iterations",
        type=_parse_iterations,
        default=None,
        help=(
            "Maximale Anzahl der Iterationen für die Pipeline. "
            "Wenn nicht gesetzt, läuft die Pipeline unbegrenzt "
            "(bis kein Schritt mehr möglich ist oder mit 'q' abgebrochen wird)."
        ),
    )

    args = parser.parse_args(remaining_argv)

    pruners = args.pruner
    if isinstance(pruners, str):
        pruners = _parse_pruners(pruners)

    cfg = RunConfig(
        openml_id=args.openml_id,
        metric=args.metric,
        qt_pct=args.qt_pct,
        target_col=args.target_col,
        iterations=args.iterations,
        up_mode=args.up_mode,
        up_l1_step_pct=float(args.up_l1_step_pct),
        up_num_intervals=int(args.up_num_intervals),
        up_num_seeds=int(args.up_num_seeds),
        up_attempts_per_width=int(args.up_attempts_per_width),
        sp_num_intervals=int(args.sp_num_intervals),
        sp_num_seeds=int(args.sp_num_seeds),
        sp_attempts_per_width=int(args.sp_attempts_per_width),
        qt_avg=args.qt_avg,
        test_size=args.test_size,
        runner=None,
        pruned_transformer_blocks=None,
        up_sp_pipeline=None,
        pruners=pruners,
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
    "SUPPORTED_PRUNERS",
]
