from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set
import argparse

from enums import UPMode

SUPPORTED_METRICS: Set[str] = {"ac", "f1", "auc"}
SUPPORTED_UP_MODES: Set[str] = {"l1", "random_fixed", "random_intervals"}
SUPPORTED_QT_AVG: Set[str] = {"micro", "macro"}


@dataclass
class RunConfig:
    openml_id: int
    metric: str
    qt_pct: float
    target_col: Optional[str]
    epsilon: float = 0.001

    # UP-Konfiguration
    up_mode: UPMode = UPMode.RANDOM_INTERVALS
    up_l1_step_pct: float = 10.0          # Schrittweite für L1-UP
    up_interval_width_pct: float = 10.0   # Intervallbreite für RANDOM_INTERVALS
    up_num_seeds: int = 5                 # Anzahl Seeds für RANDOM_FIXED / RANDOM_INTERVALS

    # SP-Konfiguration (Random-Structured-Pruning)
    sp_interval_width_pct: float = 10.0
    sp_num_seeds: int = 5

    qt_avg: str = "macro"
    test_size: float = 0.2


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


def parse_args_to_config(argv: Optional[list[str]] = None) -> RunConfig:
    parser = argparse.ArgumentParser(
        description="Pruning-Experimente für TabPFN (Unstructured + Structured)."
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

    # ----------------- UP-Flags -----------------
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

    # ----------------- SP-Flags -----------------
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

    args = parser.parse_args(argv)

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
    )
    return cfg


__all__ = [
    "RunConfig",
    "parse_args_to_config",
    "SUPPORTED_METRICS",
    "SUPPORTED_UP_MODES",
    "SUPPORTED_QT_AVG",
]
