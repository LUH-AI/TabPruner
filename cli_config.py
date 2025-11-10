from dataclasses import dataclass
from typing import Optional, List
import argparse

SUPPORTED_METRICS = {"ac", "f1", "auc"}

@dataclass
class RunConfig:
    openml_id: int
    metric: str
    qt_pct: float
    target_col: Optional[str]
    epsilon: float = 0.001

def _parse_metric(raw: str) -> str:
    m = raw.strip().lower()
    if m not in SUPPORTED_METRICS:
        raise argparse.ArgumentTypeError(f"Unbekannte Metrik: {m}. Erlaubt: {sorted(SUPPORTED_METRICS)}")
    return m

def parse_args_to_config(argv: Optional[List[str]] = None) -> RunConfig:
    p = argparse.ArgumentParser(
        prog="tabpfn-pruning",
        description="Lädt einen OpenML-Datensatz und führt Pruning durch."
    )
    p.add_argument(
        "--openml-id",
        required=True,
        type=int,
        help="OpenML Dataset-ID, z. B. 31."
    )
    p.add_argument(
        "--metric",
        required=True,
        type=_parse_metric,
        help="Genau eine Metrik: ac, f1 oder auc."
    )
    p.add_argument(
        "--qt",
        required=True,
        type=float,
        help="Erlaubter Qualitätsverlust in Prozent, z. B. 2.0."
    )
    p.add_argument(
        "--target",
        default=None,
        help="OPTIONAL: Zielspaltenname überschreiben. Normalerweise vom OpenML-Datensatz vorgegeben."
    )
    p.add_argument(
        "--epsilon",
        default=0.01,
        type=float,
        help="Toleranz für Annäherung an QT_abs."
    )

    args = p.parse_args(argv)

    if not (0.0 <= args.qt < 100.0):
        p.error("--qt muss im Bereich [0, 100) liegen.")

    return RunConfig(
        openml_id=args.openml_id,
        metric=args.metric,
        qt_pct=args.qt,
        target_col=args.target,
        epsilon=args.epsilon,
    )

__all__ = ["RunConfig", "parse_args_to_config", "SUPPORTED_METRICS"]
