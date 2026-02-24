from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Set, Any, Dict, List
import argparse
import json
import os

from pruner.pruner_step import (
    PrunerStep,
    IntervalPrunerStep,
    TransformerBlockPrunerStep,
)

SUPPORTED_METRICS: Set[str] = {"ac", "f1", "auc"}
SUPPORTED_QT_AVG: Set[str] = {"micro", "macro"}

SUPPORTED_PRUNERS: Set[str] = {"TBP", "UP", "SP"}
DEFAULT_PRUNERS: List[str] = ["TBP", "UP", "SP"]

SUPPORTED_ITERATORS: Set[str] = {"search", "fixed", "runner"}
DEFAULT_ITERATOR: str = "search"
FIXED_MARKER = "_EXE_FIXED_"


@dataclass
class RunConfig:
    openml_id: int
    metric: str
    qt_pct: float
    target_col: Optional[str]

    iterations: Optional[int] = None

    up_num_intervals: int = 10
    up_attempts_per_width: int = 5

    sp_num_intervals: int = 10
    sp_attempts_per_width: int = 5

    qt_avg: str = "macro"
    split_pct: List[int] = field(default_factory=lambda: [60, 20, 20])

    iterator: str = DEFAULT_ITERATOR

    prepruner: Optional[str] = None

    explorer_min_intervals: int = 3
    explorer_max_depth: int = 2

    pruners: List[str] = field(default_factory=lambda: DEFAULT_PRUNERS.copy())

    pipeline_order: Optional[List[str]] = None

    pipeline_steps: Optional[List[PrunerStep]] = None

    runner: Optional[str] = None

    @property
    def has_explicit_pipeline(self) -> bool:
        return self.pipeline_steps is not None

def validate_config_or_raise(cfg: RunConfig) -> None:
    it = (cfg.iterator or "").strip().lower()
    pr = [p.strip().upper() for p in (cfg.pruners or []) if str(p).strip()]

    if it == "fixed":
        if pr != [FIXED_MARKER]:
            raise ValueError(
                f"[REMOVE ME] Ungültiges Experiment: iterator=fixed erfordert pruners={FIXED_MARKER}. "
                f"Bekommen: {pr}"
            )
        if not cfg.pipeline_order:
            raise ValueError(
                "[REMOVE ME] Ungültiges Experiment: iterator=fixed benötigt pipeline_order (z.B. 'SP,UP')."
            )

    elif it == "search":
        if pr == [FIXED_MARKER] or FIXED_MARKER in pr:
            raise ValueError(
                f"[REMOVE ME] Ungültiges Experiment: iterator=search darf pruners={FIXED_MARKER} nicht verwenden."
            )
        if not pr:
            raise ValueError("[REMOVE ME] Ungültiges Experiment: iterator=search benötigt pruners (z.B. 'UP', 'SP', 'UP,SP').")

    elif it == "runner":
        return


def parse_pipeline_order(raw: Optional[str]) -> Optional[List[str]]:
    if raw is None:
        return None

    s = str(raw).strip()
    if not s:
        return None

    parts = [p.strip().upper() for p in s.split(",") if p.strip()]
    if not parts:
        return None

    if len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError(
            "pipeline_order darf keine Duplikate enthalten (z.B. 'SP,SP')."
        )

    return parts

def _parse_split_pct(raw: str) -> List[int]:
    s = str(raw).strip()
    if not s:
        raise argparse.ArgumentTypeError("--split-pct darf nicht leer sein (z.B. '60,20,20').")

    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--split-pct muss GENAU 3 Werte enthalten (z.B. '60,20,20').")

    try:
        vals = [int(p) for p in parts]
    except ValueError as e:
        raise argparse.ArgumentTypeError("--split-pct muss aus int Prozentwerten bestehen.") from e

    if any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError("--split-pct: alle Werte müssen > 0 sein.")
    if sum(vals) != 100:
        raise argparse.ArgumentTypeError("--split-pct: Summe muss 100 ergeben.")

    return vals


def _parse_metric(raw: str) -> str:
    m = str(raw).strip().lower()
    if m not in SUPPORTED_METRICS:
        raise argparse.ArgumentTypeError(
            f"Unbekannte Metrik: {m}. Erlaubt: {sorted(SUPPORTED_METRICS)}"
        )
    return m


def _parse_qt_avg(raw: str) -> str:
    m = str(raw).strip().lower()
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


def _parse_pos_int(raw: str, flag_name: str) -> int:
    try:
        v = int(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{flag_name} muss int sein: {raw}") from e
    if v <= 0:
        raise argparse.ArgumentTypeError(f"{flag_name} muss >= 1 sein.")
    return v


def _parse_iterations(raw: str) -> int:
    return _parse_pos_int(raw, "--iterations")


def _parse_pruners(raw: str) -> List[str]:
    if raw is None:
        raise argparse.ArgumentTypeError("pruner darf nicht None sein.")

    parts = [p.strip().upper() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("pruner darf nicht leer sein (z.B. 'TBP,UP,SP').")

    seen = set()
    result: List[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            result.append(p)
    return result


def _parse_iterator(raw: str) -> str:
    s = str(raw).strip().lower()
    if s not in SUPPORTED_ITERATORS:
        raise argparse.ArgumentTypeError(
            f"Unbekannter iterator: {s}. Erlaubt: {sorted(SUPPORTED_ITERATORS)}"
        )
    return s


def _parse_prepruner(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    return s or None


def _parse_explorer_min_intervals(raw: str) -> int:
    return _parse_pos_int(raw, "--explorer-min-intervals")


def _parse_explorer_max_depth(raw: str) -> int:
    return _parse_pos_int(raw, "--explorer-max-depth")


def _norm_shortname(kind: str) -> str:
    k = str(kind).strip()
    if not k:
        return k
    return k.upper()


def _parse_runner_steps(data: Dict[str, Any]) -> Optional[List[PrunerStep]]:
    params: Dict[str, Any] = data.get("parameters", data)
    raw = (
        data.get("pipeline_steps")
        or params.get("pipeline_steps")
        or data.get("steps")
        or params.get("steps")
        or None
    )

    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("Runner-JSON: steps/pipeline_steps muss eine Liste sein.")

    steps: List[PrunerStep] = []
    for i, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Runner-JSON: Step (Index {i}) muss dict sein.")

        step_index = int(entry.get("step", i))
        shortname = entry.get("shortname", entry.get("kind", None))
        if shortname is None or str(shortname).strip() == "":
            raise ValueError(f"Runner-JSON: Step {step_index} benötigt 'shortname' (oder 'kind').")

        sn = _norm_shortname(shortname)

        if sn == "TBP":
            removed = entry.get("removed_indices", [])
            if removed is None:
                removed = []
            if not isinstance(removed, list):
                raise ValueError(f"Runner-JSON: TBP Step {step_index}: removed_indices muss list sein.")
            removed = [int(x) for x in removed]
            steps.append(
                TransformerBlockPrunerStep(
                    step_index=step_index,
                    shortname="TBP",
                    removed_indices=removed,
                )
            )
            continue

        if "seed" not in entry or entry["seed"] is None:
            raise ValueError(f"Runner-JSON: Interval Step {step_index} ({sn}) benötigt 'seed'.")
        if "intervals" not in entry or entry["intervals"] is None:
            raise ValueError(f"Runner-JSON: Interval Step {step_index} ({sn}) benötigt 'intervals'.")

        seed = int(entry["seed"])
        intervals_raw = entry["intervals"]
        if not isinstance(intervals_raw, list):
            raise ValueError(f"Runner-JSON: Step {step_index} ({sn}): intervals muss list sein.")
        intervals = [str(x) for x in intervals_raw]

        num_hint = entry.get("num_intervals_hint", None)
        num_hint = int(num_hint) if num_hint is not None else None

        steps.append(
            IntervalPrunerStep(
                step_index=step_index,
                shortname=sn,
                seed=seed,
                intervals=intervals,
                num_intervals_hint=num_hint,
            )
        )

    return steps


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

    metric = _parse_metric(str(get_opt("metric", "ac")))
    qt_avg = _parse_qt_avg(str(get_opt("qt_avg", "macro")))
    split_raw = get_opt("split_pct", [60, 20, 20])

    if isinstance(split_raw, list):
        split_pct = [int(x) for x in split_raw]
        if len(split_pct) != 3 or sum(split_pct) != 100 or any(x <= 0 for x in split_pct):
            raise ValueError("Runner-JSON: split_pct muss 3 positive Prozentwerte enthalten, Summe=100.")
    else:
        split_pct = _parse_split_pct(str(split_raw))

    target_col = params.get("target_col", None)

    iterations_raw = get_opt("iterations", None)
    iterations = None if iterations_raw is None else _parse_iterations(str(iterations_raw))

    up_num_intervals = _parse_pos_int(str(get_opt("up_num_intervals", 10)), "up_num_intervals")
    up_attempts_per_width = _parse_pos_int(str(get_opt("up_attempts_per_width", 5)), "up_attempts_per_width")

    sp_num_intervals = _parse_pos_int(str(get_opt("sp_num_intervals", 10)), "sp_num_intervals")
    sp_attempts_per_width = _parse_pos_int(str(get_opt("sp_attempts_per_width", 5)), "sp_attempts_per_width")

    iterator = _parse_iterator(str(get_opt("iterator", "runner")))
    prepruner = _parse_prepruner(get_opt("prepruner", None))

    explorer_min_intervals = _parse_pos_int(str(get_opt("explorer_min_intervals", 3)), "explorer_min_intervals")
    explorer_max_depth = _parse_pos_int(str(get_opt("explorer_max_depth", 2)), "explorer_max_depth")

    pipeline_order_raw = get_opt("pipeline_order", None)
    pipeline_order: Optional[List[str]] = None
    if pipeline_order_raw is not None:
        if isinstance(pipeline_order_raw, list):
            po = [str(x).strip().lower() for x in pipeline_order_raw if str(x).strip()]
            pipeline_order = po or None
        else:
            pipeline_order = parse_pipeline_order(pipeline_order_raw)

    pruners_raw = get_opt("pruners", None)
    if pruners_raw is None:
        pruners_cfg = DEFAULT_PRUNERS.copy()
    elif isinstance(pruners_raw, str):
        pruners_cfg = _parse_pruners(pruners_raw)
    else:
        pruners_cfg = _parse_pruners(",".join(map(str, pruners_raw)))

    pipeline_steps = _parse_runner_steps(data)

    cfg = RunConfig(
        openml_id=openml_id,
        metric=metric,
        qt_pct=qt_pct,
        target_col=target_col,
        iterations=iterations,
        up_num_intervals=up_num_intervals,
        up_attempts_per_width=up_attempts_per_width,
        sp_num_intervals=sp_num_intervals,
        sp_attempts_per_width=sp_attempts_per_width,
        qt_avg=qt_avg,
        split_pct=split_pct,
        iterator=iterator,
        prepruner=prepruner,
        explorer_min_intervals=explorer_min_intervals,
        explorer_max_depth=explorer_max_depth,
        pruners=pruners_cfg,
        pipeline_order=pipeline_order,
        pipeline_steps=pipeline_steps,
        runner=abs_path,
    )
    validate_config_or_raise(cfg)
    return cfg

def build_config_from_parameters(p: Dict[str, Any]) -> RunConfig:
    pr_raw = p.get("pruners", "tbp,up,sp")
    if isinstance(pr_raw, list):
        pruners = _parse_pruners(",".join(map(str, pr_raw)))
    else:
        pruners = _parse_pruners(str(pr_raw))

    split_raw = p.get("split_pct", [60, 20, 20])
    if isinstance(split_raw, list):
        split_pct = [int(x) for x in split_raw]
        if len(split_pct) != 3 or sum(split_pct) != 100 or any(x <= 0 for x in split_pct):
            raise ValueError("split_pct muss 3 positive Prozentwerte enthalten, Summe=100.")
    else:
        split_pct = _parse_split_pct(str(split_raw))

    iterations_raw = p.get("iterations", None)
    iterations = None if iterations_raw in (None, "") else _parse_iterations(str(iterations_raw))

    cfg = RunConfig(
        openml_id=int(p["openml_id"]),
        target_col=p.get("target_col", None),
        metric=_parse_metric(str(p.get("metric", "ac"))),
        qt_pct=_parse_qt_pct(str(p.get("qt_pct", 10.0))),
        qt_avg=_parse_qt_avg(str(p.get("qt_avg", "macro"))),
        split_pct=split_pct,
        pipeline_order=parse_pipeline_order(p.get("pipeline_order", None)),
        iterations=iterations,
        iterator=_parse_iterator(str(p.get("iterator", "search"))),
        prepruner=_parse_prepruner(p.get("prepruner", None)),
        explorer_min_intervals=_parse_explorer_min_intervals(str(p.get("explorer_min_intervals", 3))),
        explorer_max_depth=_parse_explorer_max_depth(str(p.get("explorer_max_depth", 2))),
        pruners=pruners,
        up_num_intervals=_parse_pos_int(str(p.get("up_num_intervals", 10)), "up_num_intervals"),
        up_attempts_per_width=_parse_pos_int(str(p.get("up_attempts_per_width", 5)), "up_attempts_per_width"),
        sp_num_intervals=_parse_pos_int(str(p.get("sp_num_intervals", 10)), "sp_num_intervals"),
        sp_attempts_per_width=_parse_pos_int(str(p.get("sp_attempts_per_width", 5)), "sp_attempts_per_width"),
        runner=None,
        pipeline_steps=None,
    )

    validate_config_or_raise(cfg)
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

    parser.add_argument("--openml-id", type=int, required=True, help="OpenML-Dataset-ID.")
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
        "--iterator",
        type=_parse_iterator,
        default=DEFAULT_ITERATOR,
        help="Iterator-Modus: search, fixed oder runner (Standard: search).",
    )
    parser.add_argument(
        "--prepruner",
        type=_parse_prepruner,
        default=None,
        help="Optionaler Prepruner (Shortname), z.B. TBP, UP, SP.",
    )

    parser.add_argument(
        "--explorer-min-intervals",
        type=_parse_explorer_min_intervals,
        default=3,
        help="Explorer: Mindestanzahl akzeptierter Intervalle pro Seed (Standard: 3).",
    )
    parser.add_argument(
        "--explorer-max-depth",
        type=_parse_explorer_max_depth,
        default=2,
        help="Explorer: maximale Rekursionstiefe (Standard: 2).",
    )

    parser.add_argument(
        "--pipeline-order",
        type=parse_pipeline_order,
        default=None,
        help="Feste Reihenfolge als CSV, z.B. 'TBP,SP,UP'. Leer => keine feste Reihenfolge.",
    )

    parser.add_argument(
        "--pruner",
        type=_parse_pruners,
        default="TBP,UP,SP",
        help=(
            "Kommaseparierte Liste der zu verwendenden Pruner (Kandidaten für Search/Fixed). "
            "Beispiel: --pruner \"TBP,UP\". Standard: TBP,UP,SP"
        ),
    )

    parser.add_argument(
        "--up-num-intervals",
        type=lambda s: _parse_pos_int(s, "--up-num-intervals"),
        default=10,
        help="Anzahl der Intervalle für UP (Standard: 10).",
    )
    parser.add_argument(
        "--up-num-seeds",
        type=lambda s: _parse_pos_int(s, "--up-num-seeds"),
        default=5,
        help="Anzahl der Seeds für UP (Standard: 5).",
    )
    parser.add_argument(
        "--up-attempts-per-width",
        type=lambda s: _parse_pos_int(s, "--up-attempts-per-width"),
        default=5,
        help="Versuche pro Intervallbreite für UP (Standard: 5).",
    )

    parser.add_argument(
        "--sp-num-intervals",
        type=lambda s: _parse_pos_int(s, "--sp-num-intervals"),
        default=10,
        help="Anzahl der Intervalle für SP (Standard: 10).",
    )
    parser.add_argument(
        "--sp-num-seeds",
        type=lambda s: _parse_pos_int(s, "--sp-num-seeds"),
        default=5,
        help="Anzahl der Seeds für SP (Standard: 5).",
    )
    parser.add_argument(
        "--sp-attempts-per-width",
        type=lambda s: _parse_pos_int(s, "--sp-attempts-per-width"),
        default=5,
        help="Versuche pro Intervallbreite für SP (Standard: 5).",
    )

    parser.add_argument(
        "--qt-avg",
        type=_parse_qt_avg,
        default="macro",
        help="Averaging für Metriken: micro oder macro (Standard: macro).",
    )
    parser.add_argument(
        "--split-pct",
        type=_parse_split_pct,
        default=[60, 20, 20],
        help="3-Split in Prozent: context,pruning_val,final_test (Default: 60,20,20). Summe muss 100 sein.",
    )

    parser.add_argument(
        "--iterations",
        type=_parse_iterations,
        default=None,
        help=(
            "Maximale Anzahl der Iterationen für die Pipeline. "
            "Wenn nicht gesetzt, läuft die Pipeline bis kein Schritt mehr möglich ist "
            "oder manuell abgebrochen wird."
        ),
    )

    args = parser.parse_args(argv)

    pruners = args.pruner
    if isinstance(pruners, str):
        pruners = _parse_pruners(pruners)

    cfg = RunConfig(
        openml_id=args.openml_id,
        metric=args.metric,
        qt_pct=args.qt_pct,
        target_col=args.target_col,
        pipeline_order=args.pipeline_order,
        iterations=args.iterations,
        up_num_intervals=int(args.up_num_intervals),
        up_attempts_per_width=int(args.up_attempts_per_width),
        sp_num_intervals=int(args.sp_num_intervals),
        sp_attempts_per_width=int(args.sp_attempts_per_width),
        qt_avg=args.qt_avg,
        split_pct=args.split_pct,
        iterator=args.iterator,
        prepruner=args.prepruner,
        explorer_min_intervals=int(args.explorer_min_intervals),
        explorer_max_depth=int(args.explorer_max_depth),
        runner=None,
        pipeline_steps=None,
        pruners=pruners,
    )
    validate_config_or_raise(cfg)
    return cfg


__all__ = [
    "RunConfig",
    "parse_args_to_config",
    "parse_pipeline_order",
    "SUPPORTED_METRICS",
    "SUPPORTED_QT_AVG",
    "SUPPORTED_PRUNERS",
    "SUPPORTED_ITERATORS",
    "DEFAULT_PRUNERS",
]
