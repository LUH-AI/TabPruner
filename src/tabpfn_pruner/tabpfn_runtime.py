from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Set, TYPE_CHECKING

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

if TYPE_CHECKING:
    from tabpfn import TabPFNClassifier

SUPPORTED_METRICS: Set[str] = {"ac", "f1", "auc"}


@dataclass
class TabPFNContext:
    clf: TabPFNClassifier
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    target_used: str
    device: str
    n_passes: int


@dataclass
class QualityResult:
    metric_name: str
    metric_value: float


# Abhängig vom Gerät führen wir die Berechnungen auf der CPU oder GPU aus (cuda ist GPU)
# GPU ist schneller und besser als die CPU bei dieser Art von Berechnungen
def _resolve_device(prefer: Optional[str] = None) -> str:
    if prefer in {"cpu", "cuda"}:
        return prefer
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# Lädt einen Datensatz von OpenML und gibt ihn als pandas-DataFrame zurück.
# Dabei wird die Zielspalte bestimmt (entweder über target_override oder über
# ds.default_target_attribute) und zusammen mit den Features in einem DataFrame
# zurückgegeben. Zusätzlich wird der verwendete Zielspaltenname zurückgegeben,
# damit der Rest der Pipeline weiß, welche Spalte das Target ist.
def _load_openml_dataset(
    openml_id: int,
    verbose: bool = True,
    target_override: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    log = print if verbose else (lambda *a, **k: None)
    try:
        import openml
    except ImportError as e:
        raise ImportError("Bitte `pip install openml` ausführen, um OpenML-Datensätze zu laden.") from e

    log(f"Lade OpenML-Datensatz {openml_id} ...")
    ds = openml.datasets.get_dataset(openml_id)
    target_name: str = target_override or ds.default_target_attribute
    X, y, _, _ = ds.get_data(target=target_name)
    df: pd.DataFrame = pd.concat([X, y.rename(target_name)], axis=1)
    log(f"Geladen: {ds.name} | Zeilen: {df.shape[0]} | Spalten: {df.shape[1]} | Target: {target_name}")
    return df, target_name


def init_tabpfn(
    openml_id: int,
    target_col: Optional[str] = None,
    test_size: float = 0.2,
    # Für die Reproduzierbarkeit beim Splitting einen Seed
    random_state: int = 42,
    device: Optional[str] = None,
    n_passes: Optional[int] = None,
    verbose: bool = True,
) -> TabPFNContext:
    log = print if verbose else (lambda *a, **k: None)
    t0: float = time.perf_counter()

    from tabpfn import TabPFNClassifier

    data_frame, target_used = _load_openml_dataset(
        openml_id=openml_id,
        verbose=verbose,
        target_override=target_col,
    )

    # x soll nur die Features haben
    x: pd.DataFrame = data_frame.drop(columns=[target_used])
    # y soll nur die Labels haben
    y: np.ndarray = data_frame[target_used].to_numpy()
    log(f"Feature-Matrix: {x.shape} | Zielvektor: {y.shape}")

    log("Erzeuge Train/Validation-Split ...")
    X_train, X_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        # Teile für train und valid möglichst gleichmäßig zwischen den Klassen auf
        stratify=y,
    )
    log(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]}")

    dev: str = _resolve_device(device)
    if n_passes is None:
        n_passes = 1 if dev == "cpu" else 8
    log(f"Device: {dev} | Ensembling-Durchläufe (für compute_quality): {n_passes}")

    # Das ist das TabPFN, welches wir dann trainieren und prunen
    clf: TabPFNClassifier = TabPFNClassifier(device=dev)
    log("Initialisiere TabPFN (fit) ...")
    t_fit: float = time.perf_counter()
    clf.fit(X_train, y_train)
    log(f"Initialisierung abgeschlossen. Dauer: {time.perf_counter() - t_fit:.2f}s")
    log(f"Gesamtzeit init: {time.perf_counter() - t0:.2f}s")

    return TabPFNContext(
        clf=clf,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        target_used=target_used,
        device=dev,
        n_passes=int(n_passes),
    )


def compute_quality(
    ctx: TabPFNContext,
    metric: str,
    # macro wenn wir alle Klassen gleich gewichten wollen
    # micro wenn wir alle Klassen zusammen betrachten wollen
    average: str = "macro",
    verbose: bool = True,
) -> QualityResult:
    log = print if verbose else (lambda *a, **k: None)

    m: str = metric.lower()
    if m not in SUPPORTED_METRICS:
        raise ValueError(f"Unbekannte Metrik: {m}. Erlaubt: {sorted(SUPPORTED_METRICS)}")

    t_inf: float = time.perf_counter()
    if ctx.n_passes <= 1:
        log("Erzeuge Vorhersagen (predict_proba) für den Validierungssplit ...")
        # Hier werden Vorhersagen für die jeweiligen Klassen erzeugt.
        # Beispiel: Ausgabe wäre [[0.1, 0.7, 0.2], [...], [...]]
        # Das bedeutet, dass TabPFN für den ersten Eintrag denkt: 
        # Zu 10% ist es Klasse 1
        # Zu 70% ist es Klasse 2
        # Zu 20% ist es Klasse 3
        y_proba: np.ndarray = ctx.clf.predict_proba(ctx.X_val)
    else:
        log(f"Erzeuge Vorhersagen mit Ensembling über {ctx.n_passes} Durchläufe ...")
        # Hier werden Vorhersagen für die jeweiligen Klassen erzeugt und der Durchschnitt dazu genommen.
        # Da es bei wiederholter Vorhersage zu leicht unterschiedlichen Ergebnissen kommen kann, nehmen
        # wir hier den Durchschnitt, damit wir ein stabileres Ergebnis bekommen.
        probas: list[np.ndarray] = [ctx.clf.predict_proba(ctx.X_val) for _ in range(ctx.n_passes)]
        y_proba = np.mean(probas, axis=0)
    log(f"Vorhersagen erstellt. Dauer: {time.perf_counter() - t_inf:.2f}s")

    y_true: np.ndarray = ctx.y_val
    y_pred: np.ndarray = np.argmax(y_proba, axis=1)

    classes: Optional[np.ndarray] = getattr(ctx.clf, "classes_", None)

    # Hier werden ggf. nichtnummerische Werte (Strings) in nummerische Werte umgewandelt, damit sie
    # vergleichbar mit den nummerischen Vorhersagen sind
    if classes is not None:
        if y_true.dtype.kind in ("U", "S", "O"):
            class_to_idx: dict = {label: idx for idx, label in enumerate(classes)}
            y_true_idx: np.ndarray = np.array([class_to_idx[val] for val in y_true], dtype=int)
        else:
            if not np.array_equal(np.sort(np.unique(y_true)), np.sort(np.unique(y_pred))):
                class_to_idx = {label: idx for idx, label in enumerate(classes)}
                y_true_idx = np.array([class_to_idx[val] for val in y_true], dtype=int)
            else:
                y_true_idx = y_true
    else:
        y_true_idx = y_true

    # Berechne hier die ACC
    if m == "ac":
        val: float = float(accuracy_score(y_true_idx, y_pred))

    # Berechne hier den F1
    elif m == "f1":
        val = float(f1_score(y_true_idx, y_pred, average=average, zero_division=0))

    # Berechne hier AUC ROC
    else:
        try:
            c: int = int(y_proba.shape[1])
            if c == 2:
                val = float(roc_auc_score(y_true_idx, y_proba[:, 1]))
            else:
                val = float(
                    roc_auc_score(
                        y_true_idx,
                        y_proba,
                        multi_class="ovr",
                        average=average,
                    )
                )
        except ValueError:
            val = 0.0

    log(f"Qualität ({m}): {val:.4f}")
    return QualityResult(metric_name=m, metric_value=val)
