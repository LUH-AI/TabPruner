from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Optional, Set

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from tabpfn import TabPFNClassifier
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import openml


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

@dataclass
class ModelSnapshot:
    weights_abs: int
    weights_prunable: int
    structs_abs: int
    structs_prunable: int
    weights_active_abs: int
    structs_active_abs: int
    Q: float
    t_infer: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights_abs": int(self.weights_abs),
            "weights_prunable": int(self.weights_prunable),
            "structs_abs": int(self.structs_abs),
            "structs_prunable": int(self.structs_prunable),
            "weights_active_abs": int(self.weights_active_abs),
            "structs_active_abs": int(self.structs_active_abs),
            "Q": float(self.Q),
            "t_infer": float(self.t_infer),
        }
    
    def print(self, *, log_label: str, tag: Optional[str] = None) -> None:
        t = tag or "SNAP"
        print(
            f"{log_label} SNAP {t} | "
            f"weights_active_abs={int(self.weights_active_abs)} | "
            f"structs_active_abs={int(self.structs_active_abs)} | "
            f"weights_prunable={int(self.weights_prunable)} | "
            f"structs_prunable={int(self.structs_prunable)}"
        )

@dataclass
class QualityResult:
    metric_name: str
    metric_value: float

class PrunerResult:
    label: str
    kind: str

    Q: float
    t_infer: float
    nonzero: int

    weights_abs: int
    weights_prunable: int
    structs_abs: int
    structs_prunable: int
    weights_active_abs: int
    structs_active_abs: int

    seeds_tried: list[int] = field(default_factory=list)
    num_seeds: int = 0
    seeds_from_outside: bool = False
    best_seed: Optional[int] = None

    interval_width_start_pct: float = 0.0
    interval_width_final_pct: float = 0.0
    accepted_intervals: list[tuple[float, float]] = field(default_factory=list)

    top_level_success: bool = False
    had_multi_candidate: bool = False

    n_label: float = 0.0

    state: Optional[dict[str, Any]] = None

class PrunerUtils:
    @staticmethod
    def _resolve_device(prefer: Optional[str] = None) -> str:
        if prefer in {"cpu", "cuda"}:
            return prefer
        try:
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @staticmethod
    def _load_openml_dataset(
        openml_id: int,
        target_override: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, str]:
        print(f"Lade OpenML-Datensatz {openml_id} ...")
        ds = openml.datasets.get_dataset(openml_id)
        target_name: str = target_override or ds.default_target_attribute
        X, y, _, _ = ds.get_data(target=target_name)
        df: pd.DataFrame = pd.concat([X, y.rename(target_name)], axis=1)
        print(
            f"Geladen: {ds.name} | Zeilen: {df.shape[0]} | "
            f"Spalten: {df.shape[1]} | Target: {target_name}"
        )
        return df, target_name

    @staticmethod
    def init_tabpfn(
        openml_id: int,
        target_col: Optional[str] = None,
        test_size: float = 0.2,
        random_state: int = 42,
        device: Optional[str] = None,
    ) -> TabPFNContext:
        t0: float = time.perf_counter()

        data_frame, target_used = PrunerUtils._load_openml_dataset(
            openml_id=openml_id,
            target_override=target_col,
        )

        x: pd.DataFrame = data_frame.drop(columns=[target_used])
        y: np.ndarray = data_frame[target_used].to_numpy()
        print(f"Feature-Matrix: {x.shape} | Zielvektor: {y.shape}")

        print("Erzeuge Train/Validation-Split ...")
        X_train, X_val, y_train, y_val = train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]}")

        dev: str = PrunerUtils._resolve_device(device)

        clf: TabPFNClassifier = TabPFNClassifier(
            device=dev, 
            ignore_pretraining_limits=True
        )
        print("Initialisiere TabPFN (fit) ...")
        t_fit: float = time.perf_counter()
        clf.fit(X_train, y_train)
        print(f"Initialisierung abgeschlossen. Dauer: {time.perf_counter() - t_fit:.2f}s")
        print(f"Gesamtzeit init: {time.perf_counter() - t0:.2f}s")

        return TabPFNContext(
            clf=clf,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            target_used=target_used,
            device=dev
        )

    def compute_quality(
        ctx: TabPFNContext,
        metric: str,
        average: str = "macro",
    ) -> QualityResult:
        m: str = metric.lower()
        if m not in SUPPORTED_METRICS:
            raise ValueError(f"Unbekannte Metrik: {m}. Erlaubt: {sorted(SUPPORTED_METRICS)}")

        y_proba: np.ndarray = ctx.clf.predict_proba(ctx.X_val)

        y_true: np.ndarray = ctx.y_val
        y_pred: np.ndarray = np.argmax(y_proba, axis=1)

        classes: Optional[np.ndarray] = getattr(ctx.clf, "classes_", None)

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

        if m == "ac":
            val: float = float(accuracy_score(y_true_idx, y_pred))

        elif m == "f1":
            val = float(f1_score(y_true_idx, y_pred, average=average, zero_division=0))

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

        return QualityResult(metric_name=m, metric_value=val)


    @staticmethod
    def evaluate_Q(
        ctx: TabPFNContext,
        metric: str,
        average: str,
    ) -> Tuple[float, float]:
        t0 = time.perf_counter()
        q: QualityResult = PrunerUtils.compute_quality(ctx, metric=metric, average=average)
        dt = time.perf_counter() - t0
        return float(q.metric_value), float(dt)
    
    @staticmethod
    def evaluate_and_snapshot(
        ctx: "TabPFNContext",
        *,
        metric: str,
        average: str,
        backbone: nn.Module,
    ) -> tuple["QualityResult", ModelSnapshot]:
        """
        Führt compute_quality aus, misst die Zeit und erzeugt einen ModelSnapshot (inkl. Q und t_infer).
        Gibt zusätzlich das QualityResult zurück, weil du evtl. metric_name etc. brauchst.
        """
        t0 = time.perf_counter()
        q: QualityResult = PrunerUtils.compute_quality(ctx, metric=metric, average=average)
        dt = time.perf_counter() - t0

        snap = ModelSnapshot(
            weights_abs=int(PrunerUtils.get_current_weights_abs(backbone)),
            weights_prunable=int(PrunerUtils.get_current_weights_prunable(backbone)),
            structs_abs=int(PrunerUtils.get_current_structures_abs(backbone)),
            structs_prunable=int(PrunerUtils.get_current_structures_prunable(backbone)),
            weights_active_abs=int(PrunerUtils.get_current_weights_active_abs(backbone)),
            structs_active_abs=int(PrunerUtils.get_current_structures_active_abs(backbone)),
            Q=float(q.metric_value),
            t_infer=float(dt),
        )
        return q, snap

    @staticmethod
    def find_backbone_in_classifier(clf: TabPFNClassifier) -> nn.Module:
        m = getattr(clf, "model_", None)
        if isinstance(m, nn.Module):
            return m

        for attr in dir(clf):
            m = getattr(clf, attr, None)
            if isinstance(m, nn.Module):
                return m

        raise RuntimeError("Kein PyTorch-Backbone im Klassifikator gefunden.")

    @staticmethod
    def snapshot_state_dict(module: nn.Module) -> dict:
        return copy.deepcopy(module.state_dict())
    
    @staticmethod
    def get_current_weights_abs(backbone: nn.Module) -> int:
        """
        Absolute Anzahl aller Gewichte (Parameter-Elemente) im gesamten Modell.
        """
        total = 0
        for p in backbone.parameters():
            if p is None:
                continue
            total += p.numel()
        return int(total)

    @staticmethod
    def count_nonzero_params(backbone: nn.Module) -> int:
        """
        Anzahl aktuell aktiver (nonzero) Parameter-Elemente.
        """
        total = 0
        for p in backbone.parameters():
            if p is None:
                continue
            total += int((p != 0).sum().item())
        return int(total)


    @staticmethod
    def get_current_weights_prunable(backbone: nn.Module) -> int:
        """
        Gibt die aktuell Anzahl der prunable Gewichte zurück. Die Anzahl bezieht sich nur auf den MLP Layer.
        """
        params_to_prune: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
        return PrunerUtils.remaining_active_weights(params_to_prune)

    @staticmethod
    def _collect_prunable_linear_modules(backbone: nn.Module) -> List[nn.Linear]:
        modules: List[nn.Linear] = []
        for name, module in backbone.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not (name.startswith("transformer_encoder.layers.") and ".mlp." in name):
                continue
            if hasattr(module, "weight"):
                modules.append(module)
        return modules

    @staticmethod
    def _remaining_active_outputs_for_module(m: nn.Linear) -> int:
        W = m.weight
        mask = getattr(m, "weight_mask", None)
        if mask is not None:
            M = mask
        else:
            M = (W != 0).to(W.dtype)

        row_active = (M.view(W.size(0), -1).sum(dim=1) > 0)
        return int(row_active.sum().item())

    @staticmethod
    def get_current_structures_abs(backbone: nn.Module) -> int:
        modules = PrunerUtils._collect_prunable_linear_modules(backbone)
        total = 0
        for m in modules:
            W = getattr(m, "weight", None)
            if isinstance(W, torch.Tensor):
                total += int(W.size(0))
        return int(total)

    @staticmethod
    def get_current_structures_prunable(backbone: nn.Module) -> int:
        modules = PrunerUtils._collect_prunable_linear_modules(backbone)
        total_active = 0
        with torch.no_grad():
            for m in modules:
                total_active += PrunerUtils._remaining_active_outputs_for_module(m)
        return int(total_active)

    @staticmethod
    def collect_prunable_params(backbone: nn.Module) -> List[Tuple[nn.Module, str]]:
        params: List[Tuple[nn.Module, str]] = []

        for name, module in backbone.named_modules():
            if not isinstance(module, nn.Linear):
                continue

            if not (name.startswith("transformer_encoder.layers.") and ".mlp." in name):
                continue

            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.Tensor) and weight.dim() > 1:
                params.append((module, "weight"))

        return params
    
    @staticmethod
    def get_current_weights_active_abs(backbone: nn.Module) -> int:
        return int(PrunerUtils.count_nonzero_params(backbone))

    @staticmethod
    def _collect_all_linear_modules(backbone: nn.Module) -> List[nn.Linear]:
        modules: List[nn.Linear] = []
        for _, module in backbone.named_modules():
            if isinstance(module, nn.Linear) and hasattr(module, "weight"):
                modules.append(module)
        return modules

    @staticmethod
    def get_current_structures_active_abs(backbone: nn.Module) -> int:
        modules = PrunerUtils._collect_all_linear_modules(backbone)
        total_active = 0
        with torch.no_grad():
            for m in modules:
                total_active += PrunerUtils._remaining_active_outputs_for_module(m)
        return int(total_active)


    @staticmethod
    def print_prunable_weights(backbone: nn.Module) -> None:
        params = PrunerUtils.collect_prunable_params(backbone)

        print("=== PRUNABLE WEIGHTS ===")
        if not params:
            print("  (keine prunebaren Gewichte gefunden)")
            print("=== ENDE PRUNABLE WEIGHTS ===")
            return

        name_by_module = {m: n for n, m in backbone.named_modules()}

        for module, attr_name in params:
            weight: torch.Tensor = getattr(module, attr_name)
            bias = getattr(module, "bias", None)
            mod_name = name_by_module.get(module, "<unbekannt>")

            num_w = int(weight.numel())
            num_b = int(bias.numel()) if isinstance(bias, torch.Tensor) else 0

            print(
                f"  {mod_name}: {module.__class__.__name__}.{attr_name}, "
                f"weight_shape={tuple(weight.shape)}, "
                f"bias_shape={tuple(bias.shape) if isinstance(bias, torch.Tensor) else None}, "
                f"weight_params={num_w}, bias_params={num_b}"
            )

        print("=== ENDE PRUNABLE WEIGHTS ===")

    @staticmethod
    def remaining_active_weights(
        params_to_prune: List[Tuple[nn.Module, str]]
    ) -> int:
        remaining: int = 0
        for module, name in params_to_prune:
            mask = getattr(module, f"{name}_mask", None)
            if mask is not None:
                remaining += int(mask.sum().item())
            else:
                weight = getattr(module, name).detach()
                remaining += int((weight != 0).sum().item())
        return remaining

    @staticmethod
    def bake_pruning(params_to_prune: List[Tuple[nn.Module, str]]) -> None:
        for module, name in params_to_prune:
            if hasattr(module, f"{name}_mask"):
                prune.remove(module, name)

    @staticmethod
    def get_weights_by_seed(
        backbone: nn.Module,
        params_to_prune: List[Tuple[nn.Module, str]],
        k: int,
        seed: int,
    ) -> int:
        remaining_before: int = PrunerUtils.remaining_active_weights(params_to_prune)

        total_elems: int = 0
        numels_per_param: List[int] = []
        for module, name in params_to_prune:
            weight: torch.Tensor = getattr(module, name)
            n_elements: int = weight.numel()
            numels_per_param.append(n_elements)
            total_elems += n_elements

        if total_elems == 0:
            return 0

        active_global: torch.Tensor = torch.zeros(total_elems, dtype=torch.bool)
        offset: int = 0
        for (module, name), n_elements in zip(params_to_prune, numels_per_param):
            weight = getattr(module, name).detach()
            active_local: torch.Tensor = (weight != 0).view(-1).cpu()
            active_global[offset: offset + n_elements] = active_local
            offset += n_elements

        active_indices: torch.Tensor = active_global.nonzero(as_tuple=False).view(-1)
        num_active: int = int(active_indices.numel())
        if num_active == 0:
            return 0

        k_eff: int = min(k, num_active)

        generator: torch.Generator = torch.Generator()
        generator.manual_seed(int(seed))
        permutation: torch.Tensor = torch.randperm(num_active, generator=generator)
        chosen_global: torch.Tensor = active_indices[permutation[:k_eff]]

        offset = 0
        with torch.no_grad():
            for (module, name), n_elements in zip(params_to_prune, numels_per_param):
                weight = getattr(module, name)
                end: int = offset + n_elements

                mask_local: torch.Tensor = (chosen_global >= offset) & (chosen_global < end)
                if mask_local.any():
                    idx_local: torch.Tensor = chosen_global[mask_local] - offset
                    weight_flat: torch.Tensor = weight.data.view(-1)
                    idx_local_device: torch.Tensor = idx_local.to(weight_flat.device)
                    weight_flat[idx_local_device] = 0.0

                offset = end

        new_params: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
        remaining_after: int = PrunerUtils.remaining_active_weights(new_params)
        removed: int = int(remaining_before - remaining_after)
        return removed
    
    @staticmethod
    def compute_val_proba(ctx: TabPFNContext) -> np.ndarray:
        y_proba: np.ndarray = ctx.clf.predict_proba(ctx.X_val)

        return np.asarray(y_proba, dtype=float)
    
    @staticmethod
    def kl_divergence(
        p_base: np.ndarray,
        p_new: np.ndarray,
        eps: float = 1e-12,
    ) -> float:
        if p_base.shape != p_new.shape:
            raise ValueError(
                f"KL-Divergenz: unterschiedliche Formen: base={p_base.shape}, new={p_new.shape}"
            )

        p = np.clip(p_base, eps, 1.0)
        q = np.clip(p_new, eps, 1.0)

        kl_per_sample = np.sum(p * np.log(p / q), axis=1)
        return float(np.mean(kl_per_sample))

    @staticmethod
    def kl_to_base(
        ctx: TabPFNContext,
        base_proba: np.ndarray,
        eps: float = 1e-12,
    ) -> float:
        y_proba_new: np.ndarray = PrunerUtils.compute_val_proba(ctx)
        return PrunerUtils.kl_divergence(base_proba, y_proba_new, eps=eps)
    

    @staticmethod
    def state_dict_to_sparse_checkpoint(
        sd: Dict[str, Any],
        *,
        sparsify_if_nz_frac_leq: float = 0.30,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "__format__": "sparse_state_dict_v2",
            "__torch_version__": torch.__version__,
            "tensors": {},
            "cfg": {"sparsify_if_nz_frac_leq": float(sparsify_if_nz_frac_leq)},
        }
        tensors: Dict[str, Any] = out["tensors"]


        for k, v in sd.items():
            if not torch.is_tensor(v):
                tensors[k] = {"non_tensor": True, "value": v}
                continue

            t = v.detach().cpu()
            shape = tuple(t.shape)
            dtype_str = str(t.dtype)

            if t.numel() == 0:
                tensors[k] = {"shape": shape, "dtype": dtype_str, "is_empty": True}
                continue

            flat = t.reshape(-1)
            idx = (flat != 0).nonzero(as_tuple=False).reshape(-1)
            nnz = int(idx.numel())
            n = int(flat.numel())

            if nnz == 0:
                tensors[k] = {"shape": shape, "dtype": dtype_str, "all_zero": True}
                continue

            nz_frac = nnz / n

            if nz_frac > sparsify_if_nz_frac_leq:
                tensors[k] = {
                    "shape": shape,
                    "dtype": dtype_str,
                    "dense": True,
                    "values": t,
                    "nnz": nnz,
                    "n": n,
                    "nz_frac": float(nz_frac),
                }
                continue

            vals = flat[idx]
            tensors[k] = {
                "shape": shape,
                "dtype": dtype_str,
                "dense": False,
                "indices": idx.to(torch.int32),
                "values": vals,
                "nnz": nnz,
                "n": n,
                "nz_frac": float(nz_frac),
            }

        return out
    

    @staticmethod
    def dense_state_dict_from_sparse(sparse_ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        fmt = sparse_ckpt.get("__format__", "")
        if fmt not in ("sparse_state_dict_v1", "sparse_state_dict_v2"):
            raise ValueError("Unbekanntes Sparse-Checkpoint-Format.")

        tensors_in = sparse_ckpt.get("tensors", {})
        dense: Dict[str, torch.Tensor] = {}

        for k, info in tensors_in.items():
            if info.get("non_tensor", False):
                continue

            shape = tuple(info.get("shape", ()))
            dtype_str = info.get("dtype", "torch.float32")
            dtype = getattr(torch, dtype_str.split(".")[-1]) if dtype_str.startswith("torch.") else torch.float32

            if info.get("is_empty", False):
                dense[k] = torch.empty(shape, dtype=dtype)
                continue

            if info.get("all_zero", False):
                dense[k] = torch.zeros(shape, dtype=dtype)
                continue

            if info.get("dense", False):
                dense[k] = info["values"].to(dtype)
                continue

            idx = info["indices"].to(torch.long)
            vals = info["values"].to(dtype)

            flat = torch.zeros(int(torch.prod(torch.tensor(shape))), dtype=dtype)
            flat[idx] = vals
            dense[k] = flat.view(shape)

        return dense


    @staticmethod
    def save_sparse_checkpoint_from_state_dict(state_dict: Dict[str, Any], path: str) -> None:
        ckpt = PrunerUtils.state_dict_to_sparse_checkpoint(state_dict)
        torch.save(ckpt, path)

    @staticmethod
    def load_model_from_sparse_state_dict(model: nn.Module, sparse_ckpt: Dict[str, Any], strict: bool = True) -> None:
        dense_sd = PrunerUtils.dense_state_dict_from_sparse(sparse_ckpt)
        model.load_state_dict(dense_sd, strict=strict)


    @staticmethod
    def build_active_global_indices_for_prunable_params(
        params_to_prune: List[Tuple[nn.Module, str]]
    ) -> Tuple[torch.Tensor, List[int]]:
        """
        Returns:
        active_indices: LongTensor [num_active] im globalen Flatten-Indexraum (nur nonzero)
        numels_per_param: List[int] zum global->lokal Mapping
        """
        total_elems = 0
        numels_per_param: List[int] = []
        for module, name in params_to_prune:
            w: torch.Tensor = getattr(module, name)
            n = int(w.numel())
            numels_per_param.append(n)
            total_elems += n

        if total_elems == 0:
            return torch.zeros(0, dtype=torch.long), numels_per_param

        active_global = torch.zeros(total_elems, dtype=torch.bool)
        offset = 0
        for (module, name), n in zip(params_to_prune, numels_per_param):
            w = getattr(module, name).detach()
            active_local = (w != 0).view(-1).cpu()
            active_global[offset: offset + n] = active_local
            offset += n

        active_indices = active_global.nonzero(as_tuple=False).view(-1).to(torch.long)
        return active_indices, numels_per_param
