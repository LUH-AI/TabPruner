from typing import Set

FIXED_MARKER = "_EXE_FIXED_"

class DatasetType:
    CLASSIFICATION: int = 1
    REGRESSION: int = 2


class ClassificationMetric:
    ACCURACY: str = "predictive_accuracy"
    F1: str = "f_measure"
    AUC: str = "area_under_roc_curve"
    LOG_LOSS: str = "log_loss"

    ALL: Set[str] = {
        ACCURACY,
        F1,
        AUC,
        LOG_LOSS,
    }


class RegressionMetric:
    MSE: str = "mean_squared_error"
    RMSE: str = "root_mean_squared_error"
    MAE: str = "mean_absolute_error"

    ALL: Set[str] = {
        MSE,
        RMSE,
        MAE,
    }


class QTAverage:
    MICRO: str = "micro"
    MACRO: str = "macro"

    ALL: Set[str] = {
        MICRO,
        MACRO,
    }


class IteratorType:
    SEARCH: str = "search"
    FIXED: str = "fixed"
    RUNNER: str = "runner"

    ALL: Set[str] = {
        SEARCH,
        FIXED,
        RUNNER,
    }


class PrunerName:
    TBP: str = "TBP"
    UP_INT: str = "UP-INT"
    SP_INT: str = "SP-INT"

    ALL: Set[str] = {
        TBP,
        UP_INT,
        SP_INT,
    }


class ContextName:
    TABPFN2: str = "TabPFN2"
    TABPFN2_5: str = "TabPFN2_5"
    TABPFN2_6: str = "TabPFN2_6"
    REALTABPFN2_5: str = "RealTabPFN2_5"
    TABPFN3: str = "TabPFN3"
    TABPFN3_5: str = "TabPFN3_5"
    TABPFN3_5_FAST: str = "TabPFN3_5_Fast"
    TABICL: str = "TabICL"
    TABICLV2: str = "TabICLv2"

    ALL: Set[str] = {
        TABPFN2,
        TABPFN2_5,
        TABPFN2_6,
        REALTABPFN2_5,
        TABPFN3,
        TABPFN3_5,
        TABPFN3_5_FAST,
        TABICL,
        TABICLV2,
    }

    PRUNING: Set[str] = {TABPFN2, TABPFN2_5, TABPFN2_6, TABPFN3, TABPFN3_5, TABPFN3_5_FAST, TABICLV2}


class SplitName:
    VAL: str = "val"
    TEST: str = "test"


class RunMode:
    TABARENA: str = "tabarena"
    TASK: str = "task"
    DATASET: str = "dataset"
    RUNNER: str = "runner"
    RESTORE: str = "restore"

    ALL: Set[str] = {
        TABARENA,
        TASK,
        DATASET,
        RUNNER,
        RESTORE
    }


class ExecutionBackend:
    LOCAL: str = "local"
    PY_EXPERIMENTER: str = "py_experimenter"

    ALL: Set[str] = {
        LOCAL,
        PY_EXPERIMENTER,
    }


class StorageMode:
    NORMAL: str = "normal"
    ZIPPED: str = "zipped"

    ALL: Set[str] = {
        NORMAL,
        ZIPPED,
    }
