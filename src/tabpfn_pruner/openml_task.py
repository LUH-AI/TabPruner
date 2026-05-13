from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from constants import ClassificationMetric, DatasetType, RegressionMetric


@dataclass
class OpenMLTask:
    openml_task_id: int
    openml_dataset_id: int
    openml_dataset_name: str
    target_col: str
    dataset_type: int
    num_classes: Optional[int] = None
    metric_cl: Optional[str] = None
    metric_reg: Optional[str] = None
    
    def print(self) -> None:
        """Print a structured summary of the task's metadata to stdout."""
        def short(arr, n=5):
            """Return a short preview string of arr showing the first n elements and total length."""
            if arr is None:
                return "None"
            return f"{arr[:n]} ... (len={len(arr)})"

        print(
            "Task:\n"
            f"  openml_task_id: {self.openml_task_id}\n"
            f"  openml_dataset_id: {self.openml_dataset_id}\n"
            f"  openml_dataset_name: {self.openml_dataset_name}\n"
            f"  target_col: {self.target_col}\n"
            f"  dataset_type: {self.dataset_type}\n"
            f"  num_classes: {self.num_classes}\n"
            f"  metric_cl: {self.metric_cl}\n"
            f"  metric_reg: {self.metric_reg}\n"
        )