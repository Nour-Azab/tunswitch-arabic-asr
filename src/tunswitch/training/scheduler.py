"""NewBob learning rate annealing scheduler matching SpeechBrain's behavior."""

from __future__ import annotations

from typing import Any, Dict


class NewBobScheduler:
    """Anneal learning rate when validation metric stops improving."""

    def __init__(
        self,
        initial_lr: float,
        annealing_factor: float,
        improvement_threshold: float = 0.0025,
        patient: int = 0,
    ) -> None:
        self.initial_lr = float(initial_lr)
        self.lr = float(initial_lr)
        self.annealing_factor = float(annealing_factor)
        self.improvement_threshold = float(improvement_threshold)
        self.patient = int(patient)
        self.best_metric: float | None = None
        self.patience_count = 0

    def step(self, metric_value: float) -> float:
        """Update LR based on ``metric_value`` (lower is better) and return new LR."""
        current = float(metric_value)
        if self.best_metric is None:
            self.best_metric = current
            return self.lr

        rel_improvement = (self.best_metric - current) / max(abs(self.best_metric), 1e-8)
        if rel_improvement >= self.improvement_threshold:
            self.best_metric = current
            self.patience_count = 0
        else:
            if current < self.best_metric:
                self.best_metric = current
            self.patience_count += 1
            if self.patience_count > self.patient:
                self.lr *= self.annealing_factor
                self.patience_count = 0
        return self.lr

    def apply_to(self, optimizer: Any) -> None:
        """Assign current scheduled LR to all param groups of ``optimizer``."""
        for group in optimizer.param_groups:
            group["lr"] = self.lr

    def state_dict(self) -> Dict[str, Any]:
        return {
            "initial_lr": self.initial_lr,
            "lr": self.lr,
            "annealing_factor": self.annealing_factor,
            "improvement_threshold": self.improvement_threshold,
            "patient": self.patient,
            "best_metric": self.best_metric,
            "patience_count": self.patience_count,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.initial_lr = float(state["initial_lr"])
        self.lr = float(state["lr"])
        self.annealing_factor = float(state["annealing_factor"])
        self.improvement_threshold = float(state["improvement_threshold"])
        self.patient = int(state["patient"])
        self.best_metric = state["best_metric"]
        self.patience_count = int(state["patience_count"])
