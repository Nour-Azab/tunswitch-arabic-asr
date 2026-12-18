"""Training loop, dual-optimizer setup, and NewBob LR scheduling."""

from .scheduler import NewBobScheduler

__all__ = ["NewBobScheduler"]
