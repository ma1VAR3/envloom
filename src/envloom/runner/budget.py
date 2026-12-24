"""A thread-safe dollar budget shared by the rollouts of a run (``docs/08`` §5, ``docs/11`` §4)."""

import threading

from envloom.errors import BudgetExceededError

__all__ = ["RolloutBudget"]


class RolloutBudget:
    """Tracks spend against an optional limit.

    Two checks use it [DEFAULT]: before a batch starts, :meth:`check_batch` refuses it when the
    spend so far plus the batch's *upper* cost estimate would exceed the limit (so a run stops
    cleanly between batches); during a rollout the agent stops calling the model once
    :attr:`exhausted` (the spend reached the limit), and that rollout is reported as an infra error
    so it never counts as a failure.

    Args:
        limit_usd: The budget; ``None`` tracks spend without a limit.
        spent_usd: Spend already made (e.g. by an earlier part of a resumed run).
    """

    def __init__(self, limit_usd: float | None, *, spent_usd: float = 0.0) -> None:
        if limit_usd is not None and limit_usd < 0:
            raise ValueError("limit_usd must be non-negative")
        self.limit_usd = limit_usd
        self._spent = spent_usd
        self._lock = threading.Lock()

    @property
    def spent_usd(self) -> float:
        """Dollars spent so far."""
        with self._lock:
            return self._spent

    @property
    def remaining_usd(self) -> float | None:
        """Dollars left, or ``None`` without a limit."""
        if self.limit_usd is None:
            return None
        return max(self.limit_usd - self.spent_usd, 0.0)

    @property
    def exhausted(self) -> bool:
        """Whether the spend reached the limit."""
        return self.limit_usd is not None and self.spent_usd >= self.limit_usd

    def add(self, cost_usd: float | None) -> float:
        """Record a cost (``None`` = unknown, counted as 0) and return the total spent."""
        with self._lock:
            self._spent += max(cost_usd or 0.0, 0.0)
            return self._spent

    def fits(self, estimate_high_usd: float) -> bool:
        """Whether a batch whose upper estimate is ``estimate_high_usd`` fits the remainder."""
        if self.limit_usd is None:
            return True
        return self.spent_usd + estimate_high_usd <= self.limit_usd

    def check_batch(self, estimate_high_usd: float, what: str = "the next batch") -> None:
        """Raise unless :meth:`fits`.

        Raises:
            BudgetExceededError: If the batch could exceed the budget.
        """
        if not self.fits(estimate_high_usd):
            raise BudgetExceededError(
                f"budget ${self.limit_usd:.2f}: ${self.spent_usd:.4f} spent, {what} may cost up "
                f"to ${estimate_high_usd:.4f}"
            )
