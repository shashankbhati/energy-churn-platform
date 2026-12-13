"""Champion/challenger gate: a new model replaces the current one only if clearly better."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str


def should_promote(
    champion: dict[str, float],
    challenger: dict[str, float],
    primary: str = "pr_auc",
    min_gain: float = 0.005,
    guards: tuple[str, ...] = ("roc_auc", "lift_top10"),
    guard_tolerance: float = 0.02,
) -> Decision:
    """Both models must be evaluated on the SAME data.

    Promote only if the primary metric improves by at least `min_gain` (noise protection)
    AND no guard metric gets worse by more than `guard_tolerance` (relative).
    """
    gain = challenger[primary] - champion[primary]
    if gain < min_gain:
        return Decision(False, f"{primary} gain {gain:+.4f} < required {min_gain}")
    for g in guards:
        if challenger[g] < champion[g] * (1 - guard_tolerance):
            return Decision(False, f"guard {g} dropped: {champion[g]:.4f} -> {challenger[g]:.4f}")
    return Decision(True, f"{primary} improved {gain:+.4f}, guards held")
