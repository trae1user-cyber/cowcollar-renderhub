"""Turning one window's opinion into a stable answer.

A single 13-second window is not a behaviour; it is one look at a cow. Two
windows in a row that disagree (a swallow, a head turn, a step) used to move the
label on the page, which made the model look worse than it is and made the log
useless for hour-level summaries.

This module is the rule-based half of the pipeline:

1. **gate** -- a window whose best guess is barely better than a coin toss is
   not repeated as fact. Low behavior confidence becomes OTHER, low posture
   confidence becomes UNKNOWN.
2. **vote** -- take the majority over the last few windows (~1 minute).
3. **hysteresis** -- the shown behaviour changes only after the vote has pointed
   the same way for a couple of windows, so one odd window cannot flicker it.
4. **consistency** -- the two outputs must agree. A cow cannot walk or drink
   while lying down, so that combination is reported as OTHER.

The same code runs during training (to score what the page would actually show)
and live (to produce it). If it is wrong, it is wrong in one place.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

from . import settings

#: Behaviours that cannot happen while the cow is lying down.
UPRIGHT_ONLY = ("WALKING", "DRINKING")


@dataclass
class Raw:
    """What one window said, before any smoothing."""

    behavior: str
    behavior_confidence: float
    behavior_probabilities: dict[str, float]
    posture: str
    posture_confidence: float
    posture_probabilities: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Smoothed:
    """What the page shows, and the raw window it came from."""

    behavior: str
    behavior_confidence: float
    behavior_probabilities: dict[str, float]
    posture: str
    posture_confidence: float
    posture_probabilities: dict[str, float]
    behavior_raw: str
    posture_raw: str
    changed: bool
    bouts: int
    inconsistent: bool
    votes: int

    @property
    def label(self) -> str:
        return self.behavior

    @property
    def confidence(self) -> float:
        return self.behavior_confidence

    @property
    def probabilities(self) -> dict[str, float]:
        return self.behavior_probabilities


def _pick(counts: Counter, recent: list[str]) -> str:
    """Most common value; on a tie, the most recent one wins."""
    if not counts:
        return ""
    best = max(counts.values())
    tied = {value for value, count in counts.items() if count == best}
    for value in reversed(recent):
        if value in tied:
            return value
    return next(iter(tied))


class Smoother:
    """Stateful smoother: feed it windows in order, it answers stably."""

    def __init__(self, votes: int | None = None, switch_after: int | None = None,
                 min_behavior_confidence: float | None = None,
                 min_posture_confidence: float | None = None) -> None:
        self.votes = max(1, int(votes or settings.SMOOTH_VOTES))
        self.switch_after = max(1, int(switch_after or settings.SMOOTH_SWITCH_VOTES))
        self.min_behavior_confidence = (settings.MIN_BEHAVIOR_CONFIDENCE
                                        if min_behavior_confidence is None
                                        else min_behavior_confidence)
        self.min_posture_confidence = (settings.MIN_POSTURE_CONFIDENCE
                                       if min_posture_confidence is None
                                       else min_posture_confidence)
        self._recent: deque[tuple[str, str, dict[str, float], dict[str, float]]] = deque(
            maxlen=self.votes)
        self._behavior: str | None = None
        self._posture: str | None = None
        self._behavior_streak = 0
        self._posture_streak = 0
        self._bouts = 0

    def reset(self) -> None:
        self._recent.clear()
        self._behavior = None
        self._posture = None
        self._behavior_streak = 0
        self._posture_streak = 0
        self._bouts = 0

    # -- the gates ----------------------------------------------------------
    def _gated(self, decision: Raw) -> tuple[str, str, dict[str, float], dict[str, float]]:
        probabilities = {label: float(value)
                         for label, value in (decision.behavior_probabilities or {}).items()}
        behavior = decision.behavior
        if decision.behavior_confidence < self.min_behavior_confidence:
            behavior = "OTHER"
            # Keep the model's own numbers, but give OTHER the mass that "not one
            # of the clear behaviours" actually carries. Otherwise the page would
            # show OTHER at 2% while saying OTHER.
            share = probabilities.get("OTHER", 0.0)
            target = max(share, 1.0 - float(decision.behavior_confidence))
            if target > 0.0:
                scale = max(0.0, 1.0 - target) / max(1e-6, 1.0 - share)
                probabilities = {label: value * scale for label, value in probabilities.items()}
                probabilities["OTHER"] = target

        posture = decision.posture
        posture_probabilities = {label: float(value)
                                 for label, value in (decision.posture_probabilities or {}).items()}
        if decision.posture_confidence < self.min_posture_confidence:
            posture = "UNKNOWN"
        return behavior, posture, probabilities, posture_probabilities

    def _mean(self, index: int) -> dict[str, float]:
        if not self._recent:
            return {}
        totals: dict[str, float] = {}
        for item in self._recent:
            for label, value in item[index].items():
                totals[label] = totals.get(label, 0.0) + float(value)
        count = float(len(self._recent))
        return {label: value / count for label, value in totals.items()}

    # -- one window ---------------------------------------------------------
    def update(self, decision: Raw) -> Smoothed:
        behavior_raw = decision.behavior
        posture_raw = decision.posture
        behavior, posture, probabilities, posture_probabilities = self._gated(decision)
        self._recent.append((behavior, posture, probabilities, posture_probabilities))

        recent_behaviors = [item[0] for item in self._recent]
        recent_postures = [item[1] for item in self._recent]
        votes = _pick(Counter(recent_behaviors), recent_behaviors)
        posture_votes = _pick(Counter(recent_postures), recent_postures)

        lying_share = Counter(recent_postures).get("LYING", 0) / max(1, len(recent_postures))
        inconsistent = (votes in UPRIGHT_ONLY and posture_votes == "LYING"
                        and lying_share >= 0.6)
        if inconsistent:
            votes = "OTHER"

        changed = False
        if self._behavior is None:
            self._behavior = votes
            changed = True
        elif votes == self._behavior:
            self._behavior_streak = 0
        else:
            self._behavior_streak += 1
            if self._behavior_streak >= self.switch_after:
                self._behavior = votes
                self._behavior_streak = 0
                changed = True

        if self._posture is None:
            self._posture = posture_votes
        elif posture_votes == self._posture:
            self._posture_streak = 0
        else:
            self._posture_streak += 1
            if self._posture_streak >= self.switch_after:
                self._posture = posture_votes
                self._posture_streak = 0

        if changed:
            self._bouts += 1

        behavior_probabilities = self._mean(2)
        posture_probabilities = self._mean(3)
        total = sum(behavior_probabilities.values())
        if total > 0:
            behavior_probabilities = {label: value / total
                                      for label, value in behavior_probabilities.items()}
        stable_confidence = float(behavior_probabilities.get(self._behavior or "", 0.0))

        return Smoothed(
            behavior=self._behavior or votes,
            behavior_confidence=stable_confidence,
            behavior_probabilities={label: round(value, 4)
                                    for label, value in behavior_probabilities.items()},
            posture=self._posture or posture_votes or "UNKNOWN",
            posture_confidence=float(posture_probabilities.get(self._posture or "", 0.0)),
            posture_probabilities={label: round(value, 4)
                                   for label, value in posture_probabilities.items()},
            behavior_raw=behavior_raw,
            posture_raw=posture_raw,
            changed=changed,
            bouts=self._bouts,
            inconsistent=inconsistent,
            votes=len(self._recent),
        )


def smooth_series(decisions: list[Raw], reset_every: int | None = None) -> list[str]:
    """The behaviour a page would have shown for each of a run of windows."""
    smoother = Smoother()
    out: list[str] = []
    for index, decision in enumerate(decisions):
        if reset_every and index and index % reset_every == 0:
            smoother.reset()
        out.append(smoother.update(decision).behavior)
    return out
