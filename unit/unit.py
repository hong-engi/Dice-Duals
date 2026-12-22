from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Optional


@dataclass(frozen=True)
class DiceRoll:
    dice1: int
    dice2: int

    @property
    def total(self) -> int:
        return self.dice1 + self.dice2

    @property
    def is_double(self) -> bool:
        return self.dice1 == self.dice2


@dataclass
class DiceGameSession:
    seed: Optional[int] = None
    history: list[DiceRoll] = field(default_factory=list)
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def roll(self) -> DiceRoll:
        roll = DiceRoll(dice1=self._rng.randint(1, 6), dice2=self._rng.randint(1, 6))
        self.history.append(roll)
        return roll

    def reset(self) -> None:
        self.history.clear()

    @property
    def roll_count(self) -> int:
        return len(self.history)

    @property
    def total_score(self) -> int:
        return sum(roll.total for roll in self.history)

    @property
    def double_count(self) -> int:
        return sum(1 for roll in self.history if roll.is_double)

    @property
    def average_total(self) -> float:
        if not self.history:
            return 0.0
        return self.total_score / len(self.history)
