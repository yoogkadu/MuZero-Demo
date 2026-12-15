from typing import List
from collections import namedtuple
from typing import Optional

class Action:
    """Discrete action wrapper used by MuZero MCTS and game histories."""

    def __init__(self, index: int) -> None:
        self.index = index

    def __hash__(self) -> int:
        return hash(self.index)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Action):
            return False
        return self.index == other.index

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Action):
            return NotImplemented
        return self.index > other.index

    def __repr__(self) -> str:
        return f"Action({self.index})"


class Player:
    """Player identifier for single-player and multi-player MuZero."""

    def __init__(self, id: int = 0) -> None:
        self.id = id

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Player):
            return False
        return self.id == other.id

    def __hash__(self) -> int:
        return hash(self.id)

    def __repr__(self) -> str:
        return f"Player({self.id})"


class ActionHistory:
    """Tracks the sequence of actions played and exposes the action space."""

    def __init__(
        self,
        history: List[Action],
        action_space_size: int,
        num_players: int = 1,
    ) -> None:
        self.history = list(history)
        self.action_space_size = action_space_size
        self.num_players = num_players

    def clone(self) -> "ActionHistory":
        return ActionHistory(
            self.history,
            self.action_space_size,
            num_players=self.num_players,
        )

    def add_action(self, action: Action) -> None:
        self.history.append(action)

    def last_action(self) -> Action:
        return self.history[-1]

    def action_space(self) -> List[Action]:
        return [Action(i) for i in range(self.action_space_size)]

    def to_play(self) -> Player:
        return Player(len(self.history) % self.num_players)

KnownBounds = namedtuple("KnownBounds", ["min", "max"])

class MinMaxStats:
  """Holds min-max values encountered during search to normalize value scores."""

  def __init__(self, known_bounds: Optional['KnownBounds']):
    self.maximum = known_bounds.max if known_bounds else float('-inf')
    self.minimum = known_bounds.min if known_bounds else float('inf')

  def update(self, value: float) -> None:
    self.maximum = max(self.maximum, value)
    self.minimum = min(self.minimum, value)

  def normalize(self, value: float) -> float:
    if self.maximum > self.minimum:
      return (value - self.minimum) / (self.maximum - self.minimum)
    return value
