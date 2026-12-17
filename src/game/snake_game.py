from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import numpy as np
import torch

from EnumClass import Arguments, Direction, Flags, Objects
from controller.fruits_manager import FruitsManager
from model.arena import Arena
from model.snake import Snake

from .game import Game
from common.types import Action, ActionHistory, Player

if TYPE_CHECKING:
    from model.mctsmodel import Node

_COLLISION_FLAGS = {
    Flags.HitItselfOrBorder,
    Flags.HitPLAYERSNAKE1,
    Flags.HitPLAYERSNAKE2,
    Flags.HitAISNAKE,
}


class _FromArgsDefault:
    def __repr__(self) -> str:
        return "Arguments.max_moves"


_FROM_ARGS = _FromArgsDefault()


class SnakeGame(Game):
    """Concrete MuZero Game implementation for single-player Snake.

    Uses 3 relative actions (0: straight, 1: turn right, 2: turn left),
    maintains the UI score (+10 per fruit) on the underlying Snake instance,
    and returns normalized rewards (+1.0 fruit, -1.0 collision, 0.0 step)
    for MuZero training.
    """

    def __init__(
        self,
        width: int = 16,
        height: int = 16,
        discount: float = 0.997,
        action_space_size: int = 3,
        num_frames: int = 2,
        num_channels: int = 6,
        max_moves: Optional[int] = _FROM_ARGS,  # type: ignore[assignment]
    ) -> None:
        self.width = width
        self.height = height
        self.discount = discount
        self.action_space_size = action_space_size
        self.num_frames = num_frames
        self.num_channels = num_channels
        resolved_max_moves = (
            Arguments.max_moves.value if max_moves is _FROM_ARGS else max_moves
        )
        self.max_moves: Optional[int] = (
            None if resolved_max_moves == 0 else resolved_max_moves
        )

        self.arena = Arena(height=height, width=width)
        self.snake = Snake(
            x=width // 2,
            y=height // 2,
            arena=self.arena,
            direction=Direction.RIGHT,
            id=Objects.SNAKEPLAYER.value,
        )
        self.fruits_manager = FruitsManager(self.arena)

        self._history: List[Action] = []
        self.rewards: List[float] = []
        self.child_visits: List[List[float]] = []
        self.root_values: List[float] = []
        self.observations: List[np.ndarray] = [self.arena.getMatrix()]

    def terminal(self) -> bool:
        if not self.snake.alive:
            return True
        if self.max_moves is not None and len(self.history) >= self.max_moves:
            return True
        return False

    def legal_actions(self) -> List[Action]:
        return [Action(i) for i in range(self.action_space_size)]

    def apply(
        self,
        action: Action,
        player: Optional[Union[Player, int]] = None,
    ) -> float:
        if self.terminal():
            raise RuntimeError("Cannot apply action to a terminal SnakeGame.")

        move_idx = action.index if isinstance(action, Action) else int(action)
        

        new_direction = self.snake.translate(self.snake.direction, move_idx)
        flag = self.snake.move(new_direction, self.arena)

        if flag == Flags.AteNormalFruit:
            if np.any(self.arena.matrix == Objects.EMPTY.value):
                points = self.fruits_manager.manage_fruit_eating(flag, self.arena)
            else:
                points = self.fruits_manager.normalFruit.reward
                self.snake.alive = False
            self.snake.update_score(points)
            reward = 1.0
        elif flag in _COLLISION_FLAGS:
            reward = -1.0
        else:
            reward = 0.0

        obs_matrix = self.arena.getMatrix()
        self.rewards.append(reward)
        self.history.append(action if isinstance(action, Action) else Action(move_idx))
        self.observations.append(obs_matrix)
        return float(max(0.0, min(1.0, reward)))

    def store_search_statistics(self, root: Node) -> None:
  
        sum_visits = sum(child.visit_count for child in root.children.values())
        action_space = self.legal_actions()
        if sum_visits > 0:
            self.child_visits.append(
                [
                    root.children[a].visit_count / sum_visits
                    if a in root.children
                    else 0.0
                    for a in action_space
                ]
            )
        else:
            self.child_visits.append(
                [1.0 / self.action_space_size] * self.action_space_size
            )
        self.root_values.append(root.get_value())

    def _encode_frame(self, matrix: np.ndarray) -> torch.Tensor:
        """One-hot encode a 2D arena matrix into shape (C, H, W)."""
        encoded = torch.zeros(
            (self.num_channels, self.height, self.width), dtype=torch.int8
        )
        grid = torch.from_numpy(matrix)
        encoded[0] = (grid == Objects.EMPTY.value).float()
        encoded[1] = (grid == Objects.BORDER.value).float()
        encoded[2] = (grid == Objects.NORMALFRUIT.value).float()
        encoded[3] = (
            (grid == Objects.SNAKEPLAYER.value) | (grid == Objects.SNAKEAI.value)
        ).float()
        encoded[4] = (
            (grid == Objects.SNAKEPLAYER_HEAD.value)
            | (grid == Objects.SNAKEAI_HEAD.value)
        ).float()
        encoded[5] = (grid == Objects.SNAKEPLAYER2.value).float()
        return encoded

    def make_image(
        self,
        state_index: int,
        player: Optional[Union[Player, int]] = None,
    ) -> torch.Tensor:
        """Return stacked observation frames of shape (T, C, H, W)."""
        idx = state_index if state_index >= 0 else len(self.observations) + state_index
        if idx < 0 or idx >= len(self.observations):
            raise IndexError(
                f"state_index {state_index} out of range for {len(self.observations)} observations"
            )

        frames: List[torch.Tensor] = []
        for offset in range(self.num_frames - 1, -1, -1):
            frame_idx = idx - offset
            if frame_idx < 0:
                frames.append(
                    torch.zeros(
                        (self.num_channels, self.height, self.width),
                        dtype=torch.float32,
                    )
                )
            else:
                frames.append(self._encode_frame(self.observations[frame_idx]))

        return torch.stack(frames, dim=0)

    def make_target(
        self,
        state_index: int,
        num_unroll_steps: int,
        td_steps: int,
        to_play: Player,
    ) -> List[Tuple[float, Optional[float], List[float]]]:
        targets: List[Tuple[float, Optional[float], List[float]]] = []
        for current_index in range(state_index, state_index + num_unroll_steps + 1):
            bootstrap_index = current_index + td_steps
            if bootstrap_index < len(self.root_values):
                value = self.root_values[bootstrap_index] * (self.discount**td_steps)
            else:
                value = 0.0

            for i, reward in enumerate(self.rewards[current_index:bootstrap_index]):
                value += reward * (self.discount**i)

            if 0 < current_index <= len(self.rewards):
                last_reward: Optional[float] = self.rewards[current_index - 1]
            else:
                last_reward = None

            if current_index < len(self.root_values):
                targets.append((value, last_reward, self.child_visits[current_index]))
            else:
                targets.append((0.0, last_reward, []))
        return targets

    def to_play(self) -> Player:
        return Player()

    def action_history(self) -> ActionHistory:
        return ActionHistory(self.history, self.action_space_size)

    @property
    def history(self) -> List[Action]:
        return self._history

    @history.setter
    def history(self, value: List[Action]) -> None:
        self._history = value

    def action_size(self) -> int:
        return self.action_space_size


if __name__ == "__main__":
    game = SnakeGame()
    print(game.make_image(-1))