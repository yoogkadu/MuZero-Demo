from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import numpy as np
import torch

from EnumClass import Arguments, Colors, Direction, Flags, Objects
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

_CLOCKWISE_DIRECTIONS = [
    Direction.RIGHT,
    Direction.DOWN,
    Direction.LEFT,
    Direction.UP,
]


class _FromArgsDefault:
    def __repr__(self) -> str:
        return "Arguments.max_moves"


_FROM_ARGS = _FromArgsDefault()


class TwoPlayerSnakeGame(Game):
    """Concrete MuZero Game implementation for two-player Snake (Human vs AI).

    Player 0 controls ``human_snake`` (``Objects.SNAKEPLAYER``) and Player 1
    controls ``ai_snake`` (``Objects.SNAKEAI``), alternating turns on each
    ``apply()`` call. Both snakes use 3 relative actions (0: straight, 1: turn
    right, 2: turn left), maintain UI scores (+10 per fruit), and record
    normalized rewards (+1.0 fruit, -1.0 collision, 0.0 step) for MuZero.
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
        self.human_snake = Snake(
            x=(width * 2) // 3,
            y=height // 2,
            arena=self.arena,
            direction=Direction.RIGHT,
            id=Objects.SNAKEPLAYER.value,
            headcolor=Colors.BLUE1.value,
            bodycolor=Colors.BLUE2.value,
            initial_length=2,
        )
        self.ai_snake = Snake(
            x=width // 3,
            y=height // 2,
            arena=self.arena,
            direction=Direction.RIGHT,
            id=Objects.SNAKEAI.value,
            headcolor=Colors.BRIGHT_RED.value,
            bodycolor=Colors.DARK_RED.value,
            initial_length=2,
        )
        self.snakes ={
            Objects.SNAKEPLAYER.value: self.human_snake,
            Objects.SNAKEAI.value : self.ai_snake
        } 
        self.fruits_manager = FruitsManager(self.arena)

        self._history: List[Action] = []
        self.rewards: List[float] = []
        self.child_visits: List[List[float]] = []
        self.root_values: List[float] = []
        self.observations: List[np.ndarray] = [self.arena.getMatrix()]
        self.current_snake_id = 0

    def current_snake(self) -> Snake:
        """Return the Snake instance corresponding to the current player."""
        return self.human_snake if self.to_play().id == 0 else self.ai_snake

    def direction_to_action(
        self,
        direction: Direction,
        player: Optional[Union[Player, int]] = None,
    ) -> Action:
        """Convert an absolute Direction for the active (or specified) snake into a relative Action.

        Opposite (180-degree) directions fall back to straight (Action(0)).
        """
        if player is None:
            snake = self.current_snake()
        else:
            pid = self._resolve_player_id(player)
            snake = self.human_snake if pid == 0 else self.ai_snake
        if direction not in _CLOCKWISE_DIRECTIONS:
            return Action(0)
        curr_idx = _CLOCKWISE_DIRECTIONS.index(snake.direction)
        if direction == _CLOCKWISE_DIRECTIONS[curr_idx]:
            return Action(0)
        if direction == _CLOCKWISE_DIRECTIONS[(curr_idx + 1) % 4]:
            return Action(1)
        if direction == _CLOCKWISE_DIRECTIONS[(curr_idx - 1) % 4]:
            return Action(2)
        return Action(0)

    def apply_human_direction(self, direction: Direction) -> None:
        """Apply an absolute Direction input for the current (human) player."""
        self.apply(self.direction_to_action(direction))

    def terminal(self) -> bool:
        if not self.human_snake.alive or not self.ai_snake.alive:
            return True
        if self.max_moves is not None and len(self.history) >= self.max_moves:
            return True
        return False

    def legal_actions(self) -> List[Action]:
        return [Action(i) for i in range(self.action_space_size)]

    def _resolve_player_id(self, player: Optional[Union[Player, int]]) -> int:
        """Resolve an optional Player/int to a non-negative player index."""
        if player is None:
            player_id = self.to_play().id
        else:
            player_id = player.id if isinstance(player, Player) else int(player)
        return 0 if player_id < 0 else player_id

    def _swap_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """Return a copy of `matrix` with Player 0 and Player 1 snake IDs swapped."""
        swapped = matrix.copy()
        p_body, ai_body = Objects.SNAKEPLAYER.value, Objects.SNAKEAI.value
        p_head, ai_head = Objects.SNAKEPLAYER_HEAD.value, Objects.SNAKEAI_HEAD.value

        swapped[matrix == p_body] = ai_body
        swapped[matrix == ai_body] = p_body
        swapped[matrix == p_head] = ai_head
        swapped[matrix == ai_head] = p_head
        return swapped

    def apply(
        self,
        action: Action,
        player: Optional[Union[Player, int]] = None,
    ) -> float:
        if self.terminal():
            raise RuntimeError("Cannot apply action to a terminal TwoPlayerSnakeGame.")

        player_id = self._resolve_player_id(player)

        move_idx = action.index if isinstance(action, Action) else int(action)
        action_obj = Action(move_idx)

        snake = self.human_snake if player_id == 0 else self.ai_snake
        new_direction = snake.translate(snake.direction, move_idx)
        flag = snake.move(new_direction, self.arena)

        if flag == Flags.AteNormalFruit:
            if np.any(self.arena.matrix == Objects.EMPTY.value):
                points = self.fruits_manager.manage_fruit_eating(flag, self.arena)
            else:
                points = self.fruits_manager.normalFruit.reward
                snake.alive = False
            snake.update_score(points)
            reward = 1.0
        elif flag in _COLLISION_FLAGS:
            reward = -1.0
        else:
            reward = 0.0

        raw_matrix = self.arena.getMatrix()
        self.rewards.append(reward)
        self.history.append(action_obj)
        self.observations.append(raw_matrix)

        return float(reward)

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
            (self.num_channels, self.height, self.width), dtype=torch.float32
        )
        grid = torch.from_numpy(matrix)
        encoded[0] = (grid == Objects.SNAKEAI.value).float()
        encoded[1] = (grid == Objects.BORDER.value).float()
        encoded[2] = (grid == Objects.NORMALFRUIT.value).float()
        encoded[3] = (grid == Objects.SNAKEPLAYER.value).float()
        encoded[4] = (grid == Objects.SNAKEPLAYER_HEAD.value).float()
        encoded[5] = (grid == Objects.SNAKEAI_HEAD.value).float()
        return encoded

    def make_image(
        self,
        state_index: int,
        player: Optional[Union[Player, int]] = None,
    ) -> torch.Tensor:
        """Return stacked observation frames of shape (T, C, H, W) for ``player``."""
        idx = state_index if state_index >= 0 else len(self.observations) + state_index
        if idx < 0 or idx >= len(self.observations):
            raise IndexError(
                f"state_index {state_index} out of range for {len(self.observations)} observations"
            )

        player_id = self._resolve_player_id(player)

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
                matrix = self.observations[frame_idx]
                if player_id == 1:
                    matrix = self._swap_matrix(matrix)
                frames.append(self._encode_frame(matrix))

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
            current_player_id = current_index % 2

            if bootstrap_index < len(self.root_values):
                bootstrap_sign = 1.0 if (bootstrap_index % 2) == current_player_id else -1.0
                value = bootstrap_sign * self.root_values[bootstrap_index] * (self.discount**td_steps)
            else:
                value = 0.0

            for i, reward in enumerate(self.rewards[current_index:bootstrap_index]):
                step_index = current_index + i
                reward_sign = 1.0 if (step_index % 2) == current_player_id else -1.0
                value += reward_sign * reward * (self.discount**i)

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
        return Player(len(self.history) % 2)

    def action_history(self) -> ActionHistory:
        return ActionHistory(
            self.history,
            self.action_space_size,
            num_players=2,
        )
    @property
    def history(self) -> List[Action]:
        return self._history

    @history.setter
    def history(self, value: List[Action]) -> None:
        self._history = value

    def action_size(self)->int:
        return self.action_space_size
