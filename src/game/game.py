from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import torch

from common.types import Action, ActionHistory, Player

if TYPE_CHECKING:
    from model.mctsmodel import Node


class Game(ABC):
    """Abstract interface for a MuZero game environment.

    Subclasses must implement all abstract methods to define game rules,
    state transitions, observation encoding, and MCTS training target generation.
    """

    @abstractmethod
    def terminal(self) -> bool:
        """Check whether the game has reached a terminal state.

        Returns:
            True if the game is over, False otherwise.
        """

    @abstractmethod
    def legal_actions(self) -> List[Action]:
        """Get all legal actions available in the current state.

        Returns:
            A list of legal action objects for the current game state.
        """

    @abstractmethod
    def apply(
        self,
        action: Action,
        player: Optional[Union[Player, int]] = None,
    ) -> float:
        """Apply an action to advance the game state.

        Executes the environment transition for ``action``, updates the action
        history, and records the scalar reward obtained.

        Args:
            action: The action to execute in the current state.
            player: Optional player (or player ID) whose action is applied.

        Returns:
            The reward clamped between ``0.0`` and ``1.0``.
        """

    @abstractmethod
    def store_search_statistics(self, root: Node) -> None:
        """Record MCTS search statistics for the current state.

        Stores the normalized child visit counts (policy target) and the root
        node value estimate from MCTS for later target generation.

        Args:
            root: The root ``Node`` of the completed MCTS search tree.
        """

    @abstractmethod
    def make_image(
        self,
        state_index: int,
        player: Optional[Union[Player, int]] = None,
    ) -> torch.Tensor:
        """Build the observation tensor for a given state in the game history.

        Args:
            state_index: Index into the game history (supports negative indexing,
                e.g. ``-1`` for the latest state).
            player: Optional player (or player ID) whose perspective should be
                used to encode the observation.

        Returns:
            Observation tensor representing the state (typically shape ``(C, H, W)``).
        """

    @abstractmethod
    def make_target(
        self,
        state_index: int,
        num_unroll_steps: int,
        td_steps: int,
        to_play: Player,
    ) -> List[Tuple[float, Optional[float], List[float]]]:
        """Generate MuZero training targets starting from a given state index.

        Computes bootstrapped n-step value targets, observed rewards, and MCTS
        policy distributions across ``num_unroll_steps + 1`` steps.

        Args:
            state_index: Starting index in the game history.
            num_unroll_steps: Number of future steps to unroll during training.
            td_steps: Number of temporal-difference steps before bootstrapping.
            to_play: The player to move at ``state_index``.

        Returns:
            A list of ``(value, reward, policy)`` tuples for each unroll step,
            where ``reward`` may be ``None`` at the initial step.
        """

    @abstractmethod
    def to_play(self) -> Player:
        """Get the player whose turn it is to act.

        Returns:
            The ``Player`` to move in the current state.
        """

    @abstractmethod
    def action_history(self) -> ActionHistory:
        """Get the history of actions taken so far in the game.

        Returns:
            An ``ActionHistory`` object containing the sequence of actions played.
        """
    @property
    @abstractmethod
    def history(self) -> List[Action]:
        """Get the list of actions taken so far in the game."""

    @abstractmethod
    def action_size(self)->int:
         """Get the action_size of the game
        
                Returns:
                    ``Integer`` value of action size.
            """