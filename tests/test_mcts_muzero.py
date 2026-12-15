import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from EnumClass import Arguments
from game import Action, TwoPlayerSnakeGame
from model.mctsmodel import MCTS, MCTSParallel, MuZero, MuZeroParallel, SPG
from model.networks import (
    DynamicFunction,
    PredictionFunction,
    RepresentationFunction,
)


class TestMuZeroMCTSAndTraining(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cpu")
        self.rep = RepresentationFunction(inputChannels=6, hiddenChannels=64, numFrames=2).to(self.device)
        self.dyn = DynamicFunction(hiddenChannels=64, actionSize=3).to(self.device)
        self.pred = PredictionFunction(hiddenChannels=64, actionSize=3).to(self.device)
        params = (
            list(self.rep.parameters())
            + list(self.dyn.parameters())
            + list(self.pred.parameters())
        )
        self.optimizer = torch.optim.Adam(params, lr=1e-3)
        self.trainer = MuZeroParallel(
            representationFunction=self.rep,
            dynamicFunction=self.dyn,
            predictionFunction=self.pred,
            optimizer=self.optimizer,
            game=TwoPlayerSnakeGame,
            actionSize=3,
            device=self.device,
        )

    def test_mcts_parallel_search_expands_root(self) -> None:
        mcts = MCTSParallel(self.rep, self.dyn, self.pred, actionSize=3, device=self.device)
        spgs = [SPG(TwoPlayerSnakeGame) for _ in range(2)]
        with patch.object(Arguments.num_searches, "_value_", 2):
            mcts.search(spgs)
        for spg in spgs:
            self.assertIsNotNone(spg.root)
            self.assertTrue(spg.root.is_expanded())

    def test_single_game_mcts_and_muzero_select_action(self) -> None:
        game = TwoPlayerSnakeGame()
        agent = MuZero(self.rep, self.dyn, self.pred, actionSize=3, device=self.device)
        with patch.object(Arguments.num_searches, "_value_", 3):
            action = agent.select_action(game, player=0, temperature=0.0)
        self.assertIsInstance(action, Action)
        self.assertIn(action.index, (0, 1, 2))

    def test_learn_scheduler_and_checkpoint_reload(self) -> None:
        initial_lr = self.optimizer.param_groups[0]["lr"]
        with tempfile.TemporaryDirectory() as tmpdir, (
            patch.object(Arguments.num_parallel_games, "_value_", 2)
        ), (
            patch.object(Arguments.num_searches, "_value_", 2)
        ), (
            patch.object(Arguments.num_selfPlay_iterations, "_value_", 2)
        ), (
            patch.object(Arguments.num_iteration, "_value_", 2)
        ), (
            patch.object(Arguments.num_epochs, "_value_", 1)
        ), (
            patch.object(Arguments.batch_size, "_value_", 4)
        ):
            self.trainer.learn(checkpoint_dir=tmpdir)

            model_ckpt = os.path.join(tmpdir, "model_1_TwoPlayerSnakeGame.pt")
            opt_ckpt = os.path.join(tmpdir, "optimizer_1_TwoPlayerSnakeGame.pt")
            self.assertTrue(os.path.exists(model_ckpt))
            self.assertTrue(os.path.exists(opt_ckpt))
            self.assertLess(self.optimizer.param_groups[0]["lr"], initial_lr)

            player_agent = MuZero(self.rep, self.dyn, self.pred, actionSize=3, device=self.device)
            player_agent.load_checkpoint(model_ckpt)
            game = TwoPlayerSnakeGame()
            with patch.object(Arguments.num_searches, "_value_", 2):
                action = player_agent.select_action(game, player=1, temperature=0.0)
            self.assertIn(action.index, (0, 1, 2))


if __name__ == "__main__":
    unittest.main()
