import os
import tempfile
import unittest
from collections import deque
from unittest.mock import patch

import numpy as np
import torch

from EnumClass import Arguments, Objects
from game import Action, TwoPlayerSnakeGame
from model.mctsmodel import (
    MCTS,
    MCTSParallel,
    MuZero,
    MuZeroParallel,
    SPG,
    select_action_from_probs,
)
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

    def test_arguments_and_lr_schedule_values(self) -> None:
        self.assertEqual(Arguments.num_unroll_steps.value, 5)
        self.assertEqual(Arguments.td_steps.value, 10)
        self.assertEqual(Arguments.replay_buffer_size.value, 3000)
        self.assertEqual(Arguments.num_training_batches.value, 250)
        self.assertIsInstance(self.trainer.replay_buffer, deque)
        self.assertEqual(self.trainer.replay_buffer.maxlen, 3000)
        # Verify scheduler does not collapse LR to 1e-5 by iteration 30
        for _ in range(30):
            self.trainer.scheduler.step()
        self.assertGreater(self.optimizer.param_groups[0]["lr"], 5e-4)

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

        # Verify explicit player=1 propagates to root.to_play even when game.to_play().id == 0
        from model.mctsmodel import Node
        captured_to_play = []
        orig_expand = Node.expand_node
        def spy_expand(node_self, policy):
            if node_self.parent is None:
                captured_to_play.append(node_self.to_play)
            return orig_expand(node_self, policy)

        with patch.object(Node, "expand_node", spy_expand):
            agent.mcts.search(game, player=1, num_searches=1)
        self.assertEqual(captured_to_play, [1])

    def test_learn_single_checkpoint_resume_and_replay_buffer(self) -> None:
        initial_lr = self.optimizer.param_groups[0]["lr"]
        with tempfile.TemporaryDirectory() as tmpdir, (
            patch.object(Arguments.num_parallel_games, "_value_", 2)
        ), (
            patch.object(Arguments.num_searches, "_value_", 2)
        ), (
            patch.object(Arguments.num_selfPlay_iterations, "_value_", 2)
        ), (
            patch.object(Arguments.num_training_batches, "_value_", 2)
        ), (
            patch.object(Arguments.batch_size, "_value_", 4)
        ):
            # Phase 1: run 1 iteration -> creates latest checkpoint + replay buffer
            with patch.object(Arguments.num_iteration, "_value_", 1):
                self.trainer.learn(checkpoint_dir=tmpdir, resume=True)

            self.assertEqual(
                sorted(os.listdir(tmpdir)),
                [
                    "model_latest_TwoPlayerSnakeGame.pt",
                    "replay_buffer_latest_TwoPlayerSnakeGame.pkl",
                ],
            )
            model_ckpt = os.path.join(tmpdir, "model_latest_TwoPlayerSnakeGame.pt")
            ckpt_1 = torch.load(model_ckpt, map_location="cpu")
            self.assertEqual(ckpt_1["iteration"], 0)
            self.assertEqual(len(self.trainer.replay_buffer), 2)

            # Phase 2: resume with a fresh trainer up to 2 iterations -> keeps older games in buffer
            rep2 = RepresentationFunction(inputChannels=6, hiddenChannels=64, numFrames=2).to(self.device)
            dyn2 = DynamicFunction(hiddenChannels=64, actionSize=3).to(self.device)
            pred2 = PredictionFunction(hiddenChannels=64, actionSize=3).to(self.device)
            opt2 = torch.optim.Adam(
                list(rep2.parameters()) + list(dyn2.parameters()) + list(pred2.parameters()),
                lr=1e-3,
            )
            trainer2 = MuZeroParallel(
                representationFunction=rep2,
                dynamicFunction=dyn2,
                predictionFunction=pred2,
                optimizer=opt2,
                game=TwoPlayerSnakeGame,
                actionSize=3,
                device=self.device,
            )
            with patch.object(Arguments.num_iteration, "_value_", 2), patch.object(
                trainer2,
                "load_latest_checkpoint",
                wraps=trainer2.load_latest_checkpoint,
            ) as spy_load:
                # Simulate checkpoint_dir passed at __init__ and learn(resume=True) called after
                trainer2.checkpoint_dir = tmpdir
                trainer2._resumed_iteration = trainer2.load_latest_checkpoint(
                    tmpdir, preferred_name="model_latest_TwoPlayerSnakeGame.pt"
                )
                trainer2._loaded_checkpoint_dir = os.path.abspath(tmpdir)
                trainer2.learn(resume=True)
                self.assertEqual(spy_load.call_count, 1)

            self.assertEqual(
                sorted(os.listdir(tmpdir)),
                [
                    "model_latest_TwoPlayerSnakeGame.pt",
                    "replay_buffer_latest_TwoPlayerSnakeGame.pkl",
                ],
            )
            ckpt_2 = torch.load(model_ckpt, map_location="cpu")
            self.assertEqual(ckpt_2["iteration"], 1)
            self.assertEqual(len(trainer2.replay_buffer), 4)
            self.assertLess(opt2.param_groups[0]["lr"], initial_lr)
            self.assertGreater(opt2.param_groups[0]["lr"], 5e-4)

            # MuZeroParallel resumes from checkpoint_dir and runs batched inference
            rep3 = RepresentationFunction(inputChannels=6, hiddenChannels=64, numFrames=2).to(self.device)
            dyn3 = DynamicFunction(hiddenChannels=64, actionSize=3).to(self.device)
            pred3 = PredictionFunction(hiddenChannels=64, actionSize=3).to(self.device)
            opt3 = torch.optim.Adam(
                list(rep3.parameters()) + list(dyn3.parameters()) + list(pred3.parameters()),
                lr=1e-3,
            )
            muzero_infer = MuZeroParallel(
                rep3,
                dyn3,
                pred3,
                optimizer=opt3,
                game=TwoPlayerSnakeGame,
                actionSize=3,
                device=self.device,
                checkpoint_dir=tmpdir,
            )
            actions = muzero_infer.infer([SPG(TwoPlayerSnakeGame) for _ in range(2)], num_searches=2)
            self.assertEqual(len(actions), 2)
            for a in actions:
                self.assertIn(a.index, (0, 1, 2))

            # Single-game MuZero also loads latest checkpoint
            player_agent = MuZero(self.rep, self.dyn, self.pred, actionSize=3, device=self.device)
            loaded = player_agent.load_latest_checkpoint(tmpdir)
            self.assertEqual(loaded, model_ckpt)
            action = player_agent.select_action(TwoPlayerSnakeGame(), player=1, temperature=0.0)
            self.assertIn(action.index, (0, 1, 2))

    def test_checkpoint_scheduler_mismatch_resets_lr_and_matching_restores(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "model_latest_TwoPlayerSnakeGame.pt")

            # Save a checkpoint with CosineAnnealingLR and a decayed optimizer LR
            old_params = (
                list(self.rep.parameters())
                + list(self.dyn.parameters())
                + list(self.pred.parameters())
            )
            old_opt = torch.optim.Adam(old_params, lr=1e-3)
            old_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                old_opt, T_max=10, eta_min=1e-5
            )
            old_opt.step()
            old_sched.step()
            old_sched.step()
            self.assertLess(old_opt.param_groups[0]["lr"], 1e-3)

            torch.save(
                {
                    "iteration": 1,
                    "representation": self.rep.state_dict(),
                    "dynamics": self.dyn.state_dict(),
                    "prediction": self.pred.state_dict(),
                    "optimizer": old_opt.state_dict(),
                    "scheduler": old_sched.state_dict(),
                },
                ckpt_path,
            )

            # Loading into MultiStepLR must ignore CosineAnnealingLR state and reset LR to base_lrs
            rep_ms = RepresentationFunction(inputChannels=6, hiddenChannels=64, numFrames=2).to(self.device)
            dyn_ms = DynamicFunction(hiddenChannels=64, actionSize=3).to(self.device)
            pred_ms = PredictionFunction(hiddenChannels=64, actionSize=3).to(self.device)
            opt_ms = torch.optim.Adam(
                list(rep_ms.parameters()) + list(dyn_ms.parameters()) + list(pred_ms.parameters()),
                lr=1e-3,
            )
            sched_ms = torch.optim.lr_scheduler.MultiStepLR(
                opt_ms, milestones=[90, 140], gamma=0.3
            )
            trainer_ms = MuZeroParallel(
                representationFunction=rep_ms,
                dynamicFunction=dyn_ms,
                predictionFunction=pred_ms,
                optimizer=opt_ms,
                scheduler=sched_ms,
                game=TwoPlayerSnakeGame,
                actionSize=3,
                device=self.device,
            )
            next_iter = trainer_ms.load_latest_checkpoint(tmpdir)
            self.assertEqual(next_iter, 2)
            self.assertAlmostEqual(opt_ms.param_groups[0]["lr"], 1e-3)
            self.assertNotIn("T_max", sched_ms.state_dict())
            self.assertIn("milestones", sched_ms.state_dict())
            self.assertEqual(sched_ms.last_epoch, 0)

            # Saving and loading with matching MultiStepLR restores scheduler state
            opt_ms.step()
            sched_ms_milestones = torch.optim.lr_scheduler.MultiStepLR(
                opt_ms, milestones=[1], gamma=0.3
            )
            sched_ms_milestones.step()
            self.assertAlmostEqual(opt_ms.param_groups[0]["lr"], 3e-4)
            torch.save(
                {
                    "iteration": 2,
                    "representation": rep_ms.state_dict(),
                    "dynamics": dyn_ms.state_dict(),
                    "prediction": pred_ms.state_dict(),
                    "optimizer": opt_ms.state_dict(),
                    "scheduler": sched_ms_milestones.state_dict(),
                },
                ckpt_path,
            )

            rep_ms2 = RepresentationFunction(inputChannels=6, hiddenChannels=64, numFrames=2).to(self.device)
            dyn_ms2 = DynamicFunction(hiddenChannels=64, actionSize=3).to(self.device)
            pred_ms2 = PredictionFunction(hiddenChannels=64, actionSize=3).to(self.device)
            opt_ms2 = torch.optim.Adam(
                list(rep_ms2.parameters()) + list(dyn_ms2.parameters()) + list(pred_ms2.parameters()),
                lr=1e-3,
            )
            sched_ms2 = torch.optim.lr_scheduler.MultiStepLR(
                opt_ms2, milestones=[1], gamma=0.3
            )
            trainer_ms2 = MuZeroParallel(
                representationFunction=rep_ms2,
                dynamicFunction=dyn_ms2,
                predictionFunction=pred_ms2,
                optimizer=opt_ms2,
                scheduler=sched_ms2,
                game=TwoPlayerSnakeGame,
                actionSize=3,
                device=self.device,
            )
            next_iter2 = trainer_ms2.load_latest_checkpoint(tmpdir)
            self.assertEqual(next_iter2, 3)
            self.assertEqual(sched_ms2.last_epoch, 1)
            self.assertAlmostEqual(opt_ms2.param_groups[0]["lr"], 3e-4)

    def test_dynamic_temperature_selection(self) -> None:
        action_probs = np.array([0.6, 0.4, 0.0], dtype=np.float32)

        # Greedy when temperature <= 0.0 before move 30
        self.assertEqual(
            select_action_from_probs(action_probs, 3, temperature=0.0, history_length=5),
            0,
        )

        # Before move 30: uses provided temperature (1.0)
        captured_probs = []

        def fake_choice(size, p):
            captured_probs.append(p.copy())
            return 0

        with patch("model.mctsmodel.np.random.choice", side_effect=fake_choice):
            select_action_from_probs(action_probs, 3, temperature=1.0, history_length=29)
            select_action_from_probs(action_probs, 3, temperature=1.0, history_length=30)

        self.assertAlmostEqual(captured_probs[0][0], 0.6, places=5)
        self.assertAlmostEqual(captured_probs[0][1], 0.4, places=5)
        # After move 30: uses temperature 0.15, sharpening [0.6, 0.4, 0.0]^(1/0.15)
        expected_p0 = (0.6 ** (1.0 / 0.15)) / ((0.6 ** (1.0 / 0.15)) + (0.4 ** (1.0 / 0.15)))
        self.assertAlmostEqual(captured_probs[1][0], expected_p0, places=5)
        self.assertGreater(captured_probs[1][0], 0.9)

        # Verify MuZeroParallel.selfPlay passes history_length to select_action_from_probs
        observed_lengths = []
        orig_select = select_action_from_probs

        def spy_select(*args, **kwargs):
            observed_lengths.append(kwargs["history_length"])
            return orig_select(*args, **kwargs)

        with patch.object(Arguments.num_parallel_games, "_value_", 1), (
            patch.object(Arguments.num_searches, "_value_", 2)
        ), (
            patch.object(Arguments.max_moves, "_value_", 35)
        ), (
            patch("model.mctsmodel.select_action_from_probs", side_effect=spy_select)
        ):
            games = self.trainer.selfPlay()

        self.assertEqual(len(games), 1)
        self.assertEqual(observed_lengths, list(range(len(games[0].history))))

    def test_reset_lr_flag_skips_matching_scheduler_and_resets_lr(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "model_latest_TwoPlayerSnakeGame.pt")

            old_params = (
                list(self.rep.parameters())
                + list(self.dyn.parameters())
                + list(self.pred.parameters())
            )
            old_opt = torch.optim.Adam(old_params, lr=5e-4)
            old_sched = torch.optim.lr_scheduler.MultiStepLR(
                old_opt, milestones=[1, 60], gamma=0.3
            )
            for _ in range(110):
                old_opt.step()
                old_sched.step()
            self.assertAlmostEqual(old_opt.param_groups[0]["lr"], 4.5e-5)

            torch.save(
                {
                    "iteration": 109,
                    "representation": self.rep.state_dict(),
                    "dynamics": self.dyn.state_dict(),
                    "prediction": self.pred.state_dict(),
                    "optimizer": old_opt.state_dict(),
                    "scheduler": old_sched.state_dict(),
                },
                ckpt_path,
            )

            rep_new = RepresentationFunction(inputChannels=6, hiddenChannels=64, numFrames=2).to(self.device)
            dyn_new = DynamicFunction(hiddenChannels=64, actionSize=3).to(self.device)
            pred_new = PredictionFunction(hiddenChannels=64, actionSize=3).to(self.device)
            opt_new = torch.optim.Adam(
                list(rep_new.parameters()) + list(dyn_new.parameters()) + list(pred_new.parameters()),
                lr=3e-4,
            )
            sched_new = torch.optim.lr_scheduler.MultiStepLR(
                opt_new, milestones=[120, 240], gamma=0.3
            )
            trainer_new = MuZeroParallel(
                representationFunction=rep_new,
                dynamicFunction=dyn_new,
                predictionFunction=pred_new,
                optimizer=opt_new,
                scheduler=sched_new,
                game=TwoPlayerSnakeGame,
                actionSize=3,
                device=self.device,
            )
            next_iter = trainer_new.load_latest_checkpoint(tmpdir, reset_lr=True)
            self.assertEqual(next_iter, 110)
            self.assertAlmostEqual(opt_new.param_groups[0]["lr"], 3e-4)
            self.assertEqual(sched_new.last_epoch, 0)
            self.assertEqual(dict(sched_new.milestones), {120: 1, 240: 1})

    def test_two_player_snakes_start_with_one_body_segment(self) -> None:
        game = TwoPlayerSnakeGame(width=16, height=16)
        self.assertEqual(len(game.human_snake.body), 2)
        self.assertEqual(len(game.ai_snake.body), 2)

        matrix = game.arena.getMatrix()
        self.assertEqual(int((matrix == Objects.SNAKEPLAYER_HEAD.value).sum()), 1)
        self.assertEqual(int((matrix == Objects.SNAKEPLAYER.value).sum()), 1)
        self.assertEqual(int((matrix == Objects.SNAKEAI_HEAD.value).sum()), 1)
        self.assertEqual(int((matrix == Objects.SNAKEAI.value).sum()), 1)

        # Tail is directly behind each head (x - 1, y) for Direction.RIGHT
        self.assertEqual(game.human_snake.body[1][0].x, game.human_snake.head.x - 1)
        self.assertEqual(game.human_snake.body[1][0].y, game.human_snake.head.y)
        self.assertEqual(game.ai_snake.body[1][0].x, game.ai_snake.head.x - 1)
        self.assertEqual(game.ai_snake.body[1][0].y, game.ai_snake.head.y)

        # Resetting a snake also preserves initial length 2
        game.ai_snake.reset(game.arena)
        self.assertEqual(len(game.ai_snake.body), 2)
        matrix_after_reset = game.arena.getMatrix()
        self.assertEqual(int((matrix_after_reset == Objects.SNAKEAI_HEAD.value).sum()), 1)
        self.assertEqual(int((matrix_after_reset == Objects.SNAKEAI.value).sum()), 1)

    def test_corrupted_replay_buffer_and_atomic_save(self) -> None:
        import pickle

        with tempfile.TemporaryDirectory() as tmpdir:
            buf_path = os.path.join(tmpdir, "replay_buffer_latest_TwoPlayerSnakeGame.pkl")

            # Empty (0-byte) file should not raise EOFError
            with open(buf_path, "wb"):
                pass
            self.trainer.replay_buffer.append(TwoPlayerSnakeGame())
            self.trainer._load_replay_buffer(buf_path)
            self.assertEqual(len(self.trainer.replay_buffer), 0)

            # Truncated pickle file should not raise EOFError
            payload = pickle.dumps([TwoPlayerSnakeGame()])
            with open(buf_path, "wb") as f:
                f.write(payload[:-5])
            self.trainer._load_replay_buffer(buf_path)
            self.assertEqual(len(self.trainer.replay_buffer), 0)

            # Valid save followed by failed save keeps previous valid file intact
            self.trainer.replay_buffer.append(TwoPlayerSnakeGame())
            self.trainer._save_replay_buffer(buf_path)
            self.assertEqual(os.listdir(tmpdir), ["replay_buffer_latest_TwoPlayerSnakeGame.pkl"])

            with patch("model.mctsmodel.pickle.dump", side_effect=RuntimeError("disk full")):
                with self.assertRaises(RuntimeError):
                    self.trainer._save_replay_buffer(buf_path)

            self.assertEqual(os.listdir(tmpdir), ["replay_buffer_latest_TwoPlayerSnakeGame.pkl"])
            self.trainer.replay_buffer.clear()
            self.trainer._load_replay_buffer(buf_path)
            self.assertEqual(len(self.trainer.replay_buffer), 1)


if __name__ == "__main__":
    unittest.main()
