import argparse

import torch

from EnumClass import Arguments
from game import TwoPlayerSnakeGame
from model.mctsmodel import MuZeroParallel
from model.networks import (
    DynamicFunction,
    PredictionFunction,
    RepresentationFunction,
)


def main() -> None:
    """Initialize MuZero networks, scheduler, and run multicore or single-process training."""
    parser = argparse.ArgumentParser(description="Train MuZero on TwoPlayerSnakeGame")
    parser.add_argument(
        "--single-core",
        action="store_true",
        help="Disable multicore workers and use single-process MuZeroParallel",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of CPU self-play worker processes (default: auto)",
    )
    parser.add_argument(
        "--games-per-worker",
        type=int,
        default=None,
        help="Concurrent games per CPU worker (default: auto)",
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=512,
        help="GPU training batch size (default: 512)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Directory to save model checkpoints (default: src/checkpoint_multicore for multicore, src/checkpoint for --single-core)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start training from scratch instead of resuming from the latest checkpoint",
    )
    parser.add_argument(
        "--reset-lr",
        action="store_true",
        help="When resuming from a checkpoint, skip loading saved scheduler state and reset LR to the configured scheduler base_lrs",
    )
    args = parser.parse_args()

    checkpoint_dir = args.checkpoint_dir or (
        "src/checkpoint" if args.single_core else "src/checkpoint_multicore"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    representation_fn = RepresentationFunction(
        inputChannels=6, hiddenChannels=64, numFrames=2
    ).to(device)
    dynamic_fn = DynamicFunction(hiddenChannels=64, actionSize=3).to(device)
    prediction_fn = PredictionFunction(hiddenChannels=64, actionSize=3).to(device)

    params = (
        list(representation_fn.parameters())
        + list(dynamic_fn.parameters())
        + list(prediction_fn.parameters())
    )
    optimizer = torch.optim.Adam(params, lr=2.5e-5, weight_decay=1e-4)
    # In MuZeroParallel.__init__:
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
    optimizer,
    milestones=[120, 240],  # relative to THIS run (fires at global iter ~230 and ~350)
    gamma=0.3,              # 3e-4 -> 9e-5 -> 2.7e-5
        )

    if args.single_core:
        trainer = MuZeroParallel(
            representationFunction=representation_fn,
            dynamicFunction=dynamic_fn,
            predictionFunction=prediction_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            game=TwoPlayerSnakeGame,
            actionSize=3,
            device=device,
        )
    else:
        from model.muzero_multicore import MuZeroMultiCore

        trainer = MuZeroMultiCore(
            representationFunction=representation_fn,
            dynamicFunction=dynamic_fn,
            predictionFunction=prediction_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            game=TwoPlayerSnakeGame,
            actionSize=3,
            device=device,
            num_workers=args.workers,
            games_per_worker=args.games_per_worker,
            train_batch_size=args.train_batch_size,
        )

    trainer.learn(
        checkpoint_dir=checkpoint_dir,
        resume=not args.no_resume,
        reset_lr=args.reset_lr,
    )


if __name__ == "__main__":
    main()
