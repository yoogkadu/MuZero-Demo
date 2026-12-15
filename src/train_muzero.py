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
    """Initialize MuZero networks, scheduler, and run parallel self-play + training."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    representation_fn = RepresentationFunction(inputChannels=6, hiddenChannels=64, numFrames=2).to(device)
    dynamic_fn = DynamicFunction(hiddenChannels=64, actionSize=3).to(device)
    prediction_fn = PredictionFunction(hiddenChannels=64, actionSize=3).to(device)

    params = (
        list(representation_fn.parameters())
        + list(dynamic_fn.parameters())
        + list(prediction_fn.parameters())
    )
    optimizer = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(Arguments.num_iteration.value, 1),
        eta_min=1e-5,
    )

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
    trainer.learn(checkpoint_dir="src/checkpoint")


if __name__ == "__main__":
    main()
