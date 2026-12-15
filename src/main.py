import argparse

import numpy as np
import pygame

from EnumClass import Colors, Flags, Objects
from controller import (
    AiSnakeController,
    FruitsManager,
    KEY_TO_DIRECTION,
    OPPOSITE_DIRECTION,
    PlayerSnakeController,
    SPACESIZE,
    get_latest_model_path,
)
from game import TwoPlayerSnakeGame
from model import Arena
from model.mctsmodel import MuZero
from model.networks import (
    DynamicFunction,
    PredictionFunction,
    RepresentationFunction,
)
from view import View

# Game hyperparameters
ARENA_WIDTH = 16
ARENA_HEIGHT = 16
CELL_SIZE = SPACESIZE
HUD_HEIGHT = 100
FPS = 60
TICK_SPEED = 10.0
MAX_DT = 0.25
MODEL_DIR = "checkpoints"


def run_single_player(
    width: int = ARENA_WIDTH,
    height: int = ARENA_HEIGHT,
    space_size: int = CELL_SIZE,
    fps: int = FPS,
    tick_speed: float = TICK_SPEED,
):
    """Run Snake in single-player mode with decoupled render FPS and logic tick speed."""
    if tick_speed <= 0:
        raise ValueError("tick_speed must be positive")

    pygame.init()
    arena = Arena(width=width, height=height)
    clock = pygame.time.Clock()
    view = View(
        width=width * space_size,
        height=height * space_size + HUD_HEIGHT,
        title="Snake - Single Player",
    )

    player = PlayerSnakeController(
        arena,
        x=width // 2,
        y=height // 2,
        id=Objects.SNAKEPLAYER.value,
        headColor=Colors.BLUE1.value,
        bodyColor=Colors.BLUE2.value,
    )
    fruits_manager = FruitsManager(arena)

    tick_interval = 1.0 / tick_speed
    accumulator = 0.0

    while True:
        dt = min(clock.tick(fps) / 1000.0, MAX_DT)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            player.handle_event(event)

        accumulator += dt
        while accumulator >= tick_interval:
            accumulator -= tick_interval
            flag = player.step(arena)
            if flag and flag != Flags.HitItselfOrBorder:
                points = fruits_manager.manage_fruit_eating(flag, arena)
                if points:
                    player.snake.update_score(points)

        view.run(
            arena.getMatrix(),
            {"Player": player.snake.score},
            {"High Score": player.snake.high_score},
        )


def run_with_ai(
    width: int = ARENA_WIDTH,
    height: int = ARENA_HEIGHT,
    space_size: int = CELL_SIZE,
    model_dir: str = MODEL_DIR,
    fps: int = FPS,
    tick_speed: float = TICK_SPEED,
):
    """Run Snake with a human player competing against the AI with decoupled FPS and tick speed."""
    if tick_speed <= 0:
        raise ValueError("tick_speed must be positive")
    import torch

    try:
        from ai import ResNet, encoding_fn, SnakeGame as RLGameWrapper
    except ImportError:
        print("Error: Could not import 'ai.py'. Ensure it is in the src directory.")
        return

    pygame.init()
    arena = Arena(width=width, height=height)
    clock = pygame.time.Clock()
    view = View(
        width=width * space_size,
        height=height * space_size + HUD_HEIGHT,
        title="Human vs AI Snake",
    )

    human_player = PlayerSnakeController(
        arena,
        x=10,
        y=10,
        id=Objects.SNAKEPLAYER.value,
        headColor=Colors.BLUE1.value,
        bodyColor=Colors.BLUE2.value,
    )
    ai_player = AiSnakeController(
        arena,
        x=5,
        y=5,
        id=Objects.SNAKEAI.value,
        headColor=Colors.GREEN.value,
        bodyColor=Colors.BLUE2.value,
    )
    fruits_manager = FruitsManager(arena)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_game = RLGameWrapper(height, width)
    model = ResNet(dummy_game, 12, 4, 64).to(device)

    model_path = get_latest_model_path(model_dir)
    if model_path:
        print(f"Loading AI model from: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("No model found! AI will play randomly.")
    model.eval()

    tick_interval = 1.0 / tick_speed
    accumulator = 0.0

    while True:
        dt = min(clock.tick(fps) / 1000.0, MAX_DT)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            human_player.handle_event(event)

        accumulator += dt
        while accumulator >= tick_interval:
            accumulator -= tick_interval
            flag_human = human_player.step(arena)

            state = arena.getMatrix()
            encoded = encoding_fn(state)
            tensor_state = torch.tensor(encoded).float().unsqueeze(0).to(device)
            with torch.no_grad():
                policy, _ = model(tensor_state)
                probs = torch.softmax(policy, dim=1).cpu().numpy()[0]
                action = int(np.argmax(probs))
            flag_ai = ai_player.timeIndependentUpdate(arena, action)

            for flag, player in ((flag_human, human_player), (flag_ai, ai_player)):
                if flag and flag != Flags.HitItselfOrBorder:
                    points = fruits_manager.manage_fruit_eating(flag, arena)
                    if points:
                        player.snake.update_score(points)

        view.run(
            arena.getMatrix(),
            {"AI": ai_player.snake.score, "Human": human_player.snake.score},
            {"AI Best": ai_player.snake.high_score, "Human Best": human_player.snake.high_score},
        )


def run_with_muzero(
    width: int = ARENA_WIDTH,
    height: int = ARENA_HEIGHT,
    space_size: int = CELL_SIZE,
    checkpoint_dir: str = "src/checkpoint",
    fps: int = FPS,
    tick_speed: float = TICK_SPEED,
):
    """Run Human vs MuZero Snake using TwoPlayerSnakeGame, MuZero (MCTS), and View."""
    if tick_speed <= 0:
        raise ValueError("tick_speed must be positive")
    import torch

    pygame.init()
    clock = pygame.time.Clock()
    view = View(
        width=width * space_size,
        height=height * space_size + HUD_HEIGHT,
        title="Human vs MuZero Snake",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rep_fn = RepresentationFunction(inputChannels=6, hiddenChannels=64, numFrames=2).to(device)
    dyn_fn = DynamicFunction(hiddenChannels=64, actionSize=3).to(device)
    pred_fn = PredictionFunction(hiddenChannels=64, actionSize=3).to(device)
    muzero_agent = MuZero(
        representationFunction=rep_fn,
        dynamicFunction=dyn_fn,
        predictionFunction=pred_fn,
        actionSize=3,
        device=device,
    )

    model_path = get_latest_model_path(checkpoint_dir)
    if model_path:
        print(f"Loading latest MuZero checkpoint: {model_path}")
        muzero_agent.load_checkpoint(model_path)
    else:
        print(f"No checkpoint found in '{checkpoint_dir}'. MuZero will play with initial weights.")
        rep_fn.eval()
        dyn_fn.eval()
        pred_fn.eval()

    game = TwoPlayerSnakeGame(width=width, height=height)
    pending_direction = game.human_snake.direction
    human_best = 0
    ai_best = 0

    tick_interval = 1.0 / tick_speed
    accumulator = 0.0

    while True:
        dt = min(clock.tick(fps) / 1000.0, MAX_DT)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN and event.key in KEY_TO_DIRECTION:
                new_dir = KEY_TO_DIRECTION[event.key]
                if OPPOSITE_DIRECTION.get(game.human_snake.direction) != new_dir:
                    pending_direction = new_dir

        accumulator += dt
        while accumulator >= tick_interval:
            accumulator -= tick_interval

            # Player 0 (Human) move
            human_action = game.direction_to_action(pending_direction)
            game.apply(human_action, player=0)

            # Player 1 (MuZero AI) move if game is still active
            if not game.terminal():
                ai_action = muzero_agent.select_action(game, player=1, temperature=0.0)
                game.apply(ai_action, player=1)

            human_best = max(human_best, game.human_snake.score)
            ai_best = max(ai_best, game.ai_snake.score)

            if game.terminal():
                game = TwoPlayerSnakeGame(width=width, height=height)
                pending_direction = game.human_snake.direction

        view.run(
            game.arena.getMatrix(),
            {"AI": game.ai_snake.score, "Human": game.human_snake.score},
            {"AI Best": ai_best, "Human Best": human_best},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Snake MuZero Launcher")
    parser.add_argument(
        "--mode",
        choices=["muzero", "single", "ai"],
        default="muzero",
        help="Game mode to launch (default: muzero)",
    )
    args = parser.parse_args()
    if args.mode == "single":
        run_single_player()
    elif args.mode == "ai":
        run_with_ai()
    else:
        run_with_muzero()