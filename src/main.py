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
from model.mctsmodel import MuZero, find_latest_checkpoint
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
# MuZero checkpoint directories (change ACTIVE_CHECKPOINT_DIR to switch directories)
CHECKPOINT_DIR = "src/checkpoint"
MULTICORE_CHECKPOINT_DIR = "src/checkpoint_multicore"
PLAYABLE_CHECKPOINT_DIR = "src/playable_checkpoint"
ACTIVE_CHECKPOINT_DIR = PLAYABLE_CHECKPOINT_DIR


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
            score_colors={"Player": player.snake.bodycolor},
            high_score_colors={"High Score": player.snake.bodycolor},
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
        headColor=Colors.BRIGHT_RED.value,
        bodyColor=Colors.DARK_RED.value,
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
            score_colors={
                "AI": ai_player.snake.headcolor,
                "Human": human_player.snake.bodycolor,
            },
            high_score_colors={
                "AI Best": ai_player.snake.headcolor,
                "Human Best": human_player.snake.bodycolor,
            },
            gradient_snakes=[
                (ai_player.snake, ai_player.snake.headcolor, ai_player.snake.bodycolor)
            ],
        )


def _reset_dead_snakes(
    game: TwoPlayerSnakeGame,
    pending_direction,
):
    """Reset any dead snake without restarting the whole game and refresh the latest frame."""
    changed = False
    if not game.human_snake.alive:
        game.human_snake.reset(game.arena)
        pending_direction = game.human_snake.direction
        changed = True
    if not game.ai_snake.alive:
        game.ai_snake.reset(game.arena)
        changed = True
    if changed and game.observations:
        game.observations[-1] = game.arena.getMatrix()
    return pending_direction


def run_with_muzero(
    width: int = ARENA_WIDTH,
    height: int = ARENA_HEIGHT,
    space_size: int = CELL_SIZE,
    checkpoint_dir: str = ACTIVE_CHECKPOINT_DIR,
    fps: int = FPS,
    tick_speed: float = TICK_SPEED,
    num_searches: int = 30,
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
    preferred_name = (
        "multicore_model_latest_TwoPlayerSnakeGame.pt"
        if "multicore" in checkpoint_dir
        else "model_latest_TwoPlayerSnakeGame.pt"
    )
    model_path = find_latest_checkpoint(checkpoint_dir, preferred_name=preferred_name)

    num_frames = 2
    num_channels = 6
    if model_path:
        ckpt_peek = torch.load(model_path, map_location="cpu")
        in_conv_channels = ckpt_peek["representation"]["seqFlow.0.weight"].shape[1]
        num_channels = max(1, in_conv_channels // num_frames)

    rep_fn = RepresentationFunction(
        inputChannels=num_channels, hiddenChannels=64, numFrames=num_frames
    ).to(device)
    dyn_fn = DynamicFunction(hiddenChannels=64, actionSize=3).to(device)
    pred_fn = PredictionFunction(hiddenChannels=64, actionSize=3).to(device)
    muzero_agent = MuZero(
        representationFunction=rep_fn,
        dynamicFunction=dyn_fn,
        predictionFunction=pred_fn,
        actionSize=3,
        device=device,
    )

    loaded_path = muzero_agent.load_latest_checkpoint(
        checkpoint_dir, preferred_name=preferred_name
    )
    if loaded_path:
        print(f"Loading latest MuZero checkpoint: {loaded_path}")
    else:
        print(f"No checkpoint found in '{checkpoint_dir}'. MuZero will play with initial weights.")
        rep_fn.eval()
        dyn_fn.eval()
        pred_fn.eval()

    game = TwoPlayerSnakeGame(
        width=width,
        height=height,
        num_frames=num_frames,
        num_channels=num_channels,
        max_moves=0,
    )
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
        if accumulator >= tick_interval:
            accumulator = 0.0  # Prevent spiral-of-death back-to-back MCTS ticks

            # Player 0 (Human) move
            human_action = game.direction_to_action(pending_direction, player=0)
            game.apply(human_action, player=0)
            human_best = max(human_best, game.human_snake.score)
            pending_direction = _reset_dead_snakes(game, pending_direction)

            # Player 1 (MuZero AI) move
            ai_action = muzero_agent.select_action(
                game, player=1, temperature=0.0, num_searches=num_searches
            )
            game.apply(ai_action, player=1)
            ai_best = max(ai_best, game.ai_snake.score)
            pending_direction = _reset_dead_snakes(game, pending_direction)

            # Bound long-session memory while preserving even history parity
            if len(game.history) >= 200:
                del game.history[:-2]
                del game.rewards[:-2]
                del game.observations[:-4]

        view.run(
            game.arena.getMatrix(),
            {"AI": game.ai_snake.score, "Human": game.human_snake.score},
            {"AI Best": ai_best, "Human Best": human_best},
            score_colors={
                "AI": game.ai_snake.headcolor,
                "Human": game.human_snake.bodycolor,
            },
            high_score_colors={
                "AI Best": game.ai_snake.headcolor,
                "Human Best": game.human_snake.bodycolor,
            },
            gradient_snakes=[
                (game.ai_snake, game.ai_snake.headcolor, game.ai_snake.bodycolor)
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Snake MuZero Launcher")
    parser.add_argument(
        "--mode",
        choices=["muzero", "single", "ai"],
        default="muzero",
        help="Game mode to launch (default: muzero)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=ACTIVE_CHECKPOINT_DIR,
        help=f"Directory containing MuZero checkpoints (default: {ACTIVE_CHECKPOINT_DIR})",
    )
    parser.add_argument(
        "--searches",
        type=int,
        default=30,
        help="MCTS simulations per AI move in muzero mode (default: 30)",
    )
    args = parser.parse_args()
    if args.mode == "single":
        run_single_player()
    elif args.mode == "ai":
        run_with_ai()
    else:
        run_with_muzero(
            checkpoint_dir=args.checkpoint_dir, num_searches=args.searches
        )