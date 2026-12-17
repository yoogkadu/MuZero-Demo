# MuZero Snake

A two-player Snake game where a human player competes against a MuZero AI agent trained via self-play and Monte Carlo Tree Search (MCTS).

## Features
- **Human vs. MuZero (`--mode muzero`, default):** Live two-player matches on a `16x16` arena using `TwoPlayerSnakeGame` and `MuZero` MCTS inference, with automatic snake respawn on collision.
- **Single-Player & Legacy AI Modes:** Play classic single-player Snake (`--mode single`) or Human vs. ResNet AI (`--mode ai`).
- **Color-Coded Rendering & HUD:** Human snake renders in blue (`BLUE1`/`BLUE2`), AI snake renders with a head-to-tail red gradient (`BRIGHT_RED` to `DARK_RED`), and HUD scores/best scores match each snake's color.
- **MuZero Training Pipeline:** Batched self-play with dynamic temperature (`0.9` for the first 30 moves, `0.15` afterward), $K$-step latent unroll training, rolling replay buffer persistence, and checkpoint resuming with `--reset-lr` support.

## Controls
- **Move:** `W` / `A` / `S` / `D` or Arrow keys
- **Stop (single-player / legacy AI):** `Esc`
- **Quit:** `Q` (in single-player / legacy AI) or close the game window

## Running the Game
```bash
PYTHONPATH=src python src/main.py
```

Optional flags:
```bash
# Choose mode: muzero (default), single, or ai
PYTHONPATH=src python src/main.py --mode muzero --checkpoint-dir src/checkpoint --searches 30
```

## Training MuZero
```bash
# Train with single-process MuZeroParallel
PYTHONPATH=src python src/train_muzero.py --single-core

# Start from scratch instead of resuming
PYTHONPATH=src python src/train_muzero.py --single-core --no-resume

# Resume weights/optimizer while resetting LR to the configured scheduler base LR
PYTHONPATH=src python src/train_muzero.py --single-core --reset-lr
```

## Running Tests
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Project Structure
- [src/main.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/main.py) — Entry point and game loops (`run_with_muzero`, `run_single_player`, `run_with_ai`)
- [src/train_muzero.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/train_muzero.py) — MuZero training CLI and scheduler setup
- [src/EnumClass.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/EnumClass.py) — Shared enums (`Direction`, `Arguments`, `Flags`, `Objects`, `Colors`)
- `src/common/` — MuZero core types (`Action`, `Player`, `ActionHistory`, `MinMaxStats`)
- `src/game/` — `Game` interface, `SnakeGame`, and `TwoPlayerSnakeGame`
- `src/model/` — `Arena`, `Snake`, `Fruits`, MuZero networks (`RepresentationFunction`, `DynamicFunction`, `PredictionFunction`), and MCTS/trainer (`mctsmodel.py`)
- `src/controller/` — Input/direction constants, `PlayerSnakeController`, `AiSnakeController`, `FruitsManager`
- `src/view/` — Pygame rendering (`View`, `build_rgb_grid`) and red-gradient color utilities
- `tests/` — Unit tests for MCTS/MuZero training and view/gradient rendering

## Documentation
- [01_muzero_overview_and_architecture.md](file:///home/yoogkadu/Projects/MuZero%20Demo/docs/01_muzero_overview_and_architecture.md) — MuZero reference overview (`docs/mu zero.py`)
- [02_mcts_and_self_play.md](file:///home/yoogkadu/Projects/MuZero%20Demo/docs/02_mcts_and_self_play.md) — MCTS PUCT, Dirichlet noise, and backpropagation
- [03_training_and_unrolling.md](file:///home/yoogkadu/Projects/MuZero%20Demo/docs/03_training_and_unrolling.md) — $K$-step unrolling, $n$-step TD targets, and loss computation
- [04_snake_muzero_implementation.md](file:///home/yoogkadu/Projects/MuZero%20Demo/docs/04_snake_muzero_implementation.md) — Snake MuZero codebase architecture, observation channels, and training pipeline
