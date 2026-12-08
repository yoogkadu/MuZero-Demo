# MuZero Snake

A two-player Snake game where a human player competes against an AI agent powered by a MuZero-based engine for the second player.

## Current Status
- Single-player mode is implemented and playable (`src/main.py`).
- Human vs. AI mode (`run_with_ai`) and MuZero training/inference components are in progress.

## Controls
- **Move:** `W` / `A` / `S` / `D` or Arrow keys
- **Stop:** `Esc`
- **Quit:** `Q` or close window

## Running the Game
```bash
python src/main.py
```

Game settings (arena size, `FPS`, `TICK_SPEED`, `MODEL_DIR`) can be configured at the top of `src/main.py`.

## Project Structure
- `src/main.py` — Entry point and fixed-timestep game loops (`run_single_player`, `run_with_ai`)
- `src/Model.py` — `Arena`, `Snake`, and `Fruits` game state logic
- `src/Controller.py` — Input handling, movement controllers, and fruit management
- `src/snakeview.py` — Pygame rendering and score/high-score HUD
- `src/EnumClass.py` — Shared enums (`Direction`, `Objects`, `Flags`, `Colors`)
