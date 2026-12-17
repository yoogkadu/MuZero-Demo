# Snake MuZero Implementation Guide

This document describes the MuZero engine implemented for Snake in `src/`, covering the neural networks, two-player environment encoding, batched MCTS self-play, $K$-step unroll training, and live gameplay integration.

For the standalone DeepMind-style reference implementation and theoretical walkthrough, see:
- [01_muzero_overview_and_architecture.md](file:///home/yoogkadu/Projects/MuZero%20Demo/docs/01_muzero_overview_and_architecture.md)
- [02_mcts_and_self_play.md](file:///home/yoogkadu/Projects/MuZero%20Demo/docs/02_mcts_and_self_play.md)
- [03_training_and_unrolling.md](file:///home/yoogkadu/Projects/MuZero%20Demo/docs/03_training_and_unrolling.md)

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    subgraph Env["Environment (src/game/)"]
        G["TwoPlayerSnakeGame / SnakeGame"] -->|"make_image(pos, player)"| Obs["Stacked Frames (T=2, C=6, H=16, W=16)"]
    end

    subgraph Nets["Neural Networks (src/model/networks.py)"]
        Obs -->|"RepresentationFunction h"| S0["Latent State s_0 (64x8x8)"]
        S0 -->|"PredictionFunction f"| PV0["Policy Logits (3) + Value (1)"]
        S0 -->|"DynamicFunction g(s_k, a_k)"| SR["Next State s_{k+1} (64x8x8) + Reward (1)"]
    end

    subgraph Engine["Search & Training (src/model/mctsmodel.py)"]
        MCTS["MCTSParallel / MCTS"] -->|"select_action_from_probs"| Act["Action(0|1|2)"]
        Act -->|"game.apply(action)"| G
        MCTS -->|"store_search_statistics"| RB["Replay Buffer (deque maxlen=4500)"]
        RB -->|"train() K=5 unroll, n=10 TD"| Nets
    end

    subgraph Play["Live App (src/main.py & src/view/)"]
        Agent["MuZero.select_action()"] -->|"MCTS"| G
        G -->|"Arena matrix + snake body"| View["View.run() (Red Gradient AI vs Blue Human)"]
    end
```

---

## 2. Module Map

| Component | File | Responsibilities |
| :--- | :--- | :--- |
| **Core Types** | [types.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/common/types.py) | `Action`, `Player`, `ActionHistory`, `KnownBounds`, `MinMaxStats` |
| **Hyperparameters & Enums** | [EnumClass.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/EnumClass.py) | `Direction`, `Arguments`, `Flags`, `Objects`, `Colors` |
| **Game Interface & Envs** | [game.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/game/game.py), [snake_game.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/game/snake_game.py), [two_player_snake_game.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/game/two_player_snake_game.py) | Abstract `Game` contract, single-player `SnakeGame`, and zero-sum `TwoPlayerSnakeGame` |
| **Neural Networks** | [networks.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/model/networks.py) | `ResBlock`, `RepresentationFunction`, `DynamicFunction`, `PredictionFunction`, `_normalize_hidden_state` |
| **MCTS & Trainer** | [mctsmodel.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/model/mctsmodel.py) | `Node`, `SPG`, `MCTSParallel`, `MCTS`, `MuZero`, `MuZeroParallel`, `select_action_from_probs` |
| **Training CLI** | [train_muzero.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/train_muzero.py) | Network initialization, Adam + `MultiStepLR`, checkpoint resume/`--reset-lr` |
| **Playable App & View** | [main.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/main.py), [snake_view.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/view/snake_view.py), [colors.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/view/colors.py) | `run_with_muzero`, `run_single_player`, `run_with_ai`, red-gradient rendering, color-matched HUD |

---

## 3. Neural Networks (`src/model/networks.py`)

All three MuZero functions operate on spatial $(C=64, H=8, W=8)$ latent feature maps downsampled from $16 \times 16$ board observations:

1. **`RepresentationFunction`**
   - **Input:** `(B, T, C, H, W)` (typically `(B, 2, 6, 16, 16)`). If fewer than `numFrames` frames are provided, zero-padding is prepended along time.
   - **Trunk:** Reshapes frames to `(B, T * C, H, W)`, applies a stride-2 `Conv2d(12, 64, kernel_size=3, padding=1, bias=False)` + `BatchNorm2d` + `ReLU`, followed by `resblocks=2` residual blocks (`ResBlock(64)`).
   - **Output:** Latent state $s_0$ normalized to $[0, 1]$ per sample via `_normalize_hidden_state`.

2. **`DynamicFunction`**
   - **Inputs:** Latent state `hiddenState` `(B, 64, 8, 8)` and integer `action` `(B,)`.
   - **Action Conditioning:** One-hot encodes `action` over `actionSize=3`, broadcasts to `(B, 3, 8, 8)`, and concatenates channel-wise (`64 + 3 = 67` channels).
   - **Trunk & Reward Head:** `Conv2d(67, 64, 3, 1, 1)` + `BatchNorm2d` + `ReLU` + `resblocks=2` `ResBlock(64)` $\rightarrow$ normalized next hidden state $s_k$, plus a $1\times 1$ conv (`64 -> 16`) + `Flatten` + `Linear(1024, 1)` predicting scalar reward $r_k$.

3. **`PredictionFunction`**
   - **Input:** Latent state `(B, 64, 8, 8)`.
   - **Heads:** Shared $1\times 1$ conv (`64 -> 16`) + `BatchNorm2d` + `ReLU` + `Flatten`, feeding `policyLinearLayer` (`Linear(1024, 3)`) and `valueLinearLayer` (`Linear(1024, 1)`).

---

## 4. Environment & Observation Encoding (`TwoPlayerSnakeGame`)

`TwoPlayerSnakeGame` ([two_player_snake_game.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/game/two_player_snake_game.py)) implements an alternating two-player zero-sum game on a $16 \times 16$ `Arena`:

- **Players & Starting State:**
  - `Player(0)` controls `human_snake` (`Objects.SNAKEPLAYER`, blue, spawned at `(10, 8)`).
  - `Player(1)` controls `ai_snake` (`Objects.SNAKEAI`, red gradient, spawned at `(5, 8)`).
  - Both snakes start with `initial_length=2` (`1` head + `1` body segment behind the head).
- **Action Space (`action_space_size = 3`):** Relative turns (`0`: straight, `1`: turn right, `2`: turn left).
- **Rewards:** `+1.0` on eating `NORMALFRUIT` (plus `+10` HUD score), `-1.0` on border/self/opponent collision, `0.0` per empty step.
- **Canonical Perspective (`make_image`):** Stacks the last `num_frames=2` observations (`(2, 6, 16, 16)`). When encoding for `Player(1)`, `_swap_matrix` swaps player and AI body/head IDs so the active player always sees itself in the same channels:

| Channel | Encoded Object (`Player 0` view) |
| :---: | :--- |
| `0` | Opponent snake body (`SNAKEAI`) |
| `1` | Arena border (`BORDER`) |
| `2` | Fruit (`NORMALFRUIT`) |
| `3` | Active player body (`SNAKEPLAYER`) |
| `4` | Active player head (`SNAKEPLAYER_HEAD`) |
| `5` | Opponent snake head (`SNAKEAI_HEAD`) |

- **Zero-Sum Targets (`make_target`):** Computes $n$-step TD value targets across `num_unroll_steps + 1` steps, flipping reward and bootstrap signs whenever `(step_index % 2) != current_player_id`.

---

## 5. MCTS, Dynamic Temperature & Training (`MuZeroParallel`)

### Batched Self-Play (`MCTSParallel` & `MuZeroParallel.selfPlay`)
1. **Root Evaluation:** Stacks `make_image(-1)` across all active `SPG` games, calls `RepresentationFunction` + `PredictionFunction`, and adds Dirichlet noise ($\epsilon = 0.20, \alpha = 0.6$) to root priors.
2. **Tree Simulations (`num_searches = 50`):** Traverses expanded nodes using PUCT UCB (`cIntialConst = 1.25`, `cBaseConst = 19652`, `discount = 0.97`, normalized with `MinMaxStats`). Leaves are evaluated in a single batched `DynamicFunction` + `PredictionFunction` pass and backed up via `Node.backpropagate_path` with turn-aware sign negation.
3. **Dynamic Temperature (`select_action_from_probs`):**
   - For the first 30 moves (`len(history) < 30`), samples with `Arguments.temperature.value` (`0.9`).
   - From move 30 onward, sharpens sampling to `late_temperature = 0.15` (or `argmax` when `move_temp <= 0.0`).

### Unroll Training (`MuZeroParallel.train`)
- Samples `(game, pos)` pairs into a `deque` replay buffer (`maxlen = 4500`).
- Unrolls $K = 5$ steps in latent space using `actions_unroll` from `game.history`, scaling hidden-state gradients by `0.5` at each dynamics step and scaling unrolled step losses by `1 / K`.
- Optimizes combined **Value MSE + Policy Cross-Entropy + Reward MSE** with gradient clipping (`max_norm = 5.0`), Adam, and `MultiStepLR`.
- Saves checkpoints (`model_latest_TwoPlayerSnakeGame.pt` + `replay_buffer_latest_TwoPlayerSnakeGame.pkl`) and supports safe resume in `load_latest_checkpoint` (validates scheduler state-dict keys before loading, and supports `--reset-lr` to reset LR to `scheduler.base_lrs`).

### Current `Arguments` Configuration ([EnumClass.py](file:///home/yoogkadu/Projects/MuZero%20Demo/src/EnumClass.py#L13-L31))

| Argument | Value | Argument | Value |
| :--- | :---: | :--- | :---: |
| `num_iteration` | `500` | `num_searches` | `50` |
| `num_selfPlay_iterations` | `300` | `num_parallel_games` | `150` |
| `num_training_batches` | `300` | `batch_size` | `256` |
| `num_unroll_steps` | `5` | `td_steps` | `10` |
| `replay_buffer_size` | `4500` | `discount` | `0.97` |
| `temperature` | `0.9` | `max_moves` | `300` |
| `dirichlet_epsilon` | `0.20` | `dirichlet_alpha` | `0.6` |
