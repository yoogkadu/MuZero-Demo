# MuZero Overview & Architecture

MuZero is a model-based reinforcement learning algorithm that learns a **latent model of the environment**—without ever needing to reconstruct observations or know the true game rules during planning. It combines Monte Carlo Tree Search (MCTS) with three learned neural network functions: **Representation ($h$)**, **Dynamics ($g$)**, and **Prediction ($f$)**.

This document breaks down the core architecture and data flow in [docs/mu zero.py](file:///home/yoogkadu/Projects/MuZero%20Demo/docs/mu%20zero.py).

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    subgraph SelfPlay["1. Self-Play Actors (run_selfplay)"]
        G["Game Environment"] -->|"make_image(-1)"| H["Representation h(obs)"]
        H -->|"hidden_state s_0"| MCTS["run_mcts (50-800 sims)"]
        MCTS -->|"root visit counts"| Act["select_action(temperature)"]
        Act -->|"game.apply(action)"| G
        MCTS -->|"store_search_statistics"| G
    end

    subgraph Storage["2. Shared Buffers"]
        RB["ReplayBuffer (FIFO window)"]
        SS["SharedStorage (Checkpoints)"]
    end

    subgraph Training["3. Trainer (train_network / update_weights)"]
        Sample["sample_batch(K unroll, n TD)"] --> Unroll["Unroll h + K x g + f"]
        Unroll --> Loss["Policy CE + Value MSE + Reward MSE + L2"]
        Loss -->|"SGD + Momentum"| Net["Updated MuZeroNetwork"]
    end

    G -->|"save_game"| RB
    RB -->|"sample_batch"| Sample
    Net -->|"save_network"| SS
    SS -->|"latest_network"| SelfPlay
```

### How the Pieces Interact
1. **`muzero(config)`** initializes `SharedStorage` and `ReplayBuffer`, launches `config.num_actors` self-play jobs via `launch_job(run_selfplay, ...)`, and runs `train_network(...)`.
2. **Self-Play** uses the latest checkpoint from `SharedStorage` (`latest_network()`) to play complete episodes with MCTS at every step, then stores finished `Game` objects in `ReplayBuffer`.
3. **Training** samples `(observation, K actions, K+1 targets)` from `ReplayBuffer`, unrolls the model in latent space, updates weights via SGD, and periodically publishes new checkpoints back to `SharedStorage`.

---

## 2. Section-by-Section Breakdown

### Section A: Configuration (`MuZeroConfig`)
`MuZeroConfig` centralizes hyperparameters for both self-play and training, with presets:
- **`make_board_game_config(...)`**: `discount=1.0`, `num_simulations=800`, `td_steps=max_moves`, `known_bounds=KnownBounds(-1, 1)` (zero-sum episodic returns).
- **`make_atari_config(...)`**: `discount=0.997`, `num_simulations=50`, `td_steps=10`, annealed temperature by `training_steps`.

Key parameters:
| Parameter | Role |
| :--- | :--- |
| `obs_channels`, `hidden_channels`, `spatial_size` | Defines observation depth and latent grid `(B, C, H, W)` |
| `num_simulations` | Number of MCTS rollouts per real move |
| `root_dirichlet_alpha`, `root_exploration_fraction` | Controls root exploration noise in self-play |
| `pb_c_base`, `pb_c_init` | PUCT exploration constants in `ucb_score` |
| `num_unroll_steps` ($K$) | Number of future steps unrolled during training |
| `td_steps` ($n$) | Lookahead steps before bootstrapping value targets |

---

### Section B: Core Data Structures (`Action`, `Player`, `Node`, `ActionHistory`, `Game`)
- **`Action(index)`**: Hashable, comparable wrapper around a discrete action ID used as dictionary keys in `Node.children`.
- **`Player`**: Identifies whose turn it is (`to_play()`) so multi-player search can negate opponent values during backpropagation.
- **`Node(prior)`**: Represents a latent state in the MCTS tree:
  - `visit_count` ($N$), `value_sum` ($W$), `value()` ($Q = W / N$)
  - `prior` ($P$ from policy logits), `reward` ($r$ predicted on incoming edge)
  - `hidden_state` ($s_k$), `children: Dict[Action, Node]`
- **`ActionHistory`**: Cloned per MCTS simulation (`action_history.clone()`) so tree rollouts append simulated actions without mutating the real game.
- **`Game`**: Tracks `history`, `rewards`, `child_visits`, and `root_values` for one episode, and constructs observations (`make_image`) and n-step targets (`make_target`).

---

### Section C: The Three Neural Network Functions (`MuZeroNetwork`)

```mermaid
flowchart TD
    Obs["Observation o_t (B, C_obs, H, W)"] -->|"Representation h"| S0["Initial Hidden State s_0"]
    S0 -->|"Prediction f"| P0["Policy p_0 + Value v_0"]
    S0 -->|"Dynamics g(s_0, a_1)"| S1["Next Hidden State s_1 + Reward r_1"]
    S1 -->|"Prediction f"| P1["Policy p_1 + Value v_1"]
    S1 -->|"Dynamics g(s_1, a_2)"| S2["Next Hidden State s_2 + Reward r_2"]
    S2 -->|"Prediction f"| P2["Policy p_2 + Value v_2"]
```

| Function | Method | Inputs | Outputs | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Representation ($h$)** | `initial_inference(obs)` | Observation `(B, C, H, W)` | `s_0`, `r=0`, `p_0`, `v_0` | Encodes raw pixels/grid into latent state $s_0$ |
| **Dynamics ($g$)** | `recurrent_inference(s_{k-1}, a_k)` | Latent state $s_{k-1}$ + action $a_k$ | `s_k`, `r_k`, `p_k`, `v_k` | Simulates one transition in latent space |
| **Prediction ($f$)** | Called inside both above | Latent state $s_k$ | `policy_logits`, `value` | Estimates move probabilities and expected return |

> [!NOTE]
> `docs/mu zero.py` contains two `MuZeroNetwork` variants: a spatial convolutional latent state `(B, 64, 8, 8)` (matching grid/image environments like Snake/Atari) and a 1D vector latent state `(B, hidden_dim)` using `LayerNorm` and `Linear` layers.
