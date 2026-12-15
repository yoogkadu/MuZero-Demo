# MuZero Training, Unrolling & Loss Computation

MuZero trains by sampling a position $t$ from a completed self-play `Game` and unrolling the learned model $K = \text{num\_unroll\_steps}$ steps into the future using the **actual recorded actions** $a_{t}, a_{t+1}, \dots, a_{t+K-1}$.

---

## 1. Unroll & Loss Computation Diagram

```mermaid
flowchart LR
    Obs["o_t = game.make_image(t)"] -->|"initial_inference"| S0["s_0"]
    S0 -->|"f(s_0)"| Out0["p_0, v_0 (grad_scale = 1.0)"]
    S0 -->|"recurrent_inference(s_0, a_t) + scale_grad(0.5)"| S1["s_1"]
    S1 -->|"f(s_1) + g_reward"| Out1["p_1, v_1, r_1 (grad_scale = 1/K)"]
    S1 -->|"recurrent_inference(s_1, a_{t+1}) + scale_grad(0.5)"| S2["s_2"]
    S2 -->|"f(s_2) + g_reward"| Out2["p_2, v_2, r_2 (grad_scale = 1/K)"]

    Out0 -.->|"Policy CE + Value MSE"| L["Total Loss + weight_decay * L2"]
    Out1 -.->|"Policy CE + Value MSE + Reward MSE"| L
    Out2 -.->|"Policy CE + Value MSE + Reward MSE"| L
```

---

## 2. Section-by-Section Breakdown

### `ReplayBuffer.sample_batch(num_unroll_steps, td_steps)`
1. Uniformly samples `batch_size` finished `Game` instances from `self.buffer`.
2. For each game, uniformly samples a starting index `i` via `sample_position(game)`.
3. Returns `(observation, actions, targets)`:
   - **`observation`**: `game.make_image(i)` — the state image at step $i$.
   - **`actions`**: `game.history[i : i + num_unroll_steps]` — up to $K$ actions taken after step $i$.
   - **`targets`**: `game.make_target(i, num_unroll_steps, td_steps, game.to_play())` — $K+1$ target tuples.

---

### `Game.make_target(...)` (n-Step TD Bootstrapping)

```mermaid
flowchart LR
    T0["Step t"] -->|"r_t"| T1["Step t+1"]
    T1 -->|"gamma * r_{t+1}"| Tdots["..."]
    Tdots -->|"gamma^{n-1} * r_{t+n-1}"| Tn["Step t+n (Bootstrap)"]
    Tn -->|"gamma^n * root_value[t+n]"| Z["Target Value z_t"]
```

For each unroll step `current_index` in `[state_index, ..., state_index + num_unroll_steps]`:
1. **Value target ($z_t$)**:
   $$z_t = \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n v_{t+n}$$
   where $n = \text{td\_steps}$ and $v_{t+n} = \text{root\_values}[t+n]$ (or $0.0$ if $t+n$ is past the end of the episode).
2. **Reward target ($u_t$)**:
   - `None` at $k = 0$ (no action preceded the root observation).
   - `self.rewards[current_index - 1]` for $k > 0$.
3. **Policy target ($\pi_t$)**:
   - Normalized MCTS visit counts `self.child_visits[current_index]`, or `[]` if past episode end.

---

### `update_weights(optimizer, network, batch, weight_decay, device)`
Executes one gradient-descent step over a sampled batch:
1. **Initial step ($k = 0$)**: Calls `network.initial_inference(obs)` to produce $s_0, p_0, v_0$ with `grad_scale = 1.0`.
2. **Unrolled steps ($k = 1 \dots K$)**: For each action in `actions`:
   - Calls `network.recurrent_inference(hidden_state, action)` to get $s_k, r_k, p_k, v_k$.
   - Records prediction with `grad_scale = 1.0 / num_actions` so total unroll gradient magnitude stays invariant to $K$.
   - Applies `scale_gradient(hidden_state, 0.5)` between dynamics steps to keep backpropagation through time (BPTT) stable.
3. **Per-step loss**:
   - **Policy loss**: Cross-entropy $-\sum_a \pi_k(a) \log \text{softmax}(p_k)_a$ (when `len(target_policy) > 0`).
   - **Value loss**: `scalar_loss(pred.value, target_value)` (MSE).
   - **Reward loss**: `scalar_loss(pred.reward, target_reward)` (MSE, only for $k > 0$).
4. **Regularization & step**:
   - Averages loss over `len(batch)`, adds L2 weight decay `0.5 * weight_decay * sum(param**2)`, runs `total_loss.backward()`, `optimizer.step()`, and increments `network`'s step counter.

---

### `scale_gradient(tensor, scale)`
```python
return tensor * scale + tensor.detach() * (1.0 - scale)
```
- **Forward pass**: Evaluates to `tensor * scale + tensor * (1 - scale) = tensor` (exact identity).
- **Backward pass**: `tensor.detach()` has zero gradient, so $\frac{\partial \text{out}}{\partial \text{tensor}} = \text{scale}$.

---

### `train_network(config, storage, replay_buffer)`
Runs the outer optimization loop for `config.training_steps`:
- Uses **SGD with momentum** (`lr=config.lr_init`, `momentum=config.momentum`).
- Uses exponential **learning rate decay** via `LambdaLR`:
  $$\text{lr}(\text{step}) = \text{lr\_init} \cdot \text{lr\_decay\_rate}^{\text{step} / \text{lr\_decay\_steps}}$$
- Periodically saves eval-mode checkpoints to `SharedStorage` every `config.checkpoint_interval` steps so self-play actors pick up stronger policies.
