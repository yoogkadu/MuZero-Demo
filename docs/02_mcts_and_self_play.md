# MuZero Self-Play & Monte Carlo Tree Search (MCTS)

During self-play (`play_game`), MuZero plans every move by running `config.num_simulations` lookahead simulations in **learned latent space**—never calling the real environment inside the search tree.

---

## 1. Per-Move Self-Play Sequence

```mermaid
sequenceDiagram
    participant G as Game
    participant N as MuZeroNetwork
    participant T as MCTS Tree (root)

    G->>N: initial_inference(game.make_image(-1))
    N-->>T: s_0, policy_logits, value v_0
    T->>T: expand_node(root) + backpropagate([root], v_0)
    T->>T: add_exploration_noise(root) (Dirichlet)

    loop num_simulations times
        T->>T: Selection: select_child via ucb_score until leaf
        T->>N: recurrent_inference(parent.hidden_state, last_action)
        N-->>T: s_k, reward r_k, policy_logits, value v_k
        T->>T: expand_node(leaf) + backpropagate(search_path, v_k)
    end

    T->>G: select_action(visit_counts, temperature)
    G->>G: game.apply(action) & store_search_statistics(root)
```

---

## 2. The Four Phases of `run_mcts`

```mermaid
flowchart TD
    Start["Start simulation: node = root, search_path = [root]"] --> Check{"node.expanded()?"}
    Check -->|"Yes (Selection)"| UCB["select_child via ucb_score(parent, child, min_max_stats)"]
    UCB --> Descend["history.add_action(action); search_path.append(child)"]
    Descend --> Check
    Check -->|"No (Leaf reached)"| Dyn["recurrent_inference(parent.hidden_state, history.last_action())"]
    Dyn --> Exp["expand_node: store s_k, r_k & softmax child priors"]
    Exp --> Back["backpropagate(search_path, v_k, to_play, discount, min_max_stats)"]
    Back --> Next{"More simulations?"}
    Next -->|"Yes"| Start
    Next -->|"No"| Done["Return to play_game -> select_action"]
```

---

## 3. Section-by-Section Function Breakdown

### `play_game(config, network, device)`
Runs one full episode until `game.terminal()` or `len(game.history) >= config.max_moves`:
1. Calls `network.initial_inference(game.make_image(-1))` to get the root latent state $s_0$, initial policy logits, and root value $v_0$.
2. Calls `expand_node(...)` and `backpropagate([root], ...)` to initialize root children and statistics.
3. Calls `add_exploration_noise(config, root)` so the root explores diverse moves.
4. Calls `run_mcts(...)`, picks a move via `select_action(...)`, applies it to the real `Game`, and saves root visit counts via `game.store_search_statistics(root)`.

---

### `add_exploration_noise(config, node)`
Mixes Dirichlet noise into the root's child priors:
$$P(s, a) \leftarrow (1 - \epsilon) P(s, a) + \epsilon \cdot \eta_a, \quad \eta \sim \text{Dir}(\alpha)$$
where $\alpha = \text{config.root\_dirichlet\_alpha}$ and $\epsilon = \text{config.root\_exploration\_fraction}$ (typically $0.25$). This prevents self-play from collapsing onto a single deterministic line early in training.

---

### `select_child` & `ucb_score` (PUCT Formula)
At every internal node, `select_child` picks the child maximizing MuZero's PUCT score:
$$\text{UCB}(s, a) = Q_{\text{norm}}(s, a) + P(s, a) \cdot \frac{\sqrt{N(s)}}{N(s, a) + 1} \left( c_{\text{init}} + \log \frac{N(s) + c_{\text{base}} + 1}{c_{\text{base}}} \right)$$

Where:
- **Exploration term (`prior_score`)**: `pb_c * child.prior` — favors high-prior or rarely visited actions.
- **Exploitation term (`value_score`)**:
  - If `child.visit_count > 0`: `min_max_stats.normalize(child.reward + config.discount * child.value())`
  - If `child.visit_count == 0`: `0.0`
- **`MinMaxStats`**: Normalizes unbounded environment returns (e.g., Atari scores) into $[0, 1]$ so the exploration constant $c_{\text{init}}$ works consistently across different reward scales.

---

### `expand_node(node, to_play, actions, network_output)`
Populates a newly reached leaf `Node`:
- Stores `node.to_play`, `node.hidden_state` (detached on CPU), and `node.reward` ($r_k$).
- Converts `policy_logits` into normalized prior probabilities over `actions` and creates unvisited child `Node(prior)` entries in `node.children`.

---

### `backpropagate(search_path, value, to_play, discount, min_max_stats)`
Walks `search_path` in reverse (from leaf back to `root`):
1. Adds `+value` if `node.to_play == to_play` else `-value` (zero-sum two-player sign flip).
2. Increments `node.visit_count += 1` and updates `min_max_stats.update(node.value())`.
3. Computes the parent backup value:
   $$\text{value} \leftarrow r_{\text{node}} + \gamma \cdot \text{value}$$

---

### `select_action` & `softmax_sample`
Converts root visit counts $N(s_0, a)$ into action probabilities using temperature $T$:
$$\pi(a) = \frac{N(s_0, a)^{1/T}}{\sum_b N(s_0, b)^{1/T}}$$
- When $T = 0$, `softmax_sample` greedily picks the most-visited action (`argmax`).
- When $T > 0$, it samples stochastically to encourage early-game exploration.
