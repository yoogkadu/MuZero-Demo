import collections
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. Search Normalization & Configuration
# ==============================================================================

MAXIMUM_FLOAT_VALUE = float("inf")



class MinMaxStats:
  """Tracks min-max Q-values seen during MCTS to normalize value estimates to [0, 1]."""

  def __init__(self, known_bounds: Optional['KnownBounds']):
    # If the game has known value bounds (e.g., [-1, 1] for board games), pre-seed them;
    # otherwise start with (+/- inf) so bounds are discovered dynamically during search.
    self.maximum = known_bounds.max if known_bounds else -MAXIMUM_FLOAT_VALUE
    self.minimum = known_bounds.min if known_bounds else MAXIMUM_FLOAT_VALUE

  def update(self, value: float) -> None:
    """Expand observed min/max bounds with a newly backpropagated node value."""
    self.maximum = max(self.maximum, value)
    self.minimum = min(self.minimum, value)

  def normalize(self, value: float) -> float:
    """Scale `value` into [0, 1] using observed bounds so UCB balances prior & value."""
    if self.maximum > self.minimum:
      return (value - self.minimum) / (self.maximum - self.minimum)
    return value


class MuZeroConfig:
  """Configuration container for self-play and PyTorch training."""

  def __init__(
      self,
      obs_channels: int,
      hidden_channels: int = 64,
      spatial_size: int = 8,
      action_space_size: int = 18,
      max_moves: int = 512,
      discount: float = 0.997,
      dirichlet_alpha: float = 0.25,
      num_simulations: int = 50,
      batch_size: int = 128,
      td_steps: int = 10,
      num_actors: int = 1,
      lr_init: float = 1e-3,
      lr_decay_steps: float = 100_000,
      visit_softmax_temperature_fn: Optional[Callable[[int, int], float]] = None,
      known_bounds: Optional[KnownBounds] = None,
      device: Optional[torch.device] = None,
  ):
    # Spatial & observation layout: hidden_state shape is (B, hidden_channels, spatial_size, spatial_size)
    self.obs_channels = obs_channels
    self.hidden_channels = hidden_channels
    self.spatial_size = spatial_size

    # Self-play
    self.action_space_size = action_space_size
    self.num_actors = num_actors
    self.visit_softmax_temperature_fn = (
        visit_softmax_temperature_fn
        if visit_softmax_temperature_fn is not None
        else default_temperature_fn
    )
    self.max_moves = max_moves
    self.num_simulations = num_simulations
    self.discount = discount

    self.root_dirichlet_alpha = dirichlet_alpha
    self.root_exploration_fraction = 0.25

    self.pb_c_base = 19652
    self.pb_c_init = 1.25
    self.known_bounds = known_bounds

    # Training
    self.training_steps = int(1000e3)
    self.checkpoint_interval = int(1e3)
    self.window_size = int(1e6)
    self.batch_size = batch_size
    self.num_unroll_steps = 5
    self.td_steps = td_steps

    self.weight_decay = 1e-4
    self.momentum = 0.9

    self.lr_init = lr_init
    self.lr_decay_rate = 0.1
    self.lr_decay_steps = lr_decay_steps

    self.device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

  def new_game(self) -> "Game":
    """Instantiate a fresh Game environment using this config's action space and discount."""
    return Game(
        action_space_size=self.action_space_size, discount=self.discount
    )


def default_temperature_fn(num_moves: int, training_steps: int) -> float:
  """Default action-selection temperature: explore for 30 moves, then play greedily."""
  if num_moves < 30:
    return 1.0
  return 0.0


def make_board_game_config(
    obs_channels: int,
    action_space_size: int,
    max_moves: int,
    dirichlet_alpha: float,
    lr_init: float,
) -> MuZeroConfig:
  """Create a MuZeroConfig tuned for two-player zero-sum board games (e.g., Chess/Go)."""
  def visit_softmax_temperature(num_moves: int, training_steps: int) -> float:
    if num_moves < 30:
      return 1.0
    return 0.0

  return MuZeroConfig(
      obs_channels=obs_channels,
      hidden_channels=64,
      spatial_size=8,
      action_space_size=action_space_size,
      max_moves=max_moves,
      discount=1.0,
      dirichlet_alpha=dirichlet_alpha,
      num_simulations=800,
      batch_size=2048,
      td_steps=max_moves,
      num_actors=3000,
      lr_init=lr_init,
      lr_decay_steps=400e3,
      visit_softmax_temperature_fn=visit_softmax_temperature,
      known_bounds=KnownBounds(-1, 1),
  )


def make_atari_config(
    obs_channels: int = 4, action_space_size: int = 18
) -> MuZeroConfig:
  """Create a MuZeroConfig tuned for single-player Atari environments with reward discounting."""
  def visit_softmax_temperature(num_moves: int, training_steps: int) -> float:
    # Anneal exploration temperature as training progresses.
    if training_steps < 500e3:
      return 1.0
    elif training_steps < 750e3:
      return 0.5
    return 0.25

  return MuZeroConfig(
      obs_channels=obs_channels,
      hidden_channels=64,
      spatial_size=8,
      action_space_size=action_space_size,
      max_moves=27000,
      discount=0.997,
      dirichlet_alpha=0.25,
      num_simulations=50,
      batch_size=1024,
      td_steps=10,
      num_actors=350,
      lr_init=0.05,
      lr_decay_steps=350e3,
      visit_softmax_temperature_fn=visit_softmax_temperature,
  )


# ==============================================================================
# 2. Core Data Structures: Action, Player, MCTS Node, History & Game
# ==============================================================================


class Action:
  """Hashable, comparable wrapper around a discrete integer action index."""

  def __init__(self, index: int):
    self.index = index

  def __hash__(self) -> int:
    return hash(self.index)

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, Action):
      return False
    return self.index == other.index

  def __gt__(self, other: object) -> bool:
    if not isinstance(other, Action):
      return NotImplemented
    return self.index > other.index


class Player:
  """Placeholder player identifier (extend with an ID for multi-player games)."""
  pass


class Node:
  """A single node in the Monte Carlo Tree Search (MCTS) tree.

  Stores the latent `hidden_state` predicted by the network, the learned
  immediate `reward` on the incoming edge, the prior probability `prior` from
  the policy head, and running visit/value statistics used by UCB selection.
  """

  def __init__(self, prior: float):
    self.visit_count: int = 0
    self.to_play: Any = -1
    self.prior: float = prior
    self.value_sum: float = 0.0
    self.children: Dict[Action, "Node"] = {}
    self.hidden_state: Optional[torch.Tensor] = None
    self.reward: float = 0.0

  def expanded(self) -> bool:
    """Return True if this node has already been expanded with child nodes."""
    return len(self.children) > 0

  def value(self) -> float:
    """Return the mean empirical value Q(s, a) = value_sum / visit_count."""
    if self.visit_count == 0:
      return 0.0
    return self.value_sum / self.visit_count


class ActionHistory:
  """Lightweight action-sequence tracker cloned per MCTS simulation."""

  def __init__(self, history: List[Action], action_space_size: int):
    self.history = list(history)
    self.action_space_size = action_space_size

  def clone(self) -> "ActionHistory":
    """Return an independent copy so MCTS simulations do not mutate real game history."""
    return ActionHistory(self.history, self.action_space_size)

  def add_action(self, action: Action) -> None:
    """Append a simulated or real action to the sequence."""
    self.history.append(action)

  def last_action(self) -> Action:
    """Return the most recent action (used as input to recurrent dynamics)."""
    return self.history[-1]

  def action_space(self) -> List[Action]:
    """Return all discrete Action objects available in this environment."""
    return [Action(i) for i in range(self.action_space_size)] ##Action(LEFT) , ACTION(RIGHT) etc

  def to_play(self) -> Player:
    """Return the player to move next."""
    return Player()


class Environment:
  """Stub environment interface wrapped by Game."""

  def step(self, action: Action) -> float:
    # Override with environment transition logic returning scalar reward.
    return 0.0


class Game:
  """Manages a single episode: environment transitions, MCTS stats, and training targets."""

  def __init__(self, action_space_size: int, discount: float):
    self.environment = Environment()
    self.history: List[Action] = []
    self.rewards: List[float] = []
    self.child_visits: List[List[float]] = []
    self.root_values: List[float] = []
    self.action_space_size = action_space_size
    self.discount = discount

  def terminal(self) -> bool:
    """Return True when the episode has ended."""
    return len(self.history) >= 100
  #should be a terminal condition

  def legal_actions(self) -> List[Action]:
    """Return the list of valid actions in the current state."""
    return [Action(i) for i in range(self.action_space_size)]

  def apply(self, action: Action) -> None:
    """Execute `action` in the real environment and record reward and action history."""
    reward = self.environment.step(action)
    self.rewards.append(reward)
    self.history.append(action)

  def store_search_statistics(self, root: Node) -> None:
    """Save normalized MCTS root visit counts (policy target) and root value."""
    sum_visits = sum(child.visit_count for child in root.children.values())
    action_space = [Action(index) for index in range(self.action_space_size)]
    if sum_visits > 0:
      self.child_visits.append([
          root.children[a].visit_count / sum_visits if a in root.children else 0.0 for a in action_space
      ])
    else:
      self.child_visits.append([1.0 / self.action_space_size] * self.action_space_size)
    self.root_values.append(root.value())

  def make_image(self, state_index: int) -> torch.Tensor:
    """Build the observation tensor (C, H, W) for `state_index`."""
    # Override to return observation tensor of shape (C, H, W) for state_index.
    return torch.zeros((4, 84, 84), dtype=torch.float32)

  def make_target(
      self,
      state_index: int,
      num_unroll_steps: int,
      td_steps: int,
      to_play: Player,
  ) -> List[Tuple[float, Optional[float], List[float]]]:
    """Compute (value, reward, policy) training targets for `num_unroll_steps + 1` steps.

    Value targets use n-step TD bootstrapping:
      z_t = sum_{i=0}^{n-1} gamma^i * r_{t+i} + gamma^n * v_{t+n}
    """
    targets: List[Tuple[float, Optional[float], List[float]]] = []
    for current_index in range(state_index, state_index + num_unroll_steps + 1):
      # Bootstrap from MCTS root value `td_steps` ahead if within episode bounds.
      bootstrap_index = current_index + td_steps
      if bootstrap_index < len(self.root_values):
        value = self.root_values[bootstrap_index] * (self.discount**td_steps)
      else:
        value = 0.0

      # Accumulate discounted intermediate rewards up to the bootstrap step.
      for i, reward in enumerate(self.rewards[current_index:bootstrap_index]):
        value += reward * (self.discount**i)

      # Immediate reward leading into `current_index` (None for the initial step k=0).
      if 0 < current_index <= len(self.rewards):
        last_reward: Optional[float] = self.rewards[current_index - 1]
      else:
        last_reward = None

      if current_index < len(self.root_values):
        targets.append((value, last_reward, self.child_visits[current_index]))
      else:
        # Past episode end: absorbing state with 0 value and empty policy.
        targets.append((0.0, last_reward, []))
    return targets

  def to_play(self) -> Player:
    """Return the player to act in the current state."""
    return Player()

  def action_history(self) -> ActionHistory:
    """Return an ActionHistory snapsIn this architecture (where Game / SnakeGame sits alongsidhot for MCTS."""
    return ActionHistory(self.history, self.action_space_size)


class ReplayBuffer:
  """Fixed-window FIFO buffer of completed self-play games for training."""

  def __init__(self, config: MuZeroConfig):
    self.window_size = config.window_size
    self.batch_size = config.batch_size
    self.buffer: List[Game] = []

  def save_game(self, game: Game) -> None:
    """Append a finished game, evicting the oldest game if at capacity."""
    if len(self.buffer) >= self.window_size:
      self.buffer.pop(0)
    self.buffer.append(game)

  def sample_batch(
      self, num_unroll_steps: int, td_steps: int
  ) -> List[Tuple[torch.Tensor, List[Action], List[Tuple[float, Optional[float], List[float]]]]]:
    """Sample a mini-batch of (observation, unroll_actions, targets) tuples."""
    games = [self.sample_game() for _ in range(self.batch_size)]
    game_pos = [(g, self.sample_position(g)) for g in games]
    return [
        (
            g.make_image(i),
            g.history[i : i + num_unroll_steps],
            g.make_target(i, num_unroll_steps, td_steps, g.to_play()),
        )
        for (g, i) in game_pos
    ]

  def sample_game(self) -> Game:
    """Uniformly sample a game from the replay buffer."""
    idx = np.random.randint(0, len(self.buffer))
    return self.buffer[idx]

  def sample_position(self, game: Game) -> int:
    """Uniformly sample a starting timestep within `game`."""
    if len(game.history) == 0:
      return 0
    return int(np.random.randint(0, len(game.history)))


# ==============================================================================
# 3. Neural Networks (Representation, Dynamics, Prediction)
# ==============================================================================

import collections
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KnownBounds = collections.namedtuple("KnownBounds", ["min", "max"])



# ==============================================================================
# 3. Neural Networks (Representation, Dynamics, Prediction)
# ==============================================================================


class NetworkOutput:
  """Container for predictions returned by initial_inference and recurrent_inference."""

  def __init__(
      self,
      value: torch.Tensor,
      reward: torch.Tensor,
      policy_logits: torch.Tensor,
      hidden_state: torch.Tensor,
  ):
    self.value = value
    self.reward = reward
    self.policy_logits = policy_logits
    self.hidden_state = hidden_state


class MuZeroNetwork(nn.Module):
  """PyTorch implementation of MuZero's representation, dynamics, and prediction networks."""

  def __init__(
      self,
      obs_channels: int,
      hidden_dim: int,
      action_space_size: int,
      reward_dim: int = 1,
      value_dim: int = 1,
  ):
    super().__init__()
    self.action_space_size = action_space_size
    self.hidden_dim = hidden_dim
    self._training_steps = 0

    # Representation function h: observation -> hidden_state
    self.representation_net = nn.Sequential(
        nn.Conv2d(obs_channels, 64, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, hidden_dim, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
    )

    # Dynamics function g: (hidden_state, action_one_hot) -> (next_hidden_state, reward)
    self.dynamics_hidden = nn.Sequential(
        nn.Linear(hidden_dim + action_space_size, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
    )
    self.dynamics_reward = nn.Sequential(
        nn.Linear(hidden_dim + action_space_size, 64),
        nn.ReLU(),
        nn.Linear(64, reward_dim),
    )

    # Prediction function f: hidden_state -> (policy_logits, value)
    self.prediction_policy = nn.Sequential(
        nn.Linear(hidden_dim, 128),
        nn.ReLU(),
        nn.Linear(128, action_space_size),
    )
    self.prediction_value = nn.Sequential(
        nn.Linear(hidden_dim, 128),
        nn.ReLU(),
        nn.Linear(128, value_dim),
    )

  def _encode_action(self, action: int, batch_size: int, device: torch.device) -> torch.Tensor:
    one_hot = torch.zeros(
        (batch_size, self.action_space_size), dtype=torch.float32, device=device
    )
    one_hot[:, action] = 1.0
    return one_hot

  def initial_inference(self, observation: torch.Tensor) -> NetworkOutput:
    """Representation + prediction from observation tensor of shape (B, C, H, W)."""
    hidden_state = self.representation_net(observation)
    policy_logits = self.prediction_policy(hidden_state)
    value = self.prediction_value(hidden_state).squeeze(-1)
    zero_reward = torch.zeros_like(value)
    return NetworkOutput(value, zero_reward, policy_logits, hidden_state)

  def recurrent_inference(
  self, hidden_state: torch.Tensor, action_index: int
  ) -> NetworkOutput:
    """Dynamics + prediction from hidden_state (B, D) and discrete action_index   self.representation_net = nn.Sequential(
        nn.Conv2d(obs_channels, 64, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, hidden_dim, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
    )."""
    batch_size = hidden_state.shape[0]
    action_vec = self._encode_action(
        action_index, batch_size, hidden_state.device
    )
    x = torch.cat([hidden_state, action_vec], dim=-1)
    next_hidden_state = self.dynamics_hidden(x)
    reward = self.dynamics_reward(x).squeeze(-1)
    policy_logits = self.prediction_policy(next_hidden_state)
    value = self.prediction_value(next_hidden_state).squeeze(-1)
    return NetworkOutput(value, reward, policy_logits, next_hidden_state)

  def training_steps(self) -> int:
    return self._training_steps

  def increment_steps(self) -> None:
    self._training_steps += 1


def scale_gradient(tensor: torch.Tensor, scale: float) -> torch.Tensor:
  """Scales gradients during backpropagation while keeping forward values intact."""
  return tensor * scale + tensor.detach() * (1.0 - scale)


def scalar_loss(
    prediction: torch.Tensor, target: torch.Tensor, use_mse: bool = True
) -> torch.Tensor:
  """Scalar value or reward loss (MSE for continuous/board values)."""
  target_tensor = torch.as_tensor(
      target, dtype=prediction.dtype, device=prediction.device
  )
  if use_mse:
    return F.mse_loss(prediction, target_tensor)
  return F.smooth_l1_loss(prediction, target_tensor)


def update_weights(
    optimizer: torch.optim.Optimizer,
    network: MuZeroNetwork,
    batch: List[Tuple[torch.Tensor, List[int], List[Tuple]]],
    weight_decay: float,
    device: torch.device,
) -> float:
  """Unrolls the model over sampled trajectories and performs one optimizer step."""
  network.train()
  optimizer.zero_grad()

  total_loss = torch.tensor(0.0, device=device)
  num_items = len(batch)

  for obs, actions, targets in batch:
    obs_batch = obs.unsqueeze(0).to(device)
    output = network.initial_inference(obs_batch)
    hidden_state = output.hidden_state
    predictions: List[Tuple[float, NetworkOutput]] = [(1.0, output)]

    num_actions = max(len(actions), 1)
    for action_idx in actions:
      output = network.recurrent_inference(hidden_state, action_idx)
      hidden_state = output.hidden_state
      predictions.append((1.0 / num_actions, output))
      hidden_state = scale_gradient(hidden_state, 0.5)

    for k, ((grad_scale, pred), target) in enumerate(
        zip(predictions, targets)
    ):
      target_value, target_reward, target_policy = target
      step_loss = torch.tensor(0.0, device=device)

      if len(target_policy) > 0:
        policy_target_tensor = torch.tensor(
            target_policy, dtype=torch.float32, device=device
        ).unsqueeze(0)
        log_probs = F.log_softmax(pred.policy_logits, dim=-1)
        policy_loss = -(policy_target_tensor * log_probs).sum(dim=-1).mean()
        step_loss = step_loss + policy_loss

      step_loss = step_loss + scalar_loss(
          pred.value.squeeze(0), target_value, use_mse=True
      )

      if k > 0 and target_reward is not None:
        step_loss = step_loss + scalar_loss(
            pred.reward.squeeze(0), target_reward, use_mse=True
        )

      total_loss = total_loss + scale_gradient(step_loss, grad_scale)

  total_loss = total_loss / max(num_items, 1)

  # Explicit L2 weight decay term matching tf.nn.l2_loss semantics
  l2_reg = torch.tensor(0.0, device=device)
  for param in network.parameters():
    if param.requires_grad:
      l2_reg = l2_reg + 0.5 * torch.sum(param**2)
  total_loss = total_loss + weight_decay * l2_reg

  total_loss.backward()
  optimizer.step()
  network.increment_steps()
  return float(total_loss.detach().cpu().item())


def train_network_pytorch(
    network: MuZeroNetwork,
    replay_buffer,
    training_steps: int,
    checkpoint_interval: int,
    num_unroll_steps: int,
    td_steps: int,
    lr_init: float,
    lr_decay_rate: float,
    lr_decay_steps: float,
    momentum: float,
    weight_decay: float,
    storage,
    device: Optional[torch.device] = None,
) -> None:
  """PyTorch training loop with exponential learning rate decay and SGD+momentum."""
  if device is None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  network.to(device)

  optimizer = torch.optim.SGD(
      network.parameters(), lr=lr_init, momentum=momentum
  )
  scheduler = torch.optim.lr_scheduler.LambdaLR(
      optimizer, lr_lambda=lambda step: lr_decay_rate ** (step / lr_decay_steps)
  )

  for step in range(training_steps):
    if step % checkpoint_interval == 0:
      storage.save_network(step, network)
    batch = replay_buffer.sample_batch(num_unroll_steps, td_steps)
    update_weights(optimizer, network, batch, weight_decay, device)
    scheduler.step()

  storage.save_network(training_steps, network)
  def _action_to_planes(
      self, action: Action, batch_size: int, device: torch.device
  ) -> torch.Tensor:
    planes = torch.zeros(
        (batch_size, self.action_space_size, self.spatial_size, self.spatial_size),
        dtype=torch.float32,
        device=device,
    )
    planes[:, action.index, :, :] = 1.0
    return planes

  def initial_inference(self, observation: torch.Tensor) -> NetworkOutput:
    if observation.ndim == 3:
      observation = observation.unsqueeze(0)
    hidden_state = self.representation_net(observation)
    policy_logits = self.prediction_policy_head(hidden_state)
    value = self.prediction_value_head(hidden_state).squeeze(-1)
    zero_reward = torch.zeros_like(value)
    return NetworkOutput(
        value=value,
        reward=zero_reward,
        policy_logits=policy_logits,
        hidden_state=hidden_state,
    )

  def recurrent_inference(
      self, hidden_state: torch.Tensor, action: Action
  ) -> NetworkOutput:
    if hidden_state.ndim == 3:
      hidden_state = hidden_state.unsqueeze(0)
    batch_size = hidden_state.shape[0]
    action_planes = self._action_to_planes(action, batch_size, hidden_state.device)
    dynamics_input = torch.cat([hidden_state, action_planes], dim=1)
    next_hidden_state = self.dynamics_conv(dynamics_input)
    reward = self.dynamics_reward_head(next_hidden_state).squeeze(-1)
    policy_logits = self.prediction_policy_head(next_hidden_state)
    value = self.prediction_value_head(next_hidden_state).squeeze(-1)
    return NetworkOutput(
        value=value,
        reward=reward,
        policy_logits=policy_logits,
        hidden_state=next_hidden_state,
    )

  def training_steps(self) -> int:
    return self._training_steps

  def increment_training_steps(self) -> None:
    self._training_steps += 1


# ==============================================================================
# 4. Shared Storage & Orchestration Entrypoint
# ==============================================================================


class SharedStorage:
  """In-memory checkpoint store shared between self-play actors and the trainer."""

  def __init__(self, config: MuZeroConfig):
    self.config = config
    self._networks: Dict[int, MuZeroNetwork] = {}

  def latest_network(self) -> MuZeroNetwork:
    """Return the most recently saved network checkpoint, or a fresh uniform one."""
    if self._networks:
      return self._networks[max(self._networks.keys())]
    return make_uniform_network(self.config)

  def save_network(self, step: int, network: MuZeroNetwork) -> None:
    """Clone and store an eval-mode snapshot of `network` at training `step`."""
    snapshot = MuZeroNetwork(
        obs_channels=network.obs_channels,
        hidden_channels=network.hidden_channels,
        spatial_size=network.spatial_size,
        action_space_size=network.action_space_size,
    ).to(self.config.device)
    snapshot.load_state_dict(network.state_dict())
    snapshot._training_steps = network.training_steps()
    snapshot.eval()
    self._networks[step] = snapshot


def make_uniform_network(config: MuZeroConfig) -> MuZeroNetwork:
  """Create an untrained network in eval mode for initial self-play."""
  net = MuZeroNetwork(
      obs_channels=config.obs_channels,
      hidden_channels=config.hidden_channels,
      spatial_size=config.spatial_size,
      action_space_size=config.action_space_size,
  ).to(config.device)
  net.eval()
  return net


def muzero(config: MuZeroConfig) -> MuZeroNetwork:
  """Top-level MuZero entrypoint: launches self-play actors and trains the network."""
  storage = SharedStorage(config)
  replay_buffer = ReplayBuffer(config)

  for _ in range(config.num_actors):
    launch_job(run_selfplay, config, storage, replay_buffer)

  train_network(config, storage, replay_buffer)
  return storage.latest_network()


# ==============================================================================
# 5. Self-Play & Monte Carlo Tree Search (MCTS)
# ==============================================================================


def run_selfplay(
    config: MuZeroConfig, storage: SharedStorage, replay_buffer: ReplayBuffer
) -> None:
  """Continuously play full episodes using the latest network and save them to ReplayBuffer."""
  while True:
    network = storage.latest_network()
    game = play_game(config, network, config.device)
    replay_buffer.save_game(game)


def play_game(
    config: MuZeroConfig, network: MuZeroNetwork, device: torch.device
) -> Game:
  """Play one complete episode using MCTS at every move and record training statistics."""
  game = config.new_game()
  network.eval()

  while not game.terminal() and len(game.history) < config.max_moves:
    min_max_stats = MinMaxStats(config.known_bounds)
    root = Node(0.0)

    # 1. Encode the current observation into a latent hidden state via h(obs) & f(s_0).
    current_observation = game.make_image(-1).to(device)
    with torch.no_grad():
      network_output = network.initial_inference(current_observation)

    # 2. Initialize the MCTS root with prior probabilities, value, and Dirichlet noise.
    expand_node(
        root, game.to_play(), game.legal_actions(), network_output
    )
    backpropagate(
        [root],
        float(network_output.value.squeeze(0).item()),
        game.to_play(),
        config.discount,
        min_max_stats,
    )
    add_exploration_noise(config, root)

    # 3. Run `num_simulations` lookahead rollouts in latent space, then pick an action.
    run_mcts(config, root, game.action_history(), network, min_max_stats, device)
    action = select_action(config, len(game.history), root, network)
    game.apply(action)
    game.store_search_statistics(root)

  return game


def run_mcts(
    config: MuZeroConfig,
    root: Node,
    action_history: ActionHistory,
    network: MuZeroNetwork,
    min_max_stats: MinMaxStats,
    device: torch.device,
) -> None:
  """Execute `config.num_simulations` MCTS iterations (Select -> Expand/Eval -> Backprop)."""
  for _ in range(config.num_simulations):
    history = action_history.clone()
    node = root
    search_path = [node]

    # Selection: descend the tree via UCB until reaching an unexpanded leaf node.
    while node.expanded():
      action, node = select_child(config, node, min_max_stats)
      history.add_action(action)
      search_path.append(node)

    # Expansion & Evaluation: unroll one step in latent space using g(s_{k-1}, a_k).
    parent = search_path[-2]
    assert parent.hidden_state is not None
    with torch.no_grad():
      network_output = network.recurrent_inference(
          parent.hidden_state.to(device), history.last_action()
      )

    expand_node(node, history.to_play(), history.action_space(), network_output)
    # Backpropagation: propagate the predicted leaf value and intermediate rewards up the path.
    backpropagate(
        search_path,
        float(network_output.value.squeeze(0).item()),
        history.to_play(),
        config.discount,
        min_max_stats,
    )


def select_action(
    config: MuZeroConfig, num_moves: int, node: Node, network: MuZeroNetwork
) -> Action:
  """Sample (or greedily pick) an action from root visit counts using temperature."""
  visit_counts = [
      (child.visit_count, action) for action, child in node.children.items()
  ]
  temperature = config.visit_softmax_temperature_fn(
      num_moves=num_moves, training_steps=network.training_steps()
  )
  _, action = softmax_sample(visit_counts, temperature)
  return action


def select_child(
    config: MuZeroConfig, node: Node, min_max_stats: MinMaxStats
) -> Tuple[Action, Node]:
  """Select the child of `node` that maximizes the PUCT / UCB score."""
  _, action, child = max(
      (ucb_score(config, node, child, min_max_stats), action, child)
      for action, child in node.children.items()
  )
  return action, child


def ucb_score(
    config: MuZeroConfig,
    parent: Node,
    child: Node,
    min_max_stats: MinMaxStats,
) -> float:
  """Compute MuZero's PUCT score = exploration_prior + normalized_Q_value."""
  pb_c = (
      math.log((parent.visit_count + config.pb_c_base + 1) / config.pb_c_base)
      + config.pb_c_init
  )
  pb_c *= math.sqrt(parent.visit_count) / (child.visit_count + 1)

  prior_score = pb_c * child.prior
  if child.visit_count > 0:
    # Combine immediate learned reward with discounted child value, normalized to [0, 1].
    value_score = min_max_stats.normalize(
        child.reward + config.discount * child.value()
    )
  else:
    value_score = 0.0
  return prior_score + value_score


def expand_node(
    node: Node,
    to_play: Player,
    actions: List[Action],
    network_output: NetworkOutput,
) -> None:
  """Populate `node` with its latent state, reward, and softmax-normalized child priors."""
  node.to_play = to_play
  node.hidden_state = network_output.hidden_state.detach().cpu()
  node.reward = float(network_output.reward.squeeze(0).item())

  logits_1d = network_output.policy_logits.squeeze(0).detach().cpu()
  policy = {
      a: math.exp(float(logits_1d[a.index].item())) for a in actions
  }
  policy_sum = sum(policy.values())
  for action, p in policy.items():
    prior = (p / policy_sum) if policy_sum > 0 else (1.0 / len(actions))
    node.children[action] = Node(prior)


def backpropagate(
    search_path: List[Node],
    value: float,
    to_play: Player,
    discount: float,
    min_max_stats: MinMaxStats,
) -> None:
  """Walk `search_path` bottom-up, updating visit counts, value sums, and MinMaxStats."""
  for node in reversed(search_path):
    node.value_sum += value if node.to_play == to_play else -value
    node.visit_count += 1
    min_max_stats.update(node.value())
    value = node.reward + discount * value


def add_exploration_noise(config: MuZeroConfig, node: Node) -> None:
  """Mix Dirichlet noise into root child priors to encourage diverse self-play exploration."""
  actions = list(node.children.keys())
  if not actions:
    return
  noise = np.random.dirichlet([config.root_dirichlet_alpha] * len(actions))
  frac = config.root_exploration_fraction
  for a, n in zip(actions, noise):
    node.children[a].prior = node.children[a].prior * (1.0 - frac) + float(n) * frac


# ==============================================================================
# 6. Training Loop, Unroll Loss & Utilities
# ==============================================================================


def scale_gradient(tensor: torch.Tensor, scale: float) -> torch.Tensor:
  """Scale backward gradients by `scale` while leaving forward tensor values unchanged."""
  return tensor * scale + tensor.detach() * (1.0 - scale)


def scalar_loss(
    prediction: torch.Tensor, target: float, use_mse: bool = True
) -> torch.Tensor:
  """Compute scalar regression loss (MSE or Smooth L1) for value and reward heads."""
  target_tensor = torch.tensor(
      target, dtype=prediction.dtype, device=prediction.device
  )
  if use_mse:
    return F.mse_loss(prediction, target_tensor)
  return F.smooth_l1_loss(prediction, target_tensor)


def update_weights(
    optimizer: torch.optim.Optimizer,
    network: MuZeroNetwork,
    batch: List[Tuple[torch.Tensor, List[Action], List[Tuple[float, Optional[float], List[float]]]]],
    weight_decay: float,
    device: torch.device,
) -> float:
  """Unroll `network` for K steps per sample, sum policy/value/reward losses, and step SGD."""
  network.train()
  optimizer.zero_grad()

  total_loss = torch.tensor(0.0, device=device)
  for observation, actions, targets in batch:
    obs_tensor = observation.to(device)
    network_output = network.initial_inference(obs_tensor)
    hidden_state = network_output.hidden_state
    predictions: List[Tuple[float, NetworkOutput]] = [(1.0, network_output)]

    # Unroll K steps using recurrent_inference; scale hidden-state gradients by 0.5
    # to stabilize backpropagation through time across unrolled latent states.
    num_actions = max(len(actions), 1)
    for action in actions:
      network_output = network.recurrent_inference(hidden_state, action)
      hidden_state = network_output.hidden_state
      predictions.append((1.0 / num_actions, network_output))
      hidden_state = scale_gradient(hidden_state, 0.5)

    for k, ((grad_scale, prediction), target) in enumerate(
        zip(predictions, targets)
    ):
      target_value, target_reward, target_policy = target
      step_loss = torch.tensor(0.0, device=device)

      # Policy cross-entropy loss against MCTS visit distribution.
      if len(target_policy) > 0:
        policy_target = torch.tensor(
            target_policy, dtype=torch.float32, device=device
        ).unsqueeze(0)
        log_probs = F.log_softmax(prediction.policy_logits, dim=-1)
        policy_loss = -(policy_target * log_probs).sum(dim=-1).mean()
        step_loss = step_loss + policy_loss

      # Value loss at every step k >= 0.
      step_loss = step_loss + scalar_loss(
          prediction.value.squeeze(0), target_value, use_mse=True
      )

      # Reward loss only for unrolled steps k > 0 (initial step k=0 has no prior action).
      if k > 0 and target_reward is not None:
        step_loss = step_loss + scalar_loss(
            prediction.reward.squeeze(0), target_reward, use_mse=True
        )

      total_loss = total_loss + scale_gradient(step_loss, grad_scale)

  total_loss = total_loss / max(len(batch), 1)

  # L2 regularization across all trainable network weights.
  l2_loss = torch.tensor(0.0, device=device)
  for param in network.parameters():
    if param.requires_grad:
      l2_loss = l2_loss + 0.5 * torch.sum(param**2)
  total_loss = total_loss + weight_decay * l2_loss

  total_loss.backward()
  optimizer.step()
  network.increment_training_steps()
  return float(total_loss.detach().cpu().item())


def train_network(
    config: MuZeroConfig, storage: SharedStorage, replay_buffer: ReplayBuffer
) -> None:
  """Main training loop: samples batches from ReplayBuffer and saves periodic checkpoints."""
  network = MuZeroNetwork(
      obs_channels=config.obs_channels,
      hidden_channels=config.hidden_channels,
      spatial_size=config.spatial_size,
      action_space_size=config.action_space_size,
  ).to(config.device)

  optimizer = torch.optim.SGD(
      network.parameters(), lr=config.lr_init, momentum=config.momentum
  )
  scheduler = torch.optim.lr_scheduler.LambdaLR(
      optimizer,
      lr_lambda=lambda step: config.lr_decay_rate ** (step / config.lr_decay_steps),
  )

  for i in range(config.training_steps):
    if i % config.checkpoint_interval == 0:
      storage.save_network(i, network)
    batch = replay_buffer.sample_batch(config.num_unroll_steps, config.td_steps)
    update_weights(optimizer, network, batch, config.weight_decay, config.device)
    scheduler.step()

  storage.save_network(config.training_steps, network)


def softmax_sample(
    visit_counts: List[Tuple[int, Action]], temperature: float
) -> Tuple[float, Action]:
  """Sample an action proportional to N(s, a)^(1/temperature); greedy argmax if T == 0."""
  if not visit_counts:
    raise ValueError("visit_counts must not be empty")
  if temperature == 0:
    _, best_action = max(visit_counts, key=lambda item: item[0])
    return 1.0, best_action

  counts = np.array([c for c, _ in visit_counts], dtype=np.float64)
  actions = [a for _, a in visit_counts]
  scaled = counts ** (1.0 / temperature)
  probs = scaled / np.sum(scaled)
  idx = int(np.random.choice(len(actions), p=probs))
  return float(probs[idx]), actions[idx]


def launch_job(f: Callable[..., Any], *args: Any) -> None:
  """Launch a worker function (synchronous placeholder for multi-process/thread actors)."""
  # Placeholder for parallel worker execution (e.g., multiprocessing / threads).
  f(*args)