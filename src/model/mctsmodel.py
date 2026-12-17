from __future__ import annotations

import glob
import math
import os
import pickle
import random
import tempfile
from collections import deque, namedtuple
from typing import TYPE_CHECKING, Any, Callable, Deque, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from tqdm import trange
except ImportError:
    def trange(*args: Any, **kwargs: Any) -> range:
        return range(*args)

from EnumClass import Arguments
from common.types import Action, ActionHistory, MinMaxStats
from .networks import DynamicFunction, NetworkOutput, PredictionFunction, RepresentationFunction

if TYPE_CHECKING:
    from game import Game





def find_latest_checkpoint(
    checkpoint_dir: str,
    preferred_name: Optional[str] = None,
) -> Optional[str]:
    """Return the latest model checkpoint path in ``checkpoint_dir``, if any."""
    if not os.path.exists(checkpoint_dir):
        return None
    if preferred_name is not None:
        preferred_path = os.path.join(checkpoint_dir, preferred_name)
        if os.path.isfile(preferred_path):
            return preferred_path
    candidates = [
        path
        for path in glob.glob(os.path.join(checkpoint_dir, "*.pt"))
        if not os.path.basename(path).startswith(
            ("optimizer_", "multicore_optimizer_", ".tmp_")
        )
    ]
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def _atomic_write(target_path: str, writer: Callable[[str], None]) -> None:
    """Write ``target_path`` atomically via a temporary file in the same directory."""
    abs_path = os.path.abspath(target_path)
    target_dir = os.path.dirname(abs_path)
    os.makedirs(target_dir, exist_ok=True)
    _, ext = os.path.splitext(abs_path)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=ext, dir=target_dir)
    os.close(fd)
    try:
        writer(tmp_path)
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def select_action_from_probs(
    action_probs: np.ndarray,
    action_size: int,
    temperature: float,
    history_length: int,
    temp_threshold: int = 30,
    late_temperature: float = 0.15,
) -> int:
    """Sample an action index using ``temperature`` early and ``late_temperature`` after ``temp_threshold`` moves."""
    move_temp = temperature if history_length < temp_threshold else late_temperature
    if move_temp <= 0.0:
        return int(np.argmax(action_probs))
    scaled = np.power(
        np.maximum(np.asarray(action_probs, dtype=np.float64), 0.0),
        1.0 / move_temp,
    )
    scaled_sum = scaled.sum()
    probs = (
        scaled / scaled_sum
        if scaled_sum > 0
        else np.full(action_size, 1.0 / action_size, dtype=np.float64)
    )
    return int(np.random.choice(action_size, p=probs))


class Node:
    def __init__(self,
                 hiddenState:Optional[Tensor],
                 prior=0.0,
                 reward:float =0,
                action:Optional[Action]=None,
                 parent:Optional['Node']=None,
                 to_play:int=0):
        self.hiddenState:Optional[Tensor]= hiddenState.detach().cpu() if hiddenState is not None else None
        self.parent:Optional['Node']= parent
        self.children:Dict['Action','Node']={}
        self.reward :float=reward
        self.visit_count: int = 0
        self.to_play: Any = to_play
        self.prior: float = prior
        self.value_sum: float = 0.0
        self.action:Optional[Action]=action

    def is_expanded(self):
        return len(self.children)>0

    def get_value(self):
        if self.visit_count==0:
            return 0.0
        else:
            return self.value_sum/self.visit_count

    def get_ucb(self,child:'Node',minMaxstats : MinMaxStats)->float:
        qScore=0.0
        cPUCT = (Arguments.cIntialConst.value + math.log((self.visit_count+Arguments.cBaseConst.value+1)/Arguments.cBaseConst.value))
        if child.visit_count > 0:
            child_val = (
                child.get_value()
                if child.to_play == self.to_play
                else -child.get_value()
            )
            q_val = child.reward + Arguments.discount.value * child_val
            qScore = minMaxstats.normalize(q_val)
        uScore = cPUCT*child.prior*(math.sqrt(max(self.visit_count, 1))/(child.visit_count+1))
        return qScore + uScore

    def select_best_child(self,minMaxStat:MinMaxStats)->'Node':
        assert len(self.children) > 0 , "No child found of current node"
        best_child:Optional[Node] = None
        best_ucb = float('-inf')

        for child in self.children.values():
            childUcb = self.get_ucb(child,minMaxStat)
            if best_child is None or childUcb>best_ucb :
                best_ucb=childUcb
                best_child = child

        if best_child is not None:
            return best_child
        raise RuntimeError('Something went wrong')

    def expand_node(self,policy):
        self.children = {}
        next_player = 1 - self.to_play
        for actionidx, prob in enumerate(policy):
            p = float(prob.item()) if hasattr(prob, "item") else float(prob)
            if p > 0.0:
                action= Action(actionidx)
    
                child = Node(prior=p,
                             parent=self,
                             hiddenState=None,
                             action=action,
                             reward=0.0,
                             to_play=next_player
                           )
                self.children[action]=child

    @staticmethod
    def backpropagate_path(
        search_path: List['Node'],
        leaf_value: float,
        discount: float,
        minMaxStat: MinMaxStats,
    ) -> None:
        if not search_path:
          return
        value = float(leaf_value)
        for node in reversed(search_path):
            node.visit_count += 1
            node.value_sum += value

            if node.parent is not None:
                # Step value up to parent's perspective (negate if turn changed)
                parent_val = (
                    value if node.parent.to_play == node.to_play else -value
                )
                q_from_parent = node.reward + discount * (
                    node.get_value()
                    if node.parent.to_play == node.to_play
                    else -node.get_value()
                )
                minMaxStat.update(q_from_parent)
                value = node.reward + discount * parent_val
            


class SPG():
    def __init__(self,game:type[Game]):
        self.game = game()
        self.memory=[]
        self.root:Optional[Node]=None
        self.node:Optional[Node]=None
        self.index=0

class MCTSParallel():
    def __init__(self,
                 representationFunction:RepresentationFunction,
                 dynamicFunction:DynamicFunction,
                 predictionFunction:PredictionFunction,
                 actionSize:int=3,
                 device:torch.device | str='cpu'):
        self.representationFunction = representationFunction
        self.dynamicFunction= dynamicFunction
        self.predictionFunction = predictionFunction
        self.device=device
        self.actionSize:int =actionSize

    @torch.no_grad()
    def infer(
        self,
        spGames: List[SPG],
        temperature: float = 0.0,
        num_searches: Optional[int] = None,
    ) -> List[Action]:
        """Run MCTSParallel search in eval mode and return chosen Actions for each game."""
        self.representationFunction.eval()
        self.dynamicFunction.eval()
        self.predictionFunction.eval()
        self.search(spGames, num_searches=num_searches)

        chosen_actions: List[Action] = []
        for spg in spGames:
            action_probs = np.zeros(self.actionSize, dtype=np.float32)
            if spg.root is not None:
                for child in spg.root.children.values():
                    if child and child.action is not None:
                        action_probs[child.action.index] = child.visit_count
            total = action_probs.sum()
            if total > 0:
                action_probs /= total
            else:
                action_probs.fill(1.0 / self.actionSize)

            if temperature <= 0.0:
                chosen_actions.append(Action(int(np.argmax(action_probs))))
            else:
                scaled = np.power(np.maximum(action_probs, 0.0), 1.0 / temperature)
                scaled_sum = scaled.sum()
                probs = (
                    scaled / scaled_sum
                    if scaled_sum > 0
                    else np.full(self.actionSize, 1.0 / self.actionSize)
                )
                chosen_actions.append(Action(int(np.random.choice(self.actionSize, p=probs))))
        return chosen_actions
 
        
    @torch.no_grad()
    def search(self, spGames:List[SPG], num_searches: Optional[int] = None,add_noise:bool=True):

        if not spGames : 
            return
        minMaxStat= MinMaxStats(None)
        neutralState = torch.stack([spg.game.make_image(-1).cpu().detach() for spg in spGames])
        hiddenNeutralState:Tensor = self.representationFunction(
                                 neutralState.to(device=self.device).float()
                                )                        
        policy,_ = self.predictionFunction(hiddenNeutralState)
        policy = torch.softmax(policy,dim=1).cpu().numpy()
        if add_noise:
            orgpolicy =(1 - Arguments.dirichlet_epsilon.value)*policy
            randpolicy = Arguments.dirichlet_epsilon.value * \
            np.random.dirichlet([Arguments.dirichlet_alpha.value]*spGames[0].game.action_size(),size=policy.shape[0])
            policy = orgpolicy + randpolicy

       
        for i,spg in enumerate(spGames):
            root = Node(prior=1.0, parent=None,hiddenState=hiddenNeutralState[i],
                        to_play=spg.game.to_play().id)
            spg.node = None
            root.expand_node(policy[i])  # creates child Nodes with prior = priors[i][a]
            spg.root = root

        searches = Arguments.num_searches.value if num_searches is None else num_searches
        for _ in range(searches):
            search_paths: Dict[int, List[Node]] = {}
            expandable_indices: List[int] = []
            for idx,spg in enumerate(spGames):
                if spg.root is None:
                    continue
                
                node: Node = spg.root
                path: List[Node]=[node]
                while node.is_expanded():
                    node = node.select_best_child(minMaxStat=minMaxStat)
                    path.append(node)
                spg.node = node
                search_paths[idx]=path
                if node.parent is not None and node.action is not None and node.parent.hiddenState is not None:
                    expandable_indices.append(idx)
            if not expandable_indices:
                continue


            hiddenStates = torch.stack(
                [spGames[mappingIdx].node.parent.hiddenState for mappingIdx in expandable_indices]  # type: ignore[union-attr]
            ).to(device=self.device, dtype=torch.float32)
            actions_tensor = torch.tensor(
                    [
                        spGames[idx].node.action.index  # type: ignore[union-attr]
                        for idx in expandable_indices
                    ],
                    device=self.device,
                    dtype=torch.long,
                )
            
            leaf_hiddens, leaf_rewards = self.dynamicFunction(
            hiddenStates, actions_tensor
                 )
            leaf_logits, leaf_values = self.predictionFunction(leaf_hiddens)
            leaf_probs = torch.softmax(leaf_logits, dim=1).cpu().numpy()
        

            for batch_i, game_idx in enumerate(expandable_indices):
                spg = spGames[game_idx]
                leaf_node = spg.node
                if leaf_node is None:
                    continue
                leaf_node.hiddenState = leaf_hiddens[batch_i].detach().cpu()
                leaf_node.reward = float(leaf_rewards[batch_i].squeeze().item())
                leaf_node.expand_node(
                    leaf_probs[batch_i],
                )
                Node.backpropagate_path(
                    search_paths[game_idx],
                    leaf_value=float(leaf_values[batch_i].squeeze().item()),
                    discount=Arguments.discount.value,
                    minMaxStat=minMaxStat,
                )

    @torch.no_grad()
    def dynamicStageProcess(
        self,
        hiddenNeutralState: Tensor,
        actionSize: int,
        
    ) -> Tuple[Tensor, Tensor]:
        """Expand hidden states across all actions and run the dynamics function.

        Returns:
            Tuple of ``(rewards, next_hidden_5d)`` with shapes ``(B, A)`` and
            ``(B, A, C, H, W)``.
        """
        B, C, H, W = hiddenNeutralState.shape
        A = actionSize
        device = hiddenNeutralState.device
        expanded_hidden = hiddenNeutralState.repeat_interleave(repeats=A, dim=0)
        all_action = torch.arange(A, device=device, dtype=torch.long).repeat(B)
        nextHiddenStateWithActionState, rewardWithAction = self.dynamicFunction(
            expanded_hidden, all_action
        )
        next_hidden_5d = nextHiddenStateWithActionState.view(B, A, C, H, W)
        rewards = rewardWithAction.view(B, A)
        return rewards, next_hidden_5d


            

class MCTS:
    """Single-game MCTS used for live gameplay and evaluation."""

    def __init__(
        self,
        representationFunction: RepresentationFunction,
        dynamicFunction: DynamicFunction,
        predictionFunction: PredictionFunction,
        actionSize: int = 3,
        device: torch.device | str = "cpu",
    ) -> None:
        self.representationFunction = representationFunction
        self.dynamicFunction = dynamicFunction
        self.predictionFunction = predictionFunction
        self.actionSize = actionSize
        self.device = device

    @torch.no_grad()
    def search(
        self,
        game: Game,
        player: Optional[int] = None,
        minMaxStat: Optional[MinMaxStats] = None,
        num_searches: Optional[int] = None,
    ) -> np.ndarray:
        """Run MCTS simulations from the current game state and return action probabilities."""
        if minMaxStat is None:
            minMaxStat = MinMaxStats(None)

        active_player = game.to_play().id if player is None else player
        obs = game.make_image(-1, player=active_player).unsqueeze(0).to(
            device=self.device, dtype=torch.float32
        )
        hidden_root = self.representationFunction(obs)
        policy_logits, _ = self.predictionFunction(hidden_root)
        priors = torch.softmax(policy_logits, dim=1).squeeze(0).cpu().numpy()
        root = Node(prior=1.0, parent=None, hiddenState=hidden_root[0], to_play=active_player)
        root.expand_node(priors)

        searches = Arguments.num_searches.value if num_searches is None else num_searches
        for _ in range(searches):
            node = root
            search_path = [root]
            while node.is_expanded():
                node = node.select_best_child(minMaxStat=minMaxStat)
                search_path.append(node)

            parent = node.parent
            if parent is None or parent.hiddenState is None or node.action is None:
                continue

            action_tensor = torch.tensor([node.action.index], device=self.device, dtype=torch.long)
            leaf_hidden, leaf_reward = self.dynamicFunction(
                parent.hiddenState.unsqueeze(0).to(device=self.device, dtype=torch.float32),
                action_tensor,
            )
            leaf_policy_logits, leaf_value = self.predictionFunction(leaf_hidden)
            leaf_priors = torch.softmax(leaf_policy_logits, dim=1).squeeze(0).cpu().numpy()

            
            
            node.hiddenState = leaf_hidden[0].detach().cpu()
            node.reward = float(leaf_reward[0].squeeze().item())
            node.expand_node(leaf_priors)
            Node.backpropagate_path(
                search_path,
                leaf_value=float(leaf_value[0].squeeze().item()),
                discount=Arguments.discount.value,
                minMaxStat=minMaxStat,
            )

        action_probs = np.zeros(self.actionSize, dtype=np.float32)
        for child in root.children.values():
            if child.action is not None:
                action_probs[child.action.index] = child.visit_count
        total = action_probs.sum()
        if total > 0:
            action_probs /= total
        else:
            action_probs.fill(1.0 / self.actionSize)
        return action_probs


class MuZero:
    """Single-game MuZero agent for playing and evaluating with a trained checkpoint."""

    def __init__(
        self,
        representationFunction: RepresentationFunction,
        dynamicFunction: DynamicFunction,
        predictionFunction: PredictionFunction,
        actionSize: int = 3,
        device: torch.device | str = "cpu",
    ) -> None:
        self.representationFunction = representationFunction
        self.dynamicFunction = dynamicFunction
        self.predictionFunction = predictionFunction
        self.actionSize = actionSize
        self.device = device
        self.mcts = MCTS(
            representationFunction=representationFunction,
            dynamicFunction=dynamicFunction,
            predictionFunction=predictionFunction,
            actionSize=actionSize,
            device=device,
        )

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load representation, dynamics, and prediction weights and switch to eval mode."""
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.representationFunction.load_state_dict(ckpt["representation"])
        self.dynamicFunction.load_state_dict(ckpt["dynamics"])
        self.predictionFunction.load_state_dict(ckpt["prediction"])
        self.representationFunction.eval()
        self.dynamicFunction.eval()
        self.predictionFunction.eval()

    def load_latest_checkpoint(
        self,
        checkpoint_dir: str = "src/checkpoint",
        preferred_name: Optional[str] = None,
    ) -> Optional[str]:
        """Load the latest model checkpoint from ``checkpoint_dir`` if available."""
        latest_path = find_latest_checkpoint(checkpoint_dir, preferred_name=preferred_name)
        if latest_path is None:
            return None
        self.load_checkpoint(latest_path)
        return latest_path

    @torch.no_grad()
    def select_action(
        self,
        game: Game,
        player: Optional[int] = None,
        temperature: float = 0.0,
        num_searches: Optional[int] = None,
    ) -> Action:
        """Choose an Action for ``player`` using single-game MCTS."""
        action_probs = self.mcts.search(
            game, player=player, num_searches=num_searches
        )
        if temperature <= 0.0:
            return Action(int(np.argmax(action_probs)))
        scaled = np.power(np.maximum(action_probs, 0.0), 1.0 / temperature)
        scaled_sum = scaled.sum()
        probs = (
            scaled / scaled_sum
            if scaled_sum > 0
            else np.full(self.actionSize, 1.0 / self.actionSize)
        )
        return Action(int(np.random.choice(self.actionSize, p=probs)))


class MuZeroParallel():
    """Parallel self-play and training orchestrator for MuZero."""

    def __init__(self,
                 representationFunction:RepresentationFunction,
                 dynamicFunction:DynamicFunction,
                 predictionFunction:PredictionFunction,
                  optimizer: torch.optim.Optimizer,
                  game : type[Game],
                  actionSize:int=3,
                 device:torch.device | str='cpu',
                 scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
                 checkpoint_dir: Optional[str] = None,
                 resume: bool = True,
                 replay_buffer_size: Optional[int] = None,
                 reset_lr: bool = False,
                ) -> None:
        self.representationFunction = representationFunction
        self.dynamicFunction= dynamicFunction
        self.predictionFunction = predictionFunction
        self.device=device
        self.optimizer = optimizer
        self.scheduler = (
            scheduler
            if scheduler is not None
            else torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(Arguments.num_iteration.value, 100),
                eta_min=1e-4,
            )
        )
        self.game = game
        self.actionSize=actionSize
        self.checkpoint_dir = checkpoint_dir
        self.reset_lr = reset_lr
        self._resumed_iteration = 0
        self._loaded_checkpoint_dir: Optional[str] = None
        buffer_maxlen = (
            Arguments.replay_buffer_size.value
            if replay_buffer_size is None
            else replay_buffer_size
        )
        self.replay_buffer: Deque[Game] = deque(maxlen=buffer_maxlen)
        self.mcts = MCTSParallel(representationFunction=self.representationFunction,
                            dynamicFunction=self.dynamicFunction,
                                 predictionFunction=predictionFunction,
                                device=device,
                                actionSize=actionSize)
        if checkpoint_dir is not None and resume:
            self._resumed_iteration = self.load_latest_checkpoint(
                checkpoint_dir, reset_lr=reset_lr
            )
            if self._resumed_iteration > 0:
                self._loaded_checkpoint_dir = os.path.abspath(checkpoint_dir)


    def selfPlay(self):
        finished_game : List[Game]=[]
        spGames = [SPG(self.game) for spg in range(Arguments.num_parallel_games.value)]

        while len(spGames)>0:
            self.mcts.search(spGames)
            for i in range(len(spGames))[::-1]:
                spg = spGames[i]
                action_probs = np.zeros(self.actionSize)
                if spg.root is None:
                    continue
                spg.game.store_search_statistics(spg.root)

                for child in spg.root.children.values():
                    if child and child.action is not None:
                        action_probs[child.action.index]= child.visit_count
                total_visits = action_probs.sum()
                if total_visits > 0:
                    action_probs /= total_visits
                else:
                    # Fallback if root children have 0 visits
                    action_probs.fill(1.0 / self.actionSize)

                action = select_action_from_probs(
                    action_probs=action_probs,
                    action_size=self.actionSize,
                    temperature=float(Arguments.temperature.value),
                    history_length=len(spg.game.history),
                )
                spg.game.apply(action=Action(action))

                if spg.game.terminal():
                    finished_game.append(spg.game)
                    del spGames[i]
        
        return finished_game


    def _build_unroll_batch(
        self,
        batch: List[Tuple[Game, int]],
        num_unroll_steps: int,
        td_steps: int,
        target_device: Optional[torch.device | str] = None,
        pin_memory: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Assemble CPU/GPU batch tensors for K-step MuZero unrolling."""
        dev = self.device if target_device is None else target_device
        non_blocking = pin_memory and torch.device(dev).type == "cuda"
        B = len(batch)

        obs_list: List[Tensor] = []
        actions_unroll = torch.zeros((B, num_unroll_steps), dtype=torch.long)
        target_values = torch.zeros((B, num_unroll_steps + 1), dtype=torch.float32)
        target_rewards = torch.zeros((B, num_unroll_steps + 1), dtype=torch.float32)
        target_policies = torch.zeros(
            (B, num_unroll_steps + 1, self.actionSize), dtype=torch.float32
        )
        policy_mask = torch.zeros((B, num_unroll_steps + 1), dtype=torch.float32)
        reward_mask = torch.zeros((B, num_unroll_steps + 1), dtype=torch.float32)

        for i, (g, pos) in enumerate(batch):
            player_at_pos = pos % 2
            obs_list.append(g.make_image(pos, player=player_at_pos))
            targets = g.make_target(
                pos, num_unroll_steps, td_steps, to_play=g.to_play()
            )

            for k in range(num_unroll_steps):
                if pos + k < len(g.history):
                    actions_unroll[i, k] = g.history[pos + k].index
                else:
                    actions_unroll[i, k] = random.randrange(self.actionSize)

            for k, (val, rew, pol) in enumerate(targets):
                target_values[i, k] = val
                if rew is not None:
                    target_rewards[i, k] = rew
                    reward_mask[i, k] = 1.0
                if len(pol) == self.actionSize:
                    target_policies[i, k] = torch.tensor(pol, dtype=torch.float32)
                    policy_mask[i, k] = 1.0

        obs_batch = torch.stack(obs_list, dim=0).float()
        if pin_memory and torch.device(dev).type == "cuda":
            obs_batch = obs_batch.pin_memory()
            actions_unroll = actions_unroll.pin_memory()
            target_values = target_values.pin_memory()
            target_rewards = target_rewards.pin_memory()
            target_policies = target_policies.pin_memory()
            policy_mask = policy_mask.pin_memory()
            reward_mask = reward_mask.pin_memory()

        return (
            obs_batch.to(device=dev, non_blocking=non_blocking),
            actions_unroll.to(device=dev, non_blocking=non_blocking),
            target_values.to(device=dev, non_blocking=non_blocking),
            target_rewards.to(device=dev, non_blocking=non_blocking),
            target_policies.to(device=dev, non_blocking=non_blocking),
            policy_mask.to(device=dev, non_blocking=non_blocking),
            reward_mask.to(device=dev, non_blocking=non_blocking),
        )

    def _save_replay_buffer(self, buffer_path: str) -> None:
        games = list(self.replay_buffer)

        def _write_pickle(tmp_path: str) -> None:
            with open(tmp_path, "wb") as f:
                pickle.dump(games, f)

        _atomic_write(buffer_path, _write_pickle)

    def _load_replay_buffer(self, buffer_path: str) -> None:
        if not os.path.isfile(buffer_path):
            return
        try:
            with open(buffer_path, "rb") as f:
                games = pickle.load(f)
        except (EOFError, pickle.UnpicklingError, OSError) as exc:
            print(
                f"Warning: failed to load replay buffer from '{buffer_path}' "
                f"({exc}); starting with an empty replay buffer."
            )
            self.replay_buffer.clear()
            return
        self.replay_buffer.clear()
        self.replay_buffer.extend(games)

    def train(
        self,
        games: Union[List[Game], Deque[Game]],
        num_unroll_steps: Optional[int] = None,
        td_steps: Optional[int] = None,
        num_batches: Optional[int] = None,
    ) -> float:
        """Train representation, dynamics, and prediction networks via K-step unrolling."""
        eligible_games = [g for g in games if len(g.history) > 0]
        if not eligible_games:
            return 0.0

        unroll_steps = (
            Arguments.num_unroll_steps.value
            if num_unroll_steps is None
            else num_unroll_steps
        )
        n_td = Arguments.td_steps.value if td_steps is None else td_steps
        batches_to_run = (
            Arguments.num_training_batches.value
            if num_batches is None
            else num_batches
        )
        batch_size = max(Arguments.batch_size.value, 2)
        total_loss = 0.0

        for _ in trange(batches_to_run, desc="Training"):
            batch = [
                (g := random.choice(eligible_games), random.randrange(len(g.history)))
                for _ in range(batch_size)
            ]
            (
                obs_batch,
                actions_unroll,
                target_values,
                target_rewards,
                target_policies,
                policy_mask,
                reward_mask,
            ) = self._build_unroll_batch(batch, unroll_steps, n_td)

            # Step 0: representation -> prediction
            hidden = self.representationFunction(obs_batch)
            pred_policy, pred_value = self.predictionFunction(hidden)

            loss_val = F.mse_loss(pred_value.squeeze(-1), target_values[:, 0])
            log_probs = F.log_softmax(pred_policy, dim=1)
            loss_pol = -(target_policies[:, 0] * log_probs).sum(dim=1)
            loss_pol = (loss_pol * policy_mask[:, 0]).sum() / policy_mask[:, 0].sum().clamp(min=1.0)
            loss = loss_val + loss_pol

            # Steps 1..K: dynamics -> prediction
            step_scale = 1.0 / max(unroll_steps, 1)
            for k in range(1, unroll_steps + 1):
                hidden, pred_reward = self.dynamicFunction(
                    hidden, actions_unroll[:, k - 1]
                )
                hidden.register_hook(lambda grad: grad * 0.5)
                pred_policy, pred_value = self.predictionFunction(hidden)

                step_val_loss = F.mse_loss(pred_value.squeeze(-1), target_values[:, k])

                step_rew_err = (pred_reward.squeeze(-1) - target_rewards[:, k]) ** 2
                step_rew_loss = (
                    (step_rew_err * reward_mask[:, k]).sum()
                    / reward_mask[:, k].sum().clamp(min=1.0)
                )

                log_probs = F.log_softmax(pred_policy, dim=1)
                step_pol_err = -(target_policies[:, k] * log_probs).sum(dim=1)
                step_pol_loss = (
                    (step_pol_err * policy_mask[:, k]).sum()
                    / policy_mask[:, k].sum().clamp(min=1.0)
                )

                loss = loss + step_scale * (step_val_loss + step_rew_loss + step_pol_loss)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.representationFunction.parameters())
                + list(self.dynamicFunction.parameters())
                + list(self.predictionFunction.parameters()),
                max_norm=5.0,
            )
            self.optimizer.step()

            total_loss += float(loss.detach().cpu().item())

        return total_loss / max(batches_to_run, 1)

    def _reset_optimizer_lr(self) -> None:
        """Reset optimizer param group LRs to the current scheduler's base LRs."""
        for group, base_lr in zip(
            self.optimizer.param_groups,
            getattr(self.scheduler, "base_lrs", ()),
        ):
            group["lr"] = base_lr

    def load_latest_checkpoint(
        self,
        checkpoint_dir: str = "src/checkpoint",
        preferred_name: Optional[str] = None,
        resume_optimizer: bool = True,
        reset_lr: Optional[bool] = None,
    ) -> int:
        """Resume weights, optimizer, scheduler, and iteration from the latest checkpoint.

        Returns:
            The next iteration index to run (``0`` if no checkpoint was found).
        """
        game_name = self.game.__name__
        if preferred_name is None:
            preferred_name = f"model_latest_{game_name}.pt"

        latest_path = find_latest_checkpoint(checkpoint_dir, preferred_name=preferred_name)
        if latest_path is None:
            return 0

        ckpt = torch.load(latest_path, map_location=self.device)
        self.representationFunction.load_state_dict(ckpt["representation"])
        self.dynamicFunction.load_state_dict(ckpt["dynamics"])
        self.predictionFunction.load_state_dict(ckpt["prediction"])

        if resume_optimizer:
            if "optimizer" in ckpt:
                self.optimizer.load_state_dict(ckpt["optimizer"])
            else:
                legacy_opt = os.path.join(
                    checkpoint_dir,
                    os.path.basename(latest_path).replace("model_", "optimizer_", 1),
                )
                if os.path.isfile(legacy_opt):
                    self.optimizer.load_state_dict(
                        torch.load(legacy_opt, map_location=self.device)
                    )
            if reset_lr is None:
                effective_reset_lr = self.reset_lr
            else:
                effective_reset_lr = reset_lr
            if effective_reset_lr:
                print(
                    "--reset-lr enabled; skipping saved scheduler state and "
                    "resetting LR to new scheduler config."
                )
                self._reset_optimizer_lr()
            elif "scheduler" in ckpt:
                saved_sched = ckpt["scheduler"]
                # Only load if the saved state matches the current scheduler class
                if isinstance(saved_sched, dict) and set(saved_sched.keys()) == set(
                    self.scheduler.state_dict().keys()
                ):
                    self.scheduler.load_state_dict(saved_sched)
                else:
                    print("Scheduler changed; resetting LR to new scheduler config.")
                    self._reset_optimizer_lr()

        last_iter = ckpt.get("iteration")
        if last_iter is None:
            # Infer iteration from legacy filename model_{iter}_{game}.pt if present
            parts = os.path.basename(latest_path).split("_")
            last_iter = int(parts[1]) if len(parts) >= 3 and parts[1].isdigit() else -1

        start_iteration = int(last_iter) + 1
        print(
            f"Resuming from latest checkpoint -> {latest_path} "
            f"(next iteration={start_iteration + 1})"
        )
        return start_iteration

    @torch.no_grad()
    def infer(
        self,
        spGames: List[SPG],
        temperature: float = 0.0,
        num_searches: Optional[int] = None,
        checkpoint_dir: Optional[str] = None,
    ) -> List[Action]:
        """Run batched MCTS inference via ``MuZeroParallel``, optionally resuming from checkpoint."""
        target_dir = checkpoint_dir or self.checkpoint_dir
        if checkpoint_dir is not None:
            self.load_latest_checkpoint(target_dir, resume_optimizer=False)
        return self.mcts.infer(
            spGames, temperature=temperature, num_searches=num_searches
        )

    def learn(
        self,
        checkpoint_dir: Optional[str] = None,
        resume: bool = True,
        reset_lr: Optional[bool] = None,
    ) -> None:
        """Run alternating self-play and fixed-batch training over a rolling replay buffer."""
        target_dir = checkpoint_dir or self.checkpoint_dir or "src/checkpoint"
        os.makedirs(target_dir, exist_ok=True)
        game_name = self.game.__name__
        num_iterations = Arguments.num_iteration.value
        num_training_batches = Arguments.num_training_batches.value
        num_selfplay_batches = max(
            1,
            Arguments.num_selfPlay_iterations.value
            // Arguments.num_parallel_games.value,
        )

        latest_name = f"model_latest_{game_name}.pt"
        buffer_path = os.path.join(target_dir, f"replay_buffer_latest_{game_name}.pkl")
        start_iteration = 0
        abs_target_dir = os.path.abspath(target_dir)
        if resume:
            if self._loaded_checkpoint_dir == abs_target_dir:
                start_iteration = self._resumed_iteration
            else:
                start_iteration = self.load_latest_checkpoint(
                    target_dir, preferred_name=latest_name, reset_lr=reset_lr
                )
                self._loaded_checkpoint_dir = abs_target_dir
                self._resumed_iteration = start_iteration
            if start_iteration > 0 and len(self.replay_buffer) == 0:
                self._load_replay_buffer(buffer_path)

        if start_iteration >= num_iterations:
            print(
                f"Checkpoint already completed {start_iteration}/{num_iterations} iterations; "
                f"skipping training."
            )
            return

        model_path = os.path.join(target_dir, latest_name)
        for iteration in trange(start_iteration, num_iterations, desc="Iterations"):
            current_lr = self.optimizer.param_groups[0]["lr"]
            print(f"[Iteration {iteration + 1}/{num_iterations}] Starting self-play (lr={current_lr:.6f})...")

            self.representationFunction.eval()
            self.dynamicFunction.eval()
            self.predictionFunction.eval()
            new_games: List[Game] = []
            for _ in trange(num_selfplay_batches, desc="Self-Play"):
                new_games.extend(self.selfPlay())
            self.replay_buffer.extend(new_games)

            print(
                f"[Iteration {iteration + 1}/{num_iterations}] Collected {len(new_games)} games "
                f"(replay_buffer={len(self.replay_buffer)}/{self.replay_buffer.maxlen}). "
                f"Training {num_training_batches} batches..."
            )
            self.representationFunction.train()
            self.dynamicFunction.train()
            self.predictionFunction.train()
            avg_loss = self.train(self.replay_buffer, num_batches=num_training_batches)
            print(f"[Iteration {iteration + 1}/{num_iterations}] loss={avg_loss:.4f}")

            self.scheduler.step()

            checkpoint_payload = {
                "iteration": iteration,
                "representation": self.representationFunction.state_dict(),
                "dynamics": self.dynamicFunction.state_dict(),
                "prediction": self.predictionFunction.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
            }
            _atomic_write(model_path, lambda tmp: torch.save(checkpoint_payload, tmp))
            self._save_replay_buffer(buffer_path)
            self._resumed_iteration = iteration + 1
            self._loaded_checkpoint_dir = abs_target_dir
            print(f"[Iteration {iteration + 1}/{num_iterations}] Updated latest checkpoint -> {model_path}")