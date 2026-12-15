import math
import os
import random
from collections import deque, namedtuple
from typing import Any, Deque, Dict, List, Optional, Tuple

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
from game import Game
from .networks import DynamicFunction, NetworkOutput, PredictionFunction, RepresentationFunction





class Node:
    def __init__(self,
                 hiddenState:Tensor,
                 prior=0.0,
                 reward:float =0,
                action:Optional[Action]=None,
                 parent:Optional['Node']=None,
                 to_play:int=0):
        self.hiddenState:Tensor= hiddenState.detach().cpu()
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
        cPUCT = (Arguments.cIntialConst.value + math.log((self.visit_count+Arguments.cBaseConst.value+1)/Arguments.cBaseConst.value))
        qScore = 0.0 if child.visit_count==0 else minMaxstats.normalize(child.get_value())
        uScore = cPUCT*child.prior*(math.sqrt(self.visit_count)/(child.visit_count+1))
        return qScore + uScore

    def select_best_child(self,minMaxStat:MinMaxStats)->'Node':
        assert len(self.children) > 0 , "No child found of current node"
        best_child:Optional[Node] = None
        best_ucb = float('-inf')

        for child in self.children.values():
            childUcb = self.get_ucb(child,minMaxStat)
            if childUcb>best_ucb or best_ucb is None:
                best_ucb=childUcb
                best_child = child

        if best_child is not None:
            return best_child
        raise RuntimeError('Something went wrong')

    def expand_node(self,policy,nextHiddenState:Tensor,reward:Tensor):
        for actionidx, prob in enumerate(policy):
            p = float(prob.item()) if hasattr(prob, "item") else float(prob)
            if p > 0.0:
                action= Action(actionidx)
                r = (
                        float(reward[actionidx].item())
                        if hasattr(reward[actionidx], "item")
                        else float(reward[actionidx])
                    )
                child = Node(prior=p,
                             parent=self,
                             hiddenState=nextHiddenState[actionidx].detach().cpu(),
                             action=Action(actionidx),
                             reward=r)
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
        leaf_player = search_path[-1].to_play
        value = float(leaf_value)
        for node in reversed(search_path):
            signed_value = value if node.to_play == leaf_player else -value
            node.visit_count += 1
            node.value_sum += signed_value
            minMaxStat.update(node.get_value())
            value = node.reward + discount * value
    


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
    def search(self, spGames:List[SPG]):

        if spGames is None: 
            return
        minMaxStat= MinMaxStats(None)
        neutralState = torch.stack([spg.game.make_image(-1).cpu().detach() for spg in spGames])
        hiddenNeutralState:Tensor = self.representationFunction(
                                 neutralState.to(device=self.device).float()
                                )                        
        policy,value = self.predictionFunction(hiddenNeutralState)
        policy = torch.softmax(policy,dim=1).cpu().numpy()
        orgpolicy =(1 - Arguments.dirichlet_epsilon.value)*policy
        randpolicy = Arguments.dirichlet_epsilon.value * \
        np.random.dirichlet([Arguments.dirichlet_alpha.value]*spGames[0].game.action_size(),size=policy.shape[0])
        policy = orgpolicy + randpolicy

        rewards, next_hidden_5d = self.dynamicStageProcess(
            hiddenNeutralState, self.actionSize
        )
        
        for i,spg in enumerate(spGames):
            root = Node(prior=1.0, parent=None,hiddenState=hiddenNeutralState[i])
            spg.node = None
            root.expand_node(policy[i],next_hidden_5d[i],rewards[i])  # creates child Nodes with prior = priors[i][a]
            spg.root = root

        for _ in range(Arguments.num_searches.value):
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
                if node.parent is not None and node.action is not None:
                    expandable_indices.append(idx)
            if not expandable_indices:
                continue


            hiddenStates = torch.stack(
                [spGames[mappingIdx].node.hiddenState for mappingIdx in expandable_indices if spGames is not None] # type: ignore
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
            child_rewards_2d, child_next_hiddens_5d = self.dynamicStageProcess(
                leaf_hiddens, self.actionSize
            )

            for batch_i, game_idx in enumerate(expandable_indices):
                spg = spGames[game_idx]
                leaf_node = spg.node
                if leaf_node is None:
                    continue
                leaf_node.hiddenState = leaf_hiddens[batch_i].detach().cpu()
                leaf_node.reward = float(leaf_rewards[batch_i].squeeze().item())
                leaf_node.expand_node(
                    leaf_probs[batch_i],
                    child_next_hiddens_5d[batch_i],
                    child_rewards_2d[batch_i],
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
        player: int = 0,
        minMaxStat: Optional[MinMaxStats] = None,
    ) -> np.ndarray:
        """Run MCTS simulations from the current game state and return action probabilities."""
        if minMaxStat is None:
            minMaxStat = MinMaxStats(None)

        obs = game.make_image(-1, player=player).unsqueeze(0).to(
            device=self.device, dtype=torch.float32
        )
        hidden_root = self.representationFunction(obs)
        policy_logits, _ = self.predictionFunction(hidden_root)
        priors = torch.softmax(policy_logits, dim=1).squeeze(0).cpu().numpy()

        # Expand all root children in one batched dynamics pass
        expanded_hidden = hidden_root.repeat_interleave(self.actionSize, dim=0)
        all_actions = torch.arange(self.actionSize, device=self.device, dtype=torch.long)
        next_hidden, rewards = self.dynamicFunction(expanded_hidden, all_actions)

        root = Node(prior=1.0, parent=None, hiddenState=hidden_root[0])
        root.expand_node(priors, next_hidden, rewards.squeeze(-1))

        for _ in range(Arguments.num_searches.value):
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

            leaf_expanded = leaf_hidden.repeat_interleave(self.actionSize, dim=0)
            leaf_next_hidden, leaf_rewards = self.dynamicFunction(leaf_expanded, all_actions)
            node.hiddenState = leaf_hidden[0].detach().cpu()
            node.reward = float(leaf_reward[0].squeeze().item())
            node.expand_node(leaf_priors, leaf_next_hidden, leaf_rewards.squeeze(-1))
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

    @torch.no_grad()
    def select_action(
        self,
        game: Game,
        player: int = 0,
        temperature: float = 0.0,
    ) -> Action:
        """Choose an Action for ``player`` using single-game MCTS."""
        action_probs = self.mcts.search(game, player=player)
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
                T_max=max(Arguments.num_iteration.value, 1),
                eta_min=1e-5,
            )
        )
        self.game = game
        self.actionSize=actionSize
        self.mcts = MCTSParallel(representationFunction=self.representationFunction,
                            dynamicFunction=self.dynamicFunction,
                                 predictionFunction=predictionFunction,
                                device=device,
                                actionSize=actionSize)


    def selfPlay(self):
        returnMemory = []
        player=1
        spGames = [SPG(self.game) for spg in range(Arguments.num_parallel_games.value)]

        while len(spGames)>0:
            self.mcts.search(spGames)
            hidden_states: list[torch.Tensor] = []
            action_list: list[int] = []
            for i in range(len(spGames))[::-1]:
                spg = spGames[i]
                action_probs = np.zeros(self.actionSize)
                if spg.root is not None:
                    for child in spg.root.children.values():
                        if child and child.action is not None:
                            action_probs[child.action.index]= child.visit_count
                total_visits = action_probs.sum()
                if total_visits > 0:
                    action_probs /= total_visits
                else:
                    # Fallback if root children have 0 visits
                    action_probs.fill(1.0 / self.actionSize)

                if spg.root is not None:
                    spg.memory.append((spg.root.hiddenState,action_probs,player))
                    temp = Arguments.temperature.value
                    if temp == 0:
                        action = int(np.argmax(action_probs))
                    else:
                        scaled = np.power(np.maximum(action_probs, 0.0), 1.0 / temp)
                        scaled_sum = scaled.sum()
                        probs = (
                            scaled / scaled_sum
                            if scaled_sum > 0
                            else np.full(self.actionSize, 1.0 / self.actionSize)
                        )
                        action = int(np.random.choice(self.actionSize, p=probs))
                    value = spg.game.apply(action=Action(action), player=player)
                    is_terminal = spg.game.terminal()

                    if is_terminal:
                        for hist_neutral_state, hist_action_probs, hist_player in spg.memory:
                            hist_outcome = value if hist_player == player else -value
                            returnMemory.append((
                                hist_neutral_state,
                                hist_action_probs,
                                hist_outcome
                            ))
                        del spGames[i]
            player=-player
        return returnMemory  


    def train(self, memory: List[Tuple[Tensor, np.ndarray, float]]) -> float:
        """Train the prediction network on a replay memory list for one epoch."""
        if not memory:
            return 0.0

        random.shuffle(memory)
        batch_size = Arguments.batch_size.value
        total_loss = 0.0
        num_batches = 0

        for batchIdx in range(0, len(memory), batch_size):
            sample = memory[batchIdx : batchIdx + batch_size]
            states, policy_targets, value_targets = zip(*sample)

            state = torch.stack(
                [s.detach().clone() for s in states]
            ).to(dtype=torch.float32, device=self.device)
            policy_targets_t = torch.tensor(
                np.array(policy_targets), dtype=torch.float32, device=self.device
            )
            value_targets_t = torch.tensor(
                np.array(value_targets).reshape(-1, 1),
                dtype=torch.float32,
                device=self.device,
            )

            out_policy, out_value = self.predictionFunction(state)

            policy_loss = F.cross_entropy(out_policy, policy_targets_t)
            value_loss = F.mse_loss(out_value, value_targets_t)
            loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += float(loss.detach().cpu().item())
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def learn(self, checkpoint_dir: str = "src/checkpoint") -> None:
        """Run alternating self-play and training iterations, saving checkpoints."""
        os.makedirs(checkpoint_dir, exist_ok=True)
        game_name = self.game.__name__
        num_iterations = Arguments.num_iteration.value
        num_epochs = Arguments.num_epochs.value
        num_selfplay_batches = max(
            1,
            Arguments.num_selfPlay_iterations.value
            // Arguments.num_parallel_games.value,
        )

        for iteration in trange(num_iterations, desc="Iterations"):
            current_lr = self.optimizer.param_groups[0]["lr"]
            print(f"[Iteration {iteration + 1}/{num_iterations}] Starting self-play (lr={current_lr:.6f})...")
            memory = []

            self.representationFunction.eval()
            self.dynamicFunction.eval()
            self.predictionFunction.eval()
            for _ in trange(num_selfplay_batches, desc="Self-Play"):
                memory += self.selfPlay()

            print(f"[Iteration {iteration + 1}/{num_iterations}] Self-play complete: {len(memory)} samples. Training {num_epochs} epochs...")
            self.representationFunction.train()
            self.dynamicFunction.train()
            self.predictionFunction.train()
            for epoch in trange(num_epochs, desc="Training"):
                avg_loss = self.train(memory)
                print(f"  [Epoch {epoch + 1}/{num_epochs}] loss={avg_loss:.4f}")

            self.scheduler.step()

            model_path = os.path.join(checkpoint_dir, f"model_{iteration}_{game_name}.pt")
            opt_path = os.path.join(checkpoint_dir, f"optimizer_{iteration}_{game_name}.pt")
            torch.save(
                {
                    "representation": self.representationFunction.state_dict(),
                    "dynamics": self.dynamicFunction.state_dict(),
                    "prediction": self.predictionFunction.state_dict(),
                },
                model_path,
            )
            torch.save(self.optimizer.state_dict(), opt_path)
            print(f"[Iteration {iteration + 1}/{num_iterations}] Saved checkpoint -> {model_path}")