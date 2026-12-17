from typing import Tuple

lazy import torch
lazy import torch.nn.functional as F
lazy from torch import Tensor, nn

device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"

class NetworkOutput:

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


class ResBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.seqential = nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(x + self.seqential(x))


class RepresentationFunction(nn.Module):
    def __init__(
        self,
        inputChannels,
        hiddenChannels=64,
        resblocks=2,
        numFrames=2,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.numFrames = numFrames
        self.inputChannels = inputChannels
        self.seqFlow = nn.Sequential(
            nn.Conv2d(inputChannels * numFrames, hiddenChannels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(hiddenChannels),
            nn.ReLU(),
        )
        self.resflow = nn.Sequential(*[ResBlock(hiddenChannels) for _ in range(resblocks)])

    def forward(self, x: Tensor) -> Tensor:
        """Requires the input tensor of the shape (B,T,C,H,W)"""
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            x = x.reshape(b, t * c, h, w)
            if t<self.numFrames:
                padding = torch.zeros(size=(b,(self.numFrames-t)*c,h,w),dtype=x.dtype,device=x.device)
                x=torch.concat((padding,x),dim=1)
        else:
            raise Exception(f'Expected 5d tensor of shape (B,T,C,H,W) got {x.ndim}')
        out = self.seqFlow(x)
        out = self.resflow(out)
        return _normalize_hidden_state(out)


class PredictionFunction(nn.Module):
    def __init__(
        self,
        hiddenChannels=64,
        actionSize=3,
        downscalechannel=16,
        hiddenStateHeight=8,
        hiddenStateWidth=8,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.Seq = nn.Sequential(
            nn.Conv2d(hiddenChannels, downscalechannel, 1, 1, bias=False),
            nn.BatchNorm2d(downscalechannel),
            nn.ReLU(),
            nn.Flatten(),
        )
        flattenval = downscalechannel * hiddenStateHeight * hiddenStateWidth
        self.policyLinearLayer = nn.Linear(flattenval, actionSize)
        self.valueLinearLayer = nn.Linear(flattenval, 1)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        out = self.Seq(x)
        policy = self.policyLinearLayer(out)
        value = self.valueLinearLayer(out)
        return policy, value


class DynamicFunction(nn.Module):
    def __init__(
        self,
        hiddenChannels=64,
        actionSize=3,
        resblocks=2,
        hiddenStateHeight=8,
        hiddenStateWidth=8,
        downScaleChannels=16,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.numAction = actionSize
        self.covIn = nn.Conv2d(hiddenChannels + actionSize, hiddenChannels, 3, 1, 1, bias=False)
        self.b1 = nn.BatchNorm2d(hiddenChannels)
        self.resflow = nn.Sequential(*[ResBlock(hiddenChannels) for _ in range(resblocks)])
        self.rewardFlow = nn.Sequential(
            nn.Conv2d(hiddenChannels, downScaleChannels, 1, 1, bias=False),
            nn.BatchNorm2d(downScaleChannels),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(downScaleChannels * hiddenStateHeight * hiddenStateWidth, 1),
        )

    def forward(self, hiddenState: Tensor, action: Tensor) -> Tuple[Tensor, Tensor]:
        # action shape (B, int)
        # Hidden state (B, 64, 8, 8)
        action = action.to(device=hiddenState.device, dtype=torch.long)
        oneHotAction = F.one_hot(action, num_classes=self.numAction).to(dtype=hiddenState.dtype)
        _, _, h, w = hiddenState.shape
        planes = oneHotAction[:, :, None, None].expand(-1, -1, h, w)
        combinedState = torch.cat([hiddenState, planes], dim=1)
        out = F.relu(self.b1(self.covIn(combinedState)), inplace=True)
        out = self.resflow(out)
        reward = self.rewardFlow(out)
        out = _normalize_hidden_state(out)
        return out, reward

def _normalize_hidden_state(x: Tensor) -> Tensor:
  """Min-max scale each (C, H, W) latent state in the batch to [0, 1]."""
  flat = x.view(x.shape[0], -1)
  min_val = flat.min(dim=1, keepdim=True).values.view(-1, 1, 1, 1)
  max_val = flat.max(dim=1, keepdim=True).values.view(-1, 1, 1, 1)
  scale = (max_val - min_val).clamp(min=1e-5)
  return (x - min_val) / scale
