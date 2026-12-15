
import torch
from typing import List
def make_image(self, state_index: int) -> torch.Tensor:
    """Return stacked observation frames of shape (T, C, H, W)."""
    idx = state_index if state_index >= 0 else len(self.observations) + state_index
    if idx < 0 or idx >= len(self.observations):
        raise IndexError(
            f"state_index {state_index} out of range for {len(self.observations)} observations"
        )

    frames: List[torch.Tensor] = []
    for offset in range(self.num_frames - 1, -1, -1):
        frame_idx = idx - offset
        if frame_idx < 0:
            frames.append(
                torch.zeros(
                    (self.num_channels, self.height, self.width),
                    dtype=torch.float32,
                )
            )
        else:
            frames.append(self._encode_frame(observations[frame_idx]))

    return torch.stack(frames, dim=0)