from typing import List, Tuple

import numpy as np

from EnumClass import Colors

# This maps the integer value of each object in the Objects enum to a color.
# The order must match the integer values of the Objects enum.
colors = np.array(
    [
        Colors.BLACK.value,         # 0: EMPTY
        Colors.BORDER_COLOR.value,  # 1: BORDER
        Colors.RED.value,           # 2: NORMALFRUIT
        Colors.BLUE2.value,         # 3: SNAKEPLAYER (Body)
        Colors.CRIMSON.value,       # 4: SNAKEAI (Body)
        Colors.BLUE2.value,         # 5: SNAKEPLAYER2
        Colors.RED.value,           # 6: NORMALFRUIT2
        Colors.RED.value,           # 7: NORMALFRUIT3
        Colors.BLUE1.value,         # 8: SNAKEPLAYER_HEAD
        Colors.BRIGHT_RED.value,    # 9: SNAKEAI_HEAD
    ]
)


def compute_color_gradient(
    length: int,
    start_rgb: Tuple[int, int, int],
    end_rgb: Tuple[int, int, int],
) -> List[Tuple[int, int, int]]:
    """Return a linear RGB gradient of ``length`` steps from ``start_rgb`` to ``end_rgb``."""
    if length <= 0:
        return []
    if length == 1:
        return [tuple(int(c) for c in start_rgb)]

    gradient: List[Tuple[int, int, int]] = []
    denom = length - 1
    for idx in range(length):
        t = idx / denom
        rgb = tuple(
            int(round(start_rgb[ch] * (1.0 - t) + end_rgb[ch] * t))
            for ch in range(3)
        )
        gradient.append(rgb)
    return gradient
