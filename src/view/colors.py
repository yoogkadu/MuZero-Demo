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
        Colors.BLUE1.value,         # 4: SNAKEAI (Body)
        Colors.BLUE2.value,         # 5: SNAKEPLAYER2
        Colors.RED.value,           # 6: NORMALFRUIT2
        Colors.RED.value,           # 7: NORMALFRUIT3
        Colors.BLUE1.value,         # 8: SNAKEPLAYER_HEAD
        Colors.DARKBLUE.value,      # 9: SNAKEAI_HEAD
    ]
)
