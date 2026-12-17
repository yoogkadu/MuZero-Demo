import glob
import os

from EnumClass import Colors, Direction, Flags, Objects
from model import Arena, Snake


class AiSnakeController:
    def __init__(
        self,
        arena: Arena,
        x=5,
        y=5,
        headColor=Colors.BLUE1.value,
        bodyColor=Colors.BLUE2.value,
        id=Objects.SNAKEPLAYER.value,
    ):
        self.snake = Snake(
            x=x,
            y=y,
            arena=arena,
            direction=Direction.RIGHT,
            headcolor=headColor,
            bodycolor=bodyColor,
            id=id,
        )
        self.move_interval = 0.07  # Speed: Move every 0.07 seconds
        self.move_timer = 0.0      # Accumulator to track time passed
        self.next_direction = Direction.RIGHT

    def timeIndependentUpdate(self, arena: Arena, action):
        self.snake.direction = self.snake.translate(self.snake.direction, action)
        flag: Flags = self.snake.move(self.snake.direction, arena)
        if flag == Flags.HitItselfOrBorder:
            self.snake.reset(arena)

        return flag

    def copy(self, new_arena: Arena):
        cls = self.__class__
        new_controller = cls.__new__(cls)
        new_controller.snake = self.snake.copy()
        new_controller.move_interval = self.move_interval
        new_controller.move_timer = self.move_timer
        new_controller.next_direction = self.next_direction
        return new_controller


def get_latest_model_path(model_dir="checkpoints"):
    if not os.path.exists(model_dir):
        return None
    files = [
        f
        for f in glob.glob(os.path.join(model_dir, "*.pt"))
        if not os.path.basename(f).startswith(("optimizer_", "multicore_optimizer_"))
    ]
    if not files:
        return None
    return max(files, key=os.path.getmtime)
