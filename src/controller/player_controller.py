from collections import deque

import pygame

from EnumClass import Colors, Direction, Flags, Objects
from model import Arena, Snake
from .constants import KEY_TO_DIRECTION, OPPOSITE_DIRECTION


class PlayerSnakeController:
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
        self.direction_queue = deque(maxlen=2)

    def _enqueue_direction(self, new_dir: Direction):
        """Buffer a valid direction change without overwriting or allowing 180-degree reversals."""
        last_dir = self.direction_queue[-1] if self.direction_queue else self.snake.show_direction()
        if new_dir != last_dir and new_dir != OPPOSITE_DIRECTION.get(last_dir):
            self.direction_queue.append(new_dir)
            self.next_direction = new_dir

    def handle_event(self, event: pygame.event.Event):
        """Handle discrete KEYDOWN events so quick taps are never dropped."""
        if event.type != pygame.KEYDOWN:
            return
        if event.key in KEY_TO_DIRECTION:
            self._enqueue_direction(KEY_TO_DIRECTION[event.key])
        elif event.key == pygame.K_ESCAPE:
            self.direction_queue.clear()
            self.next_direction = Direction.NoDIR
        elif event.key == pygame.K_q:
            pygame.quit()
            raise SystemExit

    def handle_input(self):
        """Fallback polling check for currently held keys without clearing buffered input."""
        keys = pygame.key.get_pressed()
        for key, new_dir in KEY_TO_DIRECTION.items():
            if keys[key]:
                self._enqueue_direction(new_dir)
                return
        if keys[pygame.K_ESCAPE]:
            self.direction_queue.clear()
            self.next_direction = Direction.NoDIR
        elif keys[pygame.K_q]:
            pygame.quit()
            raise SystemExit

    def step(self, arena: Arena) -> Flags:
        """Execute a single fixed-timestep movement tick."""
        if self.direction_queue:
            self.snake.direction = self.direction_queue.popleft()
        elif self.next_direction == Direction.NoDIR:
            self.snake.direction = Direction.NoDIR

        flag: Flags = self.snake.move(self.snake.direction, arena)
        if flag == Flags.HitItselfOrBorder:
            self.snake.reset(arena)
            self.direction_queue.clear()
            self.next_direction = self.snake.direction
        return flag

    def update(self, arena: Arena, dt: float) -> Flags:
        """
        Accumulates time and steps the snake at `move_interval` independent of FPS.
        dt: Time in seconds since last frame.
        """
        flag = None
        self.handle_input()
        self.move_timer += min(dt, 0.25)

        while self.move_timer >= self.move_interval:
            self.move_timer -= self.move_interval
            flag = self.step(arena)

        return flag

    def timeIndependentUpdate(self, arena: Arena, action):
        self.snake.direction = self.snake.translate(self.snake.direction, action)
        flag: Flags = self.snake.move(self.snake.direction, arena)
        if flag == Flags.HitItselfOrBorder:
            self.snake.reset(arena)

        return flag
