from typing import Tuple

import numpy as np

from EnumClass import Colors, Direction, Flags, Objects, Point
from .arena import Arena


_DIRECTION_DELTAS = {
    Direction.RIGHT: (1, 0),
    Direction.LEFT: (-1, 0),
    Direction.DOWN: (0, 1),
    Direction.UP: (0, -1),
}


class Snake:
    """
    Docstring for Snake
    """

    def __init__(
        self,
        x,
        y,
        arena: Arena,
        direction: Direction = Direction.RIGHT,
        id: int = Objects.SNAKEPLAYER.value,
        headcolor=Colors.DARKBLUE.value,
        bodycolor=Colors.BLUE1.value,
        initial_length: int = 1,
    ):
        self.head: Point = Point(x, y)
        self.direction: Direction = direction
        self.headcolor: Tuple[int, int, int] = headcolor
        self.bodycolor: Tuple[int, int, int] = bodycolor
        self.body = [(self.head, self.direction)]
        self.id: int = id
        self.initial_length: int = max(1, initial_length)

        # Determine Head ID based on Body ID
        if self.id == Objects.SNAKEPLAYER.value:
            self.head_id = Objects.SNAKEPLAYER_HEAD.value
        elif self.id == Objects.SNAKEAI.value:
            self.head_id = Objects.SNAKEAI_HEAD.value
        else:
            raise Exception("Head was not intialized properly")

        if arena.updateArena(x, y, value=self.head_id):
            self.alive = True
            self._extend_initial_body(arena)
        else:
            self.alive = False
        self.score = 0
        self.high_score = 0
        self.cutoffTail = ()
        self.lastSpawnTimer = 0

    def _extend_initial_body(self, arena: Arena) -> None:
        """Append up to ``initial_length - 1`` body segments in empty cells behind the head."""
        dx, dy = _DIRECTION_DELTAS.get(self.direction, (1, 0))
        candidate_offsets = [(-dx, -dy)] + [
            offset for offset in ((0, -1), (0, 1), (-1, 0), (1, 0)) if offset not in ((-dx, -dy), (dx, dy))
        ]
        width = arena.getWidth()
        height = arena.getHeight()
        while len(self.body) < self.initial_length:
            tail_pt, _ = self.body[-1]
            placed = False
            for ox, oy in candidate_offsets:
                tx, ty = tail_pt.x + ox, tail_pt.y + oy
                if (
                    0 <= tx < width
                    and 0 <= ty < height
                    and arena.returnObjectAtValue(tx, ty) == Objects.EMPTY.value
                ):
                    arena.updateArena(tx, ty, value=self.id)
                    self.body.append((Point(tx, ty), self.direction))
                    placed = True
                    break
            if not placed:
                break

    def reset(self, arena: Arena):
        for segment, _ in self.body:
            arena.updateArena(segment.x, segment.y, Objects.EMPTY.value)
        del self.body
        del self.cutoffTail
        self.cutoffTail = ()
        self.lastSpawnTimer = 0
        self.direction = Direction.RIGHT
        RandCoordTuple: Tuple = arena.generateRandomEmptyCoordinates()
        if RandCoordTuple is None:
            return
        x, y = RandCoordTuple
        arena.updateArena(x, y, value=self.head_id)
        self.head = Point(x, y)
        self.body = [(self.head, self.direction)]
        self._extend_initial_body(arena)
        self.alive = True
        self.score = 0

    @staticmethod
    def translate(direction, moveIdx) -> Direction:
        move = np.array([0, 0, 0])
        move[moveIdx] = 1
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(direction)
        if np.array_equal(move, [1, 0, 0]):
            new_dir = clock_wise[idx]  # no change
        elif np.array_equal(move, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx]  # right turn r -> d -> l -> u
        else:  # [0, 0, 1]
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]  # left turn r -> u -> l -> d
        return new_dir

    def obstacle_checker(self, obstacle: int) -> Flags:
        """Return the Flag of event after the snake move"""
        if obstacle == Objects.EMPTY.value:
            return Flags.EmptyGround
        if obstacle == Objects.BORDER.value or obstacle == self.id or obstacle == self.head_id:
            return Flags.HitItselfOrBorder
        if obstacle == Objects.NORMALFRUIT.value:
            return Flags.AteNormalFruit
        if obstacle == Objects.SNAKEPLAYER.value or obstacle == Objects.SNAKEPLAYER_HEAD.value:
            return Flags.HitPLAYERSNAKE1
        if obstacle == Objects.SNAKEAI.value or obstacle == Objects.SNAKEAI_HEAD.value:
            return Flags.HitAISNAKE

    def move(self, direction: Direction, arena: Arena) -> Flags:
        x = self.head.x
        y = self.head.y
        self.direction = direction
        if self.direction == Direction.RIGHT:
            x += 1
        elif self.direction == Direction.LEFT:
            x -= 1
        elif self.direction == Direction.DOWN:
            y += 1
        elif self.direction == Direction.UP:
            y -= 1
        flags = self.obstacle_checker(obstacle=arena.returnObjectAtValue(x, y))
        if (
            flags != Flags.HitPLAYERSNAKE1
            and flags != Flags.HitItselfOrBorder
            and flags != Flags.HitPLAYERSNAKE2
            and flags != Flags.HitAISNAKE
        ):
            self.updateSnake(flags, x, y, arena=arena)
        else:
            self.alive = False
        return flags

    def updateSnake(self, flags: Flags, x, y, arena: Arena):
        """Update the snake body for movement"""
        self.head = Point(x, y)
        self.body.insert(0, (self.head, self.direction))

        if flags == Flags.EmptyGround:
            self.cutoffTail = self.body.pop()
            temp, _ = self.cutoffTail
            arena.updateArena(temp.x, temp.y, Objects.EMPTY.value)

        # Update the previous head to be a body part
        if len(self.body) > 1:
            prev_head, _ = self.body[1]
            arena.updateArena(prev_head.x, prev_head.y, value=self.id)

        arena.updateArena(self.head.x, self.head.y, value=self.head_id)

    def show_direction(self):
        """Returns the direction of snake. Used for when player has not clicked the input"""
        return self.direction

    def update_score(self, value):
        """Increment the score by value parameter"""
        self.score += value
        if self.score > self.high_score:
            self.high_score = self.score

    def updateLastspawnTime(self, value):
        self.last_spawn = value

    def changeID(self, headid, bodyid):
        self.head_id = headid
        self.id = bodyid

    def getID(self) -> Tuple[int, int]:
        """
        Return HeadID and BodyID

        :param self: Description
        :return: Returns HeadID and BodyID
        :rtype: Tuple[int, int]
        """
        return self.head_id, self.id

    def copy(self):
        """Fast copy of the Snake"""
        cls = self.__class__
        new_snake = cls.__new__(cls)  # Create instance without calling __init__
        new_snake.head = self.head
        new_snake.direction = self.direction
        new_snake.headcolor = self.headcolor
        new_snake.bodycolor = self.bodycolor
        new_snake.body = self.body[:]  # Shallow copy of list is enough for immutable Points
        new_snake.id = self.id
        new_snake.head_id = self.head_id
        new_snake.alive = self.alive
        new_snake.score = self.score
        new_snake.high_score = self.high_score
        new_snake.cutoffTail = self.cutoffTail
        new_snake.lastSpawnTimer = self.lastSpawnTimer
        new_snake.initial_length = self.initial_length
        return new_snake
