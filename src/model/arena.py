import random

import numpy as np
from numpy.typing import NDArray

from EnumClass import Objects


class Arena:
    def __init__(self, height: int, width: int):
        self.height = height
        self.width = width
        self.matrix = np.zeros(shape=(height, width), dtype=np.int8)
        self._generate_border()

    def _generate_border(self) -> None:
        """Generates the border for the game"""
        self.matrix[0, :] = 1
        self.matrix[-1, :] = 1
        self.matrix[:, 0] = 1
        self.matrix[:, -1] = 1

    def updateArena(self, x: int, y: int, value: int) -> bool:
        self.matrix[y][x] = value
        return True

    def returnObjectAtValue(self, x: int, y: int) -> int:
        return self.matrix[y][x]

    def getMatrix(self) -> NDArray:
        return self.matrix.copy()

    def getHeight(self) -> int:
        return self.height

    def getWidth(self) -> int:
        return self.width

    def generateRandomEmptyCoordinates(self):
        emptyListY, emptyListX = np.where(self.matrix == Objects.EMPTY.value)
        if len(emptyListX) == 0:
            return None
        idx = random.randint(0, len(emptyListX) - 1)
        x, y = emptyListX[idx], emptyListY[idx]
        return x, y

    def replace_value(self, orignal, replaced):
        self.matrix[self.matrix == orignal] = replaced

    def exchange_value(self, value1, value2):
        """
        Exchanges the instace of value1 with value2

        :param self: self
        :param value1: first value in matrix
        :param value2: second value in matrix
        """
        self.matrix[self.matrix == value1] = -99
        self.matrix[self.matrix == value2] = value1
        self.matrix[self.matrix == -99] = value2

    def copy(self):
        """Fast copy of the Arena"""
        new_arena = Arena(self.height, self.width)
        new_arena.matrix = self.matrix.copy()
        return new_arena
