from EnumClass import Flags, Objects
from model import Arena, Fruits


class FruitsManager:
    def __init__(self, arena: Arena):
        self.normalFruit = Fruits.NormalFruit(arena, id=Objects.NORMALFRUIT.value)

    def manage_fruit_eating(self, flag: Flags, arena: Arena) -> int:
        """Checks the flag and updates fruits, returning the points gained."""
        points = 0
        if flag == Flags.AteNormalFruit:
            points = self.normalFruit.reward
            self.normalFruit.spawn(arena)
        return points

    def copy(self, new_arena: Arena):
        """Fast copy of FruitsManager"""
        cls = self.__class__
        new_fm = cls.__new__(cls)

        # Copy fruits
        new_fm.normalFruit = self._copy_fruit(self.normalFruit, new_arena)
        return new_fm

    def _copy_fruit(self, fruit, arena):
        cls = fruit.__class__
        new_fruit = cls.__new__(cls)
        new_fruit.x = fruit.x
        new_fruit.y = fruit.y
        new_fruit.reward = fruit.reward
        new_fruit.color = fruit.color
        new_fruit.id = fruit.id
        new_fruit.alive = fruit.alive
        new_fruit.last_spawned = fruit.last_spawned
        return new_fruit
