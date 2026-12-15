from EnumClass import Colors, Objects
from .arena import Arena


class Fruits:
    class BaseFruit:
        def __init__(self, arena: Arena):
            self.x, self.y = arena.generateRandomEmptyCoordinates()
            self.reward = 10
            self.color = Colors.RED.value
            self.id = Objects.NORMALFRUIT.value
            self.alive = True
            self.last_spawned = 0

        def spawn(self, arena: Arena):
            self.x, self.y = arena.generateRandomEmptyCoordinates()
            self.alive = True
            arena.updateArena(self.x, self.y, value=self.id)

    class NormalFruit(BaseFruit):
        def __init__(self, arena: Arena, id=Objects.NORMALFRUIT.value):
            super().__init__(arena)
            self.id = id
            arena.updateArena(self.x, self.y, value=self.id)
