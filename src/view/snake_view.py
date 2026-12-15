import pygame
from numpy.typing import NDArray

from EnumClass import Colors
from .colors import colors


class View:
    def __init__(self, width, height, title, offset=100):
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)
        pygame.font.init()
        self.font = pygame.font.SysFont("Arial", 30, bold=True)
        self.sub_font = pygame.font.SysFont("Arial", 22, bold=True)
        self.offset = offset

    def run(self, arena: NDArray, scores: dict = None, high_scores: dict = None):
        """
        Converts a numpy matrix with object IDs to a scaled pygame surface and displays it.
        The matrix values (0, 1, 2, etc.) correspond to objects in the Objects enum.
        The matrix is scaled up to fit the entire screen.
        'arena' is expected to be a 2D numpy array with shape (height, width),
        where arena[y, x] is the object at that position.
        """
        arena_transposed = arena.astype(int).T
        rgb_img = colors[arena_transposed]
        surface = pygame.surfarray.make_surface(rgb_img)

        # Scale the surface to the full window size
        scaled_surface = pygame.transform.scale(surface, (self.width, self.height - self.offset))

        self.screen.blit(scaled_surface, (0, self.offset))

        # Draw HUD in the top 100 pixels
        hud_rect = pygame.Rect(0, 0, self.width, self.offset)
        pygame.draw.rect(self.screen, (30, 30, 30), hud_rect)  # Dark gray background

        if scores:
            x_offset = 20
            y_offset = 15 if high_scores else 35
            for player_name, score_val in scores.items():
                score_text = self.font.render(f"{player_name}: {score_val}", True, Colors.WHITE.value)
                self.screen.blit(score_text, (x_offset, y_offset))
                x_offset += 250

        if high_scores:
            x_offset = 20
            for label, high_val in high_scores.items():
                high_text = self.sub_font.render(f"{label}: {high_val}", True, Colors.GOLDEN.value)
                self.screen.blit(high_text, (x_offset, 55))
                x_offset += 250

        pygame.display.update()
