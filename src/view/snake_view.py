from typing import Optional, Sequence

import numpy as np
import pygame
from numpy.typing import NDArray

from EnumClass import Colors
from .colors import colors, compute_color_gradient


def build_rgb_grid(
    arena: NDArray,
    gradient_snakes: Optional[Sequence] = None,
) -> np.ndarray:
    """Convert an ``(height, width)`` object grid into a ``(width, height, 3)`` RGB image."""
    arena_transposed = arena.astype(int).T
    rgb_img = colors[arena_transposed].astype(np.uint8, copy=True)

    if gradient_snakes:
        width, height = arena_transposed.shape
        for snake, start_rgb, end_rgb in gradient_snakes:
            if not getattr(snake, "alive", True) or not getattr(snake, "body", None):
                continue
            valid_ids = (
                {snake.id, snake.head_id}
                if hasattr(snake, "id") and hasattr(snake, "head_id")
                else None
            )
            gradient = compute_color_gradient(len(snake.body), start_rgb, end_rgb)
            for (segment, _), rgb in zip(snake.body, gradient):
                if 0 <= segment.x < width and 0 <= segment.y < height:
                    if valid_ids is None or int(arena_transposed[segment.x, segment.y]) in valid_ids:
                        rgb_img[segment.x, segment.y] = rgb

    return rgb_img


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

    def run(
        self,
        arena: NDArray,
        scores: Optional[dict] = None,
        high_scores: Optional[dict] = None,
        score_colors: Optional[dict] = None,
        high_score_colors: Optional[dict] = None,
        gradient_snakes: Optional[Sequence] = None,
    ):
        """
        Converts a numpy matrix with object IDs to a scaled pygame surface and displays it.
        The matrix values (0, 1, 2, etc.) correspond to objects in the Objects enum.
        The matrix is scaled up to fit the entire screen.
        'arena' is expected to be a 2D numpy array with shape (height, width),
        where arena[y, x] is the object at that position.
        """
        rgb_img = build_rgb_grid(arena, gradient_snakes=gradient_snakes)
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
                text_color = (score_colors or {}).get(player_name, Colors.WHITE.value)
                score_text = self.font.render(f"{player_name}: {score_val}", True, text_color)
                self.screen.blit(score_text, (x_offset, y_offset))
                x_offset += 250

        if high_scores:
            x_offset = 20
            for label, high_val in high_scores.items():
                text_color = (high_score_colors or {}).get(label, Colors.GOLDEN.value)
                high_text = self.sub_font.render(f"{label}: {high_val}", True, text_color)
                self.screen.blit(high_text, (x_offset, 55))
                x_offset += 250

        pygame.display.update()
