import os
import unittest

import pygame

from EnumClass import Colors, Flags, Objects
from game import TwoPlayerSnakeGame
from view import View, build_rgb_grid, colors, compute_color_gradient


class TestViewColorsAndGradient(unittest.TestCase):
    def test_static_palette_uses_red_for_ai_snake(self) -> None:
        self.assertEqual(tuple(colors[Objects.SNAKEAI.value]), Colors.CRIMSON.value)
        self.assertEqual(tuple(colors[Objects.SNAKEAI_HEAD.value]), Colors.BRIGHT_RED.value)

    def test_compute_color_gradient_interpolates_head_to_tail(self) -> None:
        self.assertEqual(compute_color_gradient(0, Colors.BRIGHT_RED.value, Colors.DARK_RED.value), [])
        self.assertEqual(
            compute_color_gradient(1, Colors.BRIGHT_RED.value, Colors.DARK_RED.value),
            [Colors.BRIGHT_RED.value],
        )

        grad = compute_color_gradient(4, Colors.BRIGHT_RED.value, Colors.DARK_RED.value)
        self.assertEqual(len(grad), 4)
        self.assertEqual(grad[0], Colors.BRIGHT_RED.value)
        self.assertEqual(grad[-1], Colors.DARK_RED.value)
        # Red channel strictly decreases from head to tail while green/blue stay <= red
        for prev_rgb, next_rgb in zip(grad, grad[1:]):
            self.assertGreater(prev_rgb[0], next_rgb[0])
            self.assertGreaterEqual(next_rgb[0], next_rgb[1])
            self.assertGreaterEqual(next_rgb[0], next_rgb[2])

    def test_build_rgb_grid_paints_ai_snake_red_gradient_and_human_blue(self) -> None:
        game = TwoPlayerSnakeGame(width=16, height=16)
        self.assertEqual(game.ai_snake.headcolor, Colors.BRIGHT_RED.value)
        self.assertEqual(game.ai_snake.bodycolor, Colors.DARK_RED.value)

        # Grow the AI snake to 3 segments so the gradient spans head -> mid -> tail
        game.ai_snake.updateSnake(Flags.AteNormalFruit, game.ai_snake.head.x + 1, game.ai_snake.head.y, game.arena)
        self.assertEqual(len(game.ai_snake.body), 3)

        rgb_grid = build_rgb_grid(
            game.arena.getMatrix(),
            gradient_snakes=[(game.ai_snake, game.ai_snake.headcolor, game.ai_snake.bodycolor)],
        )

        head_pt, _ = game.ai_snake.body[0]
        mid_pt, _ = game.ai_snake.body[1]
        tail_pt, _ = game.ai_snake.body[2]
        self.assertEqual(tuple(int(c) for c in rgb_grid[head_pt.x, head_pt.y]), Colors.BRIGHT_RED.value)
        self.assertEqual(tuple(int(c) for c in rgb_grid[tail_pt.x, tail_pt.y]), Colors.DARK_RED.value)
        mid_rgb = tuple(int(c) for c in rgb_grid[mid_pt.x, mid_pt.y])
        self.assertLess(mid_rgb[0], Colors.BRIGHT_RED.value[0])
        self.assertGreater(mid_rgb[0], Colors.DARK_RED.value[0])

        # Human snake remains blue
        human_pt = game.human_snake.head
        self.assertEqual(tuple(int(c) for c in rgb_grid[human_pt.x, human_pt.y]), Colors.BLUE1.value)

    def test_view_renders_scores_with_matching_snake_colors(self) -> None:
        prev_driver = os.environ.get("SDL_VIDEODRIVER")
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        try:
            pygame.init()
            try:
                game = TwoPlayerSnakeGame(width=16, height=16)
                view = View(512, 612, "Test")
                rendered_calls = []

                class FontSpy:
                    def __init__(self, kind: str, inner_font) -> None:
                        self.kind = kind
                        self.inner_font = inner_font

                    def render(self, text, antialias, color):
                        rendered_calls.append((self.kind, text, color))
                        return self.inner_font.render(text, antialias, color)

                view.font = FontSpy("score", view.font)
                view.sub_font = FontSpy("high", view.sub_font)
                view.run(
                    game.arena.getMatrix(),
                    {"AI": 20, "Human": 10},
                    {"AI Best": 30, "Human Best": 10},
                    score_colors={
                        "AI": game.ai_snake.headcolor,
                        "Human": game.human_snake.bodycolor,
                    },
                    high_score_colors={
                        "AI Best": game.ai_snake.headcolor,
                        "Human Best": game.human_snake.bodycolor,
                    },
                    gradient_snakes=[
                        (game.ai_snake, game.ai_snake.headcolor, game.ai_snake.bodycolor)
                    ],
                )

                self.assertIn(("score", "AI: 20", Colors.BRIGHT_RED.value), rendered_calls)
                self.assertIn(("score", "Human: 10", Colors.BLUE2.value), rendered_calls)
                self.assertIn(("high", "AI Best: 30", Colors.BRIGHT_RED.value), rendered_calls)
                self.assertIn(("high", "Human Best: 10", Colors.BLUE2.value), rendered_calls)
            finally:
                pygame.quit()
        finally:
            if prev_driver is None:
                os.environ.pop("SDL_VIDEODRIVER", None)
            else:
                os.environ["SDL_VIDEODRIVER"] = prev_driver


if __name__ == "__main__":
    unittest.main()
