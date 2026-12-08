import pygame
import numpy as np
from numpy.typing import NDArray
from EnumClass import Colors, Objects

# This maps the integer value of each object in the Objects enum to a color.
# The order must match the integer values of the Objects enum.
colors = np.array([
    Colors.BLACK.value,         # 0: EMPTY
    Colors.BORDER_COLOR.value,  # 1: BORDER
    Colors.RED.value,         # 2: NORMALFRUIT
    Colors.BLUE2.value,         # 3: SNAKEPLAYER (Body)
    Colors.BLUE1.value,         # 4: SNAKEAI (Body)
    Colors.BLUE2.value,         # 5: SNAKEPLAYER2
    Colors.RED.value,           # 6: NORMALFRUIT2
    Colors.RED.value,           # 7: NORMALFRUIT3
    Colors.BLUE1.value,         # 8: SNAKEPLAYER_HEAD
    Colors.DARKBLUE.value,      # 9: SNAKEAI_HEAD
])

class View:
    def __init__(self, width, height, title,offset=100):
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)
        pygame.font.init()
        self.font = pygame.font.SysFont('Arial', 30, bold=True)
        self.sub_font = pygame.font.SysFont('Arial', 22, bold=True)
        self.offset=offset

    def run(self, arena: NDArray, scores: dict = None, high_scores: dict = None):
        """
        Converts a numpy matrix with object IDs to a scaled pygame surface and displays it.
        The matrix values (0, 1, 2, etc.) correspond to objects in the Objects enum.
        The matrix is scaled up to fit the entire screen.
        'arena' is expected to be a 2D numpy array with shape (height, width),
        where arena[y, x] is the object at that position.
        """
        # The arena contains float enum values, so we cast to int for array indexing.
        # We transpose the arena so that its dimensions (height, width)
        # become (width, height), which is what pygame.surfarray.make_surface expects.
        
        arena_transposed = arena.astype(int).T
        rgb_img = colors[arena_transposed]
        surface = pygame.surfarray.make_surface(rgb_img)

        # Scale the surface to the full window size
        scaled_surface = pygame.transform.scale(surface, (self.width, self.height-self.offset))

        self.screen.blit(scaled_surface, (0, self.offset))
        
        # Draw HUD in the top 100 pixels
        hud_rect = pygame.Rect(0, 0, self.width, self.offset)
        pygame.draw.rect(self.screen, (30, 30, 30), hud_rect) # Dark gray background
        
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

if __name__ == "__main__":
    # Example Usage
    pygame.init()
    view = View(800, 600, "Snake")
    
    # Create a sample arena (16 rows x 16 columns)
    # The size of the arena determines the "pixels" of the game.
    game_height = 16  # Number of rows
    game_width = 16   # Number of columns
    
    # Create an arena filled with the EMPTY object value
    arena = np.full((game_height, game_width), Objects.EMPTY.value)

    # Add some objects for demonstration
    # arena[y, x]
    arena[8, 4:12] = Objects.SNAKEPLAYER.value  # A horizontal line of snake
    arena[5, 5] = Objects.NORMALFRUIT.value
    
    # Create borders
    arena[0, :] = Objects.BORDER.value      # Top border
    arena[-1, :] = Objects.BORDER.value     # Bottom border
    arena[:, 0] = Objects.BORDER.value      # Left border
    arena[:, -1] = Objects.BORDER.value     # Right border

    running = True
    while running:
        view.run(arena, scores={"Player 1": 100, "Player 2": 50})
        
        # This event check is just for this example to allow closing the window.
        # The one inside `view.run` will also work.
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
    
    pygame.quit()
