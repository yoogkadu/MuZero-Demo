# import torch
# import torch.nn as nn
# import torch.optim as optim
# import torch.nn.functional as F
from collections import deque
import glob
import os
import numpy as np
import pygame
from EnumClass import Colors, Direction, Flags, Objects
from Model import Arena, Fruits, Snake
from snakeview import View

SPACESIZE = 32

KEY_TO_DIRECTION = {
    pygame.K_w: Direction.UP,
    pygame.K_UP: Direction.UP,
    pygame.K_d: Direction.RIGHT,
    pygame.K_RIGHT: Direction.RIGHT,
    pygame.K_s: Direction.DOWN,
    pygame.K_DOWN: Direction.DOWN,
    pygame.K_a: Direction.LEFT,
    pygame.K_LEFT: Direction.LEFT,
}

OPPOSITE_DIRECTION = {
    Direction.UP: Direction.DOWN,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
    Direction.RIGHT: Direction.LEFT,
}

class FruitsManager:
    def __init__(self,arena:Arena):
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
        
class PlayerSnakeController:
    def __init__(self,arena:Arena,x=5,y=5,
                 headColor=Colors.BLUE1.value,bodyColor=Colors.BLUE2.value,id=Objects.SNAKEPLAYER.value):
        self.snake=Snake(x=5,y=5,
                         arena=arena,
                         direction=Direction.RIGHT,
                         headcolor=headColor,
                         bodycolor=bodyColor,
                         id=id)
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
    
    def timeIndependentUpdate(self, arena: Arena,action):
        
        self.snake.direction=self.snake.translate(self.snake.direction,action)
        flag: Flags = self.snake.move(self.snake.direction, arena)
        if flag == Flags.HitItselfOrBorder:
                self.snake.reset(arena)
                
        return flag

class AiSnakeController():
    def __init__(self,arena:Arena,x=5,y=5,
                 headColor=Colors.BLUE1.value,bodyColor=Colors.BLUE2.value,id=Objects.SNAKEPLAYER.value):
        self.snake=Snake(x=5,y=5,
                         arena=arena,
                         direction=Direction.RIGHT,
                         headcolor=headColor,
                         bodycolor=bodyColor,
                         id=id)
        self.move_interval = 0.07  # Speed: Move every 0.10 seconds (100ms)
        self.move_timer = 0.0      # Accumulator to track time passed
        self.next_direction = Direction.RIGHT
    
    def timeIndependentUpdate(self, arena: Arena,action):
        
        self.snake.direction=self.snake.translate(self.snake.direction,action)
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
    files = glob.glob(f"{model_dir}/*.pt")
    if not files:
        return None
    return max(files, key=os.path.getmtime)

if __name__ == "__main__":
    # Import AI components locally to avoid circular dependency
    import torch
    try:
        from ai import ResNet, encoding_fn, SnakeGame as RLGameWrapper
    except ImportError:
        print("Error: Could not import 'ai.py'. Ensure it is in the same directory.")
        exit()

    pygame.init()
    ar = Arena(width=16, height=16)
    clock = pygame.time.Clock()

    view = View(height=16 * SPACESIZE + 100, width=16 * SPACESIZE, title="Human vs AI Snake")
    
    # Human Player (Player 2 - Blue)
    human_player = PlayerSnakeController(ar, x=10, y=10, id=Objects.SNAKEPLAYER.value,
                                         headColor=Colors.BLUE1.value, bodyColor=Colors.BLUE2.value)
    
    # AI Player (Player 1 - Green)
    ai_player = AiSnakeController(ar, x=5, y=5, id=Objects.SNAKEAI.value,
                                  headColor=Colors.GREEN.value, bodyColor=Colors.BLUE2.value)
    
    fruits_manager = FruitsManager(ar)
    
    # Load AI Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dummy_game = RLGameWrapper(16, 16) # Needed for model init
    model = ResNet(dummy_game, 12, 4, 64).to(device)
    
    model_path = get_latest_model_path()
    if model_path:
        print(f"Loading AI model from: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("No model found! AI will play randomly.")
    
    model.eval()
    
    # Set a higher FPS target for smoother graphics (doesn't affect snake speed now)
    TARGET_FPS = 60 
    
    # AI Timing
    ai_move_interval = 0.1 # AI moves every 100ms
    ai_timer = 0.0

    while True:
        # clock.tick returns time passed in milliseconds. 
        # Divide by 1000 to get seconds (e.g., 0.016s).
        dt = clock.tick(TARGET_FPS) / 1000.0 
        
        # Handle Window Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()

        view.run(ar.getMatrix(), {"AI": ai_player.snake.score, "Human": human_player.snake.score})
        
        # Pass the delta time (dt) to the update method
        flag_human = human_player.update(ar, dt)
        
        # AI Update Logic
        ai_timer += dt
        flag_ai = None
        if ai_timer >= ai_move_interval:
            ai_timer = 0
            # Inference
            state = ar.getMatrix()
            encoded = encoding_fn(state)
            tensor_state = torch.tensor(encoded).float().unsqueeze(0).to(device)
            with torch.no_grad():
                policy, _ = model(tensor_state)
                probs = torch.softmax(policy, dim=1).cpu().numpy()[0]
                action = np.argmax(probs)
            
            flag_ai = ai_player.timeIndependentUpdate(ar, action)

        # Handle Flags for both players
        for flag, player in [(flag_human, human_player), (flag_ai, ai_player)]:
            if flag:
                if flag == Flags.HitItselfOrBorder:
                    player.snake.reset(ar)
                else:
                    points = fruits_manager.manage_fruit_eating(flag, ar)
                    if points != 0:
                        player.snake.update_score(points)
        
        fruits_manager.update(ar)

        pygame.display.flip()