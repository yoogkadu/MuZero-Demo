from collections import namedtuple
from enum import Enum
Point=namedtuple('Point',"x,y")

class Direction(Enum):
        RIGHT=1
        LEFT=2
        UP=3
        DOWN=4
        NoDIR=5
        AICALL=6

class Arguments(Enum):
    C = 1.25
    num_searches = 50
    num_iteration = 500
    num_selfPlay_iterations = 300
    num_epochs = 5
    num_parallel_games = 150
    batch_size = 256
    temperature = 0.6
    dirichlet_epsilon = 0.20
    dirichlet_alpha = 0.6
    cBaseConst = 19652
    cIntialConst = 1.25
    discount = 0.97
    max_moves = 300
    num_unroll_steps = 5
    td_steps = 10
    replay_buffer_size = 4500
    num_training_batches = 300

class Flags(Enum):
    EmptyGround=0
    HitItselfOrBorder=1
    HitPLAYERSNAKE2=3
    HitAISNAKE=2
    AteNormalFruit=4
    HitPLAYERSNAKE1=7
    AteNormalFruit2=8
    AteNormalFruit3=9

class Objects(Enum):
     EMPTY=0
     BORDER=1
     NORMALFRUIT=2
     SNAKEPLAYER=3
     SNAKEAI=4
     SNAKEPLAYER2=5
     NORMALFRUIT2=6
     NORMALFRUIT3=7
     SNAKEPLAYER_HEAD=8
     SNAKEAI_HEAD=9

class Colors(Enum):
    WHITE = (255, 255, 255)
    RED = (200,0,0)
    BRIGHT_RED = (255, 75, 75)
    CRIMSON = (180, 20, 20)
    DARK_RED = (110, 0, 0)
    BLUE1 = (0, 0, 255)
    BLUE2 = (0, 100, 255)
    BLACK = (0,0,0)
    GREEN=(0,255,0)
    GOLDEN=(255,215,0)
    DARKBLUE=(0,0,139)
    DARKPURPLE=(48,25,52)
    PURPLE=(128,0,128)
    BORDER_COLOR = (100, 100, 100)
