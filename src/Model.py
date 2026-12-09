import numpy as np
from EnumClass import Direction,Objects,Colors,Point,Flags
from numpy.typing import NDArray
from typing import Tuple
import random

class Arena():
    def __init__(self,height,width):
        self.height=height
        self.width=width
        self.matrix=np.zeros(shape=(height,width),dtype=np.int8)
        self._generate_border()
    
    def _generate_border(self)->None:
        """Generates the border for the game"""
        self.matrix[0,:]=1
        self.matrix[-1,:]=1
        self.matrix[:,0]=1
        self.matrix[:,-1]=1
        
    def updateArena(self,x,y,value)->bool:
        self.matrix[y][x]=value
        return True
    
    def returnObjectAtValue(self,x,y)->int:
        return self.matrix[y][x]
    

    def getMatrix(self)->NDArray:
        return self.matrix.copy()
    
    def getHeight(self)->int:
        return self.height
    
    def getWidth(self)->int:
        return self.width
    
    def generateRandomEmptyCoordinates(self):
        emptyListY,emptyListX= np.where(self.matrix==Objects.EMPTY.value)
        if len(emptyListX)==0:
            return None
        idx=random.randint(0,len(emptyListX)-1)
        x,y=emptyListX[idx],emptyListY[idx]
        return x,y
    
    def replace_value(self,orignal,replaced):
        self.matrix[self.matrix==orignal]=replaced
        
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



class Snake():
    """
    Docstring for Snake
    """
    def __init__(self,x,y,arena:Arena,
                 direction:Direction=Direction.RIGHT,
                 id:int=Objects.SNAKEPLAYER.value,
                 headcolor=Colors.DARKBLUE.value,
                 bodycolor=Colors.BLUE1.value,
                 ):
        self.head:Point=Point(x,y)
        self.direction:Direction=direction
        self.headcolor:Tuple[int,int,int]=headcolor
        self.bodycolor:Tuple[int,int,int]=bodycolor
        self.body=[(self.head,self.direction),]
        self.id:int=id
        
        # Determine Head ID based on Body ID
        if self.id == Objects.SNAKEPLAYER.value:
            self.head_id = Objects.SNAKEPLAYER_HEAD.value
        elif self.id == Objects.SNAKEAI.value:
            self.head_id = Objects.SNAKEAI_HEAD.value
        else:
            raise Exception("Head was not intialized properly")
            
        if(arena.updateArena(x,y,value=self.head_id)):
            self.alive=True
        else:
            self.alive=False
        self.score=0
        self.high_score=0
        self.cutoffTail=()
        self.lastSpawnTimer=0
    
    def reset(self,arena:Arena):
        for segment, _ in self.body:
            arena.updateArena(segment.x, segment.y, Objects.EMPTY.value)
        del self.body
        del self.cutoffTail
        self.cutoffTail=()
        self.lastSpawnTimer=0
        self.direction=Direction.RIGHT
        RandCoordTuple:Tuple=arena.generateRandomEmptyCoordinates()
        if RandCoordTuple==None:
            return 
        else:
            x,y=RandCoordTuple  
        arena.updateArena(x,y,value=self.head_id)
        self.head=Point(x,y)
        self.body=[(self.head,self.direction),]
        self.alive=True
        self.score=0
    
    @staticmethod
    def translate(direction,moveIdx)->Direction:
        move=np.array([0,0,0])
        move[moveIdx]=1
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(direction)
        if np.array_equal(move, [1, 0, 0]):
            new_dir = clock_wise[idx] # no change
        elif np.array_equal(move, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx] # right turn r -> d -> l -> u
        else: # [0, 0, 1]
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx] # left turn r -> u -> l -> d
        return new_dir
    
    def obstacle_checker(self,obstacle:int)->Flags:
        """Return the Flag of event after the snake move"""
        if obstacle==Objects.EMPTY.value:
            return Flags.EmptyGround
        if obstacle==Objects.BORDER.value or obstacle==self.id or obstacle==self.head_id:
            return Flags.HitItselfOrBorder
        
        elif obstacle==Objects.NORMALFRUIT.value:
            return Flags.AteNormalFruit
        
        elif obstacle==Objects.SNAKEPLAYER.value or obstacle==Objects.SNAKEPLAYER_HEAD.value:
            return Flags.HitPLAYERSNAKE1
    
        
        elif obstacle==Objects.SNAKEAI.value or obstacle==Objects.SNAKEAI_HEAD.value:
            return Flags.HitAISNAKE

    def move(self,direction:Direction,arena:Arena)->Flags:
        x=self.head.x
        y=self.head.y
        self.direction=direction
        if self.direction == Direction.RIGHT:
            x += 1
        elif self.direction == Direction.LEFT:
            x -= 1
        elif self.direction == Direction.DOWN:
            y += 1
        elif self.direction == Direction.UP:
            y -= 1
        flags=self.obstacle_checker(obstacle=arena.returnObjectAtValue(x,y))
        if flags!=Flags.HitPLAYERSNAKE1 and flags!=Flags.HitItselfOrBorder and flags!=Flags.HitPLAYERSNAKE2 and flags!=Flags.HitAISNAKE:
            self.updateSnake(flags,x,y,arena=arena)
        else:
            self.alive=False
        return flags
    
    def updateSnake(self,flags:Flags,x,y,arena:Arena):
        """Update the snake body for movement"""
        
        self.head = Point(x, y)
        self.body.insert(0,(self.head,self.direction))
        
        if flags==Flags.EmptyGround:
            self.cutoffTail=self.body.pop()
            temp,_=self.cutoffTail
            arena.updateArena(temp.x,temp.y,Objects.EMPTY.value)
            
        # Update the previous head to be a body part
        if len(self.body) > 1:
            prev_head, _ = self.body[1]
            arena.updateArena(prev_head.x, prev_head.y, value=self.id)
            
        arena.updateArena(self.head.x,self.head.y,value=self.head_id)
        
    def show_direction(self):
        """Returns the direction of snake. Used for when player has not clicked the input"""
        return self.direction
    
    def update_score(self,value):
        """Increment the score by value parameter"""
        self.score+=value
        if self.score > self.high_score:
            self.high_score = self.score
    
    def updateLastspawnTime(seld,value):
        seld.last_spawn=value
        
    def changeID(self,headid,bodyid):
        self.head_id=headid
        self.id=bodyid
        
    def getID(self)->Tuple[int,int]:
        """
         Return HeadID and BodyID
        
        :param self: Description
        :return: Returns HeadID and BodyID
        :rtype: Tuple[int, int]
        """
        return self.head_id,self.id
        
    def copy(self):
        """Fast copy of the Snake"""
        cls = self.__class__
        new_snake = cls.__new__(cls) # Create instance without calling __init__
        new_snake.head = self.head
        new_snake.direction = self.direction
        new_snake.headcolor = self.headcolor
        new_snake.bodycolor = self.bodycolor
        new_snake.body = self.body[:] # Shallow copy of list is enough for immutable Points
        new_snake.id = self.id
        new_snake.head_id = self.head_id
        new_snake.alive = self.alive
        new_snake.score = self.score
        new_snake.high_score = self.high_score
        new_snake.cutoffTail = self.cutoffTail
        new_snake.lastSpawnTimer = self.lastSpawnTimer
        return new_snake

class Fruits():
    class BaseFruit:
        def __init__(self,arena:Arena):
            self.x,self.y=arena.generateRandomEmptyCoordinates()
            self.reward=10
            self.color=Colors.RED.value
            self.id=Objects.NORMALFRUIT.value
            self.alive=True
            self.last_spawned=0
        def spawn(self,arena:Arena):
            self.x,self.y=arena.generateRandomEmptyCoordinates()
            self.alive=True
            arena.updateArena(self.x,self.y,value=self.id)

    class NormalFruit(BaseFruit):
        def __init__(self, arena:Arena,id=Objects.NORMALFRUIT.value):
            super().__init__(arena)
            self.id=id
            arena.updateArena(self.x,self.y,value=self.id)
            
      
if __name__=="__main__":
    np.set_printoptions(threshold=np.inf)
    ar=Arena(width=12,height=12)
    ar.updateArena(2,22,value=3)
    ar.updateArena(20,19,2)
    ar.updateArena(20,18,2)
    ar.updateArena(10,20,value=9)
    ar.updateArena(10,19,8)
    ar.updateArena(10,18,8)
    for row in ar.getMatrix():
        print(" ".join(f"{int(x)}" for x in row))
    ar.exchange_value(value1=2,value2=8)
    ar.exchange_value(value1=3,value2=9)
    for row in ar.getMatrix():
        print(" ".join(f"{int(x)}" for x in row))



lazy import torch
lazy from torch import nn
lazy from torch import Tensor
lazy import torch.nn.functional as F
device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else 'cpu'

        
class ResBlock(nn.Module):
    def __init__(self,hidden):
        super().__init__()
 
        self.seqential=nn.Sequential(
            nn.Conv2d(hidden,hidden,kernel_size=3,padding=1,bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(),
            nn.Conv2d(hidden,hidden,kernel_size=3,padding=1,bias=False), 
            nn.BatchNorm2d(hidden),
        )

    def forward(self,x:Tensor)->Tensor:
        return F.relu(x+self.seqential(x))

    
class RepresentationNetwork(nn.Module):
    def __init__(self,inputChannels,hiddenChannels=64,resblocks=2,numFrames=2, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seqFlow=nn.Sequential(
            nn.Conv2d(inputChannels*numFrames,hiddenChannels, 3,2,1,bias=False),
            nn.BatchNorm2d(hiddenChannels),
            nn.ReLU()
        )
        self.resflow= nn.Sequential(*[ResBlock(hiddenChannels) for _ in range(resblocks)])

    def forward(self,x: Tensor)->Tensor:
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            x = x.reshape(b, t * c, h, w)
        assert (
          t == self.numFrames
           ), f"Expected {self.numFrames} frames, got {t}"
        out = self.seqFlow(x)
        out=self.resflow(out)
        return out
        

class PredictionFunction(nn.Module):
    def __init__(self,hiddenChannels=64,actionSize=3, downscalechannel=16,hiddenStateHeight=8,hiddenStateWidth=8,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.Seq = nn.Sequential(
             nn.Conv2d(hiddenChannels,downscalechannel,1,1,bias=False),
             nn.BatchNorm2d(downscalechannel),
             nn.ReLU(),
             nn.Flatten()
        )
        flattenval = downscalechannel*hiddenStateHeight*hiddenStateWidth
        self.policyLinearLayer= nn.Linear(flattenval,actionSize)
        self.valueLinearLayer = nn.Linear(flattenval,1)

    def forward(self,x:Tensor)-> Tuple[Tensor,Tensor]:
        out= self.Seq(x)
        policy = self.policyLinearLayer(out)
        value = self.valueLinearLayer(out)
        return policy,value

class DynamicFunction(nn.Module):
    def __init__(self,hiddenChannels=64,actionSize=3,resblocks=2,hiddenStateHeight=8,hiddenStateWidth=8,downScaleChannels=16, *args, **kwargs):
        super().__init__(*args,**kwargs)
        self.numAction = actionSize
        self.covIn = nn.Conv2d(hiddenChannels+actionSize, hiddenChannels,3,1,1,bias=False)
        self.b1 = nn.BatchNorm2d(hiddenChannels)
        self.resflow = nn.Sequential(
            *[ResBlock(hiddenChannels) for _ in range(resblocks)]
        )
        self.rewardFlow = nn.Sequential(
            nn.Conv2d(hiddenChannels,downScaleChannels,1,1,bias=False),
            nn.BatchNorm2d(downScaleChannels),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(downScaleChannels*hiddenStateHeight*hiddenStateWidth,1)
        )

    def forward(self,hiddenState:Tensor,action:Tensor)-> Tuple[Tensor,Tensor]:
        #action shape (B,int)
        #Hidden state (B,64,6,6)
        action = action.to(device=hiddenState.device, dtype=torch.long)
        oneHotAction = F.one_hot(action,num_classes=self.numAction).to(dtype=hiddenState.dtype)
        _, _, h, w = hiddenState.shape
        planes = oneHotAction[:, :, None, None].expand(-1, -1, h, w)
        combinedState = torch.cat([hiddenState, planes], dim=1)
        out = self.b1(self.covIn(combinedState))
        out=self.resflow(out)
        reward = self.rewardFlow(out)
        return out, reward
    
