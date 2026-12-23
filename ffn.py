from torch import nn
from hyperparameter import D,D_FFN,dropout_rate

class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(D,D_FFN)
        self.up = nn.Linear(D,D_FFN)
        self.down = nn.Linear(D_FFN,D)
    def forward(self,x):
        return self.down(nn.functional.silu(self.gate(x))*self.up(x))

class FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential( 
            SwiGLU(),
        )
        
    def forward(self,x):
        return self.net(x)