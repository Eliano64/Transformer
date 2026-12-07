from torch import nn
from hyperparameter import D,D_FFN,dropout_rate

class FFN(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.net = nn.Sequential( # 升维-> relu -> 降维
            nn.Linear(D,D_FFN),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(D_FFN,D),
        )
        
    def forward(self,x):
        return self.net(x)