import torch
from torch import nn
from attention import MultiHeadAttention
from ffn import FFN
from hyperparameter import D,N,dropout_rate

class EncoderLayer(nn.Module): # 单个 Encoder
    def __init__(self):
        super().__init__()
        self.mha = MultiHeadAttention()
        self.layerNorms = nn.ModuleList([nn.LayerNorm(D) for _ in range(2)]) # 对 D 个特征做归一化
        self.ffn = FFN()
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self,x,msk):
        y = x
        y1 = self.layerNorms[0](y)
        y2 = self.dropout(self.mha(y1,y1,y1,msk)) + y
        y3 = self.layerNorms[1](y2)
        y = self.dropout(self.ffn(y3)) + y2    
    
        return y #最后一个encoder 后需要再layernorm一下
    
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [*[EncoderLayer() for _ in range(N)],
            nn.LayerNorm(D)]
        )
        
    def forward(self,x,msk):
        for layer in self.layers[:-1]:
            x = layer(x,msk)
        return self.layers[-1](x)