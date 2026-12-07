from torch import nn
from ffn import FFN
from hyperparameter import D,N,dropout_rate
from attention import CausalMaskedAttention, CrossAttention

class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.cma = CausalMaskedAttention()
        self.layerNorms = nn.ModuleList([nn.LayerNorm(D) for _ in range(3)]) # 对 D 个特征做归一化
        self.ca = CrossAttention()
        self.ffn = FFN()
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self,x,h,mask_tar,mask_src):
            y = x
            y1 = self.layerNorms[0](y)
            y2 = self.dropout(self.cma(y1,y1,y1,mask_tar)) + y
            y3 = self.layerNorms[1](y2)
            y4 = self.dropout(self.ca(y3,h,h,mask_src)) + y2
            y5 = self.layerNorms[2](y4) 
            y  = self.dropout(self.ffn(y5)) + y4  
        
            return y #最后一个decoder 后需要再layernorm一下    
class Decoder(nn.Module):
    def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(
                        [*[DecoderLayer() for _ in range(N)],
                        nn.LayerNorm(D)]
                    )      
    def forward(self,x,h,mask_tar,mask_src):
        for layer in self.layers[:-1]:
            x = layer(x,h,mask_tar,mask_src)
        return self.layers[-1](x)
             