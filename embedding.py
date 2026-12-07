"""
嵌入
"""

from torch import nn
from hyperparameter import D,dropout_rate
import math



class Embedding(nn.Module):
    def __init__(self,size): # size 是词表的大小 中文英文各嵌一份
        super().__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.embeddings = nn.Embedding(size,D) # 一张 (num_embeddings, embedding_dim) 的可训练查找表

    def forward(self,ids): # 传入 id tensor 
        return self.dropout(self.embeddings(ids) * math.sqrt(D))
    
  

        