"""

"""
from torch import nn
from hyperparameter import D
from decoder import Decoder
from encoder import Encoder
from embedding import Embedding
from hyperparameter import PAD

class Transformer(nn.Module):
    def __init__(self,srcvocabsize,tarvocabsize):
        super().__init__()
        self.src_embedding = Embedding(srcvocabsize)
        self.tar_in_embedding = Embedding(tarvocabsize)
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.linear = nn.Linear(D,tarvocabsize)
        # train: crossentropy内置softmax
        # prediction: 在外面手写即可。
        
    
    def encode(self,ids): # ids (B,L) -> (B, 1, 1, L)
        mask = (ids == PAD).reshape(ids.shape[0],1,1,-1)
        return self.encoder(self.src_embedding(ids),mask),mask
    
    def decode(self,prefix_ids,h,mask_src): # prefix_ids (B,L) -> (B, 1, 1, L)
        mask_tar = (prefix_ids == PAD).reshape(prefix_ids.shape[0],1,1,-1)
        return self.decoder(self.tar_in_embedding(prefix_ids),h,mask_tar,mask_src)
    
    def project(self, tensors):
        return self.linear(tensors)
    
    def forward(self,src_ids,tar_ids): # (B, L, D) -> (B, L, size)
       # 训练时同时也训练嵌入向量
       # output: logits
       h,mask_src = self.encode(src_ids)
       o = self.decode(tar_ids,h,mask_src)
       return self.project(o)
        
        
    
   
        
    
