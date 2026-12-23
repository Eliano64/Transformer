import torch
import math
from torch import nn
from hyperparameter import D,HEADS,device

D_H =  D // HEADS

def attention(Q,K,V,msk,causal=False): # Q K V (B,H,L,D_H)
    scores = Q @ K.mT / math.sqrt(Q.shape[-1]) # (B, H, L, L)
    scores = scores.masked_fill(msk,float("-inf")) # pad mask
    if causal:
        mask = torch.triu(torch.ones_like(scores,dtype=bool,device=device),1)
        scores = scores.masked_fill(mask,float("-inf"))
    return torch.softmax(scores,-1) @ V # 一个样本内部的所有列，所以dim = -1 (列)

def rotate(x): # x 为一个嵌入并投影之后的一个矩阵Q^i K^i，L 行 D/HEADS 列
    L = x.shape[-2]
    y = torch.zeros_like(x, device=device)
    j = torch.arange(D_H // 2, device=device)
    theta = 10000 ** (-2.0 * j / D_H)          # (C/2,)  
    ang = torch.outer(torch.arange(L,device=device),theta)      # (L,C/2)
    c, s = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    a = x[..., 0::2]                 # 位置 m 的偶数位，形状 (B, L, C/2)
    b = x[..., 1::2]                 # 奇数位
    y[..., 0::2] = a * c - b * s     # a、b 是 (B, L, C/2)，c、s 是 (L,C/2)
    y[..., 1::2] = a * s + b * c
    return y

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        # 同时处理 HEADS 头
        self.W_Q = nn.Linear(D,D) # XW_Q (S, D) * (D, D)
        self.W_K = nn.Linear(D,D) # XW_K (S, D) * (D, D)
        self.W_V = nn.Linear(D,D) # XW_V (S, D) * (D, D)
        self.W_O = nn.Linear(D,D) 
    
    def forward(self,X_Q,X_K,X_V,msk,causal=False):
        # 将 HEADS 个通道分出来，列数变为 D // HEADS:(B,L,D) -> (B,L,HEAD,D_H) -> (B, HEAD, L, D_H)
        B = X_Q.shape[0]
        Q = rotate(self.W_Q(X_Q).reshape(B,-1,HEADS,D_H).transpose(1,2))
        K = rotate(self.W_K(X_K).reshape(B,-1,HEADS,D//HEADS).transpose(1,2))
        V = self.W_V(X_V).reshape(B,-1,HEADS,D//HEADS).transpose(1,2)
        return self.W_O(attention(Q,K,V,msk,causal).transpose(1,2).reshape(B,-1,D))

# causal = True
class CausalMaskedAttention(nn.Module): # (B, L, D) -> (B, L, D)
    def __init__(self):
        super().__init__()
         # 同时处理 HEADS 头
        self.W_Q = nn.Linear(D,D) # XW_Q (L, D) * (D, D)
        self.W_K = nn.Linear(D,D) # XW_K (L, D) * (D, D)
        self.W_V = nn.Linear(D,D) # XW_V (L, D) * (D, D)
        self.W_O = nn.Linear(D,D) 
    
    def forward(self,X_Q,X_K,X_V,msk,causal=True):
        # 将 HEADS 个通道分出来，列数变为 D // HEADS:(B,L,D) -> (B,L,HEAD,D_H) -> (B, HEAD, L, D_H)
        B = X_Q.shape[0]
        Q = rotate(self.W_Q(X_Q).reshape(B,-1,HEADS,D_H).transpose(1,2))
        K = rotate(self.W_K(X_K).reshape(B,-1,HEADS,D//HEADS).transpose(1,2))
        V = self.W_V(X_V).reshape(B,-1,HEADS,D//HEADS).transpose(1,2)
        return self.W_O(attention(Q,K,V,msk,causal).transpose(1,2).reshape(B,-1,D))

# 不旋转
class CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        # 同时处理 HEADS 头
        self.W_Q = nn.Linear(D,D) # XW_Q (S, D) * (D, D)
        self.W_K = nn.Linear(D,D) # XW_K (S, D) * (D, D)
        self.W_V = nn.Linear(D,D) # XW_V (S, D) * (D, D)
        self.W_O = nn.Linear(D,D) 
    
    def forward(self,X_Q,X_K,X_V,msk,causal=False):
        # 将 HEADS 个通道分出来，列数变为 D // HEADS:(B,L,D) -> (B,L,HEAD,D_H) -> (B, HEAD, L, D_H)
        B = X_Q.shape[0]
        Q = self.W_Q(X_Q).reshape(B,-1,HEADS,D_H).transpose(1,2)
        K = self.W_K(X_K).reshape(B,-1,HEADS,D//HEADS).transpose(1,2)
        V = self.W_V(X_V).reshape(B,-1,HEADS,D//HEADS).transpose(1,2)
        return self.W_O(attention(Q,K,V,msk,causal).transpose(1,2).reshape(B,-1,D))
        