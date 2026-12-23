"""
一些超参数
"""
import torch

D = 512 # token 维度数量
HEADS = 8 # 注意力头数
D_FFN = 2048 # FFN 层的维度
N = 6 # 堆叠层数
B = 64 # batch size
dropout_rate = 0.1 # dropout 率
patience = 3 # 早停超参，容忍值
epochs = 30 #总训练轮次
 
PAD = 0
UNK = 1

T = 0.0 # 温度
P = 0.9 # top-p
K = 10 # top-k

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")