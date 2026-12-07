"""
一些超参数
"""
import torch

D = 512 # token 维度数量
HEADS = 8 # 注意力头数
D_FFN = 2048 # FFN 层的维度
N = 6 # 堆叠层数
B = 64 # batch size
dropout_rate = 0.2 # dropout 率
patience = 3 # 早停超参，容忍值
epochs = 20 #总训练轮次
 
PAD = 0
UNK = 1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")