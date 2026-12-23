from transformer import Transformer
from vocab import zh_tok, en_tok, vocab_src, vocab_tar
import torch
from torch import nn
from train_and_test import train
from hyperparameter import device, T, P, K
from pathlib import Path

model = Transformer(len(vocab_src),len(vocab_tar)).to(device)
if not Path("transformer.pt").exists():
    train(model)
model.load_state_dict(torch.load(Path("transformer.pt"), weights_only=True))
model.eval()

def translate(zh):
    src = torch.tensor([zh_tok.encode(zh).ids], device=device)
    tar_in = torch.tensor([[en_tok.token_to_id("<BOS>")]], device=device) #(1, L)
    with torch.no_grad():
        h, mask_src = model.encode(src)
        while(True):
            o = torch.reshape(model.project(model.decode(tar_in,h,mask_src))[:,-1,:],(-1,)) # (size,)
            if T == 0.0:
                next = torch.argmax(o)
            else:
                o /= T
                kth = torch.topk(o,K).values[-1]
                o = o.masked_fill(o<kth,float("-inf"))
                
                prob = torch.softmax(o, -1)
                prob, ids = torch.sort(prob,descending=True)
                prefix_sum = torch.cumsum(prob,dim=0)
                msk = (prefix_sum - o)>P
                o = o.masked_fill(msk,float("-inf"))

                o = torch.softmax(o, -1)
                selected = torch.multinomial(o,num_samples=1)[0]
                next = ids[selected]
            
            token = en_tok.id_to_token(next.item())
            if token == "<EOS>" :
                break
            tar_out = torch.tensor([[next]], device=device) #(1,1)
            tar_in = torch.cat([tar_in,tar_out],dim = 1)
    
    seq = tar_in[0,1:].tolist()
    return en_tok.decode(seq)
                


def main():
    while(1):
        print("欢迎使用傻瓜牌翻译！")
        zh = input("输入中文原句，或者输入 quit 退出: ")
        if zh == "quit" :
            break
        en = translate(zh)
        print(f"英译: {en}")
    print("Bye!")

if __name__ == "__main__" :
    main()