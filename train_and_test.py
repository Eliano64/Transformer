from transformer import Transformer
from vocab import vocab_src, vocab_tar, build_loader
import torch
from torch import nn
import matplotlib.pyplot as plt
from hyperparameter import device, PAD, epochs, patience
from torch.optim.lr_scheduler import LambdaLR
from pathlib import Path

torch.manual_seed(42)
    
validate_loader = build_loader("validate")
def validate(model):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD) 
    tol_loss = 0.0
    loader = validate_loader
    with torch.no_grad(): # 不求导，不保留导数
        for src_ids, tar_in_ids, tar_out_ids in loader:
            src_ids = src_ids.to(device)
            tar_in_ids = tar_in_ids.to(device)
            tar_out_ids = tar_out_ids.to(device)
            # optimizer.zero_grad()      # 1. 清零梯度：PyTorch 默认把每次算出的梯度累加在 .grad 里，不清零会和上一批混在一起
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = torch.flatten(model(src_ids,tar_in_ids),0,1)        # 2. 前向传播：调用模型的 forward 拿到预测结果
                loss = criterion(pred, torch.reshape(tar_out_ids,(-1,)))  # 3. 计算损失：得到一个带计算图历史的标量 Tensor
                # loss.backward()            # 4. 反向传播：autograd 沿计算图反向求导，把梯度填进各层参数的 .grad 属性
                tol_loss += loss.item() # 用 .item() 取出纯 Python 浮点数，否则整张前向计算图会一直挂在内存里释放不掉！
                # optimizer.step()           # 5. 更新权重：优化器读取各参数的 .grad，按更新公式修改权重
                # scheduler.step()
    return  tol_loss/len(loader)
        # print(f"avg_loss : { tol_loss/len(loader):.3f}")
        # losses.append(tol_loss/len(loader))

def train(model):
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)  
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4)
    loader = build_loader("train")
    B = epochs * len(loader)
    warm_up = int(B * 0.1)
    decay = int(B * 0.8)
    def wsd(step):
        if step < warm_up:
            return (step+1)/warm_up
        elif step < decay:
            return 1.0
        else:
            return (B - step) / (B - decay) + \
        0.05 * (step - decay) /(B - decay)
    
    scheduler = LambdaLR(optimizer,lr_lambda=wsd)
    
    losses = []
    validate_losses = []
    save_val = float("inf")
    P = patience
    for _ in range(epochs):
        model.train()
        tol_loss = 0.0
        for src_ids, tar_in_ids, tar_out_ids in loader:
            src_ids = src_ids.to(device)
            tar_in_ids = tar_in_ids.to(device)
            tar_out_ids = tar_out_ids.to(device)
            optimizer.zero_grad()      # 1. 清零梯度：PyTorch 默认把每次算出的梯度累加在 .grad 里，不清零会和上一批混在一起
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = torch.flatten(model(src_ids,tar_in_ids),0,1)        # 2. 前向传播：调用模型的 forward 拿到预测结果
                loss = criterion(pred, torch.reshape(tar_out_ids,(-1,)))  # 3. 计算损失：得到一个带计算图历史的标量 Tensor
            loss.backward()            # 4. 反向传播：autograd 沿计算图反向求导，把梯度填进各层参数的 .grad 属性
            tol_loss += loss.item() # 用 .item() 取出纯 Python 浮点数，否则整张前向计算图会一直挂在内存里释放不掉！
            optimizer.step()           # 5. 更新权重：优化器读取各参数的 .grad，按更新公式修改权重
            scheduler.step()
        losses.append(tol_loss/len(loader))
        validate_loss = validate(model)
        validate_losses.append(validate_loss)
        print(f"epoch = {_}, train_loss = {tol_loss/len(loader):.3f}, {validate_loss =:.3f}")
        if validate_loss < save_val :
            P = patience
            save_val = validate_loss
            torch.save(model.state_dict(),"transformer.pt")
            print(f"save epoch {_} ")
        else :
            if P <= 0:
                break
            P -= 1
    plt.plot(losses,label='train_losses')
    plt.plot(validate_losses,label='validate_losses')
    plt.title("losses curve")
    plt.legend()
    plt.show()
    
def test(model):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD) 
    loader = build_loader("test")
    tol_loss = 0.0
    with torch.no_grad():
        for src_ids, tar_in_ids, tar_out_ids in loader:
            src_ids = src_ids.to(device)
            tar_in_ids = tar_in_ids.to(device)
            tar_out_ids = tar_out_ids.to(device)
            # optimizer.zero_grad()      # 1. 清零梯度：PyTorch 默认把每次算出的梯度累加在 .grad 里，不清零会和上一批混在一起
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = torch.flatten(model(src_ids,tar_in_ids),0,1)        # 2. 前向传播：调用模型的 forward 拿到预测结果
                loss = criterion(pred, torch.reshape(tar_out_ids,(-1,)))  # 3. 计算损失：得到一个带计算图历史的标量 Tensor
                # loss.backward()            # 4. 反向传播：autograd 沿计算图反向求导，把梯度填进各层参数的 .grad 属性
                tol_loss += loss.item() # 用 .item() 取出纯 Python 浮点数，否则整张前向计算图会一直挂在内存里释放不掉！
                # optimizer.step()           # 5. 更新权重：优化器读取各参数的 .grad，按更新公式修改权重
                # scheduler.step()
        print(f"avg_loss : { tol_loss/len(loader):.3f}")
        # losses.append(tol_loss/len(loader))

def train_and_test():
    model = Transformer(len(vocab_src),len(vocab_tar)).to(device)
    if not Path("transformer.pt").exists():
        train(model)
    model.load_state_dict(torch.load(Path("transformer.pt"), weights_only=True))
    test(model)

if __name__ == "__main__":
    train_and_test()