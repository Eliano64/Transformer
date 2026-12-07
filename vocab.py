"""
先分成一个个的token且对每个token编号, 建立词表
"""

import json
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from hyperparameter import UNK, B
from pathlib import Path

def _load_sentences(mode="train"): # 先加载句子
    data_raw_zh = []
    data_raw_en = []
    path = f"./data/processed/{mode}.jsonl"
    with open(path,'r',encoding="UTF-8") as f:
        for line in f:
            raw = json.loads(line)
            data_raw_zh.append(raw["zh"])
            data_raw_en.append(raw["en"])
                  
    return data_raw_zh, data_raw_en # ["xxxxx","xxxxx",...]

def _train_tokenizers(data_raw_zh,data_raw_en):
    # 1. 建一个空的 BPE 分词器，指定先按空格和标点做基础切开（会自动把标点跟单词分开）
    en_tok = Tokenizer(BPE(unk_token="<UNK>"))
    en_tok.pre_tokenizer = Whitespace()

    # 2. 设好目标词表大小，把 4 个特殊符号放在最前面（它们的编号会自动排成 0, 1, 2, 3）
    trainer = BpeTrainer(
        vocab_size=6000,
        special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>"],
    )

    # 3. 喂入纯英文句子列表，训练合并规则
    en_tok.train_from_iterator(data_raw_en, trainer=trainer)
    
    # 1. 建一个空的 BPE 分词器，指定先按空格和标点做基础切开（会自动把标点跟单词分开）
    zh_tok = Tokenizer(BPE(unk_token="<UNK>"))
    zh_tok.pre_tokenizer = Whitespace()

    # 2. 设好目标词表大小，把特殊符号放在最前面（它们的编号会自动排成 0, 1）
    trainer = BpeTrainer(
        vocab_size=8000,
        special_tokens=["<PAD>", "<UNK>"],
    )

    # 3. 喂入纯中文句子列表，训练合并规则
    zh_tok.train_from_iterator(data_raw_zh, trainer=trainer)
    return zh_tok,en_tok

en_path = Path("data/tokenizer/en.json")
zh_path = Path("data/tokenizer/zh.json")
if en_path.exists() and zh_path.exists():
    zh_tok, en_tok = Tokenizer.from_file("data/tokenizer/zh.json"), Tokenizer.from_file("data/tokenizer/en.json")
else:
    zh_tok, en_tok = _train_tokenizers(*_load_sentences()) 
    zh_tok.save("data/tokenizer/zh.json")
    en_tok.save("data/tokenizer/en.json")
vocab_src = zh_tok.get_vocab()
vocab_tar = en_tok.get_vocab()

def _to_samples(data_raw_zh,data_raw_en, zh_tokenizer=zh_tok, en_tokenizer=en_tok): # 将句子转化为 token id 数组
    sentences_id_matrix = []
    for zh_en in zip(data_raw_zh,data_raw_en):
        src_id_tensor = zh_tok.encode(zh_en[0]).ids
        tar_id_tensor = [en_tok.token_to_id("<BOS>")] \
            + en_tok.encode(zh_en[1]).ids + [en_tok.token_to_id("<EOS>")]
        sentences_id_matrix.append({
                "zh": torch.tensor(src_id_tensor),
                "en": torch.tensor(tar_id_tensor)
            }
        )
    return sentences_id_matrix
    # sentences_id_matrix= [{"zh":[x,x,x,x,...],"en":[x,x,x,x,...]},...]
    
    

# 1. 定义 Dataset：只管“总共有几条”和“按下标取第 idx 条”
class _VocabDataset(Dataset):
    def __init__(self,samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

# 2. 定义打包函数：DataLoader 每次抽齐 B 条样本放进列表 batch，自动传到这里
def collate(batch):
    # 这里 batch 是长度为 B 的 list，里面每个元素都是 __getitem__ 的返回值
    src_ids = [elem["zh"] for elem in batch]
    tar_out_ids = [elem["en"][1:] for elem in batch] # decoder 输出
    tar_in_ids = [elem["en"][:-1] for elem in batch] # decoder 输入
    return [pad_sequence(src_ids, batch_first=True, padding_value=0),
        pad_sequence(tar_in_ids, batch_first=True, padding_value=0),
        pad_sequence(tar_out_ids, batch_first=True, padding_value=0)]


def build_loader(mode):

    raw = _load_sentences(mode)

    ds = _VocabDataset(_to_samples(*raw))
    dl = DataLoader(ds,batch_size=B,shuffle=(mode=="train"),collate_fn=collate)
    
    return dl