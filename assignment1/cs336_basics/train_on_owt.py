from bpe_tokenizer import BPETokenizer
import os
from typing import List
import pickle

file_path = '/home/yangyike/self-learning/cs336/assignment1/data/owt_train.txt'

def save_vocab_and_merges(tokenizer, out_dir="./bpe_owt_result"):
    os.makedirs(out_dir, exist_ok=True)
    
    vocab_path = os.path.join(out_dir, "vocab.pkl")
    merges_path = os.path.join(out_dir, "merges.pkl")
    
    # 直接保存原始数据结构
    with open(vocab_path, "wb") as f:
        pickle.dump(tokenizer.vocab, f)
    with open(merges_path, "wb") as f:
        pickle.dump(tokenizer.merges, f)
    
    print(f"Saved vocab to {vocab_path} and merges to {merges_path}")
    
if __name__ == "__main__":
	model = BPETokenizer(vocab_size=32000, special_tokens=['<|endoftext|>'])
	model.train(file_path)
	save_vocab_and_merges(model)
    
