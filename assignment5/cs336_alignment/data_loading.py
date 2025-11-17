import torch
from torch.utils.data import Dataset
import os
from transformers import PreTrainedTokenizerBase # type: ignore
import json
import numpy as np
from torch.utils.data import DataLoader

class InstructionDataset(Dataset):
    def __init__(self, 
                tokenizer: PreTrainedTokenizerBase, 
                dataset_path: str | os.PathLike, 
                seq_length: int, 
                shuffle: bool,
    ):
        data_str_list = []

        with open(dataset_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                prompt, response = data['prompt'], data['response']
                data_str = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{prompt}\n\n### Response:\n{response}"""
                data_str += tokenizer.eos_token

                data_str_list.append(data_str)

        self.tokenizer = tokenizer
        self.seq_length = seq_length

        if shuffle:
            import random
            random.shuffle(data_str_list)

        data_ids_list = [tokenizer.encode(x) for x in data_str_list]
        data_ids = []
        for l in data_ids_list:
            data_ids.extend(l)
        
        input_ids, labels = data_ids[:-1], data_ids[1:]

        n = len(input_ids)
        n = n - n % seq_length      
        starts = np.arange(n, step=seq_length)
        
        input_ids_seq_len = []
        labels_seq_len = []
        
        for start in starts:
            input_ids_seq_len.append(input_ids[start : start + seq_length])
            labels_seq_len.append(labels[start : start + seq_length])
        
        self.X, self.y = torch.tensor(input_ids_seq_len, dtype=torch.long), torch.tensor(labels_seq_len, dtype=torch.long)
        print(len(self.y))
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return {'input_ids': self.X[i], 'labels': self.y[i]}

def iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)