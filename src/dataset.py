import json
import torch
from torch.utils.data import Dataset

class PromptDataset(Dataset):
    def __init__(self, path, max_len=128, train=True):
        self.data = []
        self.max_len = max_len
        self.train = train

        with open(path) as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        obj = self.data[idx]
        ids = obj["input_ids"][:self.max_len]
        mask = obj["attention_mask"][:self.max_len]

        pad = self.max_len - len(ids)
        ids += [0] * pad
        mask += [0] * pad

        out = {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(mask)
        }

        if self.train:
            out["label"] = torch.tensor(obj["label"], dtype=torch.float)

        return out
