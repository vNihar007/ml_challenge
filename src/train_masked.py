import json, torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import PromptDataset
from masking import mask_tokens
from model_masked import MaskedTokenModel
import torch.nn as nn

MAX_LEN = 128
BATCH = 64
EPOCHS = 3
LR = 3e-4

def vocab_size(path):
    mx = 0
    with open(path) as f:
        for l in f:
            mx = max(mx, max(json.loads(l)["input_ids"]))
    return mx + 1

VOCAB = vocab_size("data/train.jsonl")
MASK_ID = VOCAB + 1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ds = PromptDataset("data/train.jsonl", MAX_LEN)
dl = DataLoader(ds, BATCH, shuffle=True)

model = MaskedTokenModel(VOCAB, MAX_LEN).to(device)
opt = torch.optim.AdamW(model.parameters(), LR)
loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

for ep in range(EPOCHS):
    total = 0
    for b in tqdm(dl, desc=f"Epoch {ep+1}"):
        ids = b["input_ids"].to(device)
        mask = b["attention_mask"].to(device)

        mid, labels = mask_tokens(ids.clone(), mask, MASK_ID)
        out = model(mid, mask)

        loss = loss_fn(out.view(-1, out.size(-1)), labels.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()

    print(f"Epoch {ep+1} loss:", total / len(dl))

torch.save(model.state_dict(), "models/masked_structure_model.pt")
