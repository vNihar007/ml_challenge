import torch
import numpy as np

from dataset import PromptDataset
from model_masked import MaskedTokenModel
from utils import get_vocab_size   # ✅ shared utility

# -----------------------------
# CONFIG
# -----------------------------
DATA_PATH = "data/train.jsonl"
MODEL_PATH = "models/masked_structure_model.pt"
OUT_X = "surprisal_X.npy"
OUT_Y = "surprisal_y.npy"

MAX_LEN = 128

# -----------------------------
# SETUP
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VOCAB = get_vocab_size(DATA_PATH)
MASK_ID = VOCAB + 1

print("VOCAB:", VOCAB)
print("MASK_ID:", MASK_ID)
print("DEVICE:", device)

# -----------------------------
# LOAD MODEL
# -----------------------------
model = MaskedTokenModel(VOCAB, MAX_LEN)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# -----------------------------
# LOAD DATA
# -----------------------------
ds = PromptDataset(DATA_PATH, MAX_LEN, train=True)

features = []
labels = []

# -----------------------------
# SURPRISAL EXTRACTION
# -----------------------------
with torch.no_grad():
    for x in ds:
        ids = x["input_ids"].unsqueeze(0).to(device)        # [1, T]
        mask = x["attention_mask"].unsqueeze(0).to(device) # [1, T]

        logits = model(ids, mask)
        probs = torch.softmax(logits, dim=-1)

        surprisal = []

        for t in range(ids.size(1)):
            if mask[0, t] == 1:
                token_id = ids[0, t].item()
                p = probs[0, t, token_id].item()
                surprisal.append(-np.log(p + 1e-9))

        # Safety: skip empty sequences (should not happen, but prod-grade)
        if len(surprisal) == 0:
            continue

        features.append([
            np.mean(surprisal),
            np.std(surprisal),
            np.max(surprisal),
            np.percentile(surprisal, 75)
        ])

        labels.append(x["label"].item())

# -----------------------------
# SAVE OUTPUTS
# -----------------------------
features = np.array(features, dtype=np.float32)
labels = np.array(labels, dtype=np.float32)

np.save(OUT_X, features)
np.save(OUT_Y, labels)

print("Saved:")
print(" ", OUT_X, features.shape)
print(" ", OUT_Y, labels.shape)
