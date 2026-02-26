import torch
import numpy as np
import joblib
from dataset import PromptDataset
from model_masked import MaskedTokenModel
from utils import get_vocab_size
import csv

# -----------------------------
# CONFIG
# -----------------------------
TEST_PATH = "data/test.jsonl"
MODEL_MASKED = "models/masked_structure_model.pt"
MODEL_REG = "models/quality_regressor.joblib"
OUT_CSV = "submission.csv"

MAX_LEN = 128

# -----------------------------
# SETUP
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VOCAB = get_vocab_size("data/train.jsonl")
MASK_ID = VOCAB + 1

# -----------------------------
# LOAD MODELS
# -----------------------------
masked_model = MaskedTokenModel(VOCAB, MAX_LEN)
masked_model.load_state_dict(
    torch.load(MODEL_MASKED, map_location=device)
)
masked_model.to(device)
masked_model.eval()

regressor = joblib.load(MODEL_REG)

# -----------------------------
# LOAD TEST DATA
# -----------------------------
ds = PromptDataset(TEST_PATH, MAX_LEN, train=False)

example_ids = []
features = []

# -----------------------------
# EXTRACT SURPRISAL
# -----------------------------
with torch.no_grad():
    for i, x in enumerate(ds):
        ids = x["input_ids"].unsqueeze(0).to(device)
        mask = x["attention_mask"].unsqueeze(0).to(device)

        logits = masked_model(ids, mask)
        probs = torch.softmax(logits, dim=-1)

        surprisal = []
        for t in range(ids.size(1)):
            if mask[0, t] == 1:
                tok = ids[0, t].item()
                p = probs[0, t, tok].item()
                surprisal.append(-np.log(p + 1e-9))

        if len(surprisal) == 0:
            mean, std, mx, p75 = 0, 0, 0, 0
        else:
            mean = np.mean(surprisal)
            std = np.std(surprisal)
            mx = np.max(surprisal)
            p75 = np.percentile(surprisal, 75)

        ratio = mean / (std + 1e-6)

        features.append([mean, std, mx, p75, ratio])
        example_ids.append(ds.data[i]["example_id"])

# -----------------------------
# PREDICT
# -----------------------------
X = np.array(features, dtype=np.float32)
preds = regressor.predict(X)

# clip to [0,1] as required
preds = np.clip(preds, 0.0, 1.0)

# -----------------------------
# WRITE SUBMISSION
# -----------------------------
with open(OUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["example_id", "label"])
    for eid, p in zip(example_ids, preds):
        writer.writerow([eid, float(p)])

print("Saved submission to:", OUT_CSV)
