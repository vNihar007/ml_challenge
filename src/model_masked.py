import torch.nn as nn
import torch

class MaskedTokenModel(nn.Module):
    def __init__(self, vocab_size, max_len, dim=128):
        super().__init__()

        self.embed = nn.Embedding(vocab_size + 2, dim)
        self.pos = nn.Embedding(max_len, dim)

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.head = nn.Linear(dim, vocab_size + 2)

    def forward(self, ids, mask):
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device).unsqueeze(0)
        x = self.embed(ids) + self.pos(pos)

        x = self.encoder(x, src_key_padding_mask=(mask == 0))
        return self.head(x)
