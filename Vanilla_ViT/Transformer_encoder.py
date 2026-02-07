import torch.nn as nn
import torch

class TransformerBlock(nn.Module):
    def __init__(self, emb_size = 768, heads = 6, dropout = 0.01) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_size)
        self.attn = nn.MultiheadAttention(emb_size,heads,dropout,batch_first=True)

        self.norm2 = nn.LayerNorm(emb_size)
        self.mlp = nn.Sequential(nn.Linear(emb_size,emb_size*4), # Expansion factor of 4 cause it captures the non-linearity well in emb
                                 nn.GELU(),
                                 nn.Dropout(),
                                 nn.Linear(emb_size *4, emb_size),
                                 nn.Dropout()
                                 )

    def forward(self,x):
        # Pre-Norm
        # 1.Norm -> Attn -> Residual
        x_norm = self.norm1(x)
        attn_out , _ = self.attn(x_norm,x_norm,x_norm)

        x = x + attn_out

        # 2. Norm -> MLP -> Residual
        x_norm = self.norm2(x)
        mlp_out = self.mlp(x_norm)
        x = x + mlp_out

        return x

