import torch.nn as nn
import torch

class ViTInput(nn.Module):
    def __init__(self, emb_size=768, n_patches=196) -> None:
        super().__init__()
        # 1. Learnable [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1,1,emb_size))

        #2. Learnable Pos Emb
        # n_patch + 1 cause we added the CLS token
        self.positions = nn.Parameter(torch.randn(1,n_patches +1, emb_size))

    def forward(self, x):
        # x shape: [Batch, n_patches, emb_size]
        batch_size = x.shape[0]

        # Repeat class token for the whole batch
        cls_tokens = self.cls_token.expand(batch_size,-1,-1)

        # prepend [CLS] to the patch sequence
        x = torch.cat((cls_tokens,x),dim=1)

        # Add pos emb (broadcasting across batch)
        x += self.positions
        return x
