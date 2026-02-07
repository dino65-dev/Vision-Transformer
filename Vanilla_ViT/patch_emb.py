import torch.nn as nn
import torch

class PatchEmbedding(nn.Module):
    def __init__(self, in_chanels=3, patch_size=16, emb_size=768, img_size=224) -> None:
        super().__init__()
        self.patch_size = patch_size

        # Method : Conv2D as a "Linear Projection of Flattened Patches"
        # Kernel & stride = patch_size ensures we slide over non-overlapping patches
        self.projection = nn.Sequential(
            nn.Conv2d(in_chanels,emb_size,kernel_size=patch_size, stride=patch_size),
            nn.Flatten(2) # Flatten the H_out & W_out into single sequence dim
        )

    def forward(self,x):
        X = self.projection(x) # Input: [Batch, channels,height,width]
        #Output after conv : [Batch ,Emb_size, H/P, W/P]
        # Output after Flatten: [Batch, Emb_size , Num_Patches]

        X = X.transpose(1,2)
        # Final shape: [Batch, Num_batches, Emb_Size] -> Ready for Transformer
        return X
