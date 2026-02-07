import torch.nn as nn
from patch_emb import PatchEmbedding
from Transformer_encoder import TransformerBlock
from ViT_Input import ViTInput

class VisionTransformer(nn.Module):
    def __init__(self, num_classes = 1000, layers = 6) -> None:
        super().__init__()
        self.patch_embed = PatchEmbedding()
        self.input_layers = ViTInput()

        # Stack of Transformer blocks
        self.transformer = nn.Sequential(*[
            TransformerBlock() for _ in range(layers)
        ])

        # Final Classifier
        self.norm = nn.LayerNorm(768)
        self.classifier = nn.Linear(768,num_classes)

    def forward(self,x):
        #1. Turn image into seq
        x = self.patch_embed(x)

        # 2. Add CLS token and pos
        x = self.input_layers(x)

        # 3. pass through Transformer Encoder
        x = self.transformer(x)

        # 4. Classification head
        # Index 0 is CLS Token
        cls_output = x[:,0]
        cls_output = self.norm(cls_output)

        return self.classifier(cls_output)
