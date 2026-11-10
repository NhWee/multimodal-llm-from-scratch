"""Small additive spatial/temporal embeddings, not Qwen2-VL's M-RoPE.

Input is already patch-projected [B,T,P,D]. The lookup tables are trainable
but randomly initialized in this demonstration; they do not understand motion.
Run: python advanced/temporal_embeddings.py
"""
import torch
from torch import nn


class VideoPositionEmbedding(nn.Module):
    def __init__(self, max_frames=8, max_patches=24, dim=32):
        super().__init__()
        self.space = nn.Embedding(max_patches, dim)
        self.time = nn.Embedding(max_frames, dim)
        nn.init.normal_(self.space.weight, std=0.02)
        nn.init.normal_(self.time.weight, std=0.02)

    def forward(self, patches):
        if patches.ndim != 4:
            raise ValueError('Expected [B,T,P,D] patch embeddings')
        _, t, p, d = patches.shape
        if not 0 < t <= self.time.num_embeddings or not 0 < p <= self.space.num_embeddings:
            raise ValueError('Frame/patch count exceeds the embedding table')
        if d != self.space.embedding_dim:
            raise ValueError('Feature width must match the embedding width')
        patch_ids = torch.arange(p, device=patches.device)
        frame_ids = torch.arange(t, device=patches.device)
        spatial = self.space(patch_ids)[None, None, :, :]
        temporal = self.time(frame_ids)[None, :, None, :]
        return patches + spatial + temporal


def main():
    torch.manual_seed(7)
    model = VideoPositionEmbedding().eval()
    with torch.no_grad():
        # Identical content makes the contribution of position easy to inspect.
        patches = torch.zeros(2, 3, 24, 32)
        positioned = model(patches)
        tokens = positioned.flatten(1, 2)
        print('patches:', tuple(patches.shape))
        print('positioned:', tuple(positioned.shape))
        print('tokens:', tuple(tokens.shape))
        print('frame 0, patch 0:', positioned[0, 0, 0, :4].tolist())
        print('frame 1, patch 0:', positioned[0, 1, 0, :4].tolist())
        print('frame 0, patch 1:', positioned[0, 0, 1, :4].tolist())
        print('Random lookup tables: position signals, not learned motion understanding.')


if __name__ == '__main__':
    main()
