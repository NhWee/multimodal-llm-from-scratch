"""A trainable VLM from scratch: patches -> vision transformer -> GPT decoder.

The CLI trains on synthetic 8x8 images. Notebook 07 uses the RGB patch sequence.
Run: python advanced/tiny_vlm.py --steps 250
"""
import argparse
import torch
from torch import nn
import torch.nn.functional as F

PAD, BOS, QUESTION, LEFT, RIGHT, EOS = range(6)
VOCAB = {PAD:'<pad>', BOS:'<bos>', QUESTION:'밝은곳?', LEFT:'왼쪽', RIGHT:'오른쪽', EOS:'<eos>'}
IGNORE = -100

class VisionEncoder(nn.Module):
    def __init__(self, image_size=8, patch=4, vision_dim=32, lm_dim=48, *, in_channels=1):
        super().__init__()
        assert image_size % patch == 0
        self.num_patches = (image_size // patch) ** 2
        self.patch = nn.Conv2d(in_channels, vision_dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, self.num_patches, vision_dim) * .02)
        layer = nn.TransformerEncoderLayer(vision_dim, nhead=4, dim_feedforward=vision_dim*2,
                                           dropout=0., batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.projector = nn.Sequential(nn.Linear(vision_dim, lm_dim), nn.GELU(),
                                       nn.Linear(lm_dim, lm_dim))
    def forward(self, image):
        patches = self.patch(image).flatten(2).transpose(1, 2)
        return self.encode_patches(patches)

    def encode_patches(self, patches):
        assert patches.size(1) == self.num_patches
        return self.projector(self.encoder(patches + self.pos))

class CausalSelfAttention(nn.Module):
    def __init__(self, dim=48, heads=4):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def split(t): return t.reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        q, k, v = map(split, (q, k, v))   # [B,H,N,Dh]
        # SDPA chooses an available backend. This call does NOT guarantee FlashAttention.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.)
        return self.out(y.transpose(1, 2).contiguous().view(b, n, c))

class GPTBlock(nn.Module):
    def __init__(self, dim=48):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))

class TinyVLM(nn.Module):
    def __init__(self, dim=48, *, image_size=8, patch=4, in_channels=1):
        super().__init__()
        self.vision = VisionEncoder(image_size=image_size, patch=patch, lm_dim=dim, in_channels=in_channels)
        self.tok = nn.Embedding(len(VOCAB), dim)
        # Training appends BOS, question and answer to the patch sequence.
        self.pos = nn.Embedding(max(32, self.vision.num_patches + 3), dim)
        self.blocks = nn.Sequential(GPTBlock(dim), GPTBlock(dim))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, len(VOCAB), bias=False)
    def forward(self, image, text_ids):
        return self.decode(self.vision(image), text_ids)

    def decode(self, visual, text_ids):
        text = self.tok(text_ids)
        x = torch.cat([visual, text], dim=1)            # [B, patches + text tokens, dim]
        pos = torch.arange(x.size(1), device=x.device)
        x = x + self.pos(pos)[None]
        return self.head(self.norm(self.blocks(x)))

def build_batch(batch_size, device='cpu'):
    labels = torch.randint(0, 2, (batch_size,), device=device)
    images = torch.randn(batch_size, 1, 8, 8, device=device) * .08
    # 0 -> left half bright, 1 -> right half bright
    for i in range(batch_size):
        images[i, 0, :, 0:4] += (labels[i] == 0).float()
        images[i, 0, :, 4:8] += (labels[i] == 1).float()
    answer = torch.where(labels == 0, LEFT, RIGHT)
    text = torch.stack([torch.full_like(answer, BOS), torch.full_like(answer, QUESTION), answer], dim=1)
    # Visual prefix, BOS are context. QUESTION predicts answer, answer predicts EOS.
    targets = torch.full((batch_size, 7), IGNORE, dtype=torch.long, device=device)
    targets[:, 5] = answer
    targets[:, 6] = EOS
    return images, text, targets, answer

def answer_logits(model, images):
    prompt = torch.tensor([BOS, QUESTION], device=images.device).expand(images.size(0), -1)
    return model(images, prompt)[:, -1, :]

def train(steps=250, batch_size=32, seed=7, device='cpu'):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = TinyVLM().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for step in range(steps):
        image, text, targets, _ = build_batch(batch_size, device)
        logits = model(image, text)
        # targets align with the positions that predict them: no additional shift here.
        loss = F.cross_entropy(logits.reshape(-1, len(VOCAB)), targets.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (0, steps-1): print(f'step {step+1:3d}: loss={loss.item():.4f}')
    model.eval()
    with torch.no_grad():
        image, _, _, answer = build_batch(256, device)
        pred = answer_logits(model, image).argmax(-1)
        accuracy = (pred == answer).float().mean().item()
    print(f'fresh synthetic samples: answer accuracy={accuracy:.1%}')
    print('합성 분포의 간단한 위치 문제입니다. 실제 이미지 이해 성능이 아닙니다.')
    return model, accuracy

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=250)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    a = p.parse_args()
    train(a.steps, a.batch_size, device=a.device)
