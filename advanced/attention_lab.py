"""Causal softmax, PyTorch SDPA, and normalized kernel attention comparisons."""
import math
import torch
import torch.nn.functional as F

def manual_causal(q, k, v):
    # q/k/v: [B,H,N,D], here query length equals key length.
    n = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    future = torch.ones(n, n, device=q.device, dtype=torch.bool).triu(1)
    return scores.masked_fill(future, float('-inf')).softmax(-1) @ v

def tiled_online_causal(q, k, v, block=4):
    """Readable online softmax. This is NOT an optimized FlashAttention kernel."""
    n = q.size(-2)
    scale = 1 / math.sqrt(q.size(-1))
    m = q.new_full((*q.shape[:-1], 1), float('-inf'))
    normalizer = q.new_zeros(*q.shape[:-1], 1)
    weighted_sum = q.new_zeros(*q.shape[:-1], v.size(-1))
    rows = torch.arange(n, device=q.device)[:, None]
    for start in range(0, n, block):
        stop = min(start + block, n)
        cols = torch.arange(start, stop, device=q.device)[None, :]
        scores = (q @ k[..., start:stop, :].transpose(-2,-1)) * scale
        scores = scores.masked_fill(cols > rows, float('-inf'))
        new_m = torch.maximum(m, scores.amax(dim=-1, keepdim=True))
        old_scale = torch.exp(m - new_m)
        weights = torch.exp(scores - new_m)
        normalizer = old_scale * normalizer + weights.sum(-1, keepdim=True)
        weighted_sum = old_scale * weighted_sum + weights @ v[..., start:stop, :]
        m = new_m
    return weighted_sum / normalizer

def kernel_pairwise(q, k, v):
    q, k = F.elu(q) + 1, F.elu(k) + 1
    weights = q @ k.transpose(-2, -1)
    n = q.size(-2)
    future = torch.ones(n, n, device=q.device, dtype=torch.bool).triu(1)
    weights = weights.masked_fill(future, 0.)
    return (weights @ v) / weights.sum(-1, keepdim=True).clamp_min(1e-8)

def kernel_recurrent(q, k, v):
    q, k = F.elu(q) + 1, F.elu(k) + 1
    b, h, n, d = q.shape
    dv = v.size(-1)
    S = q.new_zeros(b, h, d, dv)
    z = q.new_zeros(b, h, d)
    outputs = []
    for t in range(n):
        S = S + k[:,:,t,:,None] * v[:,:,t,None,:]
        z = z + k[:,:,t,:]
        numerator = torch.einsum('bhd,bhdv->bhv', q[:,:,t], S)
        denominator = torch.einsum('bhd,bhd->bh', q[:,:,t], z).unsqueeze(-1)
        outputs.append(numerator / denominator.clamp_min(1e-8))
    return torch.stack(outputs, dim=2)

def main():
    torch.manual_seed(7)
    q, k, v = [torch.randn(2, 4, 16, 8) for _ in range(3)]
    manual = manual_causal(q,k,v)
    sdpa = F.scaled_dot_product_attention(q,k,v, is_causal=True, dropout_p=0.)
    tiled = tiled_online_causal(q,k,v)
    pair, state = kernel_pairwise(q,k,v), kernel_recurrent(q,k,v)
    torch.testing.assert_close(manual, sdpa, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(manual, tiled, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(pair, state, rtol=1e-5, atol=1e-6)
    print('manual vs tiled online softmax max error:', (manual-tiled).abs().max().item())
    print('manual softmax vs SDPA max error:', (manual-sdpa).abs().max().item())
    print('kernel pairwise vs recurrent max error:', (pair-state).abs().max().item())
    print('softmax vs kernel max difference:', (manual-pair).abs().max().item())
    print('Device:', q.device, '| SDPA auto-selects a backend; CPU run is not proof of CUDA FlashAttention.')
    print('Explicit CUDA backend selection is in flash_cuda.py (requires compatible CUDA GPU).')

if __name__ == '__main__': main()
