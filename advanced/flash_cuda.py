"""Explicitly require CUDA FlashAttention; report unsupported configurations.

PyTorch's FLASH_ATTENTION backend selection does not reproduce its CUDA kernel.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

def main():
    if not torch.cuda.is_available():
        print('SKIP: CUDA device unavailable. No FlashAttention backend was tested.')
        return
    torch.manual_seed(7)
    q, k, v = [torch.randn(2, 4, 128, 64, device='cuda', dtype=torch.float16) for _ in range(3)]
    try:
        with sdpa_kernel(SDPBackend.MATH):
            reference = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            result = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        torch.cuda.synchronize()
        torch.testing.assert_close(result, reference, rtol=2e-2, atol=2e-2)
        print('CUDA FLASH_ATTENTION vs MATH max error:', (result-reference).abs().max().item())
    except RuntimeError as exc:
        print('SKIP: this GPU/PyTorch/input combination cannot run FlashAttention:', exc)

if __name__ == '__main__': main()
