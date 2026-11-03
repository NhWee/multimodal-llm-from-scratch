"""Inspect actual image patches and verify Conv2d = unfold + linear.

Example: python advanced/patchify_real.py presentation/assets/photos/rocket.jpg
Requires Pillow and PyTorch. This is an educational processor, not CLIP's
exact normalization/interpolation or a pretrained vision encoder.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F


def load_center_crop(path: Path, size: int) -> torch.Tensor:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    width, height = image.size
    scale = size / min(width, height)
    resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BICUBIC)
    left, top = (resized.width - size) // 2, (resized.height - size) // 2
    cropped = resized.crop((left, top, left + size, top + size))
    return torch.from_numpy(np.asarray(cropped, dtype=np.float32).copy()).permute(2, 0, 1).unsqueeze(0) / 255


def inspect(path: Path, size: int = 336, patch_size: int = 14, dim: int = 32) -> dict:
    if size <= 0 or patch_size <= 0 or dim <= 0 or size % patch_size:
        raise ValueError("size, patch_size and dim must be positive; size must be divisible by patch_size")
    pixels = load_center_crop(path, size)
    # F.unfold follows channel-first, row, column order within each patch.
    patches = F.unfold(pixels, kernel_size=patch_size, stride=patch_size).transpose(1, 2)
    torch.manual_seed(42)
    conv = torch.nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
    projected = F.linear(patches, conv.weight.flatten(1), conv.bias)
    via_conv = conv(pixels).flatten(2).transpose(1, 2)
    torch.testing.assert_close(projected, via_conv, rtol=1e-4, atol=1e-5)
    return {"pixels": tuple(pixels.shape), "patches": tuple(patches.shape),
            "projected": tuple(projected.shape),
            "max_abs_difference": (projected - via_conv).abs().max().item()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--size", type=int, default=336)
    parser.add_argument("--patch-size", type=int, default=14)
    parser.add_argument("--dim", type=int, default=32)
    args = parser.parse_args()
    result = inspect(args.image, args.size, args.patch_size, args.dim)
    for name, value in result.items():
        print(f"{name}: {value}")
    print("Verified: unfold + linear == Conv2d (random, untrained weights)")


if __name__ == "__main__":
    main()
