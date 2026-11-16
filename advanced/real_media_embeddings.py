"""Decode real RGB files and record their patch-projection tensors.

Run from the repository root after installing requirements-media.txt and torch:
    python advanced/real_media_embeddings.py

The Conv2d weights are randomly initialized, not pretrained. The saved numbers
show input processing and patch embeddings, not recognition or motion understanding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import imageio.v2 as iio
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def preprocess(image: Image.Image, size: int) -> tuple[Image.Image, torch.Tensor]:
    """Resize the shorter side, center crop, then scale RGB bytes to [0, 1]."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    scale = size / min(rgb.size)
    resized = rgb.resize(tuple(round(x * scale) for x in rgb.size), Image.Resampling.BICUBIC)
    left, top = (resized.width - size) // 2, (resized.height - size) // 2
    cropped = resized.crop((left, top, left + size, top + size))
    pixels = torch.from_numpy(np.asarray(cropped, dtype=np.float32).copy()).permute(2, 0, 1) / 255
    return cropped, pixels


def decode_video(path: Path, seconds: list[float]) -> tuple[dict, list[Image.Image]]:
    """Sample a constant-frame-rate teaching clip by rounded frame indices."""
    if not seconds or any(not math.isfinite(t) or t < 0 for t in seconds):
        raise ValueError("Sample times must be finite, nonnegative seconds")
    if seconds != sorted(set(seconds)):
        raise ValueError("Sample times must be strictly increasing")
    reader = iio.get_reader(str(path), format="ffmpeg")
    try:
        metadata = reader.get_meta_data()
        fps = float(metadata["fps"])
        duration = float(metadata["duration"])
        if any(t >= duration for t in seconds):
            raise ValueError(f"Sample time must be smaller than video duration {duration}")
        indices = [round(t * fps) for t in seconds]
        frames = [Image.fromarray(reader.get_data(i)).convert("RGB") for i in indices]
    finally:
        reader.close()
    return {"fps": fps, "duration_seconds": duration, "source_size_wh": list(frames[0].size),
            "requested_seconds": seconds, "frame_indices": indices,
            "sampled_seconds": [i / fps for i in indices]}, frames


def describe_file(path: Path) -> dict:
    try:
        display = str(path.resolve().relative_to(ROOT))
    except ValueError:
        display = path.name
    return {"file": display, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def project(conv: torch.nn.Conv2d, pixels: torch.Tensor) -> torch.Tensor:
    return conv(pixels).flatten(2).transpose(1, 2).contiguous()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "presentation/assets/photos/rocket.jpg")
    parser.add_argument("--video", type=Path, default=ROOT / "presentation/assets/media/cockatoo.mp4")
    parser.add_argument("--output", type=Path, default=ROOT / "presentation/assets/media/run")
    parser.add_argument("--seconds", type=float, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--size", type=int, default=336)
    parser.add_argument("--patch", type=int, default=14)
    parser.add_argument("--dim", type=int, default=32)
    args = parser.parse_args()
    if min(args.size, args.patch, args.dim) < 1 or args.size % args.patch:
        parser.error("Size, patch and dim must be positive; size must be divisible by patch")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    conv = torch.nn.Conv2d(3, args.dim, kernel_size=args.patch, stride=args.patch).eval()
    with Image.open(args.image) as source:
        image_size = list(ImageOps.exif_transpose(source).size)
        crop, image_pixels = preprocess(source, args.size)
    crop.save(args.output / "image-crop.jpg", quality=95)
    row = col = (args.size // args.patch) // 2
    crop.crop((col * args.patch, row * args.patch, (col + 1) * args.patch,
               (row + 1) * args.patch)).save(args.output / "image-patch.png")
    video_meta, frames = decode_video(args.video, args.seconds)
    # The source uses H.264 4:4:4. Export a small, silent 4:2:0 preview for browsers.
    preview_duration = min(video_meta["duration_seconds"], max(args.seconds) + 1)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                    "-y", "-i", str(args.video), "-t", str(preview_duration),
                    "-vf", "scale=640:-2", "-c:v", "libx264", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
                    str(args.output / "video-preview.mp4")], check=True)
    frame_tensors = []
    for index, frame in enumerate(frames):
        frame.save(args.output / f"frame-{index}.jpg", quality=90)
        processed, tensor = preprocess(frame, args.size)
        processed.save(args.output / f"frame-{index}-crop.jpg", quality=90)
        frame_tensors.append(tensor)
    video_pixels = torch.stack(frame_tensors).unsqueeze(0)  # [B,T,Ch,H,W]
    b, t, c, h, w = video_pixels.shape
    with torch.no_grad():
        image_tokens = project(conv, image_pixels.unsqueeze(0))
        video_tokens = project(conv, video_pixels.reshape(b * t, c, h, w))
        frame_tokens = video_tokens.reshape(b, t, -1, args.dim)
        sequence = frame_tokens.flatten(1, 2)
        # Verify that packing frames as a batch preserves the framewise result.
        independent = torch.stack([project(conv, f.unsqueeze(0))[0] for f in frame_tensors], dim=0)
        torch.testing.assert_close(frame_tokens[0], independent)
        # Verify that a selected patch uses the same weights as the Conv2d.
        pixel_patch = image_pixels[:, row * args.patch:(row + 1) * args.patch,
                                   col * args.patch:(col + 1) * args.patch].reshape(-1)
        selected = torch.nn.functional.linear(pixel_patch, conv.weight.flatten(1), conv.bias)
        patch_index = row * (args.size // args.patch) + col
        torch.testing.assert_close(selected, image_tokens[0, patch_index], rtol=1e-4, atol=1e-5)
    result = {
        "seed": 7, "torch_version": str(torch.__version__),
        "weights": "random initialization; no pretraining or semantic evaluation",
        "preprocessing": "RGB, bicubic short-side resize, center crop, divide by 255",
        "size": args.size, "patch_size": args.patch, "dim": args.dim,
        "image": {**describe_file(args.image), "source_size_wh": image_size,
                  "pixels_shape": [1, *image_pixels.shape], "tokens_shape": list(image_tokens.shape),
                  "selected_patch_row_col_zero_based": [row, col], "selected_patch_index": patch_index,
                  "first_six_features": image_tokens[0, patch_index, :6].tolist()},
        "video": {**describe_file(args.video), **video_meta, "pixels_shape": list(video_pixels.shape),
                  "frame_tokens_shape": list(frame_tokens.shape), "tokens_shape": list(sequence.shape),
                  "first_patch_first_six_features_by_frame": frame_tokens[0, :, 0, :6].tolist()},
    }
    np.savez_compressed(args.output / "embeddings.npz", image=image_tokens.numpy(),
                        frames=frame_tokens.numpy(), video=sequence.numpy())
    (args.output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
