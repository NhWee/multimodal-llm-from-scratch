"""Run the real-video experiments used in slides 13-20.

python advanced/video_results.py

Uses the bundled constant-frame-rate cockatoo video, a random RGB patch
projection and a pinned pretrained CLIP checkpoint. First use downloads model
weights to the normal Hugging Face cache; weights are never copied into GitHub.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import platform
import os
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")
import transformers
from transformers import CLIPModel, CLIPProcessor

from real_media_embeddings import ROOT, decode_video, describe_file, preprocess, project

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
PROMPTS = ["a photo of a cockatoo.", "a photo of a rocket launch.",
           "a photo of a dog.", "a photo of a car."]


def run(video: Path, image: Path, output: Path, threads: int) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    torch.manual_seed(7)
    conv = torch.nn.Conv2d(3, 32, kernel_size=14, stride=14).eval()
    conditions, arrays = [], {}
    four_frames = None
    for rate in (1, 2, 4):
        seconds = [i / rate for i in range(4 * rate)]
        metadata, frames = decode_video(video, seconds)
        pixels = torch.stack([preprocess(frame, 336)[1] for frame in frames])
        with torch.inference_mode():
            encoded = project(conv, pixels)
            independent = torch.stack([project(conv, p[None])[0] for p in pixels])
            torch.testing.assert_close(encoded, independent)
            max_error = (encoded - independent).abs().max().item()
            for _ in range(3):
                project(conv, pixels)
            durations = []
            for _ in range(7):
                start = time.perf_counter()
                project(conv, pixels)
                durations.append((time.perf_counter() - start) * 1000)
        tokens = encoded.reshape(1, -1, 32)
        arrays[f"patch_{rate}fps"] = tokens.numpy()
        condition = {"sample_fps": rate, "frame_count": len(frames),
                     "sample_seconds": metadata["sampled_seconds"],
                     "source_indices": metadata["frame_indices"],
                     "pixels_shape": [1, *pixels.shape],
                     "frame_tokens_shape": [1, *encoded.shape],
                     "tokens_shape": list(tokens.shape),
                     "token_count": tokens.shape[1],
                     "token_storage_bytes": tokens.numel() * tokens.element_size(),
                     "projection_cpu_ms_median": statistics.median(durations),
                     "projection_cpu_ms_samples": durations,
                     "framewise_vs_batch_max_abs_error": max_error}
        conditions.append(condition)
        print(f"Sampling {rate} fps: {len(frames)} frames, {tokens.shape[1]} patch tokens", flush=True)
        if rate == 1:
            four_frames = frames
        for i, frame in enumerate(frames):
            if rate == 4:
                frame.resize((256, 144)).save(output / f"sample-{i:02}.jpg", quality=85)

    print("Loading pinned pretrained CLIP model...", flush=True)
    processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
    model = CLIPModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=False, weights_only=True).eval()
    with Image.open(image) as source:
        control = source.convert("RGB")
    inputs = processor(text=PROMPTS, images=[*four_frames, control],
                       return_tensors="pt", padding=True)
    with torch.inference_mode():
        result = model(**inputs, return_dict=True)
        image_features = result.image_embeds.float()   # Already L2 normalized by CLIP.
        text_features = result.text_embeds.float()
        scores = image_features @ text_features.T
        clip_frames = image_features[:4]
        pooled = F.normalize(clip_frames.mean(dim=0), dim=0)
        reversed_frames = clip_frames.flip(0)
        reversed_pooled = F.normalize(reversed_frames.mean(dim=0), dim=0)
        pooled_error = (pooled - reversed_pooled).abs().max().item()
        sequence_error = (clip_frames - reversed_frames).abs().max().item()
        torch.testing.assert_close(pooled, reversed_pooled, rtol=1e-5, atol=1e-7)
        assert sequence_error > 0, "The selected frames must differ for the order comparison"
        similarities = clip_frames @ clip_frames.T
    labels = ["cockatoo", "rocket launch", "dog", "car"]
    frame_scores = scores[:4].numpy()
    # Mean of per-frame cosines. This is not a probability or a calibrated confidence.
    video_scores = frame_scores.mean(axis=0)
    control_scores = scores[4].numpy()
    arrays.update(clip_frames=clip_frames.numpy(), clip_text=text_features.numpy(),
                  clip_frame_scores=frame_scores, clip_control_scores=control_scores,
                  clip_frame_similarity=similarities.numpy(), clip_mean=pooled.numpy(),
                  clip_reversed_mean=reversed_pooled.numpy())
    np.savez_compressed(output / "tensors.npz", **arrays)
    output_data = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "transformers": transformers.__version__, "device": "cpu",
                        "threads": threads, "machine": platform.machine()},
        "inputs": {"video": describe_file(video), "control_image": describe_file(image)},
        "patch_projection": {"weights": "random, seed 7", "rgb_size": 336,
                             "kernel_size": 14, "stride": 14, "out_channels": 32,
                             "window_seconds": [0, 4], "sampling": conditions,
                             "timing_scope": "CPU Conv2d plus flatten/transpose only, excluding decode and CLIP",
                             "storage_scope": "float32 output token tensor only, excluding model and activations"},
        "clip": {"model": MODEL, "revision": REVISION, "weights": "pretrained",
                 "pixel_values_shape": list(inputs["pixel_values"].shape),
                 "video_pixels_shape": [4, *inputs["pixel_values"].shape[1:]],
                 "video_hidden_shape": [4, *result.vision_model_output.last_hidden_state.shape[1:]],
                 "frame_embedding_shape": list(clip_frames.shape), "prompts": PROMPTS,
                 "labels": labels, "scores_type": "L2-normalized image/text cosine similarity",
                 "frame_scores": frame_scores.tolist(),
                 "mean_frame_scores": video_scores.tolist(),
                 "control_scores": control_scores.tolist(),
                 "video_top_label": labels[int(video_scores.argmax())],
                 "control_top_label": labels[int(control_scores.argmax())],
                 "frame_similarity": similarities.tolist(),
                 "first_frame_first_six_features": clip_frames[0, :6].tolist()},
        "order_test": {"input": "four normalized pretrained CLIP frame embeddings",
                       "forward_seconds": [0, 1, 2, 3], "reversed_seconds": [3, 2, 1, 0],
                       "mean_pool_max_abs_difference": pooled_error,
                       "ordered_sequence_max_abs_difference": sequence_error,
                       "mean_pool_equal_with_atol_1e_7": True,
                       "interpretation": "Mean pooling is invariant to permutation; no motion task was evaluated"},
        "scope": "One video, one control image, four selected prompts; not a general accuracy benchmark",
    }
    (output / "results.json").write_text(json.dumps(output_data, ensure_ascii=False, indent=2) + "\n")
    write_report(output_data, output)
    return output_data


def write_report(data: dict, output: Path) -> None:
    """Keep the human-readable GitHub report tied to the recorded numeric values."""
    sampling = data["patch_projection"]["sampling"]
    clip = data["clip"]
    order = data["order_test"]
    lines = ["# 실제 비디오 실행 결과", "",
             "같은 MP4의 처음 4초를 처리하고, 사전학습 CLIP 특징을 비교한 실행 기록입니다.", "",
             "## 재현", "", "```bash",
             "python -m pip install -r advanced/requirements-video-results.txt",
             "python advanced/video_results.py",
             "python advanced/plot_video_results.py",
             "node presentation/build_html.mjs --embeddings", "```", "",
             "첫 실행은 약 605 MB의 공개 모델 가중치를 Hugging Face 캐시에 내려받습니다. 가중치는 저장소에 포함하지 않습니다. GPU와 API 키는 필요하지 않습니다.", "",
             f"기록 시각(UTC): `{data['run_utc']}`. Python {data['environment']['python']}, "
             f"PyTorch {data['environment']['torch']}, Transformers {data['environment']['transformers']}, "
             f"CPU {data['environment']['threads']} threads.", "",
             "## 샘플링과 패치 사영", "",
             "실제 cockatoo.mp4는 20 fps, 1280×720, 14초입니다. 비교 구간은 `0 ≤ t < 4 s`입니다. "
             "336×336 RGB, kernel/stride 14, 출력 채널 32를 고정했습니다. Conv2d 가중치는 seed 7의 임의 초기화입니다.", "",
             "| 샘플링 | 프레임 | 패치 토큰 | 출력 텐서 MiB | CPU 사영 중앙값 ms | framewise/batch 최대 차이 |",
             "|---|---:|---:|---:|---:|---:|"]
    for c in sampling:
        lines.append(f"| {c['sample_fps']} fps | {c['frame_count']} | {c['token_count']:,} | "
                     f"{c['token_storage_bytes']/1048576:.5f} | {c['projection_cpu_ms_median']:.3f} | "
                     f"{c['framewise_vs_batch_max_abs_error']:.3g} |")
    lines += ["", "출력 텐서 저장 공간은 float32 값만 셉니다. 모델·중간 activation·KV cache 메모리는 포함하지 않습니다. "
              "시간은 decode와 CLIP을 제외한 CPU Conv2d 및 reshape 계열 연산입니다. 3회 warmup 후 7회 중앙값이며, 환경에 따라 달라집니다.", "",
              "## 사전학습 CLIP", "",
              f"모델: [`{MODEL}`](https://huggingface.co/{MODEL}), revision `{REVISION}`.", "",
              "공식 processor의 224×224 전처리와 사전학습 가중치를 사용했습니다. 실제 hidden shape는 `[4,50,768]`, "
              "L2 정규화한 frame embedding은 `[4,512]`입니다. 50은 49개 패치와 CLS입니다. "
              "앞의 임의 초기화 `[T,576,32]` 패치 사영과 다른 경로입니다.", "",
              "| 후보 설명 | 영상: 프레임별 cosine 평균 | 로켓 사진 대조 |", "|---|---:|---:|"]
    for label, v, control in zip(clip["labels"], clip["mean_frame_scores"], clip["control_scores"]):
        lines.append(f"| {label} | {v:.6f} | {control:.6f} |")
    lines += ["", f"선택한 네 후보 중 영상은 **{clip['video_top_label']}**, 사진은 **{clip['control_top_label']}**가 가장 높았습니다. "
              "점수는 cosine similarity이며 확률이나 보정된 confidence가 아닙니다. 전체 영어 prompt는 results.json에 저장했습니다.", "",
              "| 시점 | cockatoo | rocket launch | dog | car |", "|---|---:|---:|---:|---:|"]
    for t, values in enumerate(clip["frame_scores"]):
        lines.append("| " + str(t) + " s | " + " | ".join(f"{x:.6f}" for x in values) + " |")
    lines += ["", "3초 프레임에서는 cockatoo와 dog 점수의 간격이 작습니다. "
              "한 영상과 한 대조 사진, 네 후보만 사용한 결과이므로 일반 인식 정확도를 측정한 결과는 아닙니다.", "",
              "## 프레임 순서 대조", "",
              "같은 네 특징을 `[0,1,2,3]`과 `[3,2,1,0]` 순서로 비교했습니다.", "",
              f"- 정규화한 평균 벡터의 최대 절대 차이: `{order['mean_pool_max_abs_difference']:.9g}`",
              f"- 순서가 있는 특징 배열의 최대 절대 차이: `{order['ordered_sequence_max_abs_difference']:.9g}`",
              "- 평균 벡터는 atol 1e-7 비교를 통과했습니다.", "",
              "평균 pooling은 순열에 불변입니다. 이 집계만으로는 앞뒤 순서를 구별할 수 없습니다. "
              "행동 인식 모델을 학습하거나 정확도를 평가한 것은 아닙니다. 시간 위치와 내용의 상호작용을 다루는 temporal model이 다음 단계입니다.", "",
              "## 저장된 근거", "",
              "- `results.json`: 모든 수치, 입력 SHA-256, 모델 revision, 환경과 측정 범위",
              "- `tensors.npz`: 세 샘플링 조건의 전체 patch token, CLIP frame/text 특징과 유사도 행렬",
              "- `sampling.csv`, `text_scores.csv`: 표 데이터",
              "- `console.txt`: 발표에 사용한 실제 실행의 표준 출력",
              "- `sample-00.jpg`–`sample-15.jpg`: 4 fps 조건에서 고른 실제 프레임",
              "- [`presentation/assets/video-results`](../../../presentation/assets/video-results): 수치에서 그린 PNG와 SVG",
              "- 원본과 미리보기 출처: [media README](../../../presentation/assets/media/README.md)", "",
              "임의 초기화 패치 사영과 사전학습 CLIP의 결과를 구분합니다. "
              "실제 LLM 응답 생성, temporal encoder 학습, 여러 영상에 대한 성능 평가는 이번 실행 범위에 포함하지 않습니다.", ""]
    (output / "README.md").write_text("\n".join(lines))
    with (output / "sampling.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_fps", "frames", "tokens", "output_bytes", "projection_cpu_ms_median"])
        for c in sampling:
            writer.writerow([c["sample_fps"], c["frame_count"], c["token_count"],
                             c["token_storage_bytes"], c["projection_cpu_ms_median"]])
    with (output / "text_scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "video_mean_cosine", "rocket_control_cosine"])
        writer.writerows(zip(clip["labels"], clip["mean_frame_scores"], clip["control_scores"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=ROOT / "presentation/assets/media/cockatoo.mp4")
    parser.add_argument("--image", type=Path, default=ROOT / "presentation/assets/photos/rocket.jpg")
    parser.add_argument("--output", type=Path, default=ROOT / "advanced/results/video")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    result = run(args.video, args.image, args.output, args.threads)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
