"""Convert real image or sampled video frames into toy VLM input tensors.

This only preprocesses and encodes input; RANDOM weights are not image understanding.
Install optional dependencies: pip install -r advanced/requirements-media.txt
"""
import argparse
import numpy as np
from PIL import Image
import torch
from tiny_vlm import VisionEncoder
from video_tokens import encode_frames

def image_to_tensor(image):
    # Educational model expects grayscale 8x8; production models differ.
    image = image.convert('L').resize((8,8))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy()).unsqueeze(0)  # [1,8,8]

def read_image(path):
    with Image.open(path) as image:
        return image_to_tensor(image).unsqueeze(0)     # [B=1,1,8,8]

def read_video(path, stride, max_frames):
    import imageio.v3 as iio
    frames = []
    for i, frame in enumerate(iio.imiter(path)):
        if i % stride == 0:
            frames.append(image_to_tensor(Image.fromarray(frame)))
            if len(frames) == max_frames:
                break
    if not frames:
        raise ValueError('비디오에서 프레임을 읽지 못했습니다.')
    return torch.stack(frames).unsqueeze(0)            # [1,T,1,8,8]

def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--image')
    group.add_argument('--video')
    parser.add_argument('--stride', type=int, default=10, help='원본 프레임 중 N개마다 하나')
    parser.add_argument('--max-frames', type=int, default=4)
    args = parser.parse_args()
    if args.stride < 1 or args.max_frames < 1:
        parser.error('--stride와 --max-frames는 양수여야 합니다.')
    torch.manual_seed(7)
    encoder = VisionEncoder().eval()  # RANDOM weights!
    with torch.no_grad():
        if args.image:
            x = read_image(args.image)
            tokens = encoder(x)
        else:
            x = read_video(args.video, args.stride, args.max_frames)
            tokens = encode_frames(encoder, x).flatten(1,2)
    print('입력 텐서:', tuple(x.shape), '시각 토큰:', tuple(tokens.shape))
    print('임의 초기화된 인코더 출력입니다. 이미지·영상의 의미를 인식한 결과가 아닙니다.')

if __name__ == '__main__': main()
