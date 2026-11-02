"""Apply the toy image encoder independently to sampled frame tensors.
No video file decoding is performed: input is an artificial [B,T,C,H,W] tensor.
"""
import torch
from tiny_vlm import VisionEncoder

def encode_frames(encoder, video):
    b, t, c, h, w = video.shape
    assert c == 1 and h == 8 and w == 8
    # row-major time ordering: each video's T frames remain adjacent.
    features = encoder(video.reshape(b*t, c, h, w)) # [B*T,P,D]
    _, p, d = features.shape
    return features.reshape(b,t,p,d)               # [B,T,P,D]

if __name__ == '__main__':
    model = VisionEncoder().eval()
    with torch.no_grad():
        video = torch.randn(2, 3, 1, 8, 8)
        x = encode_frames(model, video)
        frame_pos = torch.arange(x.shape[1]).view(1,-1,1,1).float()
        x = x + frame_pos  # simple demonstrative frame signal, not a trained time embedding
        tokens = x.flatten(1, 2)
        print('video:', tuple(video.shape), '-> frame patches:', tuple(x.shape), '-> tokens:', tuple(tokens.shape))
        print('프레임별 합성 입력이며 비디오 파일 디코딩·시간 이해 모델이 아닙니다.')
