"""프레임 샘플링과 이미지 토큰 수를 직접 계산한다."""
import argparse

def budget(seconds, fps, height, width, patch, text_tokens):
    if seconds <= 0 or fps <= 0 or patch <= 0 or height <= 0 or width <= 0 or text_tokens < 0:
        raise ValueError('길이, FPS, 크기, patch는 양수여야 합니다.')
    if height % patch or width % patch:
        raise ValueError('이 단순 예제에서 높이와 너비는 patch의 배수여야 합니다.')
    nframes = int(seconds * fps)
    per_frame = (height // patch) * (width // patch)
    visual = nframes * per_frame
    return nframes, per_frame, visual, visual + text_tokens

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seconds', type=float, default=10)
    p.add_argument('--fps', type=float, default=1)
    p.add_argument('--height', type=int, default=224)
    p.add_argument('--width', type=int, default=224)
    p.add_argument('--patch', type=int, default=16)
    p.add_argument('--text-tokens', type=int, default=100)
    a = p.parse_args()
    n, per, visual, total = budget(a.seconds, a.fps, a.height, a.width, a.patch, a.text_tokens)
    print(f'프레임 {n}개 × 패치 {per}개 = 시각 토큰 {visual}개')
    print(f'텍스트 {a.text_tokens}개를 더하면 총 {total}개')
    print(f'조밀한 어텐션 점수 행렬: {total}² = {total**2:,}개 원소 (헤드 1개, 마스킹 전)')
    print('실제 모델은 토큰 병합·시간 패치·가변 해상도 등을 사용하므로 위 숫자와 다를 수 있습니다.')
