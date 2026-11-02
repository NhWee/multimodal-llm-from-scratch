"""4x4 흑백 이미지 -> 2x2 패치 -> 선형 투영. 표준 라이브러리만 필요."""
image = [
    [1, 1, 0, 0],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [0, 0, 1, 1],
]
# 4개 픽셀을 3차원으로 보내는 학습 가능한 행렬이라고 가정한다.
W = [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5],
     [1.0, 0.0, -0.5], [0.0, 1.0, -0.5]]

def patches(image, size=2):
    h, w = len(image), len(image[0])
    assert h % size == 0 and w % size == 0
    return [[image[y + dy][x + dx] for dy in range(size) for dx in range(size)]
            for y in range(0, h, size) for x in range(0, w, size)]

def project(patch):
    return [sum(patch[i] * W[i][j] for i in range(4)) for j in range(3)]

if __name__ == '__main__':
    ps = patches(image)
    zs = [project(p) for p in ps]
    print('image: [4, 4] -> patches:', ps)
    print('patches: [4, 4] -> projected image embeddings [4, 3]:', zs)
    print('text embeddings [2, 3] + image embeddings [4, 3] -> [6, 3]')
    print('W는 임의값이며 학습된 시각 인코더가 아닙니다.')
