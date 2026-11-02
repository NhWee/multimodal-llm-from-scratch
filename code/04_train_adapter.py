"""두 숫자의 가상 이미지 특징을 정답 단어와 연결하는 가장 작은 학습 예.

2차원 이미지 특징 x → 학습 가능한 W → 2개 답변 토큰 logits.
실제 시각 인코더/트랜스포머는 없으며, 고정된 출력층은 단위행렬이다.
"""
from math import exp, log

# 특징은 실제 픽셀이 아니라 미리 주어진 가상의 시각 특징이다.
DATA = [([1.0, 0.0], 0), ([0.0, 1.0], 1)]
VOCAB = ['왼쪽', '오른쪽']

def logits(x, W):
    return [sum(x[i] * W[i][j] for i in range(2)) for j in range(2)]

def probabilities(scores):
    m = max(scores)
    e = [exp(s-m) for s in scores]
    return [v / sum(e) for v in e]

def loss_and_gradient(x, target, W):
    p = probabilities(logits(x, W))
    loss = -log(p[target])
    grad = [[x[i] * (p[j] - (1.0 if j == target else 0.0))
             for j in range(2)] for i in range(2)]
    return loss, grad

def train(epochs=40, lr=0.2):
    W = [[0.0, 0.0], [0.0, 0.0]]
    history = []
    for _ in range(epochs):
        total = 0.0
        for x, target in DATA:
            loss, grad = loss_and_gradient(x, target, W)
            total += loss
            for i in range(2):
                for j in range(2): W[i][j] -= lr * grad[i][j]
        history.append(total / len(DATA))
    return W, history

if __name__ == '__main__':
    W, history = train()
    print(f'교차 엔트로피 손실: {history[0]:.4f} -> {history[-1]:.4f}')
    print('학습된 프로젝터 W:', [[round(v, 3) for v in row] for row in W])
    for x, target in DATA:
        p = probabilities(logits(x, W))
        chosen = max(range(len(p)), key=p.__getitem__)
        print(f'특징 {x} → {VOCAB[chosen]} (정답: {VOCAB[target]}, 확률: {p[chosen]:.3f})')
    print('훈련 데이터를 다시 확인한 결과입니다. 일반화 또는 실제 이미지 이해 평가는 아닙니다.')
