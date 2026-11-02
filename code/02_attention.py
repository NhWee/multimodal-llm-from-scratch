"""인과 softmax attention과 인과 kernel linear attention을 직접 비교한다."""
from math import exp, sqrt

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def softmax(xs):
    m = max(xs)
    es = [exp(x - m) for x in xs]
    return [x / sum(es) for x in es]

def softmax_causal(qs, ks, vs):
    out = []
    for t, q in enumerate(qs):
        weights = softmax([dot(q, k) / sqrt(len(q)) for k in ks[:t+1]])
        out.append([sum(weights[i] * vs[i][j] for i in range(t+1))
                    for j in range(len(vs[0]))])
    return out

def phi(x):
    # ELU(x)+1. 양수 feature map의 한 예; softmax와 같지 않다.
    return [x_i + 1 if x_i >= 0 else exp(x_i) for x_i in x]

def linear_explicit(qs, ks, vs):
    out = []
    for t, q in enumerate(qs):
        weights = [dot(phi(q), phi(k)) for k in ks[:t+1]]
        denom = sum(weights)
        out.append([sum(weights[i] * vs[i][j] for i in range(t+1)) / denom
                    for j in range(len(vs[0]))])
    return out

def linear_recurrent(qs, ks, vs):
    dk, dv = len(qs[0]), len(vs[0])
    S = [[0.0] * dv for _ in range(dk)]  # 누적된 key-value 외적
    z = [0.0] * dk                        # 누적된 key
    out = []
    for q, k, v in zip(qs, ks, vs):
        q, k = phi(q), phi(k)
        for i in range(dk):
            z[i] += k[i]
            for j in range(dv):
                S[i][j] += k[i] * v[j]
        denom = dot(q, z)
        out.append([sum(q[i] * S[i][j] for i in range(dk)) / denom
                    for j in range(dv)])
    return out

if __name__ == '__main__':
    q = [[1, 0], [0, 1], [1, 1]]
    k = [[1, 1], [1, 0], [0, 1]]
    v = [[1, 0], [0, 2], [2, 1]]
    soft, explicit, recurrent = softmax_causal(q, k, v), linear_explicit(q, k, v), linear_recurrent(q, k, v)
    error = max(abs(a-b) for row1, row2 in zip(explicit, recurrent) for a, b in zip(row1, row2))
    assert error < 1e-12
    print('causal softmax:', soft)
    print('linear pairwise:', explicit)
    print('linear recurrent:', recurrent)
    print(f'같은 커널의 두 구현 간 최대 차이: {error:.2e}')
    print('softmax와 linear는 서로 다른 결과가 정상입니다.')
