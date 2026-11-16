# 실제 비디오 실행 결과

같은 MP4의 처음 4초를 처리하고, 사전학습 CLIP 특징을 비교한 실행 기록입니다.

## 재현

```bash
python -m pip install -r advanced/requirements-video-results.txt
python advanced/video_results.py
python advanced/plot_video_results.py
node presentation/build_html.mjs --embeddings
```

첫 실행은 약 605 MB의 공개 모델 가중치를 Hugging Face 캐시에 내려받습니다. 가중치는 저장소에 포함하지 않습니다. GPU와 API 키는 필요하지 않습니다.

기록 시각(UTC): `2026-11-16T05:26:39.771540+00:00`. Python 3.10.12, PyTorch 2.14.1+cpu, Transformers 4.57.6, CPU 2 threads.

## 샘플링과 패치 사영

실제 cockatoo.mp4는 20 fps, 1280×720, 14초입니다. 비교 구간은 `0 ≤ t < 4 s`입니다. 336×336 RGB, kernel/stride 14, 출력 채널 32를 고정했습니다. Conv2d 가중치는 seed 7의 임의 초기화입니다.

| 샘플링 | 프레임 | 패치 토큰 | 출력 텐서 MiB | CPU 사영 중앙값 ms | framewise/batch 최대 차이 |
|---|---:|---:|---:|---:|---:|
| 1 fps | 4 | 2,304 | 0.28125 | 0.724 | 0 |
| 2 fps | 8 | 4,608 | 0.56250 | 1.402 | 0 |
| 4 fps | 16 | 9,216 | 1.12500 | 3.062 | 0 |

출력 텐서 저장 공간은 float32 값만 셉니다. 모델·중간 activation·KV cache 메모리는 포함하지 않습니다. 시간은 decode와 CLIP을 제외한 CPU Conv2d 및 reshape 계열 연산입니다. 3회 warmup 후 7회 중앙값이며, 환경에 따라 달라집니다.

## 사전학습 CLIP

모델: [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32), revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.

공식 processor의 224×224 전처리와 사전학습 가중치를 사용했습니다. 실제 hidden shape는 `[4,50,768]`, L2 정규화한 frame embedding은 `[4,512]`입니다. 50은 49개 패치와 CLS입니다. 앞의 임의 초기화 `[T,576,32]` 패치 사영과 다른 경로입니다.

| 후보 설명 | 영상: 프레임별 cosine 평균 | 로켓 사진 대조 |
|---|---:|---:|
| cockatoo | 0.296274 | 0.166689 |
| rocket launch | 0.149941 | 0.264952 |
| dog | 0.219238 | 0.174127 |
| car | 0.172048 | 0.200232 |

선택한 네 후보 중 영상은 **cockatoo**, 사진은 **rocket launch**가 가장 높았습니다. 점수는 cosine similarity이며 확률이나 보정된 confidence가 아닙니다. 전체 영어 prompt는 results.json에 저장했습니다.

| 시점 | cockatoo | rocket launch | dog | car |
|---|---:|---:|---:|---:|
| 0 s | 0.298477 | 0.155963 | 0.197230 | 0.173119 |
| 1 s | 0.310435 | 0.142814 | 0.214295 | 0.162043 |
| 2 s | 0.314069 | 0.139673 | 0.216708 | 0.165792 |
| 3 s | 0.262114 | 0.161314 | 0.248720 | 0.187237 |

3초 프레임에서는 cockatoo와 dog 점수의 간격이 작습니다. 한 영상과 한 대조 사진, 네 후보만 사용한 결과이므로 일반 인식 정확도를 측정한 결과는 아닙니다.

## 프레임 순서 대조

같은 네 특징을 `[0,1,2,3]`과 `[3,2,1,0]` 순서로 비교했습니다.

- 정규화한 평균 벡터의 최대 절대 차이: `1.49011612e-08`
- 순서가 있는 특징 배열의 최대 절대 차이: `0.151179224`
- 평균 벡터는 atol 1e-7 비교를 통과했습니다.

평균 pooling은 순열에 불변입니다. 이 집계만으로는 앞뒤 순서를 구별할 수 없습니다. 행동 인식 모델을 학습하거나 정확도를 평가한 것은 아닙니다. 시간 위치와 내용의 상호작용을 다루는 temporal model이 다음 단계입니다.

## 저장된 근거

- `results.json`: 모든 수치, 입력 SHA-256, 모델 revision, 환경과 측정 범위
- `tensors.npz`: 세 샘플링 조건의 전체 patch token, CLIP frame/text 특징과 유사도 행렬
- `sampling.csv`, `text_scores.csv`: 표 데이터
- `console.txt`: 발표에 사용한 실제 실행의 표준 출력
- `sample-00.jpg`–`sample-15.jpg`: 4 fps 조건에서 고른 실제 프레임
- [`presentation/assets/video-results`](../../../presentation/assets/video-results): 수치에서 그린 PNG와 SVG
- 원본과 미리보기 출처: [media README](../../../presentation/assets/media/README.md)

임의 초기화 패치 사영과 사전학습 CLIP의 결과를 구분합니다. 실제 LLM 응답 생성, temporal encoder 학습, 여러 영상에 대한 성능 평가는 이번 실행 범위에 포함하지 않습니다.
