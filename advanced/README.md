# 심화 실습: 직접 만드는 VLM과 어텐션

책 2–5·7장을 읽은 독자를 대상으로 텐서 모양, 학습, 인과 마스킹, 구현 검증까지 따라갑니다. `tiny_vlm.py`는 실제로 학습되는 비전 인코더 + 프로젝터 + GPT형 인과 디코더입니다. **사전학습 모델이나 실제 사진에 대한 성능을 재현하지 않습니다.**

**코드와 결과를 함께 보려면 [실행된 Jupyter notebooks](../notebooks/README.md)부터 확인하세요.** 실제 이미지·비디오와 CLIP 추론, 32개 필터의 계산표·출력 맵, 작은 패치와 문맥에 관한 대조 실험을 출력이 저장된 `.ipynb`로 제공합니다. 아래 `.py`는 재사용 가능한 구현과 CLI로 유지합니다.

## 1. 설치와 실행

Python 3.10 이상과 PyTorch가 필요합니다. 아래는 CPU 예시이며, 설치 시 인터넷이 필요합니다. GPU 사용자는 본인 CUDA에 맞는 [공식 설치 안내](https://pytorch.org/get-started/locally/)를 따르세요.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy  # 일부 PyTorch 버전의 NumPy 초기화 경고 방지
python advanced/tiny_vlm.py --steps 250
python advanced/collect_evidence.py  # 발표에 사용한 140-step 결과 재현
python advanced/attention_lab.py
python advanced/video_tokens.py
python advanced/flash_cuda.py
python -m unittest discover -s advanced -v
```

- `tiny_vlm.py`: 8×8 가상 이미지에서 밝은 쪽을 예측하는 작은 모델을 처음부터 학습합니다.
- `attention_lab.py`: 인과 softmax, 타일별 online softmax, SDPA와 커널 attention의 순차 상태를 비교합니다.
- `video_tokens.py`: 합성 프레임 텐서를 패치 토큰으로 변환합니다.
- `flash_cuda.py`: 지원되는 CUDA 장치에서 `FLASH_ATTENTION`만 강제하고 `MATH`와 비교합니다. 지원이 안 되면 사유를 출력하고 건너뜁니다. CPU에서 기본 SDPA가 실행되어도 CUDA Flash가 실행되었다는 증거는 아닙니다.
- `test_advanced.py`: 텐서·라벨 정렬, 인과성, 수식과 미분, 학습과 이미지 교체를 검증합니다.

## 2. 실제 파일을 텐서로 열어보기 (선택)

```bash
python -m pip install -r advanced/requirements-media.txt
python advanced/prepare_media.py --image /path/to/image.jpg
python advanced/prepare_media.py --video /path/to/video.mp4 --stride 10 --max-frames 4
```

Pillow로 이미지를 열고, imageio/ffmpeg로 영상에서 프레임을 일정 간격으로 읽습니다. 여기서 `--stride 10`은 10초 또는 초당 10프레임이 아니라 **원본의 10프레임마다 하나**라는 뜻입니다. 8×8 흑백으로 축소하므로 세부 정보는 크게 사라집니다. 랜덤 인코더가 만드는 텐서 모양을 확인하는 예제이며 이미지나 영상을 이해하지 않습니다. 입력 파일은 로컬에서만 읽습니다.

### RGB 사진·비디오의 실행 결과

```bash
python advanced/real_media_embeddings.py
```

`real_media_embeddings.py`는 336×336 RGB 파일을 입력으로 사용합니다. 사진은 576개, MP4의 네 프레임은 2304개의 폭 32 패치 벡터가 됩니다. 실제 파일 디코딩, 전처리 이미지, 전체 `.npz` 텐서와 결과 JSON을 함께 저장합니다. 8×8 toy 인코더와 별개이며 같은 임의 초기화 Conv2d를 모든 프레임에 적용합니다. [실제 데이터와 실행 안내](../presentation/assets/media/README.md)를 참고하세요.

## 3. 실제 모델과의 차이

| 구성 | 이 저장소의 구현 | 일반적인 실전 접근 예 |
|---|---|---|
| 이미지 | 8×8 흑백, 4패치 | 다양한 해상도와 사전학습된 ViT |
| 학습 | 합성된 좌/우 2분류에 답변 토큰 2개 | 대규모 이미지·텍스트 정렬 및 지시 미세조정 |
| 언어 모델 | 2개 작은 GPT형 블록, 임의 초기화 | 사전학습된 LLM과 tokenizer |
| Flash | 읽기 쉬운 online softmax와 SDPA 호출 | 최적화된 타일·메모리 CUDA 커널 |
| Linear | ELU+1 커널, 순차 루프 | chunk/scan 커널, 다양한 게이트 및 갱신 규칙 |
| 비디오 | 입력 프레임 선택 및 패치 변환 | 시간 위치, 프레임/토큰 병합, 오디오 결합 등 |

FlashAttention의 타일 풀이와 normalized kernel의 순차 합은 **서로 다른 알고리즘**입니다. 이 저장소는 Gated DeltaNet 공식 구현이 아닙니다. 프레임 처리도 Video-LLaVA 재현이 아닙니다. 각 코드의 적용 범위는 [심화 해설](../docs/심화해설.md)과 [발표자 대본](../docs/심화-발표대본.md)에 있습니다.

## 4. 확인된 결과

2026-11-02, Python 3.10, PyTorch 2.14.1+cpu에서 검증했습니다. 140 step의 합성 학습에서 손실 2.1210 → 0.0035, 새 합성 샘플 256개 정확도 100%가 나왔습니다. 두 장의 이미지를 좌우로 바꾸는 대조 실험도 통과했습니다. **해당 합성 분포에 한정된 단순 실험**입니다.

float32 비교에서 manual/tiled online 최대 차이 3.58e-7, manual/SDPA 2.98e-7, 같은 커널의 pairwise/recurrent 3.58e-7이었습니다. 환경·난수에 따라 달라집니다. CUDA 장치가 없어 CUDA FlashAttention의 실행 및 속도는 검증하지 못했습니다.

## 비디오의 공간·시간 임베딩

```bash
python advanced/temporal_embeddings.py
```

`VideoPositionEmbedding`은 patch-projected 입력 `[B,T,P,D]`에 trainable spatial lookup `[1,1,P,D]`와 temporal lookup `[1,T,1,D]`를 더합니다. 데모는 동일한 내용이 위치에 따라 다른 벡터가 되는지와 `[B,T*P,D]` 형태를 보여 줍니다. 임의 초기화 상태이므로 동작 이해를 학습한 모델이 아니며, Qwen2-VL의 M-RoPE 구현도 아닙니다. 이미 공간 위치를 더한 vision encoder 출력에 spatial term을 중복 적용하는 기본 경로로 쓰지 않습니다.


## 실제 비디오 결과 발표

```bash
python -m pip install -r advanced/requirements-video-results.txt
python advanced/video_results.py
python advanced/plot_video_results.py
```

[비디오 실행 결과](results/video/README.md)는 프레임 샘플링 조건별 패치 토큰, CPU 실행 값, 사전학습 CLIP의 텍스트 유사도, 프레임 역순 대조를 정리합니다. `results/video/results.json`, `tensors.npz`, CSV와 실제 실행 로그를 함께 보관합니다. 체크포인트 revision과 입력 SHA-256을 기록하며 가중치는 저장소에 넣지 않습니다. 발표 13–20장은 이 실행 결과를 사용합니다.

`plot_video_results.py`는 PNG와 SVG를 `presentation/assets/video-results`에 생성합니다. CLIP은 224×224 전처리와 사전학습 특징을 쓰므로 336×336 무작위 패치 사영의 결과와 구분합니다. 한 영상과 한 대조 사진의 선택 후보 비교이며 행동 인식 benchmark가 아닙니다.
