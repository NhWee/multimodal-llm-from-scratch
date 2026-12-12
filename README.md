# 텍스트를 넘어: 멀티모달 LLM과 효율적 어텐션

Sebastian Raschka의 *Build a Large Language Model (From Scratch)* 2·3·5·7장을 공부한 독자를 위한 후속 연구와 실습입니다. 이 저장소는 원저자의 공식 자료가 아닌 독립적인 학습 자료입니다. 원서·그림·가중치는 포함하지 않습니다.

## 실행 결과를 바로 보는 Jupyter notebooks

이미지·비디오 전처리, 필터 연산, 공간 문맥을 실행 코드와 출력으로 정리했습니다. GitHub에서 `.ipynb`를 열면 사진·그래프·계산표를 볼 수 있습니다.

| 내용 | 노트북 | 출력 |
|---|---|---|
| 이미지·비디오 전처리 | [01 · 전처리와 CLIP 임베딩](notebooks/01_real_image_video.ipynb) | JPG·MP4 디코딩, 샘플링, 패치 텐서, 이미지·텍스트 유사도 |
| 패치 임베딩의 필터 연산 | [02 · 필터 연산](notebooks/02_32_filters.ipynb) | RGB별 가중합과 bias, 필터 가중치와 출력 맵, 사전학습 CLIP 필터 |
| 패치 크기와 공간 문맥 | [03 · 패치 크기와 공간 문맥](notebooks/03_patch_size_context.ipynb) | 분할·재조립 오차, crop 크기별 CLIP 점수, 투영 행렬의 차원 |
| 시각 입력과 답변의 학습 | [04 · 학습 과정과 결과](notebooks/04_training_flow.ipynb) | 합성 이미지의 학습 전후 확률, 답변 손실, 필터와 모듈별 가중치 변화 |
| 여러 입력의 비교 | [05 · 입력별 결과와 attention](notebooks/05_input_examples.ipynb) | 패치3개, 합성입력6개, attention 가중치와 낮은 대비의 실패 사례 |
| 필터 전체와 학습 개발 | [06 · 필터와 처음부터 학습](notebooks/06_training_development.ipynb) | 32개 필터 전체, 학습 전후, 밝기 데이터 개선, 검증 비교 |
| 실제 사진의 밝기 질문 | [07 · 로켓 사진으로 첫 업데이트](notebooks/07_rocket_photo_training.ipynb) | 원본·반전본의 밝기 라벨, 토큰 확률, 첫 업데이트 전후 필터 출력 |
| Linear Transformer 연결 | [08 · Linear Transformer 벤치마크](notebooks/08_linear_transformer_benchmark.ipynb) | TinyVLM 디코더 교체(3-seed), 길이 스케일링($N=128..8192$), 다중 덮어쓰기 3:1 Hybrid 회복 |
| 실제 CIFAR-10 패치·성능 검증 | [09 · 실제 데이터 최적 패치 크기 $P^*$ & TinyVLM 개선](notebooks/09_cifar10_patch_tinyvlm.ipynb) | `P=32..2` 파레토 최적점(`P*=4`), 미사용 테스트 +17.1%p 개선, 단일 예시 `#4928` 추적, 3:1 Hybrid 비교 & 오분류 분석 |
| 실제 미디어 E2E 결합 검증 | [10 · 멀티모달 + Linear Attention 실제 미디어 4-레이어 실측](notebooks/10_multimodal_linear_bridge.ipynb) | 저장된 CIFAR·로켓·비디오 텐서(`N=66..9,218`) 4-레이어 지연·메모리·KV-Cache 실측(1장 사진에서 역전) |

[설치와 실행 결과](notebooks/README.md) · [수치 JSON](notebooks/results/)

랜덤 Conv2d32는 계산 원리를, 사전학습 CLIP은 실제 사진·프레임의 내용에 대응하는 결과를 확인합니다. 패치 **분할**, 단독 **crop**, 낮은 차원으로의 **투영**을 구분하며, 내부 패치 크기만 바꾼 인식 성능 평가라고 해석하지 않습니다.

## 발표: 용어 정의와 방법 시각화

- **[최종 통합 10분 발표: 멀티모달 + Linear Attention 결합 정당성 · 실측 결과 · 3단계 Future Plan · 본문 9장 + 배경·Q&A 백업 8장(B1–B8) HTML](slides/talk-10min-multimodal-linear-plan.html)** — `NB 01–10` 전체 실측 근거와 각 슬라이드 하단 클릭형 GitHub 출처 링크로 ① 왜 합쳐야 하는가(정당성 + `NB 10` 실제 미디어 E2E 역전) → ② 최적 패치 `P*=4`·실제 CIFAR-10 `+17.1%p`·`3:1 Hybrid`·오차 분석 → ③ GPU·비디오·물리 데이터 3단계 Future Plan까지 완결 정리하고, 모든 배경 설명·수식·실습 데모는 백업 `B1–B8`로 분리한 마스터 슬라이드입니다.
- **[실제 CIFAR-10 단일 예시(`#4928`) 중심 10분 컨트리뷰션 발표 · 본문 8장 + Q&A 백업 4장 HTML](slides/contribution-10min-cifar10-tinyvlm.html)** — 교수님 보고용 3대 기여(최적 패치 크기 `P*=4` 탐색, 실제 데이터 `+17.1%p` 성능 향상 검증, `3:1 Hybrid` 연결 및 오분류 분석)를 실제 테스트 사진 1장으로 일관 추적하는 10분 발표자료입니다.
- **[멀티모달 임베딩 → Linear Transformer 10분 결과 중심 발표 · 본문 9장 + Q&A 백업 4장 HTML](slides/results-10min-multimodal-linear.html)** — `notebooks/01–08` 실제 실행 그래프·수치 위주로 10분 발표(장별 타임라인 + 라이브 스톱워치 + 한국어 대본 `N`)에 맞춰 구성한 결과 중심 슬라이드입니다.
- **[연구 데이터를 Transformer에 맞게 임베딩하기 · 결과 중심 16장 HTML](slides/shaping-research-data-for-transformers.html)** — `notebooks/01–07` 실제 실행 그림·수치를 바탕으로 이미지·비디오에서 시계열(PatchTST)·수치(Periodic PLR)·입자 집합(ParT), FlashAttention·Linear Attention·Gated DeltaNet까지 발표장용 대형 폰트와 인터랙티브 데모·한국어 발표 대본(`N`)으로 정리한 통합 발표자료입니다.
- [이미지·비디오 임베딩 10분 발표 · 본문 8장과 질문용 부록 8장](slides/image-video-embeddings.html)에서 로켓 사진의 패치와 TinyVLM의 첫 학습, 앵무새 영상의 프레임과 CLIP 문장 순위를 따라갑니다. 한국어 발표자 노트에 장별 시간과 대본이 있습니다.

[실제 파일 처리 코드](advanced/real_media_embeddings.py) · [입력 데이터와 계산 결과](presentation/assets/media/README.md)

### 비디오 코드와 실제 실행 결과

[결과표와 재현 안내](advanced/results/video/README.md) · [실험 코드](advanced/video_results.py) · [원시 수치](advanced/results/video/results.json) · [전체 텐서](advanced/results/video/tensors.npz)

```bash
python -m pip install -r advanced/requirements-video-results.txt
python advanced/video_results.py
python advanced/plot_video_results.py
node presentation/build_html.mjs --embeddings
```

- 같은 4초 구간에서 4·8·16프레임을 선택해 2,304·4,608·9,216개 패치 토큰을 생성했습니다.
- 공개 사전학습 CLIP을 실행해 영상과 로켓 사진이 네 후보 설명 중 각각 cockatoo와 rocket launch에 가장 높은 cosine score를 보임을 확인했습니다.
- 같은 프레임을 역순으로 놓으면 평균 벡터는 1e−7 이내로 같았습니다. 평균 pooling의 순서 손실을 확인한 결과입니다.

실행 범위는 한 영상·한 대조 사진·네 후보이며 일반 정확도나 행동 인식 성능을 평가하지 않았습니다. 첫 실행은 약 605 MB의 공개 체크포인트를 캐시에 다운로드합니다. 가중치는 GitHub에 포함하지 않습니다.

[HTML 발표자료](slides/multimodal-attention.html) · [PPTX 발표자료](slides/multimodal-attention-method-visuals-v3.pptx) · [HTML 사용법](presentation/README.md) · [시각화 미리보기](slides/method-preview.png) · [한국어 발표 대본](docs/용어와방법-발표대본.md)

멀티모달 용어를 정의한 뒤 이미지 패치, 프로젝터, 영상 프레임, FlashAttention 타일, Linear Attention 상태 갱신을 그림과 코드로 설명합니다. 본문 33장과 백업 2장이며 남색·청록 레이아웃을 유지합니다. 도식과 실행 코드는 교육용이고 실제 상용 모델 전체의 재현이 아닙니다.

## 발표: 코드 구현과 연구 흐름

[발표자료: 남색·청록 레이아웃](slides/multimodal-attention-navy-teal.pptx) · [레이아웃 미리보기](slides/layout-preview.png) · [이전 가을색 버전](slides/multimodal-attention-unoh-style-v2.pptx) · [한국어 발표 대본](docs/스타일-발표대본.md) · [글꼴 설치 안내](slides/fonts/README.md)

영어 본문 17장과 백업 6장으로, 시각 입력·학습 결과·FlashAttention·Linear Attention을 하나의 이야기로 묶었습니다. 학습 결과는 [재현 스크립트](advanced/collect_evidence.py)와 [실행 결과](advanced/results/toy_training.json)에서 확인할 수 있습니다. 이 실험은 합성 데이터에 한정되며 CUDA FlashAttention은 해당 컴퓨터에서 검증하지 못했습니다.

## 심화 발표와 PyTorch 실습

[심화 발표자료](slides/심화-멀티모달-어텐션-v2.pptx) · [심화 발표 대본](docs/심화-발표대본.md) · [심화 해설](docs/심화해설.md) · [설치와 실행](advanced/README.md)

`advanced/`에는 직접 학습하는 작은 Vision Transformer + GPT형 디코더, 실제 이미지·비디오 파일을 읽는 전처리 예제, FlashAttention의 online softmax, PyTorch SDPA 및 커널 기반 Linear Attention 비교가 있습니다. **심화 실습은 PyTorch 설치가 필요합니다.** 실제 사진 이해나 CUDA FlashAttention 성능을 재현한다는 뜻은 아닙니다.

## 기존 기초 실습 먼저 실행하기

Python 3.9 이상, 표준 라이브러리만 필요합니다. GPU, API 키, 인터넷, 모델 다운로드는 필요하지 않습니다.

```bash
python3 code/01_image_tokens.py
python3 code/02_attention.py
python3 code/03_video_budget.py
python3 code/03_video_budget.py --seconds 30 --fps 2
python3 code/04_train_adapter.py
python3 -m unittest discover -s code -v
```

| 순서 | 질문 | 파일 |
|---|---|---|
| 1 | 픽셀은 어떻게 LLM과 같은 차원의 벡터가 될까? | [이미지 패치](code/01_image_tokens.py) |
| 2 | Linear Attention은 무엇을 바꾸며, 순환 상태와 어떻게 같을까? | [어텐션 비교](code/02_attention.py) |
| 3 | 영상의 길이와 샘플링은 토큰 수에 어떤 영향을 줄까? | [영상 토큰 예산](code/03_video_budget.py) |
| 4 | 시각 특징과 답변 토큰을 연결하는 가중치는 어떻게 학습할까? | [작은 학습 루프](code/04_train_adapter.py) |
| 5 | 발표 흐름, 수식, 한계, 논문 출처는? | [상세 해설](docs/해설.md), [발표 대본](docs/발표대본.md), [출처](docs/출처.md) |
| 6 | 발표 | [편집 가능한 슬라이드](slides/멀티모달과-효율적-어텐션.pptx) |

## 책과의 연결

- **2장**: 토큰 ID → 텍스트 임베딩. 이미지에서는 패치 → 시각 인코더 → 프로젝터 → 같은 폭의 연속 벡터가 된다. 시각 벡터에 반드시 텍스트 토큰 ID가 있는 것은 아니다.
- **3장**: Q·K·V와 causal mask. FlashAttention은 같은 softmax attention을 GPU 메모리에 맞게 계산한다. Linear Attention은 다른 유사도 커널과 누적 상태를 사용한다.
- **5·7장**: 모델의 답변은 여전히 텍스트 다음 토큰을 예측할 수 있다. 멀티모달 학습에서는 이미지와 답변을 연결하는 데이터와 학습이 필요하다.

## 실습의 범위

실습 1의 선형 행렬은 임의값이고 시각 인코더나 학습된 멀티모달 모델이 아닙니다. 실습 2는 교육용 ELU+1 커널이며 softmax 또는 Gated DeltaNet의 구현이 아닙니다. 실습 3은 프레임별 독립 패치라는 단순 가정으로, 모델의 실제 청구 토큰이나 벤치마크가 아닙니다. 실습 4는 인위적인 특징 두 개와 답변 두 개를 같은 훈련 데이터에서 다시 예측하는 학습 예제입니다. 일반화 성능, 실제 이미지 인식·영상 인식을 평가하지 않습니다.

‘Flash’는 여러 뜻으로 쓰입니다. Gemini Flash는 모델 계열 이름, FlashAttention은 exact softmax attention 구현, linear attention은 별도의 알고리즘 계열입니다. 이름만으로 특정 상용 모델 내부에 linear attention이 사용됐다고 판단할 수 없습니다.

참고 논문과 공식 문서는 [출처](docs/출처.md)에 모았습니다. 조사 기준: 2026-11-02.
