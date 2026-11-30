# HTML 발표자료

## 이미지·비디오 임베딩 10분 발표

[브라우저 발표자료](../slides/image-video-embeddings.html)의 본문은 8장입니다. 한국어 대본은 **발표자 노트(N)**에서 열 수 있습니다. 장면 전환과 4초 영상 재생을 포함해 9분 30초를 배분하고, 마지막 30초는 여유로 남겼습니다.

| 구간 | 슬라이드 | 발표 내용 |
|---|---|---|
| 0:00–0:35 | 1 | 두 실험의 질문 |
| 0:35–4:50 | 2–4 | 로켓 사진 → 패치 → TinyVLM의 밝기 예측과 첫 업데이트 |
| 4:50–6:05 | 5 | 영상의 첫 4초에서 프레임 네 장 추출 |
| 6:05–8:45 | 6–7 | CLIP의 이미지·문장 비교와 두 프레임의 점수 차이 |
| 8:45–9:30 | 8 | 사진의 답 토큰과 영상의 문장 순위 정리 |

다음 키로 진행하면 8장에서 끝납니다. 질문이 나오면 본문의 관련 링크나 목차에서 A1–A8을 엽니다. 필터 계산표와 갤러리, 패치 크기 실험, Conv2d·프레임 코드, 손실과 가중치 업데이트, CLIP 대조학습 예시가 있습니다.

```bash
node presentation/build_html.mjs --embeddings
```

내용은 `image_video_embeddings.json`, 추가 도식은 `feedback_diagrams.mjs`, 공통 배치는 `scene.mjs`에 있습니다. 표·도식·결과 막대는 편집 가능한 HTML 요소입니다. 그림과 숫자는 [출력이 저장된 노트북 01–07](../notebooks/README.md)와 결과 JSON을 사용합니다.

### 결과 재현과 자료 생성

```bash
python -m pip install -r notebooks/requirements.txt
python notebooks/execute.py
python advanced/real_media_embeddings.py
python advanced/export_feedback_assets.py
python advanced/export_filter_explanation.py
python advanced/export_code_examples.py
node presentation/build_html.mjs --embeddings
```

실제 RGB 투영은 336×336, P=14, D=32 랜덤 가중치입니다. 로켓 사진의 TinyVLM은 같은 576개 RGB 패치 벡터를 비전 폭 32에서 디코더 폭 48로 투영합니다. 별도의 합성 학습 실험은 8×8 흑백 입력을 패치 네 개로 나눕니다. CLIP은 공식 224×224 전처리, P=32, 비전 폭 768, 최종 512차원 벡터를 사용하며 이번 실행에서 가중치를 고정합니다.

학습 결과는 [04번 노트북](../notebooks/04_training_flow.ipynb)과 [결과 JSON](../notebooks/results/04_training_flow.json)에 있습니다. 같은 합성 입력의 정답 확률, batch 손실, 첫 step의 필터 가중치 수정, 모듈별 파라미터 변화를 기록했습니다. 전체 사진 인식 성능을 의미하지 않습니다.

CLIP 문장 점수는 [01번 결과](../notebooks/results/01_real_image_video.json)를 사용합니다. 영상 프레임 벡터를 평균하고 다시 정규화한 값입니다. 이전 `advanced/results/video/`의 프레임별 score 평균과 집계 방식을 구분합니다.

첫 CLIP 실행에는 약 605 MB의 공개 가중치를 다운로드합니다. 가중치는 저장소에 포함하지 않습니다. [기존 비디오 실행 내역](../advanced/results/video/README.md), [원시 JSON](../advanced/results/video/results.json), [전체 텐서](../advanced/results/video/tensors.npz)도 유지합니다.

### 영상 재생

비디오 입력 슬라이드의 4초 미리보기와 프레임은 HTML에 포함되어 오프라인으로 표시됩니다. 오른쪽 프레임을 클릭하면 영상의 해당 시점으로 이동합니다. 수치 결과는 Python에서 계산해 저장한 값입니다. 입력 출처와 처리 조건은 [데이터 안내](assets/media/README.md)에 있습니다.

## 상세 발표자료

[`slides/multimodal-attention.html`](../slides/multimodal-attention.html)은 브라우저에서 여는 단일 HTML 파일입니다. 폰트, 수식 이미지, 도식, 발표자 노트가 파일 안에 포함되어 있으며, 자료를 연 뒤 화면 표시에 필요한 네트워크 요청은 없습니다. 참고문헌 링크를 클릭할 때는 인터넷이 필요합니다.

- **이동:** ← / →, Page Up / Page Down 또는 화면 상단 버튼
- **처음 / 끝:** Home / End
- **목차:** 상단 `목차` 버튼
- **발표자 노트:** `N` 또는 상단 버튼
- **전체화면:** `F` 또는 상단 버튼 (브라우저가 허용하는 경우)

## 편집과 재생성

```bash
node presentation/build_html.mjs
```

Node.js가 필요하지만 npm 패키지 설치는 필요하지 않습니다. `slides.json`에는 제목, 설명과 한국어 발표자 노트가 있고 `scene.mjs`에는 도식의 위치와 배치가 있습니다. `assets/`의 수식 이미지는 사용자의 스타일에 맞춘 Computer Modern 수식입니다. 생성된 HTML은 `slides/fonts/`의 폰트를 파일 안에 포함합니다. 슬라이드의 글자와 도형은 브라우저에서 HTML 요소이므로 확대해도 선명하며, 편집은 소스 파일을 수정한 뒤 위 명령으로 다시 생성하는 방식입니다.

PPTX와 HTML은 같은 내용을 기준으로 만들었지만 자동으로 서로 동기화되지는 않습니다. 그림이나 문구를 변경하면 다른 형식도 확인하세요.

## 이미지 패치 실습

슬라이드 6에서 세 장의 사진 또는 직접 선택한 이미지로 전처리와 패치를 비교할 수 있습니다. 이미지는 브라우저 안에서만 읽으며 전송하지 않습니다. 가운데 패치를 클릭하거나 가운데 그림에 초점을 두고 방향키를 누르면 해당 패치가 확대됩니다. `Center crop`은 버린 주변을 어둡게 표시하고, `Keep ratio + pad`는 비율을 유지한 뒤 회색으로 가장자리를 채우는 **교육용 예시**입니다. Qwen2-VL의 전처리와 동일한 구현이 아닙니다.

아래 코드는 실제 이미지에서 패치를 추출하고 `unfold + linear`와 `Conv2d`가 같은 연산인지 검증합니다. 가중치는 학습되지 않았으며 실제 모델의 픽셀 정규화와 보간을 정확히 재현하지 않습니다.

```bash
python advanced/patchify_real.py presentation/assets/photos/rocket.jpg
```

데모 소스는 `patch_demo.js`와 `patch_demo.css`, 사진 출처는 `assets/photos/README.md`에 있습니다.

## 계산을 직접 조작하는 슬라이드

- **10 · 패치 사영:** 패치와 필터를 바꾸면 픽셀 내적과 각 패치의 특징이 바뀝니다.
- **12 · 비전 인코더:** query 패치에 따라 다른 패치에 부여되는 가중치를 확인합니다.
- **14, 16 · 입력과 손실:** 시각 벡터의 개수와 학습할 위치를 바꾸어 텐서 크기와 target을 봅니다.
- **19 · 비디오:** 프레임 샘플링 간격과 프레임당 패치 수에 따른 토큰 수를 비교합니다.
- **21 · 인과 어텐션:** query 위치와 마스크를 바꾸어 점수, softmax, 출력값을 확인합니다.
- **25 · FlashAttention 원리:** 타일을 단계별로 처리하면서 온라인 softmax 상태를 갱신합니다.
- **30 · 선형 어텐션:** 시점에 따라 누적되는 상태와 같은 커널의 pairwise 결과를 비교합니다.

모두 브라우저에서 직접 계산하는 작은 교육용 예제입니다. 가중치는 학습된 실제 모델이 아니고, 비디오 프레임은 합성 이미지이며 FlashAttention 화면은 GPU 커널이나 속도 측정이 아닙니다. 숫자 예제와 UI의 소스는 `labs.mjs`, `labs.js`, `labs.css`에 있습니다. 관련 PyTorch 구현은 `advanced/tiny_vlm.py`, `advanced/video_tokens.py`, `advanced/attention_lab.py`에 있습니다.

**8 · 컨볼루션 실습:** 출력 feature map의 칸을 선택하면 어떤 입력 픽셀과 필터 가중치를 곱하는지 볼 수 있습니다. 커널 크기, stride, 필터를 바꿀 수 있습니다. 6×6 흑백 이미지의 단일 필터 toy 예제이며, PyTorch Conv2d처럼 커널을 뒤집지 않는 cross-correlation입니다. 실제 RGB 입력의 14×14 패치 사영과 달리 padding과 bias는 사용하지 않습니다.

## 6장 연구 소개 발표

[`slides/research-introduction.html`](../slides/research-introduction.html)은 앞으로 살펴볼 질문과 실제 모델 사례를 짧게 소개하는 6장 자료입니다. 본문은 영어 키워드, 발표자 노트는 한국어로 작성했습니다.

- **1 · 주제:** Multimodal inputs and efficient attention
- **2 · 동기:** 시각 데이터의 입력 방식과 긴 입력의 비용
- **3 · 질문:** 각 질문에 해당하는 키워드와 조사 사례
- **4 · Linear attention:** 상태 갱신, 메모리 비용, 정보 보존
- **5 · 실제 사례:** Mamba-2와 Qwen3-Next 코드에서 살펴볼 부분
- **6 · Summary:** 연구할 범위의 핵심 키워드

기존의 별도 멀티모달 계획 장은 질문 슬라이드로 통합했습니다. 구체적인 계산이나 실험 결과는 제시하지 않으며, 큰 모델의 학습보다 작은 상태 갱신과 key–value recall 예제에서 시작할 계획입니다.

### 코드에서 살펴볼 사례

- **Mamba-2:** [논문](https://arxiv.org/abs/2405.21060), [공식 최소 모듈 `mamba2_simple.py`](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2_simple.py). Selective SSM의 상태 갱신과 어텐션 계열과의 연결을 살펴봅니다.
- **Qwen3-Next:** [공식 모델 카드](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct), [Transformers 구현](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/modeling_qwen3_next.py)의 `Qwen3NextGatedDeltaNet`. Gated DeltaNet의 recurrent state와 gated attention을 결합하는 구조를 살펴봅니다.

Mamba는 selective state space model 계열이고, Mamba-2 논문은 어텐션의 일부 변형과 연결되는 구조를 설명합니다. Qwen3-Next는 Gated DeltaNet을 사용하는 실제 hybrid 모델 사례입니다. 5장의 도식은 읽을 부분을 단순화한 개념도이며 실제 층 개수나 모델 전체 구조를 나타내지 않습니다. 이 사례들은 멀티모달 입력 경로와 별개로 어텐션·상태 갱신을 조사하기 위한 언어 모델 사례입니다.

Gemini Flash는 멀티모달 기능·사용 방식의 사례로 질문 슬라이드에 포함하고, 공개 코드가 있는 LLaVA를 구조 조사 대상으로 둡니다. Gemini Flash의 비공개 내부 구조를 추측하거나 FlashAttention과 동일시하지 않습니다.

```bash
node presentation/build_html.mjs --short
```

내용과 한국어 발표자 노트는 `presentation/research_intro.json`, 연구 소개 전용 도식과 배치는 `presentation/research_plan_scene.mjs`에서 편집합니다. 상세한 패치·컨볼루션·어텐션 실습은 39장 자료에 있습니다.

### 10분 발표의 추가 실습

부록 A1은 P300으로 F00·F01의 출력을 계산하고, A2는 RGB 필터 32개를 모두 보여줍니다. A5·A6은 원본 로켓 사진과 좌우 반전본으로 학습한 첫 단계를 설명합니다. 별도의 합성 데이터 검증과 대비 실험 결과는 [노트북 04–06](../notebooks/README.md)에서 확인할 수 있습니다.

A4와 A7은 실행된 노트북의 패치·영상 코드를 줄별 출력과 함께 보여줍니다. A8에는 같은 앵무새 프레임과 로켓 사진으로 만든 CLIP 점수표가 있습니다.

`advanced/export_code_examples.py`는 발췌 코드의 구문을 검사하고, 토큰이 실행된 노트북 소스 순서에 존재하는지 확인합니다. Pygments로 만든 색상·위치 정보는 `presentation/code_examples.json`에 저장됩니다. 코드는 캡처 이미지가 아닌 HTML 텍스트로 표시합니다. 이 자료 생성은 기존 실행 결과를 재사용하며 모델을 재학습하지 않습니다.
