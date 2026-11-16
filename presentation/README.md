# HTML 발표자료

## 이미지·비디오 임베딩 후속 발표 · 19장

[`slides/image-video-embeddings.html`](../slides/image-video-embeddings.html)은 **방법과 구현을 설명하는 19장 후속 발표**입니다. 영어 본문, 한국어 발표 노트, 브라우저에서 조작하는 실습과 실제 JPEG·MP4 처리 예시를 포함합니다.

- **1–2:** 이미지와 질문이 GPT에 연결되는 전체 다이어그램
- **3–7:** 실제 사진 전처리, RGB 패치 행렬, 공유 필터의 계산 예시, Conv2d 코드와 텐서 변화, 모델별 해상도 선택
- **8–11:** ViT의 패치 위치 정보와 전역 어텐션, 벡터 폭을 바꾸는 projector, 이미지+질문 추론 입력과 정답 학습 위치
- **12:** 실제 JPEG를 열어 전처리한 사진, 선택한 패치와 계산한 임베딩 숫자
- **13–15:** 비디오 처리 다이어그램, frame batch 코드, 실제 MP4 재생과 네 프레임의 패치 임베딩
- **16–19:** 공간·시간 위치 신호, PyTorch 구현, Qwen2-VL 입력 처리와 Summary

```bash
node presentation/build_html.mjs --embeddings
```

내용은 `presentation/image_video_embeddings.json`, 공통 배치는 `presentation/scene.mjs`에 있습니다. `embedding_scene.mjs`는 공통 renderer를 연결합니다. 상호작용 실습은 `labs.mjs`, `labs.js`, `labs.css`, 사진 패치 실습은 `patch_demo.js`, `patch_demo.css`에서 구현합니다.

다음 코드는 패치 사영과 비디오 위치 표현을 직접 확인합니다. PyTorch 설치가 필요합니다.

```bash
python advanced/patchify_real.py presentation/assets/photos/astronaut.png
python advanced/video_tokens.py
python advanced/temporal_embeddings.py
```

336×336 RGB 예제와 8×8 합성 VLM은 크기와 목적이 다릅니다. 16장의 위치 계산은 고정된 2차원 교육용 값이고, 17장의 lookup table은 학습 가능한 임의 초기화 파라미터입니다. 모두 실제 영상 이해 성능을 입증하지 않습니다. Qwen2-VL의 시공간 패치와 M-RoPE는 18장에서 별도 모델 설계로 설명합니다.

### 실제 파일 예시 재현

```bash
python -m pip install -r advanced/requirements.txt -r advanced/requirements-media.txt
python advanced/real_media_embeddings.py
```

12장은 `rocket.jpg`를 `[1,576,32]`로 사영한 실제 출력 숫자를 보여줍니다. 15장은 원본 MP4의 0,1,2,3초 프레임을 `[1,2304,32]`로 바꿉니다. 영상 재생기를 누르거나 오른쪽 프레임을 클릭해 시점을 확인할 수 있습니다. 재생용 4초 미리보기와 샘플 프레임은 HTML 안에 포함되어 오프라인으로 표시됩니다. 계산은 Python에서 실행해 저장한 결과이며, 프레임 클릭은 영상을 탐색합니다.

입력 출처, 전체 `.npz` 텐서와 숫자 기록은 [`assets/media/README.md`](assets/media/README.md)에 정리했습니다. 실제 파일을 쓰지만 가중치는 임의 초기화한 패치 사영이며 사전학습 모델의 이미지·영상 이해 결과는 아닙니다.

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
