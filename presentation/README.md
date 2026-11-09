# HTML 발표자료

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

## 7장 연구계획 발표

[`slides/research-introduction.html`](../slides/research-introduction.html)은 **앞으로 무엇을, 왜, 어떻게 연구할지** 소개하는 7장 발표자료입니다. 연구 동기 → 연구 질문 → 멀티모달 입력 조사 계획 → 어텐션 비교 계획 → 진행 단계 → 예상 산출물과 범위로 이어집니다. 슬라이드 본문은 영어이며 한국어 발표자 노트를 포함합니다.

Gemini Flash는 모델 조사 대상으로, FlashAttention과 linear attention은 계산 방법의 연구 대상으로 구분합니다. 실험 수치나 연구 결과를 미리 제시하지 않습니다. 상세한 패치·컨볼루션·어텐션 구현과 상호작용 실습은 기존 39장 자료에서 볼 수 있습니다.

```bash
node presentation/build_html.mjs --short
```

제목, 내용, 발표자 노트는 `presentation/research_intro.json`, 연구계획 전용 도식과 배치는 `presentation/research_plan_scene.mjs`에서 편집합니다. 기존 상세 발표자료의 내용과 배치는 별도로 유지됩니다. 모델·데이터·장비와 구체적인 일정은 연구 범위를 정하는 단계에서 확정합니다.
