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
