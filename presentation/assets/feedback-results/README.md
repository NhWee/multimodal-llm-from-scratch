# 노트북 결과를 사용하는 발표 자료

`advanced/export_feedback_assets.py`가 실행 결과와 원본 입력에서 생성합니다.

- `rocket-crop.png`: 로켓 JPG를 짧은 변 336으로 리사이즈하고 중앙 336×336을 자른 무손실 표시용 이미지.
- `rocket-region-14.png`: 같은 crop의 중심 14×14 영역. 03번 노트북의 단독 crop 입력과 같습니다.
- `patch-response.json`: 저장된 이미지 패치 벡터에서 꺼낸 F00의 24×24 출력 맵. 02번 노트북의 선택 패치 값과 수치 일치를 검증합니다.

사진 원본과 권리 정보는 [사진 출처](../photos/README.md)에 있습니다. 패치 응답은 seed 7의 랜덤 Conv2d 출력입니다.

발표의 학습 전후 확률·손실·가중치 수정은 [04번 결과](../../../notebooks/results/04_training_flow.json)를, CLIP 문장 점수는 [01번 결과](../../../notebooks/results/01_real_image_video.json)를 직접 읽습니다. 결과표와 막대그래프, 맵은 HTML 요소로 생성합니다.

```bash
python advanced/export_feedback_assets.py
node presentation/build_html.mjs --embeddings
```

`example-patch-0.png`…`example-patch-2.png`는 05번 노트북이 원본 rocket.jpg를336×336으로 전처리한 후 (행,열)=(3,3),(12,12),(21,9)에서 추출한14×14 RGB패치입니다. 확대나색보정 없이 PNG로 저장합니다. 출처는 [사진 기록](../photos/README.md)과 같습니다. 필터값·attention·여섯 합성입력의 결과는 [05번 JSON](../../../notebooks/results/05_input_examples.json)에 있습니다.

`filter-explanation.json`은 `python advanced/export_filter_explanation.py`로 생성합니다. P300의 첫 세 RGB 성분, 실제 F00/F01 가중치와 bias, 모든588항의 합과 출력이 들어 있습니다. 06번의 저장된 가중치와 정확히 일치하는지, 수동 계산과 Conv2d가 허용 오차 내에서 일치하는지 검증합니다. 초기화 범위는 이 Conv2d 설정의 `±1/sqrt(588)`이며 RGB 가중치를 학습 업데이트하지 않습니다.
