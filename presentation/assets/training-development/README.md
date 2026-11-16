# 32개 필터와 학습 개발 결과

[06번 노트북](../../../notebooks/06_training_development.ipynb)을 실행해 생성합니다.

- `rgb-32-weights.png`: seed7 랜덤 Conv2d의32개 전체필터. 각타일은R/G/B의14×14평면을가로로연결합니다. 공통±max절댓값, 파랑음수/흰색0/빨강양수.
- `rgb-32-responses.png`: 같은필터를336×336 로켓crop에적용한32개의24×24응답맵. 공통범위.
- `trained-32-filters.png`: 8×8 합성모델의32개흑백4×4필터. 각타일왼쪽초기/오른쪽140step후. 공통범위.

그림의원시수치는[결과JSON](../../../notebooks/results/06_training_development.json)과[NPZ](../../../notebooks/results/06_all_filters.npz)에있습니다. 로켓사진출처는[사진기록](../photos/README.md)입니다. 전자는랜덤RGB필터, 후자는합성태스크로학습한흑백필터입니다.
