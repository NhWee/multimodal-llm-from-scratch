# 이미지·비디오 임베딩 실습

노트북에 코드, 실행 번호, 사진, 그래프, 계산표가 저장되어 있습니다. GitHub에서 저장된 출력을 볼 수 있습니다.

| 순서 | 노트북 | 내용 |
|---|---|---|
| 1 | [이미지·비디오 전처리와 CLIP 임베딩](01_real_image_video.ipynb) | 파일 디코딩, 패치 투영, 이미지·텍스트 유사도 |
| 2 | [패치 임베딩의 필터 연산](02_32_filters.ipynb) | 필터별 내적, 가중치와 출력 맵, 사전학습 필터 |
| 3 | [패치 크기와 공간 문맥](03_patch_size_context.ipynb) | 분할·재조립, crop 크기별 점수, 투영 차원 |

## 실습 내용

01번은 로켓 JPG와 cockatoo MP4를 디코딩하고 패치 벡터를 생성합니다. 같은 4초 구간에서 4·8·16프레임을 선택하면 토큰 수는 2,304·4,608·9,216개입니다. 프레임별 처리와 배치 처리 결과를 비교하고, 사전학습 CLIP으로 네 후보 문장과의 cosine score를 계산합니다. 정순·역순 프레임의 평균 벡터도 비교합니다.

02번은 패치 한 개의 필터별 출력 32개를 계산합니다. 필터 하나는 3×14×14 가중치 588개와 bias 한 개로 구성됩니다. 같은 패치에 서로 다른 가중치 32세트를 적용하며, 필터 수는 첫 Conv2d의 출력 특징 폭 D에 해당합니다.

랜덤 필터 32개의 가중치와 출력 맵, 사전학습 CLIP의 필터 768개 중 앞 32개를 시각화합니다. 전자는 연산 확인용 초기값이고 후자는 학습된 가중치입니다. 출력 맵은 해당 필터의 응답을 나타냅니다.

03번은 패치 분할, 단독 crop, 선형 투영을 구분합니다. P=56·28·14·7로 나눈 모든 패치를 재조립하면 오차는 0입니다. 같은 위치에서 crop 크기를 바꾸면 CLIP 후보 점수가 달라집니다. 588→32 투영의 행렬 rank도 계산합니다.

ViT는 여러 패치를 위치 정보와 함께 처리하고 attention으로 문맥을 결합합니다. 03번의 crop 실험은 고정된 CLIP의 입력 영역을 변경합니다. 내부 패치 크기별 인식 성능 비교에는 각 설정에 맞게 학습한 모델과 별도 평가가 필요합니다.

## 로컬에서 재실행

Python 3.10 이상, CPU로 실행할 수 있습니다. 저장소 루트에서:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r notebooks/requirements.txt
python notebooks/execute.py
```

세 노트북을 각각 새 커널에서 위부터 끝까지 실행하고 성공한 노트북만 출력과 함께 저장합니다. `execute.py`는 명령을 실행한 Python 환경을 커널로 사용합니다. 전역 Jupyter 커널 설정은 바꾸지 않습니다.

한 노트북만 재실행:

```bash
python notebooks/execute.py 02_32_filters.ipynb
```

Jupyter에서 편집·실행:

```bash
python -m notebook notebooks/
```

현재 환경의 Python 커널을 선택한 뒤 **Restart Kernel and Run All Cells**를 실행하세요. 셀을 건너뛰면 앞에서 만든 텐서나 모델 변수가 없을 수 있습니다. 경로 탐색은 저장소 루트 또는 그 하위 폴더에서 시작하도록 구성되어 있습니다.

01·02·03번의 CLIP 구간은 첫 실행 시 인터넷으로 약 605 MB의 공개 모델을 받아 공용 Hugging Face 캐시에 저장합니다. 모델 ID와 revision은 고정되어 있고 이후 노트북에서 재사용합니다. API 키나 유료 API는 필요하지 않습니다. 가중치는 저장소에 포함하지 않습니다.

## 결과와 실행 범위

실제 저장된 실행 결과:

| 확인 | 결과 |
|---|---|
| 프레임별 처리 vs 배치 처리 | 최대 차이 0 |
| 한 패치의 수동 RGB 내적+bias vs Conv2d | 최대 차이 약 2.38e−7 |
| Conv2d vs 모든 패치의 unfold+Linear | 최대 차이 약 1.01e−6, 허용 오차 내 일치 |
| P=56·28·14·7 분할 후 재조립 | 네 경우 모두 최대 픽셀 오차 0 |
| 사전학습 CLIP, 영상 프레임 평균 벡터 | cockatoo 0.3105로 네 후보 중 최고 |
| 사전학습 CLIP, 로켓 JPG | rocket launch 0.2650으로 네 후보 중 최고 |
| 전처리된 로켓 사진 전체 vs 14×14 단독 crop | 최고 후보가 rocket launch → dog로 변경 |
| 영상 순서 반전 후 평균 벡터 | 최대 차이 약 1.49e−8, 순서를 보존하지 않음 |

단독 crop의 후보 변경은 작은 조각의 의미가 불명확해지는 **한 사례**이며, 같은 모델 내부 패치를 더 작게 바꾸면 성능이 떨어진다는 증거는 아닙니다.

수치는 [results/](results/)의 JSON에도 저장됩니다. 실행 환경은 Python 3.10.12, torch 2.14.1+cpu, transformers 4.57.6, CPU 2 threads, seed 7입니다. 동일 입력·가중치라도 라이브러리/장치별 float32 연산에 작은 차이가 날 수 있으므로 동등성 검증은 허용 오차를 사용합니다.

- 교육용 경로: 336×336 RGB → P=14 → D=32 랜덤 Conv2d. **전처리와 계산 검증**입니다.
- 사전학습 경로: CLIP 공식 224×224 정규화 → P=32 → 비전 D=768 → 최종 512차원 이미지 벡터. **이미지·텍스트 유사도**입니다.
- 한 사진·한 영상, 네 후보 설명의 대조입니다. cosine score는 확률이나 일반 정확도가 아닙니다. LLM 답변 생성·행동 인식·시간 추론을 재현하지 않습니다.
- 작은 crop의 점수 변화에는 문맥 제거뿐 아니라 대상의 잘림·확대·텍스처 변화도 포함됩니다. 내부 패치 크기 자체의 효과로 단정할 수 없습니다.

입력 출처와 권리 정보: [사진](../presentation/assets/photos/README.md), [MP4와 처리 내역](../presentation/assets/media/README.md).
계산 근거: [PyTorch Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html), [ViT 논문](https://arxiv.org/abs/2010.11929), [CLIP 모델 카드](https://huggingface.co/openai/clip-vit-base-patch32).
