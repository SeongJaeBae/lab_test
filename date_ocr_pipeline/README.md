# FQ-TAN 파일럿 파이프라인

컨베이어 벨트 유통기한 검증 프로젝트의 **Stage 1(품질 스코어링) ~ Stage 5(유효성 판정)** 를
실제로 돌려볼 수 있는 최소 구현입니다. Stage 0(캡처/트래킹)는 지금 단계에서는
사람이 직접 프레임을 찍어 폴더에 넣는 것으로 대체합니다.

## 실행 환경

이 저장소는 **PyTorch가 설치된 환경**(로컬 GPU 머신, Colab, 사내 서버 등)에서
실행해야 합니다. 이 코드를 만든 샌드박스 자체에는 네트워크가 막혀 있어 torch를
설치하지 못했기 때문에, torch가 필요 없는 부분(`utils/quality.py`,
`utils/decode.py`, `utils/metrics.py`, `generate_dummy_data.py`)만 직접
실행해서 로직을 검증했고, 모델/학습/추론 코드는 shape과 로직을 꼼꼼히 손으로
점검했지만 **실제 GPU 환경에서 첫 실행 시 사소한 버그가 나올 수 있습니다.**
에러 메시지를 알려주시면 바로 고쳐드릴 수 있습니다.

```bash
pip install -r requirements.txt
```

## 폴더 구조

```
date_ocr_pipeline/
  utils/
    quality.py     # Stage 1: 프레임 품질 스코어 (라플라시안 분산 + saturation)
    decode.py       # Stage 4/5: CTC greedy decode + 날짜 형식 검증
    metrics.py      # CER(문자 오류율) 계산
  generate_dummy_data.py   # 실제 캡처 전, 파이프라인 검증용 합성 데이터 생성
  dataset.py        # 멀티프레임 Dataset + collate_fn (가변 프레임 수 패딩)
  model.py          # FQ-TAN: 공유 CNN 백본 + 프레임 어텐션 융합 + BiLSTM + CTC
  train.py           # 학습 스크립트 (main CTC loss + aux deep supervision)
  infer.py            # 추론 스크립트 (예측 + confidence + 정상/오류 판정)
  run_pipeline.sh      # 위 전체를 한 번에 실행
```

## 1. 먼저 더미 데이터로 파이프라인이 도는지 확인

실제 100개를 촬영하기 전에, 코드 자체에 버그가 없는지부터 확인하는 걸 권장합니다.

```bash
bash run_pipeline.sh dummy
```

내부적으로:
1. `generate_dummy_data.py` 가 합성 날짜 이미지 + 프레임마다 다른 블러/노이즈/반사를
   씌운 가짜 멀티프레임 시퀀스를 `data/train`(80개), `data/val`(20개)에 생성
   (그중 일부는 의도적으로 형식이 틀린 날짜로 만들어서 Stage 5 오류 검출도 확인 가능)
2. `train.py` 가 30 epoch 학습 후 `checkpoints/fqtan.pt` 저장
3. `infer.py` 가 val 샘플 하나에 대해 예측 결과와 판정을 출력

## 1-1. (선택) 실제 이미지 1장 + 인위적 증강으로 한 단계 더 검증해보기

100개를 다 촬영하기 전, **실제로 찍은 사진 1장**에 프레임마다 다른 블러/노이즈/
반사를 씌워 가짜 멀티프레임 시퀀스를 만들어 볼 수 있습니다. 순수 렌더링된 폰트보다
훨씬 현실적이고, 반사 위치를 프레임마다 이동시키므로("glare sweep") 상보적
occlusion 상황도 어느 정도 재현됩니다.

```bash
python augment_real_image.py --image path/to/your_real_crop.jpg \
    --label "12/08/26" --n_frames 8 --out_dir data/real_pilot/sample_0000
```

이렇게 만든 `data/real_pilot/sample_0000` 를 `data/train` 이나 `data/val`
아래로 옮기면(혹은 여러 장 반복 생성해서 채우면) 그대로 `train.py`/`infer.py`
입력으로 쓸 수 있습니다.

**주의**: 이건 코드 검증 + 부분적인 개념 검증용입니다. 실제 모션블러 방향성이나
반사의 물리적 움직임까지 재현하지는 못하므로, 여기서 나온 성능 수치를 논문의
최종 결과로 쓰면 안 됩니다. 100개 실측 캡처 전 "중간 다리" 역할로만 활용하세요.



## 2. 실제 캡처 데이터(100개)로 교체하는 법

아래 구조로 직접 촬영한 프레임을 넣으면 됩니다. `generate_dummy_data.py`가 만든
구조와 완전히 동일합니다.

```
data/train/sample_0001/
    frames/
        frame_00.jpg
        frame_01.jpg
        ...              # 제품 하나가 지나가는 동안 손으로 찍은 N장
    label.txt             # 실제 정답 날짜 문자열, 예: "12/08/26"

data/train/sample_0002/
    ...
```

주의할 점:
- `label.txt`에 쓰는 형식은 `utils/decode.py`의 `DATE_PATTERN` 정규식과
  일치해야 "정상" 판정이 나옵니다. 실제 인쇄 포맷이 다르면 정규식부터 맞춰야 합니다
  (예: `DD/MM/YY`가 아니라 `YYYY-MM-DD`라면 `DATE_PATTERN`을 그 형식에 맞게 수정).
- `CHARS` 상수(`utils/decode.py`)에 없는 문자(예: 월 약어 "JAN" 같은 영문자)가
  라벨에 들어가면 에러가 납니다. 필요하면 `CHARS`에 문자를 추가하세요.
- 프레임 크롭은 이미 날짜 영역만 잘라서 넣는 걸 가정합니다(Stage 0/1의 ROI 검출은
  아직 미구현이라 사람이 크롭). **입력 이미지 크기/비율은 자유롭게 넣으셔도 됩니다** —
  `dataset.py`의 `letterbox_resize`가 종횡비를 유지한 채 128x32에 맞춰 축소하고,
  남는 여백은 밝은 회색(값 240)으로 패딩합니다. 단순 stretch resize와 달리 문자
  폭/자간이 크롭마다 달라지는 왜곡을 막아줍니다. 다만 크롭 비율이 4:1(가로:세로)에서
  많이 벗어나면(예: 정사각형에 가깝게 크롭) 여백이 커져서 실제 문자 영역이 상대적으로
  작아지므로, 가능하면 촬영/크롭 시점에 4:1 근처 비율로 맞춰주시는 게 인식 성능에 유리합니다.
- 지난 대화에서 말씀드렸듯, **의도적으로 형식이 틀린 날짜를 인쇄한 샘플을 일부
  섞어서 촬영**해야 Stage 5(오류 검출) 성능을 조금이라도 측정할 수 있습니다.
  100개 중 15~20개 정도는 오류 케이스로 구성하는 걸 권장합니다.

데이터를 교체한 뒤:

```bash
bash run_pipeline.sh real
```

## 3. 결과 해석 시 주의

100개짜리 파일럿은 지난 대화에서 정리했듯:
- **가능한 것**: domain gap 방향성 확인, 파이프라인 버그 발견, "이 방향이 유효한가"
  라는 정성적 판단
- **불가능한 것**: 통계적으로 신뢰할 수 있는 정확한 정확도 수치. `val_exact_match`나
  `val_CER` 숫자 자체를 논문 메인 결과로 쓰지 말고, 다음 단계 데이터 수집 규모를
  정당화하는 근거로 활용하시는 걸 권장합니다.

## 4. 다음에 확장할 만한 부분 (지금은 단순화되어 있음)

- Stage 4 문법 제약 디코딩: 지금은 greedy decode 후 정규식 검증만 함.
  실제로는 beam search + 문법 제약(WFST)으로 교체하면 형식 오류에 더 강건해짐.
- Stage 0/1의 ROI 자동 검출/트래킹: 지금은 사람이 크롭한 이미지를 그대로 사용.
- K-fold cross-validation: 100개처럼 작은 데이터셋에서는 단일 train/val split보다
  5-fold로 돌려서 평균±분산을 보는 게 훨씬 신뢰할 만함 (원하시면 스크립트 추가 가능).
