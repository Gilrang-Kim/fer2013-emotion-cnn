# 얼굴 표정 감정 분류 CNN (FER2013)

인공지능 수업 팀 프로젝트 (2026-1)

## 목적

48×48 흑백 얼굴 사진을 보고 7가지 감정(angry, disgust, fear, happy, neutral, sad, surprise) 중 하나로 분류하는 CNN 모델을 만들고, 하이퍼파라미터를 바꿔 가며 성능을 개선한다.

## 내 역할

팀에서 코드 작성을 맡았고, 그중에서도 옵티마이저 비교 실험(RMSprop, Adam, SGD, Adagrad)을 주로 담당했다.

## 데이터

- FER2013 (Kaggle): 학습 28,709장, 테스트 7,178장
- 용량이 커서 저장소에는 올리지 않았다. Kaggle에서 받아 `data/train`, `data/test`에 넣으면 실행된다.

## 모델 구조

```
Conv2D(32) → MaxPooling
Conv2D(64) → MaxPooling
Conv2D(128) → MaxPooling
Flatten → Dense(256) → Dropout(0.7) → Dense(7, softmax)
```

- 옵티마이저: RMSprop (learning rate 0.0005)
- EarlyStopping(검증 정확도가 5 epoch 동안 안 오르면 멈춤), ModelCheckpoint(가장 좋은 모델 저장) 사용

## 하이퍼파라미터 실험

같은 구조로 10 epoch씩 학습해서 검증 정확도를 비교했다.

| 옵티마이저 | 검증 정확도 |
|---|---|
| RMSprop | 55.95% |
| Adam | 51.84% |
| SGD | 37.98% |
| Adagrad | 24.71% |

| Learning rate (RMSprop) | 검증 정확도 |
|---|---|
| 0.01 | 37.87% |
| 0.001 | 56.12% |
| 0.0005 | 54.42% |
| 0.0001 | 46.59% |

| Dropout | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|
| 검증 정확도 | 54.93% | 54.24% | 55.31% | 54.96% | 56.28% | 53.93% |

짧은 학습(10 epoch)에서는 learning rate 0.001이 조금 더 높았지만, 오래 학습할 때는 0.0005가 더 안정적이어서 최종 모델에는 0.0005를 썼다.

## 결과

최종 테스트 정확도: **56.35%** (26 epoch에서 조기 종료)

**학습 곡선**

![학습 곡선](images/accuracy_curve.png)

**테스트 이미지 예측** (초록: 맞음, 빨강: 틀림)

![예측 결과](images/predictions.png)

**특성 맵**: 첫 번째 합성곱 층은 눈, 입, 얼굴 윤곽 같은 단순한 모양을 잡고, 세 번째 층으로 갈수록 더 작고 추상적인 특징을 잡는다.

![1번째 Conv 층 특성 맵](images/feature_map_conv1.png)

![3번째 Conv 층 특성 맵](images/feature_map_conv3.png)

## 배운 점

- 옵티마이저와 learning rate에 따라 같은 모델도 정확도가 20%p 넘게 차이 났다. 설정을 하나씩 바꿔 가며 비교하는 실험이 중요하다.
- 짧게 학습했을 때 좋은 설정이 오래 학습할 때도 좋은 건 아니었다.
- 학습 정확도는 계속 오르는데 검증 정확도는 55% 근처에서 멈추는 과적합이 보였다. 데이터 증강이나 더 깊은 모델을 써 보면 개선할 수 있을 것 같다.
- 예측이 틀린 사진을 보면 fear를 sad나 happy로 헷갈리는 경우가 많았다. 사람이 봐도 애매한 표정은 모델도 어려워한다.

## 사용 도구

- Python, TensorFlow / Keras, NumPy, Matplotlib
- MacBook Pro M1 Pro (Metal GPU)

## 파일 구성

```
├── README.md
├── emotion_cnn.ipynb      # 최종 모델 학습, 예측, 특성 맵
├── tuning.ipynb           # 옵티마이저 / learning rate / dropout 실험
└── images/
```
