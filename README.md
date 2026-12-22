# Data Creator Camp 2024 Ranker — 패션 스타일 이미지 분류와 스타일 선호 예측

> 🏆 우수상 (한국지능정보사회진흥원 원장상) · 📅 2024.09 ~ 2024.11 · 🏫 2024 데이터 크리에이터 캠프 대학부 (Ranker 문제) · 👥 팀 BuildUp (5인)

## 프로젝트 소개

대회 주제는 **"인공지능은 사람의 마음을 이해할 수 있을까?"** 입니다. 대회 측이 제공한 연도별 패션 스타일 이미지와 응답자 설문 라벨로 두 가지를 풀었습니다. 하나는 이미지의 **성별·스타일 분류**, 다른 하나는 응답자가 어떤 스타일 이미지를 **선호할지 예측**하는 문제입니다.
대회 조건은 세 가지였습니다. 모델 구조는 ResNet-18로 정해져 있고, 사전학습 가중치와 전이학습 네트워크는 쓸 수 없으며, 평가지표는 Top-1 accuracy입니다.

팀 BuildUp은 YOLOv8로 사람 영역만 잘라 학습 이미지를 정제한 뒤, 무작위 초기화한 ResNet-18로 31개 클래스를 분류했습니다. 이 모델에서 뽑은 특징 벡터로 item-based filtering(이미지 간 코사인 유사도)을 구현했습니다. 랭커 미션에서는 설문 응답을 벡터로 바꾸고 응답자마다 분류기를 학습시켜, 선호 예측 Top-1 정확도를 **84.09% → 92.18%** 로 올렸습니다.

## 주요 기능 / 분석 내용

| 미션 | 과제 | 방법 | 결과 |
|---|---|---|---|
| 1-1 | 이미지ID 수 기준 성별·스타일 통계 | 파일명 `{W/T}_{이미지ID}_{시대}_{스타일}_{성별}.jpg`를 `_` 기준으로 나눠 집계 | training·validation 통계표(xlsx) |
| 1-2 | ResNet-18로 성별·스타일 31개 클래스 분류 | YOLOv8m-seg로 사람을 찾아 가운데 인물 기준으로 크롭 → 무작위 초기화(He) ResNet-18, Adam(lr 5e-4) + ReduceLROnPlateau, 100 epoch | **검증 정확도 65.79%** (53 epoch) |
| 2-1 | 설문ID 수 기준 성별·스타일 통계 | 중복 이미지ID 4건 제거, 이미지와 ID가 일치하는 라벨만 사용 (training JSON 211,345 → 20,281개, validation 36,382 → 4,258개) | 통계표(xlsx) |
| 2-2 | 응답자 100명의 "스타일 선호 정보표" | `user>R_id`(응답자ID), `item>survey>Q5`(선호 여부)로 응답자별 선호·비선호 이미지 정리 | 선호 정보표(xlsx·json) |
| 3-1 | user-based / item-based 협업 필터링 비교 | 예시 행렬로 코사인 유사도를 계산하고 장단점 정리 | 노트북 마크다운 |
| 3-2 | item-based filtering 직접 구현 (image2image) | 1-2 모델의 512차원 특징 벡터로 검증 이미지와 학습 선호·비선호 이미지의 코사인 유사도를 구하고, 가장 가까운 쪽으로 예측 | **Top-1 84.09%** |
| Ranker | 설문 정보를 더해 성능 높이기 | 설문 응답 벡터화 → 휴리스틱 유사도 → ML·DL 7종 비교 → 상위 3개 Grid Search | **Top-1 92.18%** |

### 랭커 미션 상세

1. **설문 벡터화**: 설문 문항 Q412~Q414, Q4201~Q4216을 이진화해 19차원 벡터를 만들고, 여기에 이미지 정보(시대·스타일·성별) 3개를 더한 22차원 벡터도 만들었습니다.
2. **item-based filtering 검토**: 응답자 × 이미지 행렬을 만들었더니 채워진 칸이 4,895 / 448,200개로 희소도가 약 0.99였습니다. item-based filtering에는 맞지 않는 데이터라고 판단해, 설문 특징을 쓰는 content-based 방식으로 방향을 바꿨습니다.
3. **휴리스틱**: 설문 벡터 간 유사도로 예측했더니 19차원 벡터는 87.64%, 22차원 벡터는 88.73%였습니다. 22차원이 더 높아서 이후 단계는 22차원 벡터를 썼습니다.
4. **응답자별 분류기**: 응답자마다 학습(Training) 선호·비선호 벡터로 분류기를 학습하고, 그 응답자의 검증(Validation) 이미지 선호 여부를 예측했습니다.

| 단계 | 모델 | Top-1 accuracy (검증 1,100건) |
|---|---|---|
| 휴리스틱 | 19차원 벡터, 유사도 상위 2개 평균 | 87.64% |
| 휴리스틱 | 22차원 벡터, 유사도 최댓값 | 88.73% |
| 기본 모델 | KNN | 81.91% (901/1100) |
| 기본 모델 | DNN (Keras) | 84.55% (930/1100) |
| 기본 모델 | Logistic Regression | 87.27% (960/1100) |
| 기본 모델 | SVC | 88.45% (973/1100) |
| 기본 모델 | XGBoost | 89.36% (983/1100) |
| 기본 모델 | GradientBoosting | 90.36% (994/1100) |
| 기본 모델 | RandomForest | 91.45% (1006/1100) |
| Grid Search 후 | XGBoost | 89.55% (985/1100) |
| Grid Search 후 | RandomForest | 92.09% (1013/1100) |
| Grid Search 후 | **GradientBoosting** | **92.18% (1014/1100)** |

최종 모델(GradientBoosting)의 하이퍼파라미터는 `n_estimators=200, max_depth=5, learning_rate=0.15, min_samples_split=2, min_samples_leaf=2, subsample=0.7, max_features='sqrt'` 입니다.

## 진행 구조

```mermaid
flowchart LR
    A["대회 제공 데이터<br/>패션 이미지 + 설문 라벨 JSON"] --> B["1-1 성별·스타일 통계"]
    A --> C["1-2 YOLOv8 인물 크롭<br/>ResNet-18 31클래스 분류<br/>검증 65.79%"]
    A --> D["2-1·2-2 중복 제거·유효 라벨 필터링<br/>응답자 100명 선호 정보표"]
    C --> E["3-2 item-based filtering<br/>512차원 특징 벡터 + 코사인 유사도<br/>Top-1 84.09%"]
    D --> E
    D --> F["Ranker 설문 벡터화<br/>19차원 / 22차원"]
    F --> G["휴리스틱 유사도<br/>88.73%"]
    F --> H["ML·DL 7종 비교<br/>상위 3개 Grid Search"]
    H --> I["GradientBoosting<br/>Top-1 92.18%"]
```

## 기술 스택

| 분류 | 사용 기술 |
|---|---|
| 언어·환경 | Python, Google Colab, Google Drive |
| 전처리 | Ultralytics YOLOv8 (`yolov8m-seg`), OpenCV, pandas, openpyxl |
| 이미지 분류 | PyTorch, torchvision ResNet-18 (사전학습 없음) |
| 추천·분류 | scikit-learn (코사인 유사도, KNN, Logistic Regression, SVC, RandomForest, GradientBoosting), XGBoost, TensorFlow/Keras (DNN) |
| 시각화 | Matplotlib |

## 결과

- **2024 데이터 크리에이터 캠프 대학부 우수상** (한국지능정보사회진흥원 원장상). 학과 공지 기준 약 1,000명이 참가한 대회입니다.
- 미션 1-2 성별·스타일 31개 클래스 분류: 검증 정확도 **65.79%**
- 미션 3-2 item-based filtering(이미지 유사도만 사용): Top-1 **84.09%**
- 랭커 미션(설문 정보 추가): Top-1 **92.18%** (GradientBoosting, 1014/1100)

## 나의 역할 (정성령)

팀 BuildUp에서 **ML 엔지니어링·모델링**을 맡았습니다.

- **추천 방식 전환**: 응답자 × 이미지 행렬의 희소도가 0.99인 것을 확인하고, item-based 협업 필터링 대신 설문 특징을 쓰는 content-based 방식으로 방향을 바꿨습니다.
- **특징 설계**: 설문 JSON에서 22차원 특징 벡터를 만들었습니다.
- **모델 비교와 최적화**: ML·DL 모델 7종을 비교하고 상위 3개를 Grid Search로 튜닝해, GradientBoosting의 Top-1 정확도를 90.36%에서 92.18%로 높였습니다.

## 폴더 구조

```
data-creator-camp-2024-ranker/
├── notebooks/
│   ├── Mission1_BuildUp.ipynb          # 미션 1: 성별·스타일 통계, YOLOv8 전처리, ResNet-18 분류
│   ├── Mission2_BuildUp.ipynb          # 미션 2: 중복 제거, 유효 라벨 필터링, 스타일 선호 정보표
│   ├── Mission3_Ranker_BuildUp.ipynb   # 미션 3 + 랭커: 협업 필터링, 설문 벡터, ML·DL 비교
│   └── experiments/                    # 최종 제출 전 실험 기록
│       ├── 241030_FINAL11_newdata.ipynb   # 미션 1-2 시드 고정 50 epoch 실험 (검증 63.37%)
│       └── extra_file_num_check.ipynb     # 폴더별 이미지 수·중복 확인, 클래스 가중치 실험 (일부 셀 오류 출력 포함)
├── .gitignore
└── README.md
```

## 실행 방법

> ⚠️ **대회 데이터와 학습 가중치는 저장소에 없습니다.** 대회 측이 제공한 「연도별 패션 스타일 이미지 및 추천 데이터」(AI-Hub 어노테이션 포맷)는 재배포하지 않습니다.

1. Google Colab에서 노트북을 엽니다. 노트북 출력 기준 환경은 Python 3.10, PyTorch 2.5.1, ultralytics 8.3.25입니다.
2. 대회 데이터를 Google Drive의 `MyDrive/데크캠/` 아래에 아래 구조로 둡니다. 노트북의 경로가 모두 이 위치를 기준으로 합니다.

   ```
   MyDrive/데크캠/
   ├── NEWDATA3/    # 대회 제공 원본 이미지
   ├── DATA/        # 중복을 제거한 이미지·라벨 (training_image, validation_image, training_label, validation_label)
   ├── NEWDATA/     # YOLOv8로 크롭한 이미지 (processed_training_image, processed_validation_image)
   ├── model_sb/    # 미션 1-2 학습 가중치 (.pth)
   ├── 1번 문제/  2번 문제/  3번 문제/  랭커 문제/   # 미션별 결과물 (xlsx·json)
   ```

3. `Mission1` → `Mission2` → `Mission3_Ranker` 순서로 실행합니다. 미션 3은 미션 1-2의 가중치(`model_sb/16_6/model_epoch_53.pth`)와 미션 2-2의 선호 정보표를 씁니다.
4. `Mission1_BuildUp.ipynb`에는 import 셀이 없습니다. 맨 앞에 아래 셀을 추가한 뒤 실행합니다(최종 제출본 PDF의 import 목록 기준).

   ```python
   import os, glob, time
   from collections import defaultdict
   import cv2
   import numpy as np
   import pandas as pd
   import matplotlib.pyplot as plt
   import torch, torchvision
   import torch.nn as nn
   import torch.nn.init as init
   import torch.optim as optim
   from torch.utils.data import DataLoader
   from torchvision import transforms, models
   from ultralytics import YOLO
   from tqdm import tqdm
   from google.colab import drive
   drive.mount('/content/drive')
   ```

## 팀 & 크레딧

- **팀 BuildUp** (상명대학교 지능데이터융합학부): 신*진, 정성령, 한*범, 한*별, 황*정
- **대회 주관**: 과학기술정보통신부, 한국지능정보사회진흥원(NIA), 빅데이터 ICT 센터 — 2024 Data Creator Camp
- **데이터**: 대회 제공 「연도별 패션 스타일 이미지 및 추천 데이터」 (AI-Hub 어노테이션 포맷)
