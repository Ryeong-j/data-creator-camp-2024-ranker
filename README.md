<h1 align="center">Data Creator Camp 2024 · Ranker</h1>

<p align="center">패션 스타일 이미지 분류와 설문 기반 선호 예측</p>

<p align="center">
  <img src="docs/images/overview.svg" alt="미션 흐름" width="880">
</p>

| 수상 | 기간 | 인원 | 구분 |
|:---:|:---:|:---:|:---:|
| 🏆 우수상 (NIA 원장상) | 2024.09 ~ 2024.11 | 5명 | 2024 데이터 크리에이터 캠프 대학부 |

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [미션별 풀이](#2-미션별-풀이)
3. [랭커 미션 상세](#3-랭커-미션-상세)
4. [담당 역할](#4-담당-역할)
5. [기술 스택](#5-기술-스택)
6. [프로젝트 구조](#6-프로젝트-구조)
7. [실행 방법](#7-실행-방법)
8. [성과](#8-성과)

---

## 1. 프로젝트 개요

- [목차로 돌아가기](#목차)

대회 주제는 "인공지능은 사람의 마음을 이해할 수 있을까?"입니다.
대회 측이 제공한 연도별 패션 스타일 이미지와 응답자 설문 라벨로 아래 두 문제를 풀었습니다.

| 문제 | 설명 |
|---|---|
| 스타일 분류 | 패션 이미지를 성별·스타일 31개 클래스로 분류합니다. |
| 선호 예측 | 응답자가 어떤 스타일 이미지를 선호할지 예측합니다. |
| 대회 조건 | 모델 구조는 ResNet-18로 정해져 있습니다.<br>사전학습 가중치와 전이학습 네트워크는 쓸 수 없습니다. |
| 평가지표 | Top-1 accuracy |

팀은 YOLOv8로 사람 영역만 잘라 학습 이미지를 정제한 뒤, 무작위 초기화한 ResNet-18로 31개 클래스를 분류했습니다.
이 모델의 특징 벡터로 item-based filtering을 구현했고, 랭커 미션에서는 설문 응답을 벡터로 바꿔 응답자마다 분류기를 학습했습니다.
그 결과 선호 예측 Top-1 정확도가 **84.09%에서 92.18%로** 올랐습니다.

### 대회 정보

| 항목 | 내용 |
|---|---|
| 대회 | 2024 데이터 크리에이터 캠프 대학부 (Ranker 문제) |
| 주관 | 과학기술정보통신부, 한국지능정보사회진흥원(NIA), 빅데이터 ICT 센터 |
| 데이터 | 대회 제공 「연도별 패션 스타일 이미지 및 추천 데이터」 (AI-Hub 어노테이션 포맷) |

### 팀 구성

| 이름 | 담당 |
|---|---|
| 정성령 (본인) | ML 엔지니어링·모델링<br>랭커 미션의 추천 방식 전환, 특징 설계, 모델 비교·튜닝 |
| 신\*진, 한\*범, 한\*별, 황\*정 | 팀원 (팀 BuildUp, 상명대학교 지능데이터융합학부) |

---

## 2. 미션별 풀이

- [목차로 돌아가기](#목차)

미션 3-2까지는 이미지 정보만 쓰고, 랭커 미션에서는 같은 선호 예측 문제에 응답자의 설문 정보를 더합니다.

| 미션 | 과제와 방법 | 결과 |
|:---:|---|---|
| 1-1 | **이미지ID 수 기준 성별·스타일 통계**<br>파일명 `{W/T}_{이미지ID}_{시대}_{스타일}_{성별}.jpg`<br>`_` 기준으로 나눠 집계 | 통계표 (xlsx) |
| 1-2 | **ResNet-18로 성별·스타일 31개 클래스 분류**<br>YOLOv8m-seg로 사람을 찾아 가운데 인물 기준으로 크롭<br>무작위 초기화(He)한 ResNet-18을 100 epoch 학습<br>Adam(lr 5e-4), ReduceLROnPlateau | 검증 정확도 **65.79%**<br>(53 epoch) |
| 2-1 | **설문ID 수 기준 성별·스타일 통계**<br>중복 이미지ID 4건을 지우고, 이미지와 ID가 일치하는 라벨만 사용<br>라벨 JSON: training 211,345 → 20,281개, validation 36,382 → 4,258개 | 통계표 (xlsx) |
| 2-2 | **응답자 100명의 스타일 선호 정보표**<br>`user>R_id`(응답자ID)와 `item>survey>Q5`(선호 여부)로<br>응답자별 선호·비선호 이미지 정리 | 선호 정보표<br>(xlsx·json) |
| 3-1 | **user-based · item-based 협업 필터링 비교**<br>예시 행렬로 코사인 유사도를 계산하고 장단점 정리 | 노트북 설명 |
| 3-2 | **item-based filtering 구현 (image2image)**<br>1-2 모델의 512차원 특징 벡터 사용<br>검증 이미지와 학습 선호·비선호 이미지의 코사인 유사도 계산<br>가장 가까운 쪽으로 선호 여부 예측 | Top-1 **84.09%** |
| 랭커 | **설문 정보를 더해 성능 높이기**<br>설문 응답 벡터화 → 휴리스틱 → ML·DL 7종 비교 → 상위 3개 Grid Search | Top-1 **92.18%** |

---

## 3. 랭커 미션 상세

- [목차로 돌아가기](#목차)

랭커 미션은 이미지 간 유사도 외의 정보로 미션 3-2의 선호 예측 성능을 높이는 문제입니다.
설문 응답을 특징 벡터로 바꾸고, 응답자마다 분류기를 따로 학습했습니다.

### 처리 단계

| 단계 | 처리 | 결과 |
|---|---|---|
| 벡터화 | 설문 문항 Q412–Q414, Q4201–Q4216을 이진화해 19차원 벡터 생성<br>이미지 정보(시대·스타일·성별) 3개를 더한 22차원 벡터도 생성 | 19·22차원 벡터 |
| 방식 검토 | 응답자 × 이미지 행렬의 채워진 칸 4,895 / 448,200개 (희소도 약 0.99)<br>item-based filtering에 맞지 않는 데이터라고 판단<br>설문 특징을 쓰는 content-based 방식으로 전환 | content-based 전환 |
| 휴리스틱 | 설문 벡터 간 코사인 유사도로 선호 여부 예측<br>22차원이 더 높아 이후 단계는 22차원 벡터 사용 | 19차원 87.64%<br>22차원 88.73% |
| 분류기 비교 | 응답자마다 학습(Training) 선호·비선호 벡터로 분류기 학습<br>그 응답자의 검증(Validation) 이미지 선호 여부 예측<br>ML·DL 모델 7종 비교 | 최고 91.45%<br>(RandomForest) |
| 튜닝 | 상위 3개 모델을 Grid Search로 튜닝<br>(RandomForest, GradientBoosting, XGBoost) | **GradientBoosting**<br>**92.18%** |

### 모델 비교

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

### 최종 모델

```python
GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.15,
                           min_samples_split=2, min_samples_leaf=2,
                           subsample=0.7, max_features='sqrt', random_state=2024)
```

---

## 4. 담당 역할

- [목차로 돌아가기](#목차)

팀에서 ML 엔지니어링·모델링을 맡아, 랭커 미션의 방향 전환부터 최종 모델 선택까지 담당했습니다.

| 작업 | 내용 |
|---|---|
| 추천 방식 전환 | 응답자 × 이미지 행렬의 희소도가 0.99인 것을 확인했습니다.<br>item-based 협업 필터링 대신, 설문 특징을 쓰는 content-based 방식으로 바꿨습니다. |
| 특징 설계 | 설문 JSON에서 22차원 특징 벡터를 만들었습니다.<br>이후 비교한 분류 모델 7종과 Grid Search가 모두 이 벡터를 입력으로 씁니다. |
| 모델 비교·튜닝 | ML·DL 모델 7종을 비교하고 상위 3개를 Grid Search로 튜닝했습니다.<br>GradientBoosting의 Top-1 정확도를 **90.36%에서 92.18%로** 높였습니다. |

---

## 5. 기술 스택

- [목차로 돌아가기](#목차)

| 분류 | 기술 | 용도 |
|---|---|---|
| 언어·환경 | Python, Google Colab, Google Drive | 노트북 실행, 데이터·가중치 보관 |
| 전처리 | Ultralytics YOLOv8 (`yolov8m-seg`)<br>OpenCV | 인물 탐지·크롭 |
| 데이터 처리 | pandas, openpyxl | 라벨 집계, 통계표·선호 정보표 저장 |
| 이미지 분류 | PyTorch, torchvision<br>ResNet-18 (사전학습 없음) | 31개 클래스 분류, 512차원 특징 추출 |
| 추천·분류 | scikit-learn, XGBoost<br>TensorFlow/Keras | 코사인 유사도, 응답자별 분류기 7종 비교 |
| 시각화 | Matplotlib | 학습 이미지·예측 결과 확인 |

---

## 6. 프로젝트 구조

- [목차로 돌아가기](#목차)

```
data-creator-camp-2024-ranker/
├── notebooks/
│   ├── Mission1_BuildUp.ipynb          # 미션 1: 성별·스타일 통계, YOLOv8 전처리, ResNet-18 분류
│   ├── Mission2_BuildUp.ipynb          # 미션 2: 중복 제거, 유효 라벨 필터링, 스타일 선호 정보표
│   ├── Mission3_Ranker_BuildUp.ipynb   # 미션 3 + 랭커: 협업 필터링, 설문 벡터, ML·DL 비교
│   └── experiments/                    # 최종 제출 전 실험 기록
│       ├── 241030_FINAL11_newdata.ipynb   # 미션 1-2 시드 고정 50 epoch 실험 (검증 63.37%)
│       └── extra_file_num_check.ipynb     # 폴더별 이미지 수·중복 확인, 클래스 가중치 실험 (일부 셀 오류 출력 포함)
├── docs/images/overview.svg            # README 미션 흐름 그림
├── .gitignore
└── README.md
```

---

## 7. 실행 방법

- [목차로 돌아가기](#목차)

> 대회 데이터와 학습 가중치는 저장소에 없습니다. 대회 측이 제공한 「연도별 패션 스타일 이미지 및 추천 데이터」(AI-Hub 어노테이션 포맷)는 재배포하지 않습니다.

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
4. `Mission1_BuildUp.ipynb`에는 import 셀이 없습니다. 맨 앞에 아래 셀을 추가한 뒤 실행합니다(최종 제출본의 import 목록 기준).

<details>
<summary>미션 1 노트북 맨 앞에 추가할 import 셀</summary>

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

</details>

---

## 8. 성과

- [목차로 돌아가기](#목차)

| 항목 | 결과 |
|---|---|
| 수상 | 2024 데이터 크리에이터 캠프 대학부 **우수상** (한국지능정보사회진흥원 원장상) |
| 참가 규모 | 학과 공지 기준 약 1,000명 |
| 미션 1-2 | 성별·스타일 31개 클래스 분류 검증 정확도 65.79% |
| 미션 3-2 | 이미지 유사도만 쓴 item-based filtering Top-1 84.09% |
| 랭커 미션 | 설문 정보를 더한 GradientBoosting Top-1 92.18% (1014/1100) |
