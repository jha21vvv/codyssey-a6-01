# 🧠 Codyssey A6-01: Pure NumPy Mini Deep Learning Framework (AutoGrad)

> **구현 → 검증 → 실험** 3단계로 완성한 순수 NumPy 기반 자동 미분(AutoGrad) 엔진, 기울기 검증(Gradient Checking), 가중치 초기화(Zero / Random / He / Xavier) 비교 실험 및 MNIST 분류 프레임워크입니다.

---

## 📌 1. 프레임워크 구조

![프레임워크 전체 아키텍처](diagrams/01_framework_architecture.png)

```text
codyssey-a6-01/
├── README.md                              # 프로젝트 개요, 설치·실행, 사용 예시, 평가자 검증 가이드
├── gradient_check.py                      # 모든 연산·레이어 Gradient Checking 실행 스크립트 (< 1e-7)
├── train_xor.py                           # XOR 문제 학습 및 검증 스크립트 (He Init + Adam)
├── experiment_init.py                     # Zero vs Random vs He (+Xavier) 초기화 비교 실험 & 그래프 생성
├── train_mnist.py                         # MNIST 원본 UBYTE 파싱 + 1-Epoch 분류 학습 스크립트
├── NOTEBOOKLM_FULL_SOURCE.txt             # Google NotebookLM 업로드용 순수 소스코드(2단 주석 포함) 통합본
├── src/
│   ├── autograd.py                        # 반복형 DFS 위상 정렬 역전파 엔진 & unbroadcast 유틸
│   ├── tensor.py                          # Tensor 클래스 및 미분 가능한 사칙/행렬/집계/활성화 연산
│   ├── layer.py                           # Linear, ReLU, Sigmoid, Softmax, Sequential, MSE/CE Loss, Init 4종
│   ├── optimizer.py                       # SGD (+Momentum), Adam (Bias Correction)
│   ├── grad_check.py                      # 중앙 차분 수치 미분(ε=1e-5) & 상대 오차 검증기
│   └── data.py                            # 커스텀 DataLoader, XOR 생성기, MNIST UBYTE 파서/다운로더
├── tests/                                 # 초고속 Offline Mock 단위 테스트 (26개, 100% 통과)
├── scripts/
│   ├── verify_requirements.py             # 평가자용 원클릭 전 요구사항 시각적/JSON 검증 러너
│   ├── generate_diagrams_matplotlib.py    # Matplotlib 아키텍처 다이어그램(diagrams/*.png) 생성기
│   └── build_notebooklm_source.py         # NOTEBOOKLM_FULL_SOURCE.txt 자동 빌더
├── diagrams/                              # 고해상도 아키텍처·원리 해설 다이어그램 PNG (5종)
├── figures/                               # 초기화 비교 및 MNIST 학습 결과 그래프 PNG (2종)
└── study/                                 # 설계서(PLAN), 종합 리포트(REPORT), 스터디·주니어 완전정복 가이드
```

---

## ⚙️ 2. 설치 및 실행 방법

### 환경 요구 사항
- **Python 3.10+** (검증 환경: Python 3.11.5)
- **필수 패키지**: `numpy`, `matplotlib` (PyTorch / TensorFlow 미사용)

```bash
pip install numpy matplotlib
```

### 주요 실행 명령어
```bash
# 1. 기울기 검증 (모든 레이어 상대 오차 < 1e-7 검증)
python gradient_check.py

# 2. XOR 문제 학습 (He Init + Adam, 100 Epoch)
python train_xor.py

# 3. 가중치 초기화 비교 실험 (Zero vs Random vs He vs Xavier -> figures/init_comparison_xor.png)
python experiment_init.py

# 4. MNIST 1-Epoch 분류 학습 (원본 UBYTE 자동 다운로드/파싱 -> figures/mnist_training_curve.png)
python train_mnist.py

# 5. 전체 단위 테스트 (Offline Mock, 0.2초대 26개 테스트 100% 통과)
python -m unittest discover -s tests -v
```

---

## 🧩 3. 모듈별 사용 예시

### 3.1 `Tensor` 및 자동 미분 (`src/tensor.py`, `src/autograd.py`)
```python
from src.tensor import Tensor

x = Tensor([[1.0, 2.0], [3.0, 4.0]])
w = Tensor([[0.5], [-1.0]])
b = Tensor([[0.1]])  # 브로드캐스팅 자동 역전파(unbroadcast) 지원

loss = ((x @ w + b) ** 2).mean()
loss.backward()

print("dL/dw:\n", w.grad)
print("dL/db:\n", b.grad)
```

### 3.2 레이어, 초기화 전략 및 옵티마이저 (`src/layer.py`, `src/optimizer.py`)
```python
import numpy as np
from src import Tensor, Sequential, Linear, ReLU, Sigmoid, MSELoss, Adam

model = Sequential(
    Linear(2, 16, init="he", seed=42),     # init: "zero" | "random" | "he" | "xavier"
    ReLU(),
    Linear(16, 1, init="he", seed=43),
    Sigmoid(),
)
criterion = MSELoss()
optimizer = Adam(model.parameters(), lr=0.05)

X = Tensor(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64), requires_grad=False)
y = np.array([[0], [1], [1], [0]], dtype=np.float64)

for _ in range(100):
    loss = criterion(model(X), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### 3.3 기울기 검증 (`src/grad_check.py`)
```python
from src import Tensor, Linear, MSELoss, check_gradients
import numpy as np

x = Tensor(np.random.randn(4, 5))
layer = Linear(5, 3, init="he", seed=1)
y = np.random.randn(4, 3)
mse = MSELoss()

report = check_gradients(
    lambda: mse(layer(x), y),
    [("x", x)] + layer.named_parameters("linear"),
    eps=1e-5,
    tol=1e-7,
)
print("Passed:", report["passed"], "Max Relative Error:", f"{report['max_error']:.3e}")
```

### 3.4 커스텀 `DataLoader` & MNIST UBYTE 파서 (`src/data.py`)
```python
from src.data import DataLoader, load_mnist

X_train, y_train, X_test, y_test = load_mnist(data_dir="data/mnist", auto_download=True)
loader = DataLoader(X_train, y_train, batch_size=128, shuffle=True, seed=42)
for x_batch, y_batch in loader:
    break
print(x_batch.shape, y_batch.shape)  # (128, 784) (128,)
```

---

## 📈 4. 핵심 검증 및 실험 결과

### 초기화 비교 실험 (`Zero` vs `Random` vs `He` + `Xavier`)
![초기화 비교 그래프](figures/init_comparison_xor.png)

- **Zero Init**: 대칭성 문제로 50 Epoch 이후에도 Loss가 `0.250000`에 고착되어 학습 실패 완벽 재현.
- **He Init**: ReLU에 최적화된 분산 보정으로 100 Epoch 내 Loss **`0.000310`**, 정확도 **`100.0%`** 달성.

### MNIST 1-Epoch 분류 결과 (원본 UBYTE 직접 파싱)
![MNIST 학습 곡선](figures/mnist_training_curve.png)

- 순수 NumPy 2층 MLP(`784 → 128 → 10`, He Init + Adam)로 **1 Epoch 만에 테스트 정확도 `95.76%`** 달성 (기준 `80%` 대폭 초과, 소요 시간 ~5초).

---

## 📚 5. 설계·리포트·학습 문서 안내 (`study/`)

저장소 루트에는 `README.md`만 배치하고, 모든 설계·검증·학습 문서는 `study/` 폴더에 체계적으로 정리했습니다.

- [study/PLAN.md](study/PLAN.md) — 요구사항 분해, 모듈 아키텍처, 예외 처리 규격
- [study/REPORT.md](study/REPORT.md) — **검증 리포트(Gradient Checking 로그) + 실험 리포트 + 엣지 케이스 분석**
- [study/스터디.md](study/스터디.md) — 과제 전문 100% 수록, 요구사항 1:1 매핑표, 다이어그램별 3개월 차 해설
- [study/핵심_코드_스터디.md](study/핵심_코드_스터디.md) — 핵심 코드 8선 `[1차-단어분해]` & `[2차-예시/비유]` 학습서
- [study/3개월차_주니어_완전정복_가이드.md](study/3개월차_주니어_완전정복_가이드.md) — 전문용어 선정의·차트 선해독·Q&A 완전해설서 ([인터랙티브 웹 PPT](study/3개월차_주니어_완전정복_가이드_PPT.html))
- [study/NOTEBOOKLM_GUIDE.md](study/NOTEBOOKLM_GUIDE.md) — Google NotebookLM 팟캐스트 학습 가이드 및 업로드 소스 목록

---

## ✅ 6. 평가자용 원클릭 시각적 검증 러너 (`scripts/verify_requirements.py`)

평가자는 아래 명령어 한 줄로 **Gradient Checking, Zero Init 실패 재현, XOR 수렴, MNIST 1-Epoch 분류, 26개 단위 테스트, 산출물·문서 규칙**까지 전 항목을 즉시 검증하고 표 + JSON 리포트를 확인할 수 있습니다.

```bash
# 전체 검증 (테이블 + JSON 리포트 출력)
python scripts/verify_requirements.py --json

# MNIST 학습을 생략한 초고속 검증 (~1초)
python scripts/verify_requirements.py --skip-mnist
```

### 실제 실행 출력 예시 (터미널 테이블 + JSON)
```text
==============================================================================================
  CODYSSEY A6-01 — EVALUATOR ONE-CLICK REQUIREMENT VERIFICATION
==============================================================================================
  ID      | Requirement                              | Measured Result                | Status
----------------------------------------------------------------------------------------------
  REQ-01  | Gradient Checking (All Layers < 1e-7)    | max_err=3.361e-10 (7 suites)   | [PASS]
  REQ-02  | Zero Init Symmetry Failure Reproduction  | Ep1=0.2500, Ep50=0.2500        | [PASS]
  REQ-03  | XOR Problem (He Init, 100 Epochs)        | Loss=0.000310, Acc=100.0%      | [PASS]
  REQ-04  | MNIST 1-Epoch Classification (UBYTE)     | Acc=95.76% (5.08s)             | [PASS]
  REQ-05  | Automated Unit Tests (unittest + Mock)   | 26 tests, 0 failures (0.222s)  | [PASS]
  REQ-06  | Figures, Diagrams & Root README Rule     | missing=0, root_md=['README.md'] | [PASS]
----------------------------------------------------------------------------------------------
  FINAL VERDICT: ALL REQUIREMENTS PASSED  (Total elapsed: 6.12s)
==============================================================================================
```

---

## 🎯 7. 평가자용 MNIST 층별(Layer-by-Layer) 순전파 추적 시연 (`scripts/demo_mnist_predict.py`)

평가자가 **MNIST 테스트 이미지 1장(0 ~ 9999번 중 선택)**을 입력하면, 해당 이미지가 **`입력(784) → 1층 Linear(128) → ReLU → 2층 Linear(10) → Softmax`** 각 층을 통과하며 숫자가 어떻게 변환되는지 **층별로 앞 5개 값만 깔끔하게 미리보기**하고 최종 예측 숫자를 출력하는 시연 스크립트입니다. *(최초 1회 학습 후 가중치를 자동 캐싱하므로 2회차부터 0.2초 이내 즉시 실행됩니다.)*

```bash
# 기본 시연 (샘플 #0 = 숫자 '7'을 층별로 추적 + 시각화 PNG 저장)
python scripts/demo_mnist_predict.py --index 0 --save-figure

# 원하는 다른 샘플 번호로 즉시 시연 (0 ~ 9999 사이 임의 숫자)
python scripts/demo_mnist_predict.py --index 42

# 미리보기 개수를 바꾸거나(--top-k), 캐시 없이 새로 학습하려면(--retrain)
python scripts/demo_mnist_predict.py --index 7 --top-k 5 --retrain
```

### 층별 순전파 시각화 (`figures/mnist_demo_predictions.png`)
![MNIST 층별 순전파 시연](figures/mnist_demo_predictions.png)

### 실제 터미널 출력 예시 (`--index 0`)
```text
==========================================================================
  MNIST 샘플 #0 층별(Layer-by-Layer) 순전파 추적 시연 (앞 5개 미리보기)
==========================================================================

[STEP 0] 입력 이미지 (28×28 → Flatten 784개, 0~1 정규화)
    |                            |
    |      .--:.                 |
    |      +#*#%@%%%%%%%%%-      |
    |            . ....:@@:      |
    |                 :@@:       |
    |                -@%.        |
    |               :@%.         |
    |              +@#.          |
    |             %@+            |
    |           -@@-             |
    |          -@@@.             |
    |          :==               |
  - shape           : (1, 784)
  - 앞 5개 픽셀      : [+0.000, +0.000, +0.000, +0.000, +0.000, ... (총 784개)]
  - 글씨 픽셀(앞 5개): [+0.329, +0.725, +0.624, +0.592, +0.235, ... (총 116개)] (활성 픽셀 116/784개)

[STEP 1] 1층 Linear(784 → 128) : x @ W1 + b1
  - shape           : (1, 128)
  - 앞 5개 뉴런 출력 : [+0.658, +1.683, +1.613, +3.280, -0.984, ... (총 128개)]
  - 분포 요약       : 양수 62개 / 음수 66개

[STEP 2] 은닉층 ReLU() : max(0, z)  ← 음수 차단!
  - shape           : (1, 128)
  - 앞 5개 뉴런 출력 : [+0.658, +1.683, +1.613, +3.280, +0.000, ... (총 128개)]
  - 생존 뉴런       : 62 / 128개 활성화 (나머지 0으로 차단)

[STEP 3] 2층 Linear(128 → 10) : 숫자 0~9 원시 점수(Logits)
  - shape           : (1, 10)
  - 앞 5개(0~4번)  : [-3.423, -5.750, +1.475, +3.153, -7.720, ... (총 10개)]
  - 최고점 클래스   : 숫자 7 (점수 +9.646)

[STEP 4] Softmax 확률 변환 (0~100%) & 최종 예측
  - 상위 5개 후보 확률:
      1위) 숫자 7:  99.81% | ######################## ◀ 최종 예측!
      2위) 숫자 3:   0.15% | 
      3위) 숫자 2:   0.03% | 
      4위) 숫자 9:   0.00% | 
      5위) 숫자 5:   0.00% | 

==========================================================================
  FINAL RESULT: 샘플 #0 → 예측 숫자 [7] (99.81%) | 실제 정답 [7] → [CORRECT]
==========================================================================
```
