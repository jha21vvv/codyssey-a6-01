# 📊 종합 엔지니어링 & 검증·실험 리포트 (REPORT.md)

> **프로젝트**: Codyssey A6-01 — NumPy 기반 미니 딥러닝 프레임워크(AutoGrad), 기울기 검증 및 가중치 초기화 실험  
> **작성 기준**: 실제 실행 로그, 자동화 단위 테스트, 수치 미분 검증 및 실험 실측 수치 기반

---

## 1. 핵심 요약 (Executive Summary)

본 프로젝트는 PyTorch/TensorFlow 없이 **순수 NumPy와 Python 표준 라이브러리만**으로 동적 계산 그래프 기반 자동 미분(Reverse-Mode AutoGrad) 엔진, 신경망 레이어, 4종 가중치 초기화, `SGD`/`Adam` 옵티마이저, 커스텀 `DataLoader`, 원시 MNIST UBYTE 파서를 구현하고 **「구현 → 검증 → 실험」** 3단계로 무결성을 입증했습니다.

| 검증 항목 | 필수 기준 | 실측 결과 | 판정 |
| :--- | :--- | :--- | :---: |
| **Gradient Checking** | 모든 레이어 상대 오차 `< 1e-7` | 최대 상대 오차 **`3.361e-10`** (7개 스위트 / 19개 파라미터 전원 통과) | **PASS** |
| **Zero Init 실패 재현** | 50 Epoch 후 Loss 감소 없음 | Ep1 `0.250000` → Ep50 `0.250000` → Ep100 `0.250000` (대칭성 고착 재현) | **PASS** |
| **XOR 문제 (He Init)** | 100 Epoch 내 Loss `< 0.1` 또는 정확도 ≥ `95%` | Ep40에 100% 도달, Ep100 Loss **`0.000310`** / 정확도 **`100.0%`** | **PASS** |
| **MNIST 1-Epoch 분류** | 1 Epoch 정확도 ≥ `80%` | 테스트 정확도 **`95.76%`** (60,000장 학습 / 10,000장 평가, 5.08초) | **PASS** |
| **단위 테스트 자동화** | 통과율 100% (Offline Mock) | **26개 테스트 100% 통과** (`0.222s`, 네트워크 호출 0회) | **PASS** |

---

## 2. 아키텍처 및 자료구조·알고리즘 설계

![전체 아키텍처](../diagrams/01_framework_architecture.png)

### 2.1 핵심 알고리즘 선정 이유 및 복잡도
| 구성 요소 | 채택 알고리즘/자료구조 | 시간/공간 복잡도 | 선정 이유 |
| :--- | :--- | :--- | :--- |
| **계산 그래프 역전파 (`build_topo`)** | **반복형 DFS (Iterative Post-Order DFS)** + `id(node)` 방문 집합 | $O(V + E)$ / $O(V)$ | 재귀(Recursion) 방식은 깊은 그래프에서 Python 기본 재귀 한도(`1000`) 초과(`RecursionError`) 위험이 있으므로 명시적 스택으로 안정성 확보 |
| **브로드캐스팅 역전파 (`unbroadcast`)** | 차원 축 비교 후 `np.sum(axis=...)` | $O(\text{out.size})$ | NumPy 브로드캐스팅은 순전파에서 값을 암묵적으로 복제하므로, 연쇄 법칙에 따라 복제된 축을 합산해야 해석적 기울기가 정확히 일치 |
| **수치 미분 (`numerical_gradient`)** | **중앙 차분(Central Difference)** `[f(x+ε)-f(x-ε)]/(2ε)` | $O(P \cdot C_{\text{fwd}})$ | 전방 차분 $O(\varepsilon)$ 대비 절단 오차가 $O(\varepsilon^2)$로 10만 배 이상 정밀하여 `ε=1e-5`에서 `1e-10`급 검증 가능 |
| **CrossEntropyLoss** | **Log-Sum-Exp 트릭** (`x - max(x)`) + 해석적 결합 미분 `(probs - one_hot) / N` | $O(N \cdot C)$ | `exp(logit)` 오버플로 및 `log(0)` NaN 원천 차단, Softmax 야코비안 행렬 곱 대신 간결한 $O(NC)$ 역전파 |
| **MNIST 로더 (`parse_idx_*`)** | `gzip.open` + `struct.unpack(">IIII")` + `np.frombuffer` | $O(N \cdot H \cdot W)$ | 외부 라이브러리 금지 제약 준수, Python 루프 없이 C-레벨 버퍼 직독으로 60,000장을 0.3초 이내 파싱 |

---

## 3. 검증 리포트 (Verification Report — Gradient Checking)

`python gradient_check.py` 실행 결과, 모든 기본 연산·브로드캐스팅·레이어(`Linear`, `ReLU`, `Sigmoid`, `Softmax`)·손실함수(`MSELoss`, `CrossEntropyLoss`)·다층 퍼셉트론(MLP)의 상대 오차가 기준치 `1e-7`보다 **약 300배~10,000배 더 정밀한 `1e-10 ~ 1e-12` 수준**으로 일치했습니다.

```text
========================================================================
  Gradient Checking Verification Report (eps=1e-5, tolerance=1e-7)
========================================================================

[PASS] Arithmetic & Broadcasting (+,-,*,/,**) (max_err=2.589e-11)
   - a                        shape=[3, 4]     rel_err=2.589e-11 [OK]
   - b                        shape=[1, 4]     rel_err=9.024e-12 [OK]
   - c                        shape=[3, 1]     rel_err=9.633e-12 [OK]

[PASS] Linear + MSELoss (max_err=1.987e-11)
   - input                    shape=[4, 5]     rel_err=1.987e-11 [OK]
   - linear.weight            shape=[5, 3]     rel_err=1.163e-11 [OK]
   - linear.bias              shape=[1, 3]     rel_err=9.246e-12 [OK]

[PASS] ReLU Layer (max_err=1.069e-11)
   - input                    shape=[4, 5]     rel_err=1.069e-11 [OK]

[PASS] Sigmoid Layer (max_err=2.788e-11)
   - input                    shape=[4, 5]     rel_err=2.788e-11 [OK]

[PASS] Softmax Layer (max_err=1.516e-11)
   - input                    shape=[4, 5]     rel_err=1.516e-11 [OK]

[PASS] 2-Layer MLP (Linear+Sigmoid+Linear+CE) (max_err=3.361e-10)
   - input                    shape=[5, 4]     rel_err=3.361e-10 [OK]
   - mlp.0.weight             shape=[4, 6]     rel_err=1.322e-10 [OK]
   - mlp.0.bias               shape=[1, 6]     rel_err=2.854e-10 [OK]
   - mlp.2.weight             shape=[6, 3]     rel_err=1.499e-10 [OK]
   - mlp.2.bias               shape=[1, 3]     rel_err=3.926e-11 [OK]

[PASS] 2-Layer ReLU MLP (Linear+ReLU+Linear+CE) (max_err=4.242e-11)
   - input                    shape=[4, 3]     rel_err=2.484e-11 [OK]
   - relu_mlp.0.weight        shape=[3, 4]     rel_err=3.807e-11 [OK]
   - relu_mlp.0.bias          shape=[1, 4]     rel_err=2.434e-11 [OK]
   - relu_mlp.2.weight        shape=[4, 2]     rel_err=1.373e-11 [OK]
   - relu_mlp.2.bias          shape=[1, 2]     rel_err=4.242e-11 [OK]

========================================================================
  OVERALL RESULT: ALL PASSED (< 1e-7)
========================================================================
```

---

## 4. 실험 리포트 (Experiment Report)

### 4.1 가중치 초기화 비교 실험 (Zero vs Random vs He + Xavier)

동일한 2층 신경망(`Linear(2, 16) → ReLU → Linear(16, 1) → Sigmoid`), 동일한 옵티마이저(`Adam(lr=0.05)`), 동일한 시드(`seed=42`) 환경에서 초기화 전략만 변경하여 100 Epoch 학습했습니다.

![초기화 비교 그래프](../figures/init_comparison_xor.png)

| 초기화 전략 | 수식 | Epoch 1 Loss | Epoch 50 Loss | Epoch 100 Loss | 최종 정확도 | 분석 요약 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Zero Init** | $W = 0$ | `0.250000` | `0.250000` | `0.250000` | `50.0%` | **완전 학습 실패 (대칭성 문제)**: 모든 뉴런 출력이 0, `ReLU(0)=0`으로 기울기 소멸 및 대칭 고착 |
| **Random Init** | $W \sim \mathcal{N}(0, 1)$ | `0.412644` | `0.042734` | `0.005242` | `100.0%` | 초기 분산이 과도해 시작 손실(`0.4126`)이 높고 초기 수렴이 느림 (깊은 망에서는 폭주 위험) |
| **He Init** | $W \sim \mathcal{N}(0, \sqrt{2/n_{\text{in}}})$ | `0.283654` | `0.009060` | **`0.000310`** | **`100.0%`** | **최적 성능**: ReLU의 음수 절반 차단(분산 1/2 감소)을 분자 `2`로 정확히 보정하여 가장 빠르고 낮게 수렴 |
| **Xavier Init** | $W \sim \mathcal{N}(0, \sqrt{2/(n_{\text{in}}+n_{\text{out}})})$ | `0.253857` | `0.010582` | `0.001712` | `100.0%` | Sigmoid/Tanh에 최적이나 얕은 망에서는 안정적으로 수렴 (깊은 ReLU 망에서는 분산이 서서히 감소) |

### 4.2 깊은 신경망(6층 ReLU)에서의 신호 분산 전파 분석

![초기화 분산 비교](../diagrams/04_weight_init_variance.png)

- **Zero**: 1층부터 출력 표준편차가 `0`으로 붕괴.
- **Random $\mathcal{N}(0, 1)$**: 층을 지날수록 표준편차가 기하급수적으로 **폭주(Exploding)**하여 `NaN` 위험.
- **Xavier**: ReLU가 절반을 0으로 만들면서 층이 깊어질수록 표준편차가 서서히 **소실(Vanishing)**.
- **He**: 6층 끝까지 표준편차가 `~1.0` 부근에서 안정적으로 유지됨을 수치적으로 입증.

### 4.3 MNIST 1-Epoch 분류 검증

`train_mnist.py`로 원본 UBYTE 60,000장 학습 및 10,000장 테스트를 수행한 결과(`Linear(784, 128, init='he') → ReLU → Linear(128, 10, init='he')`, `Adam(lr=0.003)`, `batch_size=128`):

![MNIST 학습 곡선](../figures/mnist_training_curve.png)

- **Step 1**: 테스트 정확도 `37.25%`, 초기 Loss `2.3931`
- **Step 100**: 테스트 정확도 `92.07%` (이미 목표 80% 돌파)
- **Step 469 (1 Epoch 완료)**: 테스트 정확도 **`95.76%`**, 최종 Loss `0.1911`, 소요 시간 **`5.08초`**

---

## 5. 단위 테스트 자동화 벤치마크

`python -m unittest discover -s tests -v` 실행 결과:
- **총 테스트 수**: 26개 (`test_tensor_autograd.py` 11개 + `test_layers_optimizers.py` 8개 + `test_data_pipeline.py` 7개)
- **통과율**: **100% (26/26 OK, 0 failures, 0 errors)**
- **소요 시간**: **0.222초** (외부 네트워크 호출 0회 — `unittest.mock.patch`로 `urllib.request.urlretrieve` 및 임시 gzip IDX 파일 가상화)

---

## 6. 발견된 엣지 케이스 및 방어 엔지니어링 내역

| # | 엣지 케이스 / 잠재적 버그 | 해결 내역 | 검증 위치 |
| :---: | :--- | :--- | :--- |
| **1** | **Sigmoid 극단값 오버플로** (`exp(-(-1000))` → `inf`/`NaN`) | `x >= 0`과 `x < 0` 마스크 분기 계산으로 양수/음수 모두 음수 지수만 계산 | `src/tensor.py`, `test_sigmoid_and_softmax_numerical_stability` |
| **2** | **Softmax & CrossEntropy 지수 폭주** (`exp(1000)`) | 행별 최댓값 차감(`x - max(x)`) + Log-Sum-Exp 공식 적용 | `src/tensor.py`, `src/layer.py` |
| **3** | **브로드캐스팅 역전파 shape 불일치** (`(N, D) + (D,)` 등) | `unbroadcast()`에서 선행 축 합산 + 크기 1 축 `keepdims=True` 합산 후 `reshape` | `src/autograd.py`, `test_broadcasting_unbroadcast_gradients` |
| **4** | **다중 분기 그래프 기울기 덮어쓰기** (`y = x * x + 2 * x`) | 모든 `_backward()`에서 `=` 대신 `grad = grad + ...` 누적 연산 강제 | `src/tensor.py`, `test_shared_node_gradient_accumulation` |
| **5** | **ReLU 꺾임점(`x = 0`)에서의 수치 미분 불일치** | `gradient_check.py`에서 `ReLU` 테스트 입력을 `|x| >= 0.3`으로 생성해 미분 가능 구간에서 정밀 검증 | `gradient_check.py` |
| **6** | **Windows 콘솔 한글 인코딩(`cp949`) 깨짐** | 모든 CLI 진입점에 `sys.stdout.reconfigure(encoding="utf-8")` 안전 방어 적용 | 전 실행 스크립트 |
| **7** | **Matplotlib 로그 축 유니코드 마이너스(`U+2212`) 경고** | `FuncFormatter(lambda val, _: f"{val:g}")` 적용으로 경고 0건 및 가독성 향상 | `scripts/generate_diagrams_matplotlib.py` |
| **8** | **손상된 MNIST UBYTE 파일 로드** | 매직 넘버(`2051`/`2049`) 및 페이로드 바이트 길이 엄격 검증 후 `ValueError` 발생 | `src/data.py`, `test_corrupted_idx_magic_raises` |
| **9** | **GitHub 마크다운 이미지 깨짐 방지** | 절대경로(`file:///...`) 전면 금지, 모든 문서에 저장소 상대경로(`diagrams/*.png`, `../diagrams/*.png`) 강제 | `README.md`, `study/*.md` |
