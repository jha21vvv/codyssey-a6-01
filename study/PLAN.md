# 📐 프로젝트 설계 계획서 (PLAN.md)

> **프로젝트명**: Codyssey A6-01 — NumPy 기반 미니 딥러닝 프레임워크(AutoGrad) 구현, 기울기 검증(Gradient Checking) 및 가중치 초기화(Initialization) 실험  
> **개발 환경**: Python 3.10+ (실행 환경: Python 3.11.5), NumPy 1.26+, Matplotlib 3.7+  
> **핵심 제약**: 딥러닝 연산/레이어/옵티마이저/데이터 로더 모두 **순수 NumPy + Python 표준 라이브러리만 사용** (PyTorch/TensorFlow/torch.utils.data 사용 금지)

---

## 1. 미션 요구사항 분해

| 영역 | 요구사항 | 성공 판정 기준 | 구현 대상 |
| :--- | :--- | :--- | :--- |
| **1. 텐서 & 자동 미분** | `Tensor(data, grad, _backward)`, `backward()` 연쇄 법칙, 사칙연산(`+`, `-`, `*`, `/`), 행렬 곱(`@`), 브로드캐스팅 역전파 | 계산 그래프 동적 생성 및 다중 분기 누적 기울기 정확 전파 | `src/tensor.py`, `src/autograd.py` |
| **2. 무결성 검증** | 중앙 차분 수치 미분 `[f(x+ε)-f(x-ε)]/(2ε)` (`ε=1e-5`) vs 해석적 기울기 상대 오차 비교 | 모든 레이어 및 연산 상대 오차 `< 1e-7` | `src/grad_check.py`, `gradient_check.py` |
| **3. 레이어 & 초기화** | `Linear`, `ReLU`, `Sigmoid`, `Softmax` + `Sequential`, `MSELoss`, `CrossEntropyLoss` / 초기화 4종(`zero`, `random`, `he`, `xavier`) | 4종 초기화 모두 구현, 필수 비교 3종(Zero/Random/He) + 선택(Xavier) | `src/layer.py` |
| **4. 옵티마이저** | `SGD` (모멘텀 지원) 및 `Adam` (1차/2차 모멘트 + 편향 보정) | XOR·MNIST 정상 수렴 | `src/optimizer.py` |
| **5. 데이터 파이프라인** | 커스텀 `DataLoader` (셔플/배치) + XOR 데이터 생성 + MNIST UBYTE 바이너리 직접 파싱(`gzip`/`struct`/`urllib`) | 외부 ML 로더 미사용, NumPy 배열 반환 | `src/data.py` |
| **6. 학습 및 실험** | XOR 학습, 초기화 비교(Zero vs Random vs He vs Xavier), MNIST 1 Epoch 분류 | Zero Init 50 Epoch Loss 감소 없음 / He Init XOR 100 Epoch 내 Loss < 0.1 또는 정확도 ≥ 95% / MNIST 1 Epoch 정확도 ≥ 80% | `train_xor.py`, `experiment_init.py`, `train_mnist.py`, `figures/*.png` |
| **7. 문서·시각화·검증** | README, 검증/실험 리포트, Matplotlib 아키텍처 다이어그램, 평가자 원클릭 검증 러너, NotebookLM 통합, 2단 주석, 학습 가이드 | 루트에는 `README.md`만 배치, 나머지 `.md`는 `study/` 폴더, 상대경로 이미지 임베딩 | `README.md`, `study/*.md`, `diagrams/*.png`, `scripts/*.py` |

---

## 2. 디렉터리 및 모듈 아키텍처 (SRP 설계)

```text
codyssey-a6-01/
├── README.md                              # 프로젝트 개요, 설치/실행, 사용 예시, 평가자 검증 가이드
├── .gitignore                             # 캐시 및 대용량 데이터셋 제외
├── gradient_check.py                      # [실행] 모든 연산·레이어 Gradient Checking 스크립트
├── train_xor.py                           # [실행] XOR 문제 학습 및 검증 스크립트
├── train_mnist.py                         # [실행] MNIST 1 Epoch 분류 학습 스크립트
├── experiment_init.py                     # [실행] Zero vs Random vs He (+Xavier) 초기화 실험 & figures/ 생성
├── NOTEBOOKLM_FULL_SOURCE.txt             # [산출물] NotebookLM용 순수 구현 소스 코드 단일 텍스트
├── src/
│   ├── __init__.py                        # 공개 API 익스포트
│   ├── autograd.py                        # 위상 정렬(Topological Sort) 역전파 엔진 및 unbroadcast 유틸
│   ├── tensor.py                          # Tensor 클래스 및 미분 가능한 기본/행렬/집계/활성화 연산
│   ├── layer.py                           # Module, Linear, ReLU, Sigmoid, Softmax, Sequential, Loss, Init 4종
│   ├── optimizer.py                       # Optimizer, SGD, Adam
│   ├── grad_check.py                      # 중앙 차분 수치 미분 & 상대 오차 검증기
│   └── data.py                            # 커스텀 DataLoader, XOR 생성기, MNIST UBYTE 파서/다운로더
├── tests/
│   ├── test_tensor_autograd.py            # Tensor 연산, 브로드캐스팅, 계산 그래프, 엣지 케이스 단위 테스트
│   ├── test_layers_optimizers.py          # 레이어, 초기화 4종, 손실함수, SGD/Adam, Gradient Check 테스트
│   └── test_data_pipeline.py              # DataLoader, XOR, Mock 기반 MNIST UBYTE 파싱/다운로드 테스트
├── scripts/
│   ├── generate_diagrams_matplotlib.py    # Matplotlib 고해상도 아키텍처 다이어그램(diagrams/*.png) 생성
│   ├── verify_requirements.py             # 평가자용 원클릭 전 요구사항 시각적/JSON 검증 러너
│   └── build_notebooklm_source.py         # NOTEBOOKLM_FULL_SOURCE.txt 자동 빌더
├── diagrams/                              # 아키텍처·원리 해설 다이어그램 PNG (5종)
├── figures/                               # 초기화 비교 및 MNIST 학습 결과 그래프 PNG
├── data/mnist/                            # MNIST 원본 UBYTE .gz 파일 4종
└── study/                                 # README.md를 제외한 모든 마크다운 학습/설계/리포트 문서
    ├── PLAN.md
    ├── 스터디.md
    ├── REPORT.md
    ├── NOTEBOOKLM_GUIDE.md
    ├── 핵심_코드_스터디.md
    ├── 3개월차_주니어_완전정복_가이드.md
    ├── 코디세이 a6-01.md
    └── PROJECT_WORKFLOW_PROMPT_TEMPLATE.md
```

---

## 3. 핵심 설계 결정 및 예외 처리 규격

### 3.1 수치 안정성 및 정밀도
- **float64 기본 정밀도**: Gradient Checking 시 `ε = 1e-5`에서 오차 `< 1e-7`을 안정적으로 달성하기 위해 `Tensor` 내부 배열은 `np.float64`를 기본으로 사용합니다.
- **Sigmoid 오버플로 방어**: `x >= 0`과 `x < 0` 구간을 분기 계산(또는 안전한 클리핑)하여 `exp(-x)`의 `RuntimeWarning: overflow`를 방지합니다.
- **Softmax / CrossEntropy 수치 안정성**: `x - max(x, axis=-1, keepdims=True)` 트릭과 Log-Sum-Exp를 적용해 `exp` 폭주 및 `log(0)`에 의한 `NaN`을 원천 차단합니다.
- **나눗셈 및 상대 오차 Zero-Division 방어**: 상대 오차 분모에 안정 상수 `1e-12`를 더해 `0 / 0`을 방지합니다.

### 3.2 브로드캐스팅 역전파 (`unbroadcast`)
- 순전파에서 `(N, D) + (1, D)` 또는 `(N, D) + (D,)`처럼 차원이 확장된 경우, 역전파 기울기는 확장된 축을 따라 합산(`np.sum(..., axis=...)`)하여 원래 텐서 `shape`로 정확히 축소합니다.

### 3.3 예외 처리 규격
- `Linear`: `in_features <= 0`, `out_features <= 0`, 지원하지 않는 `init` 이름 입력 시 명확한 `ValueError` 발생.
- `Tensor.backward()`: 스칼라가 아닌 텐서에서 인자 없이 호출 시 `grad`를 `ones_like(data)`로 초기화하거나 명시적 `grad` 검증(`shape` 불일치 시 `ValueError`).
- `DataLoader`: `batch_size <= 0` 또는 `len(X) != len(y)` 또는 빈 데이터셋 입력 시 `ValueError` 발생.
- `MNIST UBYTE Parser`: 매직 넘버(`2051`, `2049`) 불일치 또는 파일 손상 시 `ValueError` 발생.
- Windows 콘솔 UTF-8 방어: CLI 진입점에서 `sys.stdout.reconfigure(encoding="utf-8")` 안전 호출.

---

## 4. 단계별 마일스톤

1. **Step 1 (완료)**: 디렉터리 정비, `study/PLAN.md` 및 `.gitignore` 작성.
2. **Step 2**: `src/` 핵심 6개 모듈 및 실행 스크립트 4종 구현.
3. **Step 3**: `gradient_check.py`, `experiment_init.py`, `train_xor.py`, `train_mnist.py` 실제 실행 및 `figures/*.png` 생성.
4. **Step 4**: `tests/` 초고속 Mock 포함 단위 테스트 작성 및 100% 통과 확인.
5. **Step 5**: `scripts/generate_diagrams_matplotlib.py`로 `diagrams/*.png` 5종 생성.
6. **Step 6**: `scripts/verify_requirements.py`, `study/REPORT.md`, `README.md` 완성.
7. **Step 7**: `src/*.py` 전 라인 `[1차]`/`[2차]` 2단 주석 추가 및 `scripts/build_notebooklm_source.py`로 `NOTEBOOKLM_FULL_SOURCE.txt` 생성 + `study/NOTEBOOKLM_GUIDE.md` 작성.
8. **Step 8**: `study/스터디.md`, `study/핵심_코드_스터디.md`, `study/3개월차_주니어_완전정복_가이드.md` 작성.
9. **Step 9**: 전 테스트, 전 스크립트, 상대경로 이미지 링크, 루트 `.md` 배치 규칙 최종 감사.
