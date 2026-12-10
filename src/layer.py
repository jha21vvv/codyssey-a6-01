"""Neural network layers, weight initialization strategies, and loss functions."""

# [1차]: 타입 어노테이션 지연 평가를 활성화합니다.
# [2차]: 타입 이름표를 나중에 해석하도록 미뤄두는 안전 설정입니다.
from __future__ import annotations

# [1차]: 리스트, 옵션, 튜플, 유니온 타입 힌트를 임포트합니다.
# [2차]: 함수 입력과 출력의 자료형을 명확히 알리는 표지판입니다.
from typing import List, Optional, Tuple, Union

# [1차]: 난수 생성 및 수치 배열 연산을 위해 NumPy를 임포트합니다.
# [2차]: 가중치 초기화 주사위와 행렬 계산을 담당하는 공학용 계산기입니다.
import numpy as np

# [1차]: 레이어 간 데이터를 주고받는 Tensor 클래스를 임포트합니다.
# [2차]: 레이어 사이를 흐르는 자동 미분 스마트 상자(Tensor)를 불러옵니다.
from src.tensor import Tensor

# [1차]: 지원하는 4가지 가중치 초기화 전략 이름 상수 튜플입니다.
# [2차]: 메뉴판에 등록된 공식 초기화 옵션 4종(Zero, Random, He, Xavier)입니다.
VALID_INITS = ("zero", "random", "he", "xavier")


# [1차]: 지정된 모드(zero/random/he/xavier)로 (in_features, out_features) 가중치 행렬을 생성합니다.
# [2차]: 신경망 층을 시작할 때 가중치 숫자들을 어떤 규칙으로 뽑아 채울지 결정하는 공장 함수입니다.
def init_weights(
    in_features: int,
    out_features: int,
    mode: str = "he",
    seed: Optional[int] = None,
) -> np.ndarray:
    """Create a weight matrix of shape ``(in_features, out_features)``."""
    # [1차]: 입력·출력 뉴런 수가 양의 정수가 아니면 ValueError를 발생시킵니다.
    # [2차]: 뉴런 개수가 0 이하인 층은 존재할 수 없으므로 즉시 차단합니다.
    if in_features <= 0 or out_features <= 0:
        raise ValueError("in_features and out_features must be positive integers.")

    # [1차]: 모드 문자열을 소문자·공백 제거로 정규화한 뒤 허용 목록에 있는지 검증합니다.
    # [2차]: "He "처럼 대문자나 공백이 섞여도 알아듣되, 메뉴판에 없는 이름은 거절합니다.
    mode_key = mode.lower().strip()
    if mode_key not in VALID_INITS:
        raise ValueError(f"Unsupported init mode '{mode}'. Choose from {VALID_INITS}.")

    # [1차]: 재현 가능한 난수 생성기(default_rng)와 가중치 모양 튜플을 준비합니다.
    # [2차]: 같은 시드면 언제나 똑같은 숫자가 나오는 공정한 주사위를 준비합니다.
    rng = np.random.default_rng(seed)
    shape = (in_features, out_features)

    # [1차]: Zero 초기화 — 모든 가중치를 0.0으로 채웁니다(대칭성 붕괴 실패 실험용).
    # [2차]: 모든 뉴런에 똑같이 0을 나눠주어 모두가 같은 답만 내는 "복제 인간 문제"를 재현합니다.
    if mode_key == "zero":
        return np.zeros(shape, dtype=np.float64)
    # [1차]: Random 초기화 — 표준정규분포 N(0, 1)에서 가중치를 샘플링합니다.
    # [2차]: 층 크기를 고려하지 않고 무작위로 표준정규분포 숫자를 뽑아 넣습니다.
    if mode_key == "random":
        return rng.standard_normal(shape).astype(np.float64)
    # [1차]: He 초기화 — ReLU용 N(0, sqrt(2 / n_in)) 분포에서 샘플링합니다.
    # [2차]: ReLU가 음수 절반을 0으로 꺼버리는 손실을 분자 2로 정확히 보정해 신호 크기를 일정하게 유지합니다.
    if mode_key == "he":
        std = np.sqrt(2.0 / in_features)
        return rng.normal(0.0, std, size=shape).astype(np.float64)
    # [1차]: Xavier 초기화 — Sigmoid/Tanh용 N(0, sqrt(2 / (n_in + n_out))) 분포에서 샘플링합니다.
    # [2차]: 입력과 출력 뉴런 수의 평균에 맞춰 보폭을 조절해 Sigmoid 포화를 방지합니다.
    if mode_key == "xavier":
        std = np.sqrt(2.0 / (in_features + out_features))
        return rng.normal(0.0, std, size=shape).astype(np.float64)

    raise ValueError(f"Unhandled init mode: {mode_key}")


# [1차]: 모든 신경망 레이어와 컨테이너가 상속하는 공통 기반 클래스입니다.
# [2차]: 어떤 레고 블록(레이어)이든 서로 끼워 맞출 수 있도록 규격을 통일한 기본 설계도입니다.
class Module:
    """Base class for all neural network layers and containers."""

    # [1차]: layer(x)처럼 객체를 함수처럼 호출하면 내부적으로 forward(x)를 실행합니다.
    # [2차]: 블록에 재료를 넣으면 자동으로 정해진 가공(forward)을 수행하도록 연결합니다.
    def __call__(self, *args, **kwargs) -> Tensor:
        return self.forward(*args, **kwargs)

    # [1차]: 각 하위 레이어가 반드시 구현해야 하는 순전파 인터페이스입니다.
    # [2차]: 각 레고 블록이 입력을 어떻게 변환할지 구체적으로 작성하는 자리입니다.
    def forward(self, *args, **kwargs) -> Tensor:
        raise NotImplementedError("Subclasses must implement forward().")

    # [1차]: 학습 가능한 파라미터 Tensor 목록을 반환합니다(기본값은 빈 리스트).
    # [2차]: 활성화 함수처럼 가중치가 없는 블록은 빈 명단을 돌려줍니다.
    def parameters(self) -> List[Tensor]:
        return []

    # [1차]: (파라미터 이름, Tensor) 쌍 목록을 반환해 Gradient Checking 리포트에 활용합니다.
    # [2차]: 각 가중치에 이름표를 붙여 건강검진표에 표시할 수 있게 합니다.
    def named_parameters(self, prefix: str = "") -> List[Tuple[str, Tensor]]:
        return []

    # [1차]: 모듈이 보유한 모든 파라미터의 기울기를 0으로 초기화합니다.
    # [2차]: 블록 안의 모든 가중치 메모장을 한 번에 지웁니다.
    def zero_grad(self) -> None:
        for param in self.parameters():
            param.zero_grad()


# [1차]: 완전 연결 선형 변환(y = x @ W + b)을 수행하는 Linear 레이어입니다.
# [2차]: 입력 특징들에 가중치(W)를 곱하고 편향(b)을 더해 다음 층으로 전달하는 핵심 신경망 블록입니다.
class Linear(Module):
    """Fully connected affine layer: ``y = x @ W + b``."""

    # [1차]: 입출력 차원, 초기화 방식, 편향 사용 여부, 시드를 받아 weight/bias Tensor를 생성합니다.
    # [2차]: 선택한 초기화 규칙으로 가중치 표(W)를 만들고, 편향(b)은 0으로 시작해 등록합니다.
    def __init__(
        self,
        in_features: int,
        out_features: int,
        init: str = "he",
        bias: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.init_mode = init.lower().strip()
        self.use_bias = bias

        w_data = init_weights(in_features, out_features, mode=self.init_mode, seed=seed)
        self.weight = Tensor(w_data, requires_grad=True)
        self.bias: Optional[Tensor] = (
            Tensor(np.zeros((1, out_features), dtype=np.float64), requires_grad=True)
            if bias
            else None
        )

    # [1차]: 입력 텐서 x와 가중치의 행렬 곱 후 편향을 브로드캐스팅 덧셈하여 반환합니다.
    # [2차]: x @ W + b 공식을 실행해 동적 계산 그래프에 자동으로 연결합니다.
    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    # [1차]: weight와 (사용 시) bias를 리스트로 반환합니다.
    # [2차]: 옵티마이저가 업데이트할 이 층의 나사(W, b) 목록을 건네줍니다.
    def parameters(self) -> List[Tensor]:
        params = [self.weight]
        if self.bias is not None:
            params.append(self.bias)
        return params

    # [1차]: 접두사(prefix)를 붙여 "prefix.weight", "prefix.bias" 형태로 반환합니다.
    # [2차]: 몇 번째 층의 가중치인지 헷갈리지 않게 층 번호 이름표를 붙여줍니다.
    def named_parameters(self, prefix: str = "") -> List[Tuple[str, Tensor]]:
        head = f"{prefix}." if prefix else ""
        items = [(f"{head}weight", self.weight)]
        if self.bias is not None:
            items.append((f"{head}bias", self.bias))
        return items


# [1차]: ReLU 활성화 함수를 모듈 형태로 감싼 레이어입니다.
# [2차]: 0 이하의 잡음을 끄고 양수 특징만 살려주는 비선형 필터 블록입니다.
class ReLU(Module):
    """Rectified Linear Unit activation layer."""

    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


# [1차]: Sigmoid 활성화 함수를 모듈 형태로 감싼 레이어입니다.
# [2차]: 출력값을 0~1 사이 확률(예: XOR 이진 분류)로 압축해 주는 블록입니다.
class Sigmoid(Module):
    """Logistic Sigmoid activation layer."""

    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()


# [1차]: Softmax 정규화 연산을 모듈 형태로 감싼 레이어입니다.
# [2차]: 여러 클래스의 점수를 합이 1.0인 확률 분포로 바꿔주는 블록입니다.
class Softmax(Module):
    """Softmax normalization layer along a chosen axis."""

    def __init__(self, axis: int = -1) -> None:
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        return x.softmax(axis=self.axis)


# [1차]: 여러 레이어를 전달받은 순서대로 직렬 실행하는 컨테이너 모듈입니다.
# [2차]: 레고 블록들을 일렬로 조립해 공장 컨베이어 벨트처럼 한 번에 통과시키는 통로입니다.
class Sequential(Module):
    """Sequential container chaining multiple layers in order."""

    def __init__(self, *layers: Module) -> None:
        self.layers: List[Module] = list(layers)

    # [1차]: 입력 텐서를 첫 번째 레이어부터 마지막 레이어까지 순차 통과시킵니다.
    # [2차]: 재료를 컨베이어 벨트 맨 앞에 올리면 끝까지 모든 공정을 거쳐 결과가 나옵니다.
    def forward(self, x: Tensor) -> Tensor:
        out = x
        for layer in self.layers:
            out = layer(out)
        return out

    # [1차]: 포함된 모든 하위 레이어의 파라미터를 하나의 리스트로 수집합니다.
    # [2차]: 공장 안 모든 기계의 가중치 나사를 한 바구니에 모아 옵티마이저에 전달합니다.
    def parameters(self) -> List[Tensor]:
        params: List[Tensor] = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    # [1차]: 각 레이어 인덱스를 접두사로 붙여 전체 모델의 이름-파라미터 목록을 반환합니다.
    # [2차]: 0번 층, 2번 층처럼 주소가 붙은 전체 파라미터 명단을 반환합니다.
    def named_parameters(self, prefix: str = "") -> List[Tuple[str, Tensor]]:
        items: List[Tuple[str, Tensor]] = []
        for idx, layer in enumerate(self.layers):
            layer_prefix = f"{prefix}.{idx}" if prefix else f"layer_{idx}"
            items.extend(layer.named_parameters(prefix=layer_prefix))
        return items


# [1차]: 평균 제곱 오차(MSELoss) 손실 함수 모듈입니다.
# [2차]: 예측값과 정답의 차이를 제곱해 평균 내는 채점표(오차가 클수록 벌점이 커짐)입니다.
class MSELoss(Module):
    """Mean Squared Error loss: ``mean((pred - target)^2)``."""

    def forward(self, pred: Tensor, target: Union[Tensor, np.ndarray]) -> Tensor:
        target_t = target if isinstance(target, Tensor) else Tensor(target, requires_grad=False)
        diff = pred - target_t
        return (diff ** 2).mean()


# [1차]: 원시 로짓(logits)에서 수치적으로 안정적인 Softmax + Cross-Entropy 손실을 계산하는 모듈입니다.
# [2차]: 다중 분류(MNIST 0~9)에서 정답 클래스 확률이 높을수록 0에 가까워지는 정밀 채점기입니다.
class CrossEntropyLoss(Module):
    """Numerically stable Softmax Cross-Entropy loss from raw logits."""

    def forward(self, logits: Tensor, targets: np.ndarray) -> Tensor:
        # [1차]: 로짓이 (배치 크기 N, 클래스 수 C) 형태의 2차원 텐서인지 검증합니다.
        # [2차]: 문제 수 × 보기 수 형태의 2차원 점수표가 맞는지 먼저 확인합니다.
        if logits.ndim != 2:
            raise ValueError(f"CrossEntropyLoss expects 2D logits (N, C), got shape {logits.shape}.")

        batch_size, num_classes = logits.shape
        target_arr = np.asarray(targets)

        # [1차]: 1차원 정수 라벨이면 원-핫(One-Hot) 행렬로 변환하고, 2차원 원-핫이면 그대로 사용합니다.
        # [2차]: 정답이 "3번"처럼 번호로 들어오면 [0,0,0,1,0,...] 형태의 OMR 카드 표기로 바꿉니다.
        if target_arr.ndim == 1:
            if target_arr.shape[0] != batch_size:
                raise ValueError("Batch size mismatch between logits and targets.")
            one_hot = np.zeros((batch_size, num_classes), dtype=np.float64)
            one_hot[np.arange(batch_size), target_arr.astype(np.int64)] = 1.0
        elif target_arr.ndim == 2 and target_arr.shape == logits.shape:
            one_hot = target_arr.astype(np.float64)
        else:
            raise ValueError(
                f"Targets must be 1D class indices (N,) or 2D one-hot (N, C), got {target_arr.shape}."
            )

        # [1차]: Log-Sum-Exp 트릭으로 오버플로 없이 log_probs, probs, 평균 교차 엔트로피 손실을 계산합니다.
        # [2차]: 각 행의 최댓값을 빼서 지수 폭주를 막은 뒤, 정답 확률에 음의 로그(-log p) 벌점을 매깁니다.
        shifted = logits.data - np.max(logits.data, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        log_probs = shifted - log_sum_exp
        probs = np.exp(log_probs)
        loss_val = -np.sum(one_hot * log_probs) / batch_size

        out = Tensor(
            np.array(loss_val, dtype=np.float64),
            _children=(logits,),
            _op="cross_entropy",
            requires_grad=logits.requires_grad,
        )

        # [1차]: Softmax + CrossEntropy의 결합 도함수 (probs - one_hot) / N 으로 역전파 기울기를 계산합니다.
        # [2차]: 복잡한 수식이 마법처럼 약분되어 "예측 확률 - 정답 OMR"을 배치 수로 나눈 깔끔한 기울기가 됩니다.
        def _backward() -> None:
            if logits.requires_grad:
                grad_logits = (probs - one_hot) / batch_size
                logits.grad = logits.grad + grad_logits * out.grad

        out._backward = _backward
        return out
