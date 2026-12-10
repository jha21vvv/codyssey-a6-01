"""NumPy-backed Tensor with dynamic computational graph and AutoGrad."""

# [1차]: 타입 힌트 지연 평가를 활성화하여 클래스 내부에서 자기 자신("Tensor")을 자연스럽게 참조합니다.
# [2차]: 설계도 안에서 자기 자신의 이름을 미리 쓸 수 있게 해주는 예약 설정입니다.
from __future__ import annotations

# [1차]: 콜백 함수, 이터러블, 집합, 튜플, 유니온 타입 힌트를 임포트합니다.
# [2차]: 각 변수에 어떤 자료형이 들어오는지 표시하는 안내 표지판 모음입니다.
from typing import Callable, Iterable, Optional, Set, Tuple, Union

# [1차]: 모든 텐서 연산의 실제 수치 계산을 담당하는 NumPy를 임포트합니다.
# [2차]: 고속 행렬·배열 연산을 처리하는 공학용 계산기를 꺼냅니다.
import numpy as np

# [1차]: 역전파 실행 엔진(run_backward)과 브로드캐스팅 축소 함수(unbroadcast)를 임포트합니다.
# [2차]: 계산 그래프를 거꾸로 밟고 내려가는 역전파 엔진과 기울기 정산 함수를 불러옵니다.
from src.autograd import run_backward, unbroadcast

# [1차]: Tensor 생성자나 연산자 인자로 허용되는 입력 타입 별칭을 정의합니다.
# [2차]: 숫자, 리스트, NumPy 배열, Tensor 중 무엇이 들어와도 받아들이는 호환 규격표입니다.
ArrayLike = Union["Tensor", np.ndarray, float, int, list, tuple]


# [1차]: 데이터(data), 기울기(grad), 역전파 클로저(_backward)를 품은 자동 미분 텐서 클래스입니다.
# [2차]: 숫자 덩어리(data) 옆에 미분 메모장(grad)과 "나를 만든 부모 노드 기록(_prev)"을 붙인 스마트 상자입니다.
class Tensor:
    """Multidimensional array wrapper supporting reverse-mode automatic differentiation."""

    # [1차]: 데이터를 float64 NumPy 배열로 래핑하고 그래프 연결 정보(_prev, _op, _backward)를 초기화합니다.
    # [2차]: 새 스마트 상자를 만들면서 알맹이(data), 빈 기울기 장부(grad), 출생 기록(_prev, _op)을 세팅합니다.
    def __init__(
        self,
        data: ArrayLike,
        _children: Iterable["Tensor"] = (),
        _op: str = "",
        requires_grad: bool = True,
    ) -> None:
        # [1차]: 이미 Tensor가 들어오면 내부 data 배열을 복사해 독립된 배열로 사용하고, 아니면 float64 배열로 변환합니다.
        # [2차]: 기존 상자를 넣으면 알맹이만 복사해 새 상자에 담고, 일반 숫자/리스트면 64비트 행렬로 바꿉니다.
        if isinstance(data, Tensor):
            arr = data.data.copy()
        else:
            arr = np.asarray(data, dtype=np.float64)

        # [1차]: 순전파 수치 데이터(data)와 동일한 shape의 0 기울기 배열(grad)을 생성합니다.
        # [2차]: 실제 숫자(data)와 그 옆에 똑같은 크기의 빈 기울기 메모장(grad)을 붙입니다.
        self.data: np.ndarray = arr
        self.grad: np.ndarray = np.zeros_like(self.data, dtype=np.float64)
        # [1차]: 기본 _backward는 아무 일도 하지 않는 빈 함수이며, 연산 결과 텐서에서 클로저로 교체됩니다.
        # [2차]: 출발 노드(잎 노드)는 더 거슬러 올라갈 부모가 없으므로 빈 역전파 함수를 달아둡니다.
        self._backward: Callable[[], None] = lambda: None
        # [1차]: 이 텐서를 생성한 부모 텐서들을 집합(set)으로 보관합니다.
        # [2차]: 나를 만들어 낸 재료 상자들의 명단(족보)을 저장합니다.
        self._prev: Set["Tensor"] = set(_children)
        # [1차]: 디버깅·시각화용 연산자 이름 문자열을 저장합니다.
        # [2차]: "내가 덧셈(+)으로 태어났는지 곱셈(*)으로 태어났는지" 이름표를 붙입니다.
        self._op: str = _op
        # [1차]: 역전파 시 이 텐서의 기울기를 계산·누적할지 여부를 불리언으로 저장합니다.
        # [2차]: 학습시켜야 할 가중치면 True, 고정 상수나 입력 데이터면 False로 스위치를 맞춥니다.
        self.requires_grad: bool = bool(requires_grad)

    # [1차]: 내부 NumPy 배열의 shape 튜플을 읽기 전용 프로퍼티로 노출합니다.
    # [2차]: 상자의 가로×세로 규격을 바로 물어볼 수 있는 단축 창구입니다.
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    # [1차]: 텐서의 차원 수(ndim)를 반환합니다.
    # [2차]: 이 배열이 1차원(줄)인지 2차원(표)인지 몇 차원인지 알려줍니다.
    @property
    def ndim(self) -> int:
        return self.data.ndim

    # [1차]: 텐서 내 전체 원소 개수(size)를 반환합니다.
    # [2차]: 상자 안에 숫자가 총 몇 칸 들어있는지 알려줍니다.
    @property
    def size(self) -> int:
        return self.data.size

    # [1차]: 내부 배열의 데이터 타입(dtype)을 반환합니다.
    # [2차]: 상자 속 숫자의 정밀도(float64 등)를 확인합니다.
    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    # [1차]: .T 프로퍼티로 행렬 전치(transpose)를 간편하게 호출합니다.
    # [2차]: 행과 열을 뒤집는 전치 연산을 짧은 별명(.T)으로 제공합니다.
    @property
    def T(self) -> "Tensor":
        return self.transpose()

    # [1차]: 원소가 1개인 스칼라 텐서에서 순수 Python float 값을 꺼냅니다.
    # [2차]: 손실값(Loss)처럼 숫자 1개만 든 상자에서 진짜 실수 숫자만 쏙 빼냅니다.
    def item(self) -> float:
        return float(self.data.item())

    # [1차]: 누적된 기울기(grad)를 0 배열로 초기화합니다.
    # [2차]: 다음 학습 단계를 위해 기울기 메모장을 지우개로 깨끗이 비웁니다.
    def zero_grad(self) -> None:
        self.grad = np.zeros_like(self.data, dtype=np.float64)

    # [1차]: 현재 텐서에서 시작해 autograd.run_backward로 전체 그래프에 역전파를 수행합니다.
    # [2차]: 이 텐서를 출발점으로 삼아 "기울기 도미노 쓰러뜨리기" 버튼을 누릅니다.
    def backward(self, grad: Optional[np.ndarray] = None) -> None:
        run_backward(self, grad=grad)

    # [1차]: 일반 파이썬 숫자나 NumPy 배열을 requires_grad=False인 Tensor로 감싸는 헬퍼입니다.
    # [2차]: 맨손으로 들어온 상수 숫자(예: 2.0)에도 임시 Tensor 상자를 씌워 연산을 통일합니다.
    @staticmethod
    def _ensure_tensor(other: ArrayLike) -> "Tensor":
        if isinstance(other, Tensor):
            return other
        return Tensor(other, requires_grad=False)

    # [1차]: 텐서 덧셈(+) 순전파와 브로드캐스팅을 지원하는 역전파 클로저를 정의합니다.
    # [2차]: 두 상자를 더할 때, 역전파에서는 위에서 내려온 기울기를 양쪽 부모에게 그대로(1배) 전달합니다.
    def __add__(self, other: ArrayLike) -> "Tensor":
        other_t = self._ensure_tensor(other)
        out = Tensor(
            self.data + other_t.data,
            _children=(self, other_t),
            _op="+",
            requires_grad=self.requires_grad or other_t.requires_grad,
        )

        # [1차]: 덧셈의 국소 미분은 1이므로 out.grad를 각 입력 shape에 맞게 unbroadcast하여 누적합니다.
        # [2차]: 더하기는 기울기 배달부 역할이라 받은 기울기를 크기만 맞춰 양쪽에 더해줍니다.
        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + unbroadcast(out.grad, self.shape)
            if other_t.requires_grad:
                other_t.grad = other_t.grad + unbroadcast(out.grad, other_t.shape)

        out._backward = _backward
        return out

    # [1차]: 숫자 + Tensor 형태의 우측 덧셈을 지원합니다.
    # [2차]: 2.0 + x 처럼 상수가 왼쪽에 와도 자연스럽게 더해지도록 연결합니다.
    def __radd__(self, other: ArrayLike) -> "Tensor":
        return self._ensure_tensor(other) + self

    # [1차]: 단항 부호 반전(-x) 순전파와 역전파(-out.grad)를 구현합니다.
    # [2차]: 숫자에 마이너스를 붙이면 기울기 방향도 반대로 뒤집어 전달합니다.
    def __neg__(self) -> "Tensor":
        out = Tensor(
            -self.data,
            _children=(self,),
            _op="neg",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad - out.grad

        out._backward = _backward
        return out

    # [1차]: 뺄셈(a - b)을 a + (-b)로 분해해 기존 덧셈·부호반전 그래프를 재사용합니다.
    # [2차]: 뺄셈은 "부호 뒤집어 더하기"로 처리해 중복 코드를 없앱니다.
    def __sub__(self, other: ArrayLike) -> "Tensor":
        return self + (-self._ensure_tensor(other))

    # [1차]: 숫자 - Tensor 형태의 우측 뺄셈을 지원합니다.
    # [2차]: 10.0 - x 처럼 상수가 앞에 있을 때도 정확히 계산합니다.
    def __rsub__(self, other: ArrayLike) -> "Tensor":
        return self._ensure_tensor(other) + (-self)

    # [1차]: 원소별 곱셈(*) 순전파와 곱셈 미분 법칙(d(ab)/da = b, d(ab)/db = a) 역전파를 구현합니다.
    # [2차]: 곱하기의 역전파는 "상대방의 값"을 곱해서 기울기를 되돌려주는 스위치 규칙입니다.
    def __mul__(self, other: ArrayLike) -> "Tensor":
        other_t = self._ensure_tensor(other)
        out = Tensor(
            self.data * other_t.data,
            _children=(self, other_t),
            _op="*",
            requires_grad=self.requires_grad or other_t.requires_grad,
        )

        # [1차]: 연쇄 법칙에 따라 각 피연산자에 상대방 값 * out.grad를 unbroadcast하여 누적합니다.
        # [2차]: a의 기울기엔 b를, b의 기울기엔 a를 곱해 원래 모양으로 정산해 더합니다.
        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + unbroadcast(other_t.data * out.grad, self.shape)
            if other_t.requires_grad:
                other_t.grad = other_t.grad + unbroadcast(self.data * out.grad, other_t.shape)

        out._backward = _backward
        return out

    # [1차]: 숫자 * Tensor 형태의 우측 곱셈을 지원합니다.
    # [2차]: 3.0 * x 처럼 상수가 왼쪽에 와도 동작하게 합니다.
    def __rmul__(self, other: ArrayLike) -> "Tensor":
        return self._ensure_tensor(other) * self

    # [1차]: 원소별 나눗셈(a / b) 순전파와 몫의 미분(1/b, -a/b^2) 역전파를 구현합니다.
    # [2차]: 분자는 1/분모 만큼, 분모는 -분자/(분모²) 만큼 기울기를 받습니다.
    def __truediv__(self, other: ArrayLike) -> "Tensor":
        other_t = self._ensure_tensor(other)
        out = Tensor(
            self.data / other_t.data,
            _children=(self, other_t),
            _op="/",
            requires_grad=self.requires_grad or other_t.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + unbroadcast(out.grad / other_t.data, self.shape)
            if other_t.requires_grad:
                grad_other = -out.grad * self.data / (other_t.data ** 2)
                other_t.grad = other_t.grad + unbroadcast(grad_other, other_t.shape)

        out._backward = _backward
        return out

    # [1차]: 숫자 / Tensor 형태의 우측 나눗셈을 지원합니다.
    # [2차]: 1.0 / x 같은 역수 계산도 자동 미분되도록 연결합니다.
    def __rtruediv__(self, other: ArrayLike) -> "Tensor":
        return self._ensure_tensor(other) / self

    # [1차]: 스칼라 거듭제곱(x ** p) 순전파와 멱함수 미분(p * x^(p-1)) 역전파를 구현합니다.
    # [2차]: 지수(p)를 앞으로 내리고 차수를 1 낮추는 고등학교 미분 공식을 코드로 옮겼습니다.
    def __pow__(self, exponent: Union[int, float]) -> "Tensor":
        # [1차]: 지수가 정수/실수가 아니면 TypeError를 발생시켜 잘못된 사용을 방어합니다.
        # [2차]: 문자열 같은 이상한 지수가 들어오면 즉시 막습니다.
        if not isinstance(exponent, (int, float)):
            raise TypeError("Tensor power only supports int or float scalar exponents.")
        out = Tensor(
            self.data ** exponent,
            _children=(self,),
            _op=f"**{exponent}",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                local_grad = exponent * (self.data ** (exponent - 1))
                self.grad = self.grad + local_grad * out.grad

        out._backward = _backward
        return out

    # [1차]: 행렬 곱(MatMul, @) 순전파와 1D·2D·배치 행렬 곱 역전파를 구현합니다.
    # [2차]: 신경망 Linear 레이어의 심장인 행렬 곱셈과, 전치 행렬을 곱해 기울기를 되돌리는 공식입니다.
    def matmul(self, other: ArrayLike) -> "Tensor":
        other_t = self._ensure_tensor(other)
        out = Tensor(
            np.matmul(self.data, other_t.data),
            _children=(self, other_t),
            _op="@",
            requires_grad=self.requires_grad or other_t.requires_grad,
        )

        # [1차]: Y = A @ B 에서 dL/dA = dL/dY @ B^T, dL/dB = A^T @ dL/dY (1D 벡터 내적/외적 분기 포함)를 계산합니다.
        # [2차]: 왼쪽 행렬의 기울기는 오른쪽 행렬을 뒤집어(전치) 뒤에 곱하고, 오른쪽 기울기는 왼쪽을 뒤집어 앞에 곱합니다.
        def _backward() -> None:
            if self.requires_grad:
                if self.ndim == 1 and other_t.ndim == 1:
                    grad_self = out.grad * other_t.data
                elif other_t.ndim == 1:
                    grad_self = np.outer(out.grad, other_t.data) if self.ndim == 2 else np.expand_dims(out.grad, -1) * other_t.data
                else:
                    grad_self = np.matmul(out.grad, np.swapaxes(other_t.data, -1, -2))
                self.grad = self.grad + unbroadcast(grad_self, self.shape)

            if other_t.requires_grad:
                if self.ndim == 1 and other_t.ndim == 1:
                    grad_other = out.grad * self.data
                elif self.ndim == 1:
                    grad_other = np.outer(self.data, out.grad) if other_t.ndim == 2 else np.expand_dims(self.data, -1) * np.expand_dims(out.grad, -2)
                else:
                    grad_other = np.matmul(np.swapaxes(self.data, -1, -2), out.grad)
                other_t.grad = other_t.grad + unbroadcast(grad_other, other_t.shape)

        out._backward = _backward
        return out

    # [1차]: 파이썬 @ 연산자를 matmul 메서드에 바인딩합니다.
    # [2차]: A.matmul(B) 대신 깔끔하게 A @ B로 쓸 수 있게 연결합니다.
    def __matmul__(self, other: ArrayLike) -> "Tensor":
        return self.matmul(other)

    # [1차]: NumPy 배열 @ Tensor 형태의 우측 행렬 곱을 지원합니다.
    # [2차]: 일반 NumPy 행렬이 왼쪽에 와도 @ 연산이 자동 미분되게 합니다.
    def __rmatmul__(self, other: ArrayLike) -> "Tensor":
        return self._ensure_tensor(other).matmul(self)

    # [1차]: 지정 축 합계(sum) 순전파와 브로드캐스트 복원 역전파를 구현합니다.
    # [2차]: 여러 숫자를 하나로 합쳤으니, 역전파에서는 합계의 기울기를 원래 모든 칸에 똑같이 나눠 복사합니다.
    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(
            np.sum(self.data, axis=axis, keepdims=keepdims),
            _children=(self,),
            _op="sum",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if not self.requires_grad:
                return
            grad = out.grad
            # [1차]: keepdims=False로 사라진 축들을 expand_dims로 복원한 뒤 원래 shape로 브로드캐스트합니다.
            # [2차]: 합계 내면서 납작해진 차원을 다시 부풀려 원래 상자 크기에 맞게 기울기를 채워 넣습니다.
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else axis
                normalized_axes = sorted(ax % self.ndim for ax in axes)
                for ax in normalized_axes:
                    grad = np.expand_dims(grad, axis=ax)
            self.grad = self.grad + np.broadcast_to(grad, self.shape)

        out._backward = _backward
        return out

    # [1차]: 지정 축 평균(mean)을 sum / 원소 개수로 합성해 기존 연산의 역전파를 재사용합니다.
    # [2차]: 평균은 "합계 나누기 개수"이므로 sum과 나눗셈을 조합해 간결하게 미분합니다.
    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            denom = float(self.size)
        elif isinstance(axis, int):
            denom = float(self.shape[axis])
        else:
            denom = float(np.prod([self.shape[ax] for ax in axis]))
        return self.sum(axis=axis, keepdims=keepdims) / denom

    # [1차]: 원소 순서를 유지한 채 차원 모양만 바꾸는 reshape 순전파·역전파를 구현합니다.
    # [2차]: 숫자 배열의 포장 모양만 바꾸므로, 역전파 때도 기울기를 원래 포장 모양으로 되돌려줍니다.
    def reshape(self, *shape: int) -> "Tensor":
        target_shape = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        out = Tensor(
            self.data.reshape(target_shape),
            _children=(self,),
            _op="reshape",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + out.grad.reshape(self.shape)

        out._backward = _backward
        return out

    # [1차]: 축 순서를 바꾸는 transpose 순전파와 역순열(inv_perm)로 되돌리는 역전파를 구현합니다.
    # [2차]: 표의 가로·세로를 뒤집었으니, 기울기도 똑같이 다시 뒤집어 원래 자리에 꽂아줍니다.
    def transpose(self, *axes: int) -> "Tensor":
        perm = None if len(axes) == 0 else (axes[0] if len(axes) == 1 and isinstance(axes[0], tuple) else axes)
        out = Tensor(
            np.transpose(self.data, axes=perm),
            _children=(self,),
            _op="transpose",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if not self.requires_grad:
                return
            if perm is None:
                self.grad = self.grad + np.transpose(out.grad)
            else:
                inv_perm = np.argsort(perm)
                self.grad = self.grad + np.transpose(out.grad, axes=inv_perm)

        out._backward = _backward
        return out

    # [1차]: 자연지수 함수 exp(x) 순전파와 자기 자신이 도함수인(exp(x) * out.grad) 역전파를 구현합니다.
    # [2차]: e^x는 미분해도 그대로 e^x이므로 계산해 둔 값을 그대로 곱해 기울기를 넘깁니다.
    def exp(self) -> "Tensor":
        exp_data = np.exp(self.data)
        out = Tensor(
            exp_data,
            _children=(self,),
            _op="exp",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + exp_data * out.grad

        out._backward = _backward
        return out

    # [1차]: 자연로그 함수 log(x) 순전파와 도함수 (1 / x) 역전파를 구현합니다.
    # [2차]: ln(x)를 미분하면 1/x이므로 위에서 온 기울기를 x로 나누어 전달합니다.
    def log(self) -> "Tensor":
        out = Tensor(
            np.log(self.data),
            _children=(self,),
            _op="log",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + (out.grad / self.data)

        out._backward = _backward
        return out

    # [1차]: ReLU(max(0, x)) 순전파와 양수 구간 마스크(x > 0) 기반 역전파를 구현합니다.
    # [2차]: 0보다 큰 신호는 통과시키고 음수는 차단하는 밸브라, 역전파 때도 열려 있던 칸만 기울기를 통과시킵니다.
    def relu(self) -> "Tensor":
        mask = (self.data > 0).astype(np.float64)
        out = Tensor(
            np.maximum(0.0, self.data),
            _children=(self,),
            _op="relu",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + mask * out.grad

        out._backward = _backward
        return out

    # [1차]: 양수·음수 분기 계산으로 오버플로를 방어한 Sigmoid 순전파와 s*(1-s) 역전파를 구현합니다.
    # [2차]: 어떤 숫자든 0~1 사이 확률로 눌러 담되, -1000 같은 극단값에서도 에러가 나지 않게 구간을 나눠 계산합니다.
    def sigmoid(self) -> "Tensor":
        pos_mask = self.data >= 0
        sig = np.empty_like(self.data, dtype=np.float64)
        sig[pos_mask] = 1.0 / (1.0 + np.exp(-self.data[pos_mask]))
        exp_neg = np.exp(self.data[~pos_mask])
        sig[~pos_mask] = exp_neg / (1.0 + exp_neg)

        out = Tensor(
            sig,
            _children=(self,),
            _op="sigmoid",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad = self.grad + (sig * (1.0 - sig)) * out.grad

        out._backward = _backward
        return out

    # [1차]: 최댓값 차감 안정화 Softmax 순전파와 벡터-야코비안 곱(VJP) 역전파를 구현합니다.
    # [2차]: 점수들을 합이 1인 확률로 변환할 때 지수 폭주를 막기 위해 최댓값을 먼저 빼고, 깔끔한 내적 공식으로 역전파합니다.
    def softmax(self, axis: int = -1) -> "Tensor":
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=axis, keepdims=True)

        out = Tensor(
            probs,
            _children=(self,),
            _op="softmax",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
                self.grad = self.grad + probs * (out.grad - dot)

        out._backward = _backward
        return out

    # [1차]: 디버깅 시 텐서의 모양, 생성 연산자, 미분 추적 여부를 한눈에 볼 수 있게 문자열로 표현합니다.
    # [2차]: print(tensor) 했을 때 상자 겉면의 요약 라벨을 보기 좋게 출력합니다.
    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op='{self._op}', requires_grad={self.requires_grad})"
