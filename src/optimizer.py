"""Optimization algorithms (SGD and Adam) built with NumPy."""

# [1차]: 타입 어노테이션을 지연 평가하여 파이썬 버전 호환성과 가독성을 높입니다.
# [2차]: 타입 이름표를 나중에 해석하도록 미뤄두는 안전 설정입니다.
from __future__ import annotations

# [1차]: 반복 가능한 파라미터 목록과 튜플 타입 힌트를 임포트합니다.
# [2차]: 함수가 어떤 모양의 입력을 받는지 알려주는 안내 표지판을 가져옵니다.
from typing import Iterable, List, Tuple

# [1차]: 수치 연산용 NumPy를 임포트합니다.
# [2차]: 고속 벡터/행렬 연산 계산기를 꺼냅니다.
import numpy as np

# [1차]: 업데이트 대상이 되는 Tensor 클래스를 임포트합니다.
# [2차]: 학습시킬 가중치 상자(Tensor) 설계도를 가져옵니다.
from src.tensor import Tensor


# [1차]: 모든 옵티마이저가 공통으로 상속받는 추상 기반 클래스를 정의합니다.
# [2차]: SGD든 Adam이든 똑같이 step()과 zero_grad() 버튼을 갖도록 맞추는 공통 리모컨 틀입니다.
class Optimizer:
    """Base class for parameter optimizers."""

    # [1차]: 학습 대상 파라미터 목록(params)과 학습률(lr)을 받아 검증 후 저장합니다.
    # [2차]: 어떤 나사(가중치)를 얼마나 세게(학습률) 조일지 등록하는 초기화 단계입니다.
    def __init__(self, params: Iterable[Tensor], lr: float = 0.01) -> None:
        # [1차]: 학습률이 0 이하이면 학습이 불가능하므로 ValueError를 발생시킵니다.
        # [2차]: 보폭이 0이거나 뒤로 가는 음수면 산에서 내려갈 수 없으므로 즉시 경고합니다.
        if lr <= 0:
            raise ValueError(f"Learning rate must be positive, got {lr}.")
        # [1차]: 이터레이터가 소진되지 않도록 파라미터들을 리스트로 고정 저장합니다.
        # [2차]: 매 스텝마다 꺼내 쓸 수 있게 가중치 명단을 종이에 적어둡니다.
        self.params: List[Tensor] = list(params)
        # [1차]: 학습률을 부동소수점 float으로 변환해 저장합니다.
        # [2차]: 한 걸음의 보폭 크기를 저장합니다.
        self.lr: float = float(lr)

    # [1차]: 실제 가중치 업데이트 로직은 하위 클래스가 반드시 구현하도록 강제합니다.
    # [2차]: "한 걸음 이동하기" 버튼의 실제 동작은 각 알고리즘(SGD, Adam)이 채워 넣습니다.
    def step(self) -> None:
        raise NotImplementedError("Subclasses must implement step().")

    # [1차]: 모든 등록 파라미터의 기울기(grad)를 0으로 초기화합니다.
    # [2차]: 다음 문제 풀기 전에 이전 문제의 오답 노트(기울기)를 지우개로 깨끗이 지웁니다.
    def zero_grad(self) -> None:
        for param in self.params:
            param.zero_grad()


# [1차]: 확률적 경사하강법(SGD)과 관성(Momentum)을 지원하는 옵티마이저를 정의합니다.
# [2차]: 언덕 아래(기울기 반대 방향)로 공을 굴려 내려가며 최저점을 찾는 기본 등산가입니다.
class SGD(Optimizer):
    """Stochastic Gradient Descent with optional classical momentum."""

    # [1차]: 파라미터, 학습률, 모멘텀 계수(0 <= momentum < 1)를 초기화합니다.
    # [2차]: 보폭과 함께 공이 굴러가는 관성(탄력)을 얼마나 유지할지 설정합니다.
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.01,
        momentum: float = 0.0,
    ) -> None:
        # [1차]: 부모 클래스(Optimizer)의 생성자를 호출해 params와 lr을 검증·저장합니다.
        # [2차]: 공통 리모컨 기본 설정을 먼저 마칩니다.
        super().__init__(params, lr=lr)
        # [1차]: 모멘텀 계수가 [0, 1) 범위를 벗어나면 발산 위험이 있으므로 예외를 발생시킵니다.
        # [2차]: 탄력이 100% 이상이면 공이 영원히 멈추지 않고 날아가므로 범위를 제한합니다.
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"Momentum must be in [0, 1), got {momentum}.")
        # [1차]: 모멘텀 계수를 저장합니다.
        # [2차]: 이전 속도를 몇 퍼센트 이어받을지 기록합니다.
        self.momentum: float = float(momentum)
        # [1차]: 각 파라미터와 동일한 모양의 속도(velocity) 버퍼를 0으로 초기화합니다.
        # [2차]: 출발 전 모든 공의 초기 속도를 0으로 맞춰둡니다.
        self.velocities: List[np.ndarray] = [
            np.zeros_like(p.data, dtype=np.float64) for p in self.params
        ]

    # [1차]: 계산된 기울기를 사용해 각 파라미터의 data를 한 스텝 업데이트합니다.
    # [2차]: 기울기가 가리키는 오르막의 반대쪽(내리막)으로 한 걸음 이동합니다.
    def step(self) -> None:
        for idx, param in enumerate(self.params):
            # [1차]: requires_grad가 False인 고정 파라미터는 건너뜁니다.
            # [2차]: 잠겨 있는 나사는 돌리지 않고 지나갑니다.
            if not param.requires_grad:
                continue
            # [1차]: 모멘텀이 0보다 크면 이전 속도에 현재 기울기를 누적해 이동합니다.
            # [2차]: 기존에 굴러가던 관성에 새 경사 힘을 보태어 작은 웅덩이도 매끄럽게 넘습니다.
            if self.momentum > 0.0:
                self.velocities[idx] = self.momentum * self.velocities[idx] + param.grad
                param.data = param.data - self.lr * self.velocities[idx]
            else:
                # [1차]: 순수 SGD 공식 w = w - lr * grad 로 업데이트합니다.
                # [2차]: 현재 위치에서 경사 반대 방향으로 딱 보폭만큼 내려갑니다.
                param.data = param.data - self.lr * param.grad


# [1차]: 1차 모멘트(평균)와 2차 모멘트(분산)를 적응적으로 활용하는 Adam 옵티마이저를 정의합니다.
# [2차]: 방향 관성과 지형별 보폭 자동 조절 기능을 모두 갖춘 최첨단 내비게이션 등산가입니다.
class Adam(Optimizer):
    """Adaptive Moment Estimation (Adam) optimizer with bias correction."""

    # [1차]: 파라미터, 학습률, 감쇠율 튜플(beta1, beta2), 수치 안정 상수(eps)를 초기화합니다.
    # [2차]: 보폭, 방향 기억력(beta1), 경사 크기 기억력(beta2), 0 나눗셈 방지 쿠션(eps)을 설정합니다.
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.001,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        # [1차]: 부모 클래스 생성자로 params와 lr을 검증·저장합니다.
        # [2차]: 공통 리모컨 기본 설정을 먼저 마칩니다.
        super().__init__(params, lr=lr)
        # [1차]: betas 튜플을 beta1, beta2로 언패킹합니다.
        # [2차]: 두 개의 기억력 계수를 각각 꺼냅니다.
        beta1, beta2 = betas
        # [1차]: beta1, beta2가 [0, 1) 범위에 있는지 검증합니다.
        # [2차]: 지수 이동 평균 비율이 올바른 범위인지 확인합니다.
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"Betas must be in [0, 1), got {betas}.")
        # [1차]: 분모 안정 상수 eps가 양수인지 검증합니다.
        # [2차]: 0으로 나누는 사고를 막아줄 쿠션 두께가 양수인지 확인합니다.
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")

        # [1차]: 하이퍼파라미터와 스텝 카운터(t)를 저장합니다.
        # [2차]: 설정값들과 "지금 몇 번째 걸음인지" 세는 만보기를 0으로 맞춥니다.
        self.beta1: float = float(beta1)
        self.beta2: float = float(beta2)
        self.eps: float = float(eps)
        self.t: int = 0
        # [1차]: 각 파라미터의 1차 모멘트(m, 기울기 이동평균) 버퍼를 0으로 초기화합니다.
        # [2차]: 각 가중치가 어느 방향으로 가고 있는지 기록할 평균 방향 장부입니다.
        self.m: List[np.ndarray] = [
            np.zeros_like(p.data, dtype=np.float64) for p in self.params
        ]
        # [1차]: 각 파라미터의 2차 모멘트(v, 기울기 제곱 이동평균) 버퍼를 0으로 초기화합니다.
        # [2차]: 각 가중치의 경사가 얼마나 가파른지 기록할 변동성 장부입니다.
        self.v: List[np.ndarray] = [
            np.zeros_like(p.data, dtype=np.float64) for p in self.params
        ]

    # [1차]: 편향 보정(Bias Correction)이 포함된 Adam 업데이트를 1스텝 수행합니다.
    # [2차]: 방향 관성과 지형별 맞춤 보폭을 계산해 가중치를 정밀하게 한 걸음 옮깁니다.
    def step(self) -> None:
        # [1차]: 타임스텝 카운터 t를 1 증가시킵니다.
        # [2차]: 만보기 숫자를 1 올립니다.
        self.t += 1
        # [1차]: 초기 0 편향을 보정하기 위한 분모 (1 - beta1^t), (1 - beta2^t)를 계산합니다.
        # [2차]: 출발 직후 장부가 0으로 비어 있어 값이 작게 잡히는 현상을 보정하는 확대경입니다.
        b1_corr = 1.0 - (self.beta1 ** self.t)
        b2_corr = 1.0 - (self.beta2 ** self.t)

        # [1차]: 모든 파라미터를 순회하며 1·2차 모멘트를 갱신하고 가중치를 업데이트합니다.
        # [2차]: 각 나사마다 방향 장부와 변동성 장부를 갱신한 뒤 맞춤 힘으로 조입니다.
        for idx, param in enumerate(self.params):
            if not param.requires_grad:
                continue
            # [1차]: 현재 파라미터의 해석적 기울기를 참조합니다.
            # [2차]: 방금 역전파로 배달된 기울기 성적표를 꺼냅니다.
            g = param.grad
            # [1차]: 1차 모멘트 m을 지수 이동 평균으로 갱신합니다.
            # [2차]: 과거 방향 90% + 새 방향 10%를 섞어 부드러운 이동 방향을 잡습니다.
            self.m[idx] = self.beta1 * self.m[idx] + (1.0 - self.beta1) * g
            # [1차]: 2차 모멘트 v를 기울기 제곱의 지수 이동 평균으로 갱신합니다.
            # [2차]: 최근 경사가 얼마나 들쭉날쭉했는지(에너지 크기)를 누적 기록합니다.
            self.v[idx] = self.beta2 * self.v[idx] + (1.0 - self.beta2) * (g * g)

            # [1차]: 편향 보정된 1차/2차 모멘트 추정치 m_hat, v_hat을 계산합니다.
            # [2차]: 출발 초반의 0 쏠림을 보정한 진짜 평균 방향과 변동성을 구합니다.
            m_hat = self.m[idx] / b1_corr
            v_hat = self.v[idx] / b2_corr
            # [1차]: 경사가 큰 축은 보폭을 줄이고 작은 축은 키워 파라미터를 갱신합니다.
            # [2차]: 가파른 절벽에선 조심조심, 완만한 평지에선 성큼성큼 걸어가게 보폭을 자동 조절합니다.
            param.data = param.data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
