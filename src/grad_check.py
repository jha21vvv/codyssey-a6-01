"""Gradient Checking via central finite differences."""

# [1차]: 타입 어노테이션 지연 평가를 활성화합니다.
# [2차]: 타입 이름표를 나중에 해석하도록 미뤄두는 안전 설정입니다.
from __future__ import annotations

# [1차]: 콜백 함수(Callable), 딕셔너리, 이터러블 타입 힌트를 임포트합니다.
# [2차]: 함수 입력과 반환값의 모양을 명확히 표시하기 위한 안내 표지판입니다.
from typing import Any, Callable, Dict, Iterable, Tuple

# [1차]: 수치 연산 및 L2 노름 계산을 위해 NumPy를 임포트합니다.
# [2차]: 고속 배열 계산과 벡터 길이 측정을 위한 공학용 계산기를 꺼냅니다.
import numpy as np

# [1차]: 검증 대상 텐서 클래스를 임포트합니다.
# [2차]: 기울기를 검사받을 Tensor 상자 설계도를 가져옵니다.
from src.tensor import Tensor


# [1차]: 중앙 차분 공식 (f(x+eps) - f(x-eps)) / (2*eps) 으로 수치 기울기를 계산하는 함수를 정의합니다.
# [2차]: 미분 공식을 전혀 쓰지 않고, 값을 살짝 올렸다 내렸다 해보며 진짜 기울기를 직접 재는 자(측정기)입니다.
def numerical_gradient(
    loss_fn: Callable[[], Tensor],
    tensor: Tensor,
    eps: float = 1e-5,
) -> np.ndarray:
    """Compute central-difference numerical gradient: ``(f(x+e) - f(x-e)) / (2e)``."""
    # [1차]: 미소 변동폭 eps가 0 이하이면 나눗셈이 성립하지 않으므로 예외를 발생시킵니다.
    # [2차]: 측정 간격이 0이면 기울기를 잴 수 없으므로 즉시 에러를 알립니다.
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}.")

    # [1차]: 텐서와 동일한 shape의 수치 기울기 결과 배열을 0으로 초기화합니다.
    # [2차]: 측정 결과를 칸마다 받아 적을 빈 성적표를 준비합니다.
    num_grad = np.zeros_like(tensor.data, dtype=np.float64)
    # [1차]: 다차원 배열의 모든 원소 좌표(multi_index)를 순회하는 NumPy 이터레이터를 생성합니다.
    # [2차]: 행렬이 1차원이든 4차원이든 빠짐없이 한 칸씩 방문하는 자동 순회 로봇입니다.
    it = np.nditer(tensor.data, flags=["multi_index"], op_flags=["readwrite"])

    # [1차]: 모든 원소를 다 검사할 때까지 루프를 반복합니다.
    # [2차]: 마지막 칸까지 하나도 빠뜨리지 않고 기울기를 측정합니다.
    while not it.finished:
        # [1차]: 현재 원소의 다차원 인덱스 튜플과 원래 값(orig)을 백업합니다.
        # [2차]: 지금 건드릴 칸의 좌표를 기록하고 원래 숫자를 메모장에 적어둡니다.
        idx = it.multi_index
        orig = float(tensor.data[idx])

        # [1차]: 해당 원소를 +eps 만큼 증가시킨 뒤 순전파 손실 f(x + eps)를 계산합니다.
        # [2차]: 값을 아주 살짝(+0.00001) 올려보고 결과가 얼마나 바뀌는지 봅니다.
        tensor.data[idx] = orig + eps
        loss_plus = loss_fn().item()

        # [1차]: 해당 원소를 -eps 만큼 감소시킨 뒤 순전파 손실 f(x - eps)를 계산합니다.
        # [2차]: 반대로 아주 살짝(-0.00001) 내려보고 결과가 얼마나 바뀌는지 봅니다.
        tensor.data[idx] = orig - eps
        loss_minus = loss_fn().item()

        # [1차]: 테스트가 끝난 원소를 원래 값으로 원상 복구합니다.
        # [2차]: 측정이 끝나면 원래 숫자를 제자리에 고이 돌려놓습니다.
        tensor.data[idx] = orig
        # [1차]: 중앙 차분 기울기 (f(x+eps) - f(x-eps)) / (2*eps)를 결과 배열에 기록합니다.
        # [2차]: 양쪽 변화량의 차이를 전체 간격(2*eps)으로 나누어 정밀한 기울기를 기록합니다.
        num_grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        # [1차]: 이터레이터를 다음 원소 좌표로 이동시킵니다.
        # [2차]: 로봇을 다음 칸으로 한 칸 전진시킵니다.
        it.iternext()

    # [1차]: 완성된 수치 기울기 배열을 반환합니다.
    # [2차]: 모든 칸의 실측 기울기가 담긴 성적표를 돌려줍니다.
    return num_grad


# [1차]: 해석적 기울기와 수치 기울기 간의 L2 상대 오차(Relative Difference)를 계산합니다.
# [2차]: 두 계산 결과가 얼마나 비슷한지 0에 가까운 비율로 채점하는 공식입니다.
def relative_error(
    analytic: np.ndarray,
    numerical: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute L2 relative difference between analytic and numerical gradients."""
    # [1차]: 두 입력을 float64 배열로 통일합니다.
    # [2차]: 정밀 비교를 위해 두 배열을 같은 64비트 저울에 올립니다.
    a = np.asarray(analytic, dtype=np.float64)
    n = np.asarray(numerical, dtype=np.float64)
    # [1차]: 두 벡터 차이의 L2 노름(유클리드 거리)을 분자로 계산합니다.
    # [2차]: 두 답안지가 전체적으로 얼마나 떨어져 있는지 직선 거리를 잽니다.
    diff_norm = float(np.linalg.norm(a - n))
    # [1차]: 두 벡터 크기의 합에 안정 상수 eps를 더해 0 나눗셈을 방어한 분모를 만듭니다.
    # [2차]: 값의 크기 자체가 클 때와 작을 때를 공평하게 비교하기 위한 기준 척도(분모)입니다.
    denom = float(np.linalg.norm(a) + np.linalg.norm(n) + eps)
    # [1차]: 상대 오차 비율을 반환합니다.
    # [2차]: 최종 오차 비율(1e-7 이하이면 합격)을 돌려줍니다.
    return diff_norm / denom


# [1차]: 주어진 손실 함수와 이름-파라미터 쌍들에 대해 자동 미분과 수치 미분을 일괄 비교합니다.
# [2차]: 역전파 엔진이 수학적으로 완벽한지 전 파라미터를 대상으로 건강검진을 수행하는 함수입니다.
def check_gradients(
    loss_fn: Callable[[], Tensor],
    named_params: Iterable[Tuple[str, Tensor]],
    eps: float = 1e-5,
    tol: float = 1e-7,
) -> Dict[str, Any]:
    """Compare analytic and numerical gradients across all ``named_params``."""
    # [1차]: 파라미터 목록을 리스트로 고정하고, 기존에 남아 있던 기울기를 모두 0으로 초기화합니다.
    # [2차]: 검사 전에 이전 기록이 섞이지 않도록 모든 파라미터의 기울기 칸을 깨끗이 비웁니다.
    param_list = list(named_params)
    for _, param in param_list:
        param.zero_grad()

    # [1차]: 순전파로 손실을 계산하고 backward()를 호출해 해석적 기울기를 산출합니다.
    # [2차]: 우리가 만든 AutoGrad 엔진으로 빠르게 한 번에 기울기(경로 A)를 구합니다.
    loss = loss_fn()
    loss.backward()

    # [1차]: 이후 수치 미분 계산 과정에서 덮어쓰이지 않도록 해석적 기울기를 복사해 보관합니다.
    # [2차]: AutoGrad가 적은 답안지를 복사해 안전하게 보관해 둡니다.
    analytic_grads = {name: param.grad.copy() for name, param in param_list}

    # [1차]: 파라미터별 상세 결과, 최대 오차, 전체 통과 여부를 집계할 변수를 초기화합니다.
    # [2차]: 최종 건강검진 결과표를 작성할 빈 양식을 준비합니다.
    results: Dict[str, Dict[str, Any]] = {}
    max_error = 0.0
    all_passed = True

    # [1차]: 각 파라미터에 대해 중앙 차분 수치 기울기를 구하고 상대 오차를 tol과 비교합니다.
    # [2차]: 파라미터 하나씩 정밀 측정기(경로 B)로 다시 재어 오차가 1e-7 이하인지 채점합니다.
    for name, param in param_list:
        num_grad = numerical_gradient(loss_fn, param, eps=eps)
        rel_err = relative_error(analytic_grads[name], num_grad)
        passed = rel_err <= tol
        max_error = max(max_error, rel_err)
        all_passed = all_passed and passed
        results[name] = {
            "shape": list(param.shape),
            "relative_error": rel_err,
            "passed": passed,
        }

    # [1차]: 전체 통과 여부, 최대 오차, 기준치, 파라미터별 상세 딕셔너리를 반환합니다.
    # [2차]: 종합 건강검진 성적표를 딕셔너리 형태로 깔끔하게 돌려줍니다.
    return {
        "passed": all_passed,
        "max_error": max_error,
        "tolerance": tol,
        "eps": eps,
        "details": results,
    }
