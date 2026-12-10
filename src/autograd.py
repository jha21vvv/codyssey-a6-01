"""Reverse-mode automatic differentiation engine and broadcasting helpers."""

# [1차]: 타입 힌트를 문자열처럼 지연 평가하여 순환 참조(circular import)를 방지합니다.
# [2차]: 아직 작성되지 않은 설계도 이름(Tensor)을 미리 적어둘 수 있게 해주는 예약 스티커입니다.
from __future__ import annotations

# [1차]: 타입 검사 시점에만 쓰이는 TYPE_CHECKING과 컬렉션 타입 힌트를 임포트합니다.
# [2차]: 코드 실행에는 방해가 안 되면서 개발자에게 자료형을 알려주는 안내 표지판을 가져옵니다.
from typing import TYPE_CHECKING, List, Optional, Set, Tuple

# [1차]: 다차원 배열 연산을 수행하는 NumPy 라이브러리를 np 별칭으로 임포트합니다.
# [2차]: 파이썬에서 고속 행렬 계산을 대신해주는 공학용 슈퍼 계산기를 꺼냅니다.
import numpy as np

# [1차]: 정적 타입 검사기(mypy 등)가 돌 때만 Tensor 클래스를 임포트하여 런타임 순환 참조를 막습니다.
# [2차]: 실제 영업시간에는 문을 닫아두고, 설계도 검사할 때만 잠깐 참고하는 비밀 문입니다.
if TYPE_CHECKING:
    from src.tensor import Tensor


# [1차]: 브로드캐스팅으로 커진 기울기 배열(grad)을 원래 텐서 모양(target_shape)으로 축소하는 함수를 정의합니다.
# [2차]: 순전파 때 복사해서 나눠 쓴 편향(b)의 책임(기울기)을 다시 한 곳으로 모으는 정산 함수입니다.
def unbroadcast(grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Reduce a broadcasted gradient back to ``target_shape`` by summing axes."""
    # [1차]: 입력 기울기를 float64 형의 NumPy 배열로 안전하게 변환합니다.
    # [2차]: 정밀한 소수점 계산을 위해 모든 숫자를 64비트 고정밀 저울 위에 올립니다.
    grad_arr = np.asarray(grad, dtype=np.float64)

    # [1차]: 원래 텐서가 스칼라(0차원, shape == ())였다면 모든 원소의 기울기를 하나로 합산해 반환합니다.
    # [2차]: 원래 숫자 하나짜리 값이었다면 사방에 흩어진 기울기를 전부 한 바구니에 쏟아 합칩니다.
    if target_shape == ():
        return np.array(np.sum(grad_arr), dtype=np.float64)

    # [1차]: 기울기 차원 수(ndim)가 목표 차원 수보다 큰 동안 맨 앞 축(axis=0)을 반복해서 합산합니다.
    # [2차]: 배치 크기만큼 앞쪽에 불어난 층을 한 겹씩 압축해서 원래 차원 수로 맞춥니다.
    while grad_arr.ndim > len(target_shape):
        grad_arr = np.sum(grad_arr, axis=0)

    # [1차]: 각 축을 순회하며 원래 크기가 1인데 확장된 축이 있으면 차원을 유지한 채(keepdims=True) 합산합니다.
    # [2차]: 원래 1칸짜리였던 줄이 여러 칸으로 복사됐다면, 그 줄을 다시 1칸으로 꾹 눌러 합칩니다.
    for axis, dim in enumerate(target_shape):
        if dim == 1 and grad_arr.shape[axis] != 1:
            grad_arr = np.sum(grad_arr, axis=axis, keepdims=True)

    # [1차]: 최종 배열을 정확히 target_shape 형태로 보정하여 반환합니다.
    # [2차]: 정산이 끝난 기울기 상자를 원래 텐서와 똑같은 규격의 포장 상자에 담아 돌려줍니다.
    return grad_arr.reshape(target_shape)


# [1차]: 최종 출력 노드(root)로부터 연결된 모든 부모 텐서를 위상 정렬 순서로 수집하는 함수를 정의합니다.
# [2차]: 요리가 완성된 접시(root)에서 거꾸로 거슬러 올라가며 재료 손질 순서표를 작성하는 함수입니다.
def build_topo(root: "Tensor") -> List["Tensor"]:
    """Return all ancestor tensors in topological order using iterative DFS."""
    # [1차]: 정렬된 텐서들을 순서대로 담을 리스트를 초기화합니다.
    # [2차]: 완성된 작업 순서표를 적을 빈 노트를 펼칩니다.
    topo: List["Tensor"] = []
    # [1차]: 이미 방문한 텐서의 고유 메모리 주소(id)를 기록할 집합을 생성합니다.
    # [2차]: 같은 노드를 두 번 방문하지 않도록 출석 체크 도장을 찍는 명부입니다.
    visited: Set[int] = set()
    # [1차]: 재귀 호출 대신 명시적 스택에 (노드, 자식 확장 여부) 튜플을 넣어 DFS를 준비합니다.
    # [2차]: 깊은 그래프에서도 파이썬 재귀 한도에 걸리지 않도록 작업 대기 바구니(스택)를 직접 관리합니다.
    stack: List[Tuple["Tensor", bool]] = [(root, False)]

    # [1차]: 스택에 처리할 노드가 남아 있는 동안 반복 탐색합니다.
    # [2차]: 대기 바구니가 완전히 빌 때까지 하나씩 꺼내서 처리합니다.
    while stack:
        # [1차]: 스택의 맨 위에서 현재 노드와 확장 완료 플래그를 꺼냅니다.
        # [2차]: 바구니 맨 위에 올려둔 최근 작업표를 집어 듭니다.
        node, expanded = stack.pop()
        # [1차]: 텐서 객체의 고유 식별자(id)를 가져옵니다.
        # [2차]: 같은 값이더라도 서로 다른 텐서를 구별하기 위해 주민등록번호(id)를 확인합니다.
        node_id = id(node)
        # [1차]: 이미 모든 부모(입력) 노드 탐색이 끝나고 돌아온 상태라면 topo 리스트에 기록합니다.
        # [2차]: 재료 준비가 다 끝난 단계이므로 순서표에 최종 이름을 적습니다.
        if expanded:
            topo.append(node)
            continue
        # [1차]: 이미 방문한 노드라면 중복 탐색을 피하기 위해 건너뜁니다.
        # [2차]: 출석 도장이 이미 찍혀 있으면 다시 세지 않고 넘어갑니다.
        if node_id in visited:
            continue
        # [1차]: 현재 노드를 방문 완료 집합에 등록합니다.
        # [2차]: 출석 명부에 도장을 쾅 찍습니다.
        visited.add(node_id)
        # [1차]: 부모 노드들이 먼저 처리된 뒤 자신을 기록하도록 (node, True)를 스택에 다시 넣습니다.
        # [2차]: "재료 다 챙긴 뒤에 내 이름 적어줘"라는 예약표를 바구니에 먼저 깔아둡니다.
        stack.append((node, True))
        # [1차]: 현재 노드를 만든 입력 노드들(_prev) 중 미방문 노드를 스택에 추가합니다.
        # [2차]: 이 연산에 들어간 재료들을 바구니 맨 위에 올려 먼저 조사하게 만듭니다.
        for child in node._prev:
            if id(child) not in visited:
                stack.append((child, False))

    # [1차]: 입력 노드에서 출력 노드 순서로 정렬된 리스트를 반환합니다.
    # [2차]: 재료 → 중간 요리 → 최종 접시 순으로 깔끔하게 정리된 순서표를 반환합니다.
    return topo


# [1차]: root 텐서에서 시작해 전체 계산 그래프에 역전파를 실행하는 함수를 정의합니다.
# [2차]: 최종 오차(Loss)의 책임을 거꾸로 전달하며 각 가중치의 수정 방향을 계산하는 엔진입니다.
def run_backward(root: "Tensor", grad: Optional[np.ndarray] = None) -> None:
    """Execute reverse-mode backpropagation starting from ``root``."""
    # [1차]: 외부에서 초기 기울기(grad)가 주어지지 않으면 root와 같은 모양의 1 배열로 시작합니다.
    # [2차]: 자기 자신(L)을 자기 자신(L)으로 미분하면 1(dL/dL = 1)이므로 출발 신호를 1로 켭니다.
    if grad is None:
        root_grad = np.ones_like(root.data, dtype=np.float64)
    else:
        # [1차]: 전달된 초기 기울기를 float64 배열로 변환하고 shape 일치 여부를 검증합니다.
        # [2차]: 밖에서 넘겨준 시작 기울기의 상자 크기가 맞는지 자로 재서 확인합니다.
        root_grad = np.asarray(grad, dtype=np.float64)
        if root_grad.shape != root.data.shape:
            raise ValueError(
                f"Gradient shape {root_grad.shape} does not match tensor shape {root.data.shape}."
            )

    # [1차]: root까지의 위상 정렬 순서를 계산합니다.
    # [2차]: 거꾸로 밟고 내려갈 계산 그래프 지도를 먼저 펼쳐둡니다.
    topo = build_topo(root)
    # [1차]: root 노드의 기울기에 초기 기울기를 누적(+)합니다.
    # [2차]: 출발점의 기울기 통장에 시작 신호 1.0을 입금합니다.
    root.grad = root.grad + root_grad

    # [1차]: 위상 정렬의 역순(출력 → 입력)으로 순회하며 각 노드의 _backward() 클로저를 실행합니다.
    # [2차]: 최종 결과에서 입력 방향으로 도미노를 쓰러뜨리며 연쇄 법칙(Chain Rule)을 전파합니다.
    for node in reversed(topo):
        node._backward()
