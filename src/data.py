"""Custom NumPy DataLoader, XOR generator, and raw MNIST UBYTE binary parser."""

# [1차]: 타입 어노테이션 지연 평가를 활성화합니다.
# [2차]: 타입 이름표를 나중에 해석하도록 미뤄두는 안전 설정입니다.
from __future__ import annotations

# [1차]: 압축 해제(gzip), 파일 경로(os), 바이너리 언패킹(struct), HTTP 다운로드(urllib.request) 표준 라이브러리를 임포트합니다.
# [2차]: 외부 딥러닝 로더 없이 파이썬 기본 도구만으로 압축 파일을 받고 바이너리를 해독하기 위한 공구함입니다.
import gzip
import os
import struct
import urllib.request
from typing import Iterator, Optional, Tuple

# [1차]: NumPy 배열 변환과 인덱싱을 위해 임포트합니다.
# [2차]: 데이터를 행렬 형태로 다루기 위한 고속 계산기를 꺼냅니다.
import numpy as np

# [1차]: MNIST 원본 UBYTE .gz 파일이 호스팅된 공식 Google Cloud Storage 미러 주소입니다.
# [2차]: MNIST 손글씨 원본 파일 4개가 보관된 안정적인 무료 창고 주소입니다.
MNIST_BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist"
# [1차]: 학습/테스트 이미지와 라벨의 표준 파일명 매핑 딕셔너리입니다.
# [2차]: 창고에서 꺼내 올 4개의 파일 이름 목록표입니다.
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


# [1차]: torch.utils.data 없이 순수 NumPy로 미니배치와 셔플을 제공하는 커스텀 DataLoader 클래스입니다.
# [2차]: 문제집(X, y)을 매 에폭마다 섞어서 한 묶음(배치)씩 모델에게 건네주는 카드 딜러입니다.
class DataLoader:
    """Pure NumPy mini-batch DataLoader with optional shuffling."""

    # [1차]: 입력 X, 정답 y, 배치 크기, 셔플 여부, 난수 시드를 검증하고 초기화합니다.
    # [2차]: 카드 뭉치(X, y)가 비어 있지 않고 짝이 맞는지 검사한 뒤 딜러를 준비합니다.
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 32,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        # [1차]: 입력 데이터를 NumPy 배열 뷰로 통일합니다.
        # [2차]: 리스트가 들어와도 안전하게 행렬로 바꿉니다.
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)

        # [1차]: 빈 데이터셋이면 학습이 불가능하므로 ValueError를 발생시킵니다.
        # [2차]: 문제가 0개면 시험을 칠 수 없으므로 즉시 오류를 알립니다.
        if X_arr.shape[0] == 0:
            raise ValueError("Dataset cannot be empty.")
        # [1차]: 입력 샘플 수와 라벨 샘플 수가 다르면 ValueError를 발생시킵니다.
        # [2차]: 문제 수와 정답지 수가 맞지 않으면 채점이 불가능하므로 막습니다.
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"Sample count mismatch: len(X)={X_arr.shape[0]} vs len(y)={y_arr.shape[0]}."
            )
        # [1차]: 배치 크기가 0 이하이면 슬라이싱이 성립하지 않으므로 ValueError를 발생시킵니다.
        # [2차]: 한 번에 0장 이하로 나눠줄 수는 없으므로 양수만 허용합니다.
        if batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}.")

        # [1차]: 데이터와 설정값을 인스턴스 속성에 저장하고 전용 난수 생성기(_rng)를 만듭니다.
        # [2차]: 문제집, 묶음 크기, 섞기 설정과 재현 가능한 주사위(_rng)를 챙겨둡니다.
        self.X = X_arr
        self.y = y_arr
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self._rng = np.random.default_rng(seed)

    # [1차]: 전체 데이터를 batch_size로 나눈 올림 개수를 반환해 len(loader)를 지원합니다.
    # [2차]: 이 문제집을 끝까지 돌려면 총 몇 묶음(스텝)을 풀어야 하는지 알려줍니다.
    def __len__(self) -> int:
        return (self.X.shape[0] + self.batch_size - 1) // self.batch_size

    # [1차]: for x_b, y_b in loader 구문에서 미니배치를 하나씩 yield하는 제너레이터입니다.
    # [2차]: 카드를 섞은 뒤 앞에서부터 batch_size 장씩 차례대로 테이블에 내려놓습니다.
    def __iter__(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        # [1차]: 0부터 N-1까지의 인덱스 배열을 생성합니다.
        # [2차]: 문제 번호표 0, 1, 2, ..., N-1을 나란히 세웁니다.
        indices = np.arange(self.X.shape[0])
        # [1차]: shuffle 옵션이 켜져 있으면 인덱스 배열을 제자리에서 무작위로 섞습니다.
        # [2차]: 모델이 문제 순서를 외우지 못하도록 번호표를 골고루 섞어줍니다.
        if self.shuffle:
            self._rng.shuffle(indices)
        # [1차]: batch_size 간격으로 인덱스를 잘라 해당 미니배치 (X, y)를 반환합니다.
        # [2차]: 섞인 번호표에서 한 묶음씩 뽑아 문제와 정답을 세트로 건네줍니다.
        for start in range(0, self.X.shape[0], self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            yield self.X[batch_idx], self.y[batch_idx]


# [1차]: 2차원 비선형 분류 문제인 XOR 진리표 데이터셋을 생성하는 함수입니다.
# [2차]: 두 입력이 다르면 1, 같으면 0이 되는 고전적인 4개짜리 퀴즈 데이터를 만듭니다.
def make_xor_dataset(repeat: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Generate the classic 2D XOR classification dataset."""
    # [1차]: 반복 횟수가 1 미만이면 예외를 발생시킵니다.
    # [2차]: 최소 1세트 이상은 만들어야 하므로 0 이하를 막습니다.
    if repeat <= 0:
        raise ValueError("repeat must be a positive integer.")
    # [1차]: XOR 입력 4개 조합(4x2)과 정답 라벨(4x1)을 float64 배열로 생성합니다.
    # [2차]: (0,0)->0, (0,1)->1, (1,0)->1, (1,1)->0 네 가지 경우의 표를 만듭니다.
    X_base = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    y_base = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)
    # [1차]: repeat이 1이면 기본 4샘플을 그대로 반환하고, 크면 np.tile로 복제해 반환합니다.
    # [2차]: 필요하면 같은 퀴즈 세트를 여러 번 복사해서 양을 늘려줍니다.
    if repeat == 1:
        return X_base, y_base
    return np.tile(X_base, (repeat, 1)), np.tile(y_base, (repeat, 1))


# [1차]: 지정 디렉터리에 없는 MNIST .gz 파일을 urllib.request로 자동 다운로드합니다.
# [2차]: 책상(data_dir)에 없는 파일만 골라서 온라인 창고에서 자동으로 받아옵니다.
def download_mnist(
    data_dir: str = "data/mnist",
    base_url: str = MNIST_BASE_URL,
) -> None:
    """Download missing MNIST UBYTE ``.gz`` files using stdlib ``urllib``."""
    # [1차]: 대상 디렉터리가 없으면 상위 폴더까지 함께 생성합니다.
    # [2차]: 파일을 보관할 서랍이 없으면 새로 만듭니다.
    os.makedirs(data_dir, exist_ok=True)
    # [1차]: 4개의 MNIST 파일 중 로컬에 없는 파일만 URL에서 내려받습니다.
    # [2차]: 이미 받은 파일은 건너뛰고 빠진 파일만 다운로드해 시간을 아낍니다.
    for filename in MNIST_FILES.values():
        dest = os.path.join(data_dir, filename)
        if not os.path.exists(dest):
            url = f"{base_url.rstrip('/')}/{filename}"
            urllib.request.urlretrieve(url, dest)


# [1차]: IDX3 UBYTE 압축 이미지 파일을 읽어 (N, H, W) uint8 배열로 직접 파싱합니다.
# [2차]: 압축된 2진수(0과 1) 덩어리의 헤더 표지를 읽고 28x28 흑백 사진 여러 장으로 복원합니다.
def parse_idx_images(gz_path: str) -> np.ndarray:
    """Parse an IDX3 UBYTE gzip file into a uint8 array of shape ``(N, H, W)``."""
    # [1차]: gzip 스트림을 바이너리 읽기 모드("rb")로 열어 앞쪽 16바이트 헤더와 본문을 읽습니다.
    # [2차]: 압축 봉투를 뜯어 맨 앞 16바이트 설명서(헤더)와 나머지 픽셀 데이터를 꺼냅니다.
    with gzip.open(gz_path, "rb") as f:
        header = f.read(16)
        # [1차]: 헤더가 16바이트 미만이면 손상된 파일로 간주합니다.
        # [2차]: 설명서가 찢어져 덜 들어있으면 오류를 알립니다.
        if len(header) < 16:
            raise ValueError(f"Corrupted IDX image header in {gz_path}.")
        # [1차]: 빅엔디안(">") 부호 없는 4바이트 정수 4개("IIII")로 매직넘버·개수·행·열을 언패킹합니다.
        # [2차]: 16바이트 설명서를 4바이트씩 4등분해 "파일 종류, 사진 수, 세로, 가로" 숫자로 해독합니다.
        magic, num_images, rows, cols = struct.unpack(">IIII", header)
        # [1차]: IDX3 이미지 매직 넘버(2051)가 아니면 잘못된 파일로 예외를 발생시킵니다.
        # [2차]: 정품 이미지 파일 인증 도장(2051)이 아니면 읽기를 중단합니다.
        if magic != 2051:
            raise ValueError(f"Invalid IDX image magic number {magic} (expected 2051).")
        # [1차]: 헤더 뒤의 모든 픽셀 바이트를 한 번에 읽어옵니다.
        # [2차]: 설명서 뒤에 붙어 있는 모든 사진의 픽셀 데이터를 통째로 꺼냅니다.
        payload = f.read()

    # [1차]: 실제 바이트 길이가 (사진 수 × 세로 × 가로)와 일치하는지 검증합니다.
    # [2차]: 사진 장수와 픽셀 수가 설명서와 딱 맞는지 검수합니다.
    expected_bytes = num_images * rows * cols
    if len(payload) != expected_bytes:
        raise ValueError(
            f"Image payload size mismatch: got {len(payload)}, expected {expected_bytes}."
        )
    # [1차]: 바이트 버퍼를 복사 없이 uint8 배열로 해석한 뒤 (N, rows, cols) 모양으로 재구성합니다.
    # [2차]: 길게 늘어진 바이트 줄을 28x28 사진 N장의 앨범 형태로 접어 반환합니다.
    return np.frombuffer(payload, dtype=np.uint8).reshape(num_images, rows, cols)


# [1차]: IDX1 UBYTE 압축 라벨 파일을 읽어 (N,) uint8 배열로 직접 파싱합니다.
# [2차]: 압축된 정답지 바이너리의 8바이트 표지를 읽고 0~9 숫자 정답 배열로 복원합니다.
def parse_idx_labels(gz_path: str) -> np.ndarray:
    """Parse an IDX1 UBYTE gzip file into a uint8 array of shape ``(N,)``."""
    # [1차]: gzip 파일을 열어 앞쪽 8바이트 헤더와 본문을 읽습니다.
    # [2차]: 정답지 압축 봉투에서 8바이트 설명서와 정답 숫자를 꺼냅니다.
    with gzip.open(gz_path, "rb") as f:
        header = f.read(8)
        if len(header) < 8:
            raise ValueError(f"Corrupted IDX label header in {gz_path}.")
        # [1차]: 빅엔디안 4바이트 정수 2개(">II")로 매직넘버와 라벨 개수를 언패킹합니다.
        # [2차]: 8바이트 설명서에서 "정답지 종류(2049)"와 "정답 개수"를 읽어냅니다.
        magic, num_labels = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"Invalid IDX label magic number {magic} (expected 2049).")
        payload = f.read()

    # [1차]: 바이트 길이가 라벨 개수와 일치하는지 검증합니다.
    # [2차]: 정답 개수가 설명서와 딱 맞는지 검수합니다.
    if len(payload) != num_labels:
        raise ValueError(
            f"Label payload size mismatch: got {len(payload)}, expected {num_labels}."
        )
    # [1차]: 바이트 버퍼를 1차원 uint8 배열로 변환해 반환합니다.
    # [2차]: 각 사진에 해당하는 0~9 숫자 정답 목록을 돌려줍니다.
    return np.frombuffer(payload, dtype=np.uint8)


# [1차]: MNIST 학습/테스트 4개 파일을 로드해 정규화·평탄화된 NumPy 배열 튜플로 반환합니다.
# [2차]: 다운로드 → 압축 해제 → 픽셀 0~1 스케일링 → 784칸 일렬 펼치기까지 한 번에 끝내는 통합 로더입니다.
def load_mnist(
    data_dir: str = "data/mnist",
    normalize: bool = True,
    flatten: bool = True,
    auto_download: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST train/test splits directly from raw UBYTE ``.gz`` files."""
    # [1차]: auto_download가 True이면 빠진 파일을 먼저 자동 다운로드합니다.
    # [2차]: 책상에 파일이 없으면 자동으로 온라인 창고에서 챙겨옵니다.
    if auto_download:
        download_mnist(data_dir=data_dir)

    # [1차]: 4개 파일의 전체 경로를 조합하고 존재 여부를 확인합니다.
    # [2차]: 4개 파일이 모두 제자리에 있는지 최종 출석 체크를 합니다.
    paths = {key: os.path.join(data_dir, fname) for key, fname in MNIST_FILES.items()}
    for path in paths.values():
        if not os.path.exists(path):
            raise FileNotFoundError(f"MNIST file not found: {path}")

    # [1차]: UBYTE 파서로 이미지를 float64로, 라벨을 int64로 로드합니다.
    # [2차]: 픽셀은 소수점 계산용 float64로, 정답 번호는 정수 int64로 변환해 불러옵니다.
    X_train = parse_idx_images(paths["train_images"]).astype(np.float64)
    y_train = parse_idx_labels(paths["train_labels"]).astype(np.int64)
    X_test = parse_idx_images(paths["test_images"]).astype(np.float64)
    y_test = parse_idx_labels(paths["test_labels"]).astype(np.int64)

    # [1차]: normalize가 True이면 0~255 픽셀 값을 255.0으로 나누어 [0.0, 1.0] 범위로 정규화합니다.
    # [2차]: 숫자가 너무 커서 학습이 흔들리지 않게 밝기 값을 0~1 사이로 맞춰줍니다.
    if normalize:
        X_train = X_train / 255.0
        X_test = X_test / 255.0
    # [1차]: flatten이 True이면 (N, 28, 28) 2D 이미지를 (N, 784) 1D 벡터로 펼칩니다.
    # [2차]: Linear 레이어가 입력으로 받을 수 있도록 28×28 격자를 784칸 한 줄로 쭉 폅니다.
    if flatten:
        X_train = X_train.reshape(X_train.shape[0], -1)
        X_test = X_test.reshape(X_test.shape[0], -1)

    # [1차]: (학습 이미지, 학습 라벨, 테스트 이미지, 테스트 라벨) 4-튜플을 반환합니다.
    # [2차]: 바로 모델 학습에 투입할 수 있는 완성된 4종 데이터 세트를 돌려줍니다.
    return X_train, y_train, X_test, y_test
