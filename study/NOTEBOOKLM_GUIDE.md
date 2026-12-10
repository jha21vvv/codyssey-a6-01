# 🎙️ Google NotebookLM 학습 및 팟캐스트(Audio Overview) 기획 가이드

> [!IMPORTANT]
> ### 📦 NotebookLM 업로드 추천 소스 파일 체크리스트 (가장 먼저 업로드하세요!)
> 아래 **4개 파일**을 Google NotebookLM 새 노트북의 소스로 함께 업로드하면 코드 구조·수학 원리·실험 결과·주니어 비유가 입체적으로 연결된 최고 품질의 팟캐스트가 생성됩니다.
>
> - [ ] `NOTEBOOKLM_FULL_SOURCE.txt` — 순수 프로덕션 소스 코드 전체 (2단 주석 포함, 테스트/가이드 제외)
> - [ ] `study/스터디.md` — 과제 요구사항 전문, 1:1 매핑표, 일상 비유, 다이어그램 해설
> - [ ] `study/REPORT.md` — Gradient Checking 검증 로그, Zero vs Random vs He 실험 분석, 엣지 케이스
> - [ ] `study/3개월차_주니어_완전정복_가이드.md` — 전문용어 선정의, 차트 해독법, 초보자 Q&A
>
> *(소스 코드 수정 후 `python scripts/build_notebooklm_source.py`를 실행하면 `NOTEBOOKLM_FULL_SOURCE.txt`가 즉시 갱신됩니다.)*

---

## 1. 팟캐스트 콘셉트 & 호스트 페르소나

- **호스트 A (시니어 DL 프레임워크 아키텍트)**: PyTorch 내부 동작을 꿰뚫고 있으며, "왜 구현 → 검증 → 실험 순서로 가야 하는가"의 엔지니어링 철학을 짚어줍니다.
- **호스트 B (3개월 차 주니어 멘토)**: 수식이 나오면 바로 일상 비유(도미노, 정산 영수증, 복제 인간, 등산가)로 번역해 청취자가 귀로만 들어도 머리에 그림이 그려지게 이끕니다.

### 대화 유도 핵심 질문 리스트
1. "PyTorch에서 `loss.backward()` 한 줄만 치면 끝나는 걸, 왜 굳이 NumPy로 `Tensor`와 `build_topo`부터 직접 만들어봤을까요?"
2. "미분 공식대로 짰다고 생각했는데 왜 `gradient_check.py`로 중앙 차분 수치 미분(`ε=1e-5`)과 비교해서 `1e-7` 이하인지 증명해야 하나요?"
3. "가중치를 전부 `0`으로 초기화하면 왜 50 Epoch을 돌려도 Loss가 `0.250000`에서 단 0.0001도 안 내려갈까요?"
4. "브로드캐스팅으로 `(N, D) + (1, D)` 편향을 더했을 때, 역전파에서 `unbroadcast`로 축 합산(`np.sum`)을 안 하면 무슨 일이 벌어지나요?"
5. "순수 NumPy 코드로 MNIST 60,000장 원본 바이너리(UBYTE)를 직접 파싱해서 1 Epoch 만에 95.76%를 달성한 비결은 무엇인가요?"

---

## 2. 핵심 기술적 결정 3가지 & 일상 비유 모음

| 기술적 결정 | 핵심 내용 | 팟캐스트용 일상 비유 |
| :--- | :--- | :--- |
| **1. 반복형 DFS 위상 정렬 (`build_topo`)** | 재귀 대신 명시적 스택으로 계산 그래프를 정렬해 `RecursionError` 방지 | "요리가 완성된 접시에서 재료 손질 순서표를 거꾸로 적고, 역순으로 도미노를 쓰러뜨리는 작업" |
| **2. 중앙 차분 수치 미분 (`grad_check.py`)** | `[f(x+ε) - f(x-ε)] / (2ε)`로 해석적 기울기를 `3.36e-10` 오차까지 교차 검증 | "복잡한 암산(역전파)이 맞는지 저울에 무게를 ±0.00001g씩 올려 직접 재보는(수치 미분) 건강검진" |
| **3. He Init vs Zero Init** | Zero는 대칭성 고착(실패), Random은 분산 폭주, He는 ReLU 절반 차단을 `√(2/n_in)`으로 보정 | "Zero는 모두 똑같이 움직이는 복제 인간, He는 절반이 꺼지는 전구(ReLU)에 맞춰 밝기를 2배 보정한 조명" |

---

## 3. 3개월 차 주니어가 반드시 깨달아야 할 청취 포인트 3가지

1. **자동 미분은 마법이 아니라 `위상 정렬 + 클로저(_backward) + 누적(+)` 3박자다.**
2. **딥러닝 디버깅의 제1원칙은 "학습을 돌리기 전에 Gradient Checking으로 역전파 무결성부터 증명하는 것"이다.**
3. **모델이 학습되지 않을 때 코드 버그뿐만 아니라 초기화(Zero/Random)로 인한 대칭성 고착이나 분산 소실·폭주도 핵심 원인이다.**

---

## 4. Customize Audio Overview 복사용 프롬프트

### 🇰🇷 한국어 전용 프롬프트
```text
두 명의 호스트(시니어 딥러닝 프레임워크 아키텍트와 3개월 차 주니어 개발자 멘토)가 나누는 한국어 기술 팟캐스트로 진행해 주세요.
단순히 코드를 줄줄 읽지 말고, '구현(NumPy AutoGrad) → 검증(Gradient Checking 3.36e-10) → 실험(Zero Init 대칭성 실패 vs He Init XOR 100% & MNIST 1-Epoch 95.76%)'의 서사를 따라가며 이야기해 주세요.
특히 브로드캐스팅 역전파(unbroadcast), 반복형 DFS 위상 정렬, Log-Sum-Exp 수치 안정성, Zero Init 실패 원인을 3개월 차 주니어도 출근길에 귀로 듣고 무릎을 칠 수 있는 일상 비유로 풀어 설명해 주세요.
```

### 🇺🇸 English Prompt
```text
Create an engaging deep-dive podcast between a Senior Deep Learning Framework Architect and a Junior Developer Mentor.
Follow the engineering narrative of "Build (Pure NumPy AutoGrad) -> Verify (Central-Difference Gradient Checking with max relative error 3.36e-10) -> Experiment (Reproducing Zero Init symmetry failure vs He Init achieving 100% on XOR and 95.76% 1-epoch test accuracy on raw UBYTE MNIST)".
Translate core concepts like iterative DFS topological sort, unbroadcasting gradients, Log-Sum-Exp numerical stability, and why He initialization scales variance by sqrt(2/n_in) for ReLU into vivid everyday analogies accessible to a 3-month junior developer.
```
