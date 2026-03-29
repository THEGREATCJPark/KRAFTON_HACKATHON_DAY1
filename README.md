<div align="center">

# MultiplierBoard
### Tiny Transformer for 6-bit Binary Multiplication

<p>
  <img alt="P1" src="https://img.shields.io/badge/P1-46-0A66C2">
  <img alt="P2" src="https://img.shields.io/badge/P2-12,546-6F42C1">
  <img alt="Acc2" src="https://img.shields.io/badge/Acc_2-100%25-2DA44E">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-Transformer-EE4C2C">
  <img alt="Status" src="https://img.shields.io/badge/Portfolio-Cleaned_Up-black">
</p>

**Started with an AI-assisted vibe-coding workflow.**  
**Finished with an exact hand-coded multiplier and a tiny trained transformer.**

해커톤 제한 시간 안에 만든 결과물을, 원래 요구사항 기준에 맞춰 다시 정리한 포트폴리오 저장소입니다.
</div>

---

## 프로젝트 한눈에 보기

이 프로젝트는 **6비트 이진수 곱셈을 수행하는 초소형 트랜스포머**를 만드는 해커톤 과제를 기반으로 합니다.

문제는 두 갈래였습니다.

- **Problem 1-1**: 손으로 설계한 가중치만으로 **정확한 곱셈**을 수행하는 모델 만들기
- **Problem 1-2**: 학습 가능한 구조 중에서 **파라미터를 최대한 적게** 쓰면서 **99% 이상 정확도** 달성하기

제가 남기고 싶었던 포인트는 단순합니다.

> "바이브코딩으로 시작했더라도, 최종 결과물이 **작동하고**, **설명 가능하고**, **재현 가능하다면** 충분히 포트폴리오가 될 수 있다."

---

## 핵심 결과

| Problem | 내용 | 결과 |
|---|---|---:|
| **P_1** | exact hand-coded model | **46 params** |
| **P_2** | trained tiny transformer | **12,546 params** |
| **Acc_2** | exact rollout accuracy on 10,000 random samples | **100.0000%** |
| Optional check | exhaustive exact rollout on all 4,096 pairs | **100.0000%** |

### Problem 1-1
- `partial products -> column sums -> carry -> parity` 구조로 이진 곱셈을 분해
- preserved code 기준 **4,096 / 4,096 exact**
- 핵심은 곱셈을 “블랙박스 학습”이 아니라 **구조적 계산 과정**으로 설계했다는 점

### Problem 1-2
- `d_model=32`, `n_heads=4`, `d_ff=128`, `R=12`, `bias=False`
- **12,546 unique trainable parameters**
- fixed sinusoidal positional encoding + shared recurrent decoder block + tied embedding/output head
- 최종 결과:
  - **10,000 random samples exact rollout acc = 100.0000%**
  - **all 4,096 pairs exact rollout acc = 100.0000%**

---

## Training Curve

<p align="center">
  <img src="assets/p2_training_curve.png" alt="Problem 1-2 training curve" width="760">
</p>

P_2 preserved run log:

```text
Device: cuda
Config: d_model=32, n_heads=4, d_ff=128, R=12, bias=False
Unique trainable params: 12,546
Epoch 001/200 | loss=0.718156 | lr=9.999383e-04
Epoch 020/200 | loss=0.175464 | lr=9.755283e-04
Epoch 040/200 | loss=0.063798 | lr=9.045085e-04
Epoch 060/200 | loss=0.030050 | lr=7.938926e-04
Epoch 080/200 | loss=0.014664 | lr=6.545085e-04
Epoch 100/200 | loss=0.000121 | lr=5.000000e-04
Epoch 120/200 | loss=0.000028 | lr=3.454915e-04
Epoch 140/200 | loss=0.000008 | lr=2.061074e-04
Epoch 160/200 | loss=0.000010 | lr=9.549150e-05
Epoch 180/200 | loss=0.000001 | lr=2.447174e-05
Epoch 200/200 | loss=0.000000 | lr=0.000000e+00

Final exact rollout acc on 10,000 random samples: 100.0000%
Optional exhaustive exact rollout acc on all 4,096 pairs: 100.0000%
```

---

## What I Actually Built

### 1) Problem 1-1 — exact hand-coded model

```mermaid
flowchart LR
    I[Input tokens<br/>A0..A5, B0..B5] --> ATTN[Broadcast self-attention]
    ATTN --> PAIRS[36 tied pair gates<br/>Ai AND Bj]
    PAIRS --> COLS[Column readout<br/>sum by i+j]
    COLS --> CARRY[Carry reconstruction<br/>from scaled prefix sums]
    CARRY --> PARITY[Parity readout]
    PARITY --> OUT[Product bits P0..P11]
```

이 모델은 binary long multiplication을 그대로 따라갑니다.

- 각 입력 비트를 self-attention으로 읽어오고
- 모든 `a_i AND b_j` partial product를 만들고
- 같은 대각선(`i + j`)에 있는 값들을 합친 뒤
- prefix 기반 carry를 복원하고
- 마지막으로 parity를 읽어 최종 product bit를 출력합니다.

즉, **곱셈 알고리즘을 해석 가능한 계산 그래프로 압축한 구조**입니다.

### 2) Problem 1-2 — tiny recurrent transformer

```mermaid
flowchart LR
    TOK[Token embedding] --> POS[+ fixed sinusoidal position]
    POS --> MASK[prefix-LM mask]
    MASK --> BLOCK[Shared decoder block]
    BLOCK --> LOOP[repeat R = 12]
    LOOP --> LN[Final LayerNorm]
    LN --> HEAD[Tied LM head]
    HEAD --> OUT[Autoregressive rollout of P0..P11]
```

P_2는 “작은 GPT 흉내”가 아니라, **정해진 형식의 이진 연산 문제에 맞춘 파라미터 효율형 구조**를 목표로 했습니다.

핵심 설계 포인트:

- **shared decoder block**을 여러 번 반복해서 깊이는 확보하고 파라미터는 절약
- **fixed sinusoidal positional encoding**으로 학습 파라미터 증가 방지
- **tied embedding / output head**로 토큰 관련 파라미터 재사용
- **prefix-LM mask**로 입력 12토큰을 보고 출력 12토큰을 autoregressive하게 생성

---

## 왜 이 프로젝트가 포트폴리오로 의미가 있나

이 저장소는 단순한 “토이 모델 학습” 기록이 아닙니다.

### 보여주고 싶은 역량

- **문제 분해 능력**  
  곱셈을 partial products, column sums, carry, parity로 분해해 모델 구조에 반영

- **파라미터 효율 설계**  
  작은 vocabulary, fixed-format sequence, weight tying, recurrent sharing을 이용해 모델 크기 절약

- **설명 가능한 구현**  
  P_1은 단순히 맞는 출력이 아니라, 왜 맞는지 설명 가능한 구조를 목표로 구성

- **AI-assisted workflow를 결과물로 바꾸는 능력**  
  빠르게 탐색하고, 살아남은 아이디어를 코드/리포트/재현 가능한 형태로 정리

---

## 산출물

- [Portfolio Report PDF](./multiplierboard_portfolio_report.pdf)
- [Single Python Submission File](./multiplierboard_portfolio_submission.py)

리포트에는 다음이 포함되어 있습니다.

- 아키텍처 설명
- P_1 approach & correctness proof
- P_2 approach
- training curve
- ablations / failed attempts 요약

---

## 실행 방법

```bash
# Problem 1-1 exact verification
python multiplierboard_portfolio_submission.py --mode p1_verify

# Problem 1-2 architecture build / parameter count
python multiplierboard_portfolio_submission.py --mode p2_build

# Problem 1-2 training with the fixed protocol
python multiplierboard_portfolio_submission.py --mode p2_train
```

권장 환경:

- Python 3.10+
- PyTorch
- CUDA 사용 가능 시 학습 속도 향상

---

## 정직한 메모

원래 해커톤 제출은 제한 시간 때문에 패키징이 아쉬웠습니다.

- single-file 정리
- training curve 포함
- 보고서 구성 보강

이 저장소는 그 결과물을 **요구사항에 맞게 다시 정리한 포트폴리오 버전**입니다.

그래서 이 리포지토리는 “완벽한 실전 제출본”보다는,

> **짧은 시간 안에 문제를 실제로 풀어냈고, 그 후에 그 결과를 더 설명 가능하고 보기 좋게 다듬은 작업물**

에 가깝습니다.

---

## 한 줄 요약

**바이브코딩으로 출발했지만, 결국은 exact hand-coded multiplier + 12,546-parameter recurrent transformer + 100% exact rollout accuracy까지 만든 프로젝트.**
