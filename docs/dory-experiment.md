# Dory2.0 실험 일지

[한영 64개 입력 결과](#두-출처를-바꾼-64개-입력의-cpu-결과) · [출처 신뢰도와 복원](#과거-출처에-대한-신뢰도를-조절한-결과) · [처리 시간과 메모리](#두-출처의-공통-구간을-한-번만-계산한-결과) · [답변 유보](#32개-중-24개에만-답한-결과)

[처음 설계](dory-base.md) · [GPU 비교 사전 등록](https://github.com/JDeun/relational-tool-memory/commit/7f69a019e8644942bd51de4fc8cca008d5eb4787) · [NVIDIA 체크포인트](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be)

## 결과를 읽는 순서

| 구분 | 무엇을 확인했는가 |
|---|---|
| [마지막 층 직전 쓰기 30개 경로](#즉시-쓰기와-지연-쓰기를-비교한-30개-경로의-결과) | 단독 52/64, 분리 단독 58, 지연 RTM과 최고 직접은 같은 60개를 맞혔다. [한국어 오답](#네-오답이-모두-한국어-긍정인-이유를-좁히기)과 [부호 및 자원 민감도](#최종-보정-진단과-자원-민감도-결과)를 확인했다. |
| [지목 본문 분리 24개 경로](#지목한-보고서의-본문을-분리한-24개-경로의-결과) | 단독 54/64, 분리 단독 58, 최고 직접 60, 주 후보 61이었다. 초기 RTM 뒤 최종 벡터 합산은 62였다. [시간과 메모리](#분리-후-시간과-메모리) 및 [잘못된 출처 선택](#지목-하나가-잘못되면-뒤집히는-우위)을 검산했다. |
| [중간 부호 조절 20개 경로](#두-지목의-중간-판독-부호를-사용한-20개-경로의-결과) | 단독 53/64, 주 후보 51, 최고 직접 57이었다. [상충 두 건을 잃었고](#상충에서-잃은-두-답) [정답당 시간이 12.41% 길었다](#비용과-실행-순서의-영향). |
| [두 상태 비교 16개 경로](#같은-질문의-두-상태를-비교한-16개-경로의-결과) | 단독 51/64, 주 후보 50, 제약 RTM과 직접 최고 52였다. 주 후보의 답은 모두 [점수 차이 증폭으로 재현 가능한 범위](#증폭만으로-재현할-수-있었던-답)에 있었다. |
| [마지막 질의 14개 경로](#마지막-질의-14개-경로의-실측-결과) | 단독과 새 후보는 같은 53/64, 기존 RTM 56, 직접 최고 57이었다. [출처 지목의 효과](#지목-문장과-본문-개입을-분리한-결과)와 [기존 릿지 RTM의 192개 고정 비교](#세-묶음에서-반복한-고정-대조)를 확인했다. |
| [반복층 보존 12개 경로의 결과](#반복층-기억-보존-12개-경로의-실제-결과) | 후보와 단독은 같은 54개를 맞혔고 최고 직접 계산은 53개였다. [출처 점수 보정](#출처-간-점수-차이를-반영한-보조-판정)에서 상충 두 개를 더 맞히고 불변 두 개를 잃었다. |
| [쓰기 한도 17개 경로의 결과](#쓰기-한도를-적용한-17개-경로의-실제-결과) | 단독 59/64, 후보 61/64, 최고 직접 계산 62/64였다. 정답당 시간 차이 4.12%는 기준을 통과했다. [공통 오답](#모든-경로가-함께-놓친-질문)과 [동일 계수 반복 검증](#두-시험에서-같은-계수를-쓴-128개-입력)을 함께 확인했다. |
| [오류 교정 실측](#오류-교정-14개-경로의-실제-비교-결과) | 64개 중 단독 46개, 후보 RTM 50개, 직접 계산 최고 57개였다. RTM은 단독보다 정답당 6.92% 빨랐지만 최고 직접 계산보다 13.98% 느렸다. [정정과 철회](#오류-교정의-출처-변경과-복원)도 검산했다. |
| [이전 4B 모델 실측](#공통-상태-실측과-고정-비교-결과) | GB10 CPU의 한영 64개 입력에서 단독 47개, 내부 RTM 54개, 직접 X 55개를 맞혔다. 비용과 정정 복원, [두 묶음 반복 비교](#두-묶음에서-동일한-기존-rtm을-비교한-결과)를 함께 기록했다. |
| [훈련 내부 진단](#쓰기-한도를-둔-훈련의-결과) | 5% 쓰기 한도를 학습에 반영했다. 명시적 보고서 차이를 유지한 주 후보는 실패했다. [같은 수의 계수를 쓴 직접 계산](#직접-반응-추정-결과)도 비교했다. 숫자는 훈련 중 일부를 빼고 구한 1차 근사다. |
| [경험을 믿는 강도](#연속-신뢰도의-한계) | 같은 훈련 자료에서 보고서 차이에 주는 신뢰도를 조절하는 것만으로는 [다시 학습한 대조](#고정된-계수에서-보고서-차이만-무시한-결과)를 따라잡지 못했다. |
| [문항별 내부 쓰기](#문항별-보정과-훈련-평균의-차이) | 한 상황씩 제외한 근사에서 문항별 보정과 같은 언어의 훈련 평균이 64개 중 63개에서 같은 답을 냈다. [같은 질문 안에서 출처별 방향을 바꾼 대조](#보류한-상황에서-내부-쓰기의-방향과-크기를-바꾼-결과)도 확인했다. |
| [재조회 개입](#복제-해제-개입의-결과) | 복제본을 새 응답으로 바꿀 수 있는 합성 도구에서 과거와 현재를 결합하면 세 가지 사전 조건을 통과했다. 과거와 무관하거나 반전되면 현재만 활용하는 쪽이 앞섰다. |
| [출처 선택의 상한](#여덟-번의-출처-선택만-개선했을-때의-한계) | 공통 RTM의 언어 응답을 고정한 합성 비교에서, 세계를 알고 8회 독립 관측을 받아도 기대 정답 상한은 25.5586/32다. 일반 재조회를 쓴 공통 직접 X는 25.6063개였다. |
| [출처를 바꾼 상태의 차이](#지목한-출처를-바꾼-차이의-훈련-결과) | 답 직전 두 상태의 차이에서 같은 언어의 훈련 평균을 제거한 내부 경로는 훈련 근사 44/64였다. 차이 항을 추론 시 없애도 답이 모두 같아 후속 실측에서 제외했다. |
| [반복층 기억의 수학 검증](#반복층-내부-쓰기의-산술-검증) | 작은 무작위 모델에서 한 번의 개입을 검산했다. [릴레이 모의시험](#이웃을-계속-보호할-때의-정확도)에서 이웃을 지켰지만 수정 대상 정확도가 내려갔다. |
| [반복층 기억 보존 시험 준비](#반복층-기억-보존-12개-경로의-재현-순서) | 17개 경로의 봉인과 검산 후 [독립 실행을 시작](#12개-경로의-반복층-기억-보존-시험-시작)했다. |
| [재설정과 동시 수정](#재설정과-읽기-직전-동시-수정의-결과) | 합성 릴레이에서 두 부호의 동시 수정은 내부 비교 기준을 통과했다. 직접 판독에 1.21∼1.33%p 뒤졌다. 과거 신뢰도가 반전되면 현재 검사만으로 신뢰도를 추정하는 편이 유리했다. |
| [두 부호 동시 수정의 한도](#두-부호의-최소-수정량과-최악의-환경에서의-상한) | 두 릴레이와 5% 제약하에서 최악의 환경을 기준으로 읽기 직전 최적 수정은 82.6428%, 직접 판독은 83.8793%였다. |
| [두 주소 분리](#주소-분리와-읽기-오차의-결과) | 새 합성 조건에서 직교화와 읽기 오차를 고려한 수정으로 두 답의 동시 정답률이 올랐다. A만 보면 악화됐고 직접 판독보다 낮았다. |
| [질문에 따라 보고서 본문 다시 읽기](#본문-어텐션의-독립-검산-결과) | 무작위 텐서 48개 조건에서 전체 확률 재배치와 마지막 질의만 쓰는 계산이 일치했다. |
| 사전 등록과 재현 | [14개 경로의 오류 교정](#오류-교정-실측의-재현-순서) · [17개 경로의 쓰기 방향 대조](#17개-경로의-재현-순서) · [두 시험에서 같은 계수 비교](#64행-계수-반복-검증-재현) |

## CPU 예비 시험 사전 등록

GB10에서 다른 vLLM 작업이 GPU를 사용하고 있다. 그 작업을 중지하지 않고 CPU로 경로를 검증한다. GPU 본 실험의 평가 상황과 정답은 열지 않는다. 예비 시험의 결과로 본 실험의 설정도 바꾸지 않는다.

- R9749의 **훈련 영역 안에서만** 앞 네 상황과 뒤 네 상황을 나눈다. 각 상황 번호 j = 0…7에서 질문 j%2, 언어 (j//2)%2를 사용한다. 각 질문에서 무작위 순서의 첫 두 쌍, 양쪽 출처를 사용한다. 훈련 16개와 별도 예측 16개다. 각 출처는 같은 비중으로 평가한다. 도구 이력까지 결합하는 검증은 별도 GPU 본 실험에 남긴다.
- 본 실험과 동일한 Dory 1회·2회와 5개 경로, 같은 릿지 식과 이동 상한을 쓴다. CPU에서는 FP32 삼각행렬 풀이로 통일한다. 프로세스 메모리는 각 경로를 별도 fork로 시작해 Linux 최대 RSS와 시작 RSS를 기록한다. 배치 8의 2개 표본을 교차한다(975301). 모델은 미리 적재하고 워밍업한다. 메모리·시간은 CPU 자료이며 같은 시스템의 다른 작업과 대역폭을 공유할 수 있다. 표본 수가 적어 p95나 통계적 우위는 주장하지 않는다.
- 평가용 입력만 따로 보내고, 예측 원본을 GitHub에 봉인한 후에 훈련 영역의 남겨 둔 정답과 결합한다. 결과가 좋아도 이 예비 시험만으로 채택하지 않는다.

## 비교에서 같은 것과 다른 것

모든 경로에 동일한 두 보고서와 A 또는 B를 쓰라는 문장이 들어간다. Dory 단독도 출처 선택을 받는다. 따라서 주어진 근거를 어떻게 사용하는지를 묻는다. 도구를 처음부터 스스로 호출하는 능력은 이 비교로 판정하지 않는다.

| 경로 | 조작 |
|---|---|
| Dory 단독 | 추가 파라미터 없이 마지막 위치에서 다음 한 토큰의 ` Yes`와 ` No` 점수 차이를 사용 |
| 직접 X 및 Z | 같은 판단 점수에 각각 입력 블록 또는 최종 블록의 특징으로 학습한 외부 선형 보정을 더함 |
| RTM | 입력 14개 층의 결과를 보존하고 작업 상태 마지막 위치에만 한 번 가산한 후 Dory의 반복과 출력 층을 실행 |
| 반복 뒤 쓰기 | 반복이 끝난 작업 상태에 한 번 가산하고 출력 층을 실행 |

[경로 구현](../research/evaluations/rtm_repair_memodaydory_read.py) · [학습](../research/evaluations/rtm_repair_memodaydory_train.py) · [수식 구현](../research/evaluations/rtm_repair_memodaydory_fit.py)

입력 특징 $x$는 답변 직전 상태, 선택 보고서와 나머지 보고서의 마지막 상태 차이를 각각 단위 노름으로 만든 뒤 상수 1을 붙인다. 직접 X와 내부 쓰기가 같은 특징을 사용한다. 반복 수별로 $b$를 원본 점수 차이, $y$를 이진 정답이라 하고 잔차 $r=4y-2-b$를 학습한다. 내부 쓰기는 상태에 대한 점수 차이의 기울기를 훈련 표본에서 구하고 상위 네 방향 $V$에 투영해 $G$를 만든다. 직접 계산은 $G$의 원소를 모두 1로 두고 열을 하나 쓴다.

$$
K=(XX^T)\odot (GG^T),\qquad
\lambda=0.1\,\|G\|_F^2/n,\qquad
W=X^T\operatorname{diag}((K+\lambda I)^{-1}r)G .
$$

내부 쓰기는 $xWV$를 상태 노름의 5% 이내로 제한하고 전체 비선형 모델로 예측한다. 내부 쓰기 파라미터 수는 36,868개, 직접 계산은 6,145개다. 같은 입력과 반복 수를 통제했고 파라미터 수와 실행 비용은 다르다. 이 때문에 자원 비교가 별도로 필요하다. 어댑터와 상태는 질문마다 계산한다. Dory 본체의 가중치는 바꾸지 않는다.

## 계산 확인

- [NeMo의 참조 예제](https://github.com/NVIDIA-NeMo/Automodel/blob/460a256ed6ff4a03834621d2a88ccd42ae55c985/tests/unit_tests/models/dory2/fixtures/generate_reference.py)에 맞춰 작은 모델의 출력과 11개 파라미터에 대한 기울기를 [CPU에서 비교](../research/evaluations/rtm_repair_memodaydory_verify.py)했다. 독립된 시점별 갱신과 삼각행렬 풀이가 반복 1·3회에서 모두 통과했다. 참조 파일의 FP32로 반올림한 44,432개 값이 일치했다.
- GB10에서 [실제 4B 체크포인트](../research/evaluations/rtm_repair_memodaydory_core.py)의 가중치 두 파일과 토크나이저 해시를 확인했다. BF16으로 배포된 가중치를 FP32로 올려 연산한다. 가중치만 16,464,811,264바이트다. 짧은 영문 기능 점검에서 CPU 두 구현의 마지막 위치 전체 어휘 점수 최대 차이는 반복 1·2회 각각 0.00004349와 0.00004578이었다. 모델 정답률이나 GPU 성능을 의미하지 않는다.
- [R9749∼9751](../research-history/experience-trust-followup.md#r9749-dory용-한영-질문과-두-보고서)의 이력과 출처 선택은 로컬에서 준비했다. GB10에 보내는 GPU 입력 묶음에는 SQLite 정답과 이력 파일이 없다. 모든 출처에 대한 예측과 사전에 고정한 경로를 로컬에서 합친 뒤 원격 브랜치에 봉인한다.

## 재현

프로젝트 루트에서 Python 3.12 이상, NumPy와 PyTorch, safetensors, tokenizers가 필요하다. GPU는 Triton과 CUDA를 사용한다. CPU 예비 시험은 Linux의 fork와 /proc을 사용한다. `DORY_MODEL`은 위의 지정 리비전에 해당하는 로컬 폴더다. 공식 원본이나 기존 결과를 덮어쓰지 않게 새 출력 디렉터리에서 실행한다.

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_math test_repair_memodaydory_decisions
python research/evaluations/rtm_repair_reproduce.py --first 9749 --last 9751
work=$(mktemp -d)
ref=https://raw.githubusercontent.com/NVIDIA-NeMo/Automodel/460a256ed6ff4a03834621d2a88ccd42ae55c985/tests/unit_tests/models/dory2/fixtures
for f in reference.json reference.npz
do
  curl -fsSL "$ref/$f" -o "$work/$f"
done
python -c 'import sys, rtm_repair_memodaydory_verify as v; print(v.verify(sys.argv[1]))' "$work"
python "${d}_stage.py" pack pilot "$work" "$work/pilot.tgz"
python "${d}_stage.py" pack train "$work" "$work/train.tgz"
```

각 묶음은 실행 호스트에서 풀어 전용 경로로 실행한다. 아래의 `stage`는 `pilot`, `train`, `eval` 중 하나다. 첫 번째만 CPU용이다. GPU는 다른 계산 프로세스가 없을 때 기존 공용 잠금을 획득하고 실행한다.

```sh
job=$(mktemp -d)
tar -xzf "$work/$stage.tgz" -C "$job"
mkdir "$job/out"
export PYTHONPATH="$job/research/evaluations"
program="$PYTHONPATH/rtm_repair_memodaydory_$stage.py"
if [ "$stage" = pilot ]
then
  CUDA_VISIBLE_DEVICES="" nice -n 12 python -u "$program" "$DORY_MODEL" "$job/out"
else
  flock -n "$RTM_RUNTIME/rtm-ordered-gpu.lock" python -u "$program" "$DORY_MODEL" "$job/out"
fi
```

GPU 학습 결과 R9752의 JSON과 NPZ를 로컬 `research/results`에 모은 뒤 `python "${d}_stage.py" pin 9752`로 입력과 수학 검산을 확인한다. 이어 `python "${d}_stage.py" pack eval "$work" "$work/eval.tgz"`를 실행한다. R9753도 같은 방식으로 검증하고 `python "${d}_seal.py"`와 `python "${d}_stage.py" pin 9754`로 예측을 고정한다. GitHub 연구 브랜치에 원본과 해시가 반영됐는지 확인한 후에만 순서대로 `score`, `cost`, `check`를 실행하고 각 단계에서 해시를 등록한다. 번호 등록은 최초 연구 기록용이다. 이미 등록된 결과는 읽기 전용 재현기를 사용한다.

## 훈련 과적합 점검

CPU 예비 시험의 계수 학습을 마친 뒤, 평가 예측을 확인하기 전에 진단을 추가한다. [CPU 사전 등록](https://github.com/JDeun/relational-tool-memory/commit/9790f9049262abd0c966ecebfde12d8587b32c45)의 시험과 GPU 본 시험 설정은 유지한다.

훈련에 넣은 16개만 이용한다. 한 상황의 네 문항을 한꺼번에 제외하고 나머지 열두 문항으로 다시 학습한다. 내부 두 경로는 제외한 문항의 기울기에 예측 이동량을 곱해 1차 근사만 확인한다. 이동 상한과 비선형 효과는 적용하지 않는다. 훈련 때 본 문항과 제외했던 문항의 평균제곱오차, 훈련 기울기 상위 네 방향이 설명하는 제곱 노름 비율을 기록한다. 각 경로에서 보정량을 그대로 쓸 때와 아예 쓰지 않을 때의 오차도 비교한다. 여기서 기울기는 사후 분석에만 쓸 수 있다. 이 결과를 실제 추론 성능으로 해석하거나 미리 등록한 가중치를 교체하지 않는다.

### 훈련 영역의 네 상황을 한 번씩 제외한 결과

[계산 코드](../research/evaluations/rtm_repair_memodaydory_diagnostic.py) · [원본과 상황별 수치](../research/results/rtm-dory2-cpu-dev-9790f9049/diagnostic.json) · [계수와 특징](../research/results/rtm-dory2-cpu-dev-9790f9049/fit.npz) · [상태 미분 검산](../research/results/rtm-dory2-cpu-dev-9790f9049/finite.json)

다음 값은 목표 점수 ±2에 대한 평균제곱오차로, 낮을수록 좋다. 내부 쓰기 두 경로는 이동 상한을 적용하기 전 1차 근사다. 같은 상황에서 보고서만 바뀐 문항이 훈련과 검증에 동시에 들어가지 않게 나눴다.

| 경로 | 1회 훈련 | 1회 제외 | 2회 훈련 | 2회 제외 |
|---|---:|---:|---:|---:|
| Dory 단독 | 2.830 | 2.830 | 6.741 | 6.741 |
| 직접 X | 0.831 | 3.188 | 2.296 | 9.835 |
| 직접 Z | 0.220 | 1.959 | 0.260 | 4.606 |
| 반복 전 RTM | 0.082 | 1.142 | 0.117 | 2.733 |
| 반복 뒤 쓰기 | 0.090 | 1.711 | 0.051 | 2.571 |

반복 전 RTM은 훈련과 제외 상황 간 격차가 컸다. 제외 상황에서 1회는 반복 전 쓰기가, 2회는 반복 뒤 쓰기가 가장 낮았다. 직접 X는 훈련 때만 오차가 감소했다. 내부 경로가 실제 문항을 더 많이 맞히는지는 이 진단으로 알 수 없다. [미분 검산 코드](../research/evaluations/rtm_repair_memodaydory_finite.py)에서 작은 참조 모델의 반복 전과 뒤 상태를 직접 바꿔 계산한 중앙차분과 자동미분의 최대 절대 차이는 6.32×10⁻¹⁰ 미만이었다.

```sh
python "${d}_finite.py" "$work"
python "${d}_diagnostic.py" research/results/rtm-dory2-cpu-dev-9790f9049/fit.npz
```

## CPU에서 실행한 Dory2.0-4B 예비 결과

**1회 반복에서는 RTM과 두 직접 계산이 같은 한 건을 고쳤고 2회에서는 Dory 단독도 전부 맞혔다.** 이 표본에서 내부 쓰기의 독자적인 이득을 확인하지 못했다. 2회에서 더 나아질 여지도 없었다. GPU 본 실험은 별도다.

| 반복 | 경로 | 정답 / 16 | 8문항 배치 평균 초 | 문항당 환산 초 | 정답당 초 | 피크 RSS MiB | 시작 대비 증가 MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Dory 단독 | 14 | 43.26 | 5.41 | 6.18 | 17,513.1 | 946.3 |
| 1 | 직접 X | 15 | 43.76 | 5.47 | 5.83 | 17,505.4 | 938.6 |
| 1 | 직접 Z | 15 | 42.79 | 5.35 | 5.70 | 17,513.0 | 946.1 |
| 1 | 반복 전 RTM | 15 | 43.19 | 5.40 | 5.76 | 17,506.0 | 939.2 |
| 1 | 반복 뒤 쓰기 | 15 | 41.86 | 5.23 | 5.58 | 17,506.2 | 939.3 |
| 2 | Dory 단독 | 16 | 61.88 | 7.73 | 7.73 | 17,505.2 | 938.3 |
| 2 | 직접 X | 16 | 61.62 | 7.70 | 7.70 | 17,505.2 | 938.3 |
| 2 | 직접 Z | 16 | 61.55 | 7.69 | 7.69 | 17,505.0 | 938.1 |
| 2 | 반복 전 RTM | 16 | 61.92 | 7.74 | 7.74 | 17,505.8 | 938.9 |
| 2 | 반복 뒤 쓰기 | 16 | 62.23 | 7.78 | 7.78 | 17,506.3 | 939.4 |

문항당 환산 시간은 배치 시간의 1/8이며 단일 요청 지연과 다르다. 정답당 시간은 두 배치 시간의 합을 맞힌 건수로 나눈 값이다. 경로별로 두 배치만 측정해 속도 순위는 유보한다. 프로세스 최대 상주 메모리에는 FP32 모델과 상속한 메모리가 포함된다. GPU 메모리 수치와 구별해야 한다. 같은 GB10에서 별도 vLLM이 동작했고 이 실험은 CUDA를 비활성화한 채 CPU 여섯 스레드로 실행했다.

16개는 네 상황에서 두 출처를 번갈아 지목한 입력이다. 출처에 따라 답이 달라지는 여섯 문항에서 1회 Dory 단독은 4개, 내부 쓰기와 두 직접 계산은 5개를 맞혔다. 나머지 열 문항은 모두 맞혔다. 운영 트래픽이나 전체 도구 이력을 결합한 성능으로 일반화할 수 없다.

[예측 고정 커밋](https://github.com/JDeun/relational-tool-memory/commit/92bcd75d01c11c50a467090ff05b181a073ebfac) · [예측 원본](../research/results/rtm-dory2-cpu-dev-9790f9049/pilot.npz) · [측정 정보](../research/results/rtm-dory2-cpu-dev-9790f9049/pilot.json) · [채점 결과](../research/results/rtm-dory2-cpu-dev-9790f9049/scores.json) · [채점](../research/evaluations/rtm_repair_memodaydory_devscore.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_proof.py)

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
d=research/evaluations/rtm_repair_memodaydory
pilot=research/results/rtm-dory2-cpu-dev-9790f9049
python "${d}_devscore.py" "$pilot" bd8bf177f7eeb5aa4f831eee0e2e71aa5e2b8af6e5fcfb55ce4721d003982e2e
python "${d}_proof.py" "$pilot"
```

## 후속 CPU 실험 사전 등록

같은 한 문항을 여러 경로가 고쳤고 반복 2회에서는 모든 문항을 맞혔다. 다음에는 두 보고서가 실제로 충돌하는 경우에 집중한다. 두 번째 계산을 요청할 문항을 더 잘 가려내면 정확도가 같은 경우에도 비용을 줄일 수 있다.

- 기존 예비 시험의 계수를 그대로 사용한다. 별도의 8개 새 상황과 두 언어에서 A·B 출처를 번갈아 주어 32개를 만든다. 보고서 위치와 배치 순서를 무작위로 고정한다(975801). 보고서의 처음 위치, 질문, 지정 출처는 모든 경로가 동일하게 본다. 언어별 양쪽 출처에 같은 가중치를 준다. GPU 본 실험의 등대·양모 및 별도 타자기·아코디언은 여전히 사용하지 않는다.
- Dory 단독, 직접 X·Z, 반복 전 RTM의 네 경로에서 각각 반복 1회와 2회를 측정한다. 추가 후보는 자기 경로의 1회 판단에서 Yes와 No의 점수 차이 절댓값이 가장 작은 한 건만 배치마다 새로 2회 실행한다. 동점은 첫 위치를 택한다. 적응형의 시간에는 1회 전체 비용과 선택 및 1개 재실행 시간을 더한다. 메모리는 두 단계 중 큰 피크를 쓴다. 2회로 예산을 바꾸면 첫 반복의 조건도 달라져 처음부터 다시 실행해야 한다.
- 8개씩 네 배치에서 경로·반복 순서를 교차하고 각 조합을 새 CPU 자식 프로세스에서 실행한다. 고정 2회 결과와 한 건 재실행의 부호 일치를 확인한다. 1회 예측과 재실행 대상 및 모든 결과를 봉인한 뒤 정답을 연다.
- 탐색 기준은 해당 경로의 고정 2회와 같거나 더 많이 맞히면서 총시간이 10% 이상 줄고 피크가 1% 넘게 늘지 않는 것이다. 내부 적응형의 독자적 우위는 직접 X·Z 각각과 비교해 정답이 늘고 정답당 시간이 늘지 않을 때만 후속 검증 후보로 남긴다. 8개 상황만으로 일반 우위를 확정하지 않는다.

### 실행과 회수

2026-12-24 14:10 KST에 GB10의 분리된 폴더 `~/llm/rtm-runtime/dory2-d6a003a0/adaptive-85298fa84`에서 시작했다. [등록 커밋](https://github.com/JDeun/relational-tool-memory/commit/85298fa84b5c0afb8a62c3dc7ab66631e11b5a97) · [입력 상황](../research/evaluations/rtm_repair_memodaydory_conflicts.py) · [실행 코드](../research/evaluations/rtm_repair_memodaydory_adaptive.py) · [판정 코드](../research/evaluations/rtm_repair_memodaydory_adaptivescore.py). 4개 배치에 네 경로와 반복 두 가지를 교차해 32개 측정을 수집한다. 한 건 재실행은 1회 경로의 측정에 함께 들어간다. 첫 번째 CPU 예비 시험의 16개 학습 문항으로 얻은 계수를 재사용한다.

CPU 전용 잠금 `cpu.lock`과 `compute.log`를 확인하고 중복 실행을 피한다. 실행 폴더의 `out/adaptive.json`과 `out/adaptive.npz` 두 파일이 완성되면 `research/results/rtm-dory2-cpu-adaptive-85298fa84/`에 보관하고 SHA-256과 실행 등록 정보를 확인한다. 입력 묶음은 `54ce38dcd660863894bde209ac15acac46ece76ea9da79c67f1fb5944cfcf008`, 학습 묶음은 `f2e3fcaf8bdff7f22bed2c4fcfa138a341298513b3429afc7fbe4c039f1bff85`다. 원격 연구 브랜치에 원본과 예측이 반영된 뒤에만 채점한다.

재현 시 로컬에서 아래와 같이 준비한다. `work`는 비어 있는 작업 폴더다. 추론에는 보고서와 지정 출처, 기존 계수만 보낸다.

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
d=research/evaluations/rtm_repair_memodaydory
python "${d}_adaptive.py" "$work/conflicts.npz"
cp research/results/rtm-dory2-cpu-dev-9790f9049/fit.npz "$work/"
tar -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,adaptive}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
```

GB10에서는 같은 작업 폴더에 두 NPZ 파일과 코드 묶음을 놓고 실행한다. GPU에서 다른 프로세스가 실행 중이면 별도 작업을 중단하지 않고 GPU 본 비교를 보류한다. 이번 CPU 경로는 그 작업과 통합 메모리 대역폭을 공유할 수 있다.

```sh
cd "$work"
tar -xzf code.tgz
mkdir out
export PYTHONPATH="$PWD/research/evaluations"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
flock -n "$RTM_RUNTIME/dory2-d6a003a0/cpu.lock" nice -n 12 python -u "$PYTHONPATH/rtm_repair_memodaydory_adaptive.py" "$DORY_MODEL" "$PWD/out"
```

봉인 후에는 로컬에서 `python "${d}_adaptivescore.py" "$output_directory" "$sealed_json_sha256"`를 실행한다. 결과의 축 순서는 고정 1회, 고정 2회, 선택 재실행 순이며 각 행에서 단독·직접 X·직접 Z·반복 전 RTM 순으로 읽는다. 1회에서 선택한 한 문항이 고정 2회와 다른 답을 내면 판정을 중단한다.

### 같은 재실행 예산의 무작위 대조

2026-12-24 14:15 KST에 시험이 진행 중인 상태에서 등록했다. 실행 로그의 소요 시간만 확인했고 예측 및 채점 결과는 열지 않았다. 주된 채택 기준과 재실행 대상은 그대로 둔다.

한 배치에서 임의로 한 문항을 골라도 결과가 비슷한지 확인한다. 여덟 후보가 든 배치 네 개에서 하나씩 고르는 4,096가지 선택을 전부 계산한다. 각 문항에 대해 이미 예정된 고정 1회와 고정 2회의 정답 여부 차이를 사용한다. 두 실행이 같은 답을 내면 0, 재실행으로 고치면 +1, 틀리게 되면 −1이다. 따라서 무작위 경로의 예상 정답 수는 1회 정답 수에 두 조건의 정답 수 차이의 1/8을 더한 값이다.

- 경로마다 실제 선택이 무작위 평균보다 얼마나 나은지, 같은 점수 이상이 몇 가지인지 기록한다. 네 배치의 분포를 차례로 합성한 결과와 모든 선택을 직접 열거한 결과가 같아야 한다.
- 직접 X·Z와 RTM의 격차를 비교할 때 무작위 대조에는 같은 네 문항을 준다. 경로마다 자신이 고른 문항의 실제 재실행은 별도로 유지한다.
- 사후에 가장 유리한 네 문항을 골라도 고정 2회에 못 미치는 부분과 선택 방식으로 개선할 수 있는 부분을 구분한다. 최선의 선택은 예측기로 취급하지 않는다.
- 실제로 다시 실행하지 않은 문항은 고정 2회 배치의 답을 사용한 가정이다. 실제로 선택한 문항은 개별 실행과 배치의 답이 같아야 한다. 무작위 대조의 실행 시간과 메모리는 추정하지 않는다. 4,096가지는 같은 32개 응답을 조합한 값이므로 독립 표본 수로 세지 않는다.

예측 봉인과 기본 채점 후 [무작위 대조 코드](../research/evaluations/rtm_repair_memodaydory_retrycontrol.py)를 실행한다. [합성 검사](../tests/test_repair_memodaydory_retrycontrol.py)는 배치별로 고칠 수 있는 문항이 하나씩일 때 네 건 모두를 선택하는 조합이 하나인지, 모든 문항에 두 번째 계산이 필요하면 추가 예산으로도 28건이 남는지 검사한다.

```sh
python "${d}_retrycontrol.py" "$output_directory" "$sealed_json_sha256" > "$output_directory/retrycontrol.json"
```

### 자원과 채점의 독립 검산

`scores.json`이 생성된 뒤 [독립 검산기](../research/evaluations/rtm_repair_memodaydory_adaptivecheck.py)로 입력·계수 해시와 실행 순서를 재확인한다. 보고서 순서와 언어별 정답 수, 각 비교에서 두 경로 모두 맞힌 수와 한 경로만 맞힌 수, 양쪽 모두 틀린 수를 다시 계산한다. 선택 재실행은 선택 시간까지 더하고, 시작 시점에 비해 얼마나 메모리가 늘었는지 확인한다. 배치가 조건별 네 개이므로 원시 시간, 중앙값, 최솟값, 최댓값을 남긴다. 두 번째 계산에서 개별 요청과 배치의 점수 차이 최댓값도 보고한다. [합성 검산](../tests/test_repair_memodaydory_adaptivecheck.py)은 별도 난수 시드로 실행한다.

```sh
python "${d}_adaptivecheck.py" "$output_directory" "$sealed_json_sha256" > "$output_directory/check.json"
```

## 새 SQLite 이력에서 재계산할 위치 선택

2026-12-24, 상충 보고서의 정답을 열기 전 추가 등록했다. 16문항 예비 시험에서는 모든 경로가 2회 반복에서 만점을 얻었다. 그 시험에서는 어느 보고서가 맞는지 항상 지정했다. 실제로 어느 출처를 믿을지 불확실하면, 모델이 문항을 더 깊이 해석해도 잘못된 출처를 고친다는 보장이 없다.

- 위 상충 보고서의 1·2회 고정 점수만 출처별로 사용한다. 기존 배치의 선택과 개별 재실행 결과는 가져오지 않는다. R9750과 독립적인 R9668 SQLite 이력 512쌍을 만든다(975901∼3). 조회 정책 3개를 모두 실행하고 첫 정책의 관측 여덟 개만 공통 입력으로 쓴다. 정상·오염·수리·철회 시점, 복제율 0·절반·1을 보존한다. GPU 본 실험의 자료는 사용하지 않는다.
- 난수 975904로 32개 위치를 섞고 8개씩 네 배치를 만든다. 배치마다 여덟 상황을 한 번씩 쓴다. 각 상황에 한국어 두 번과 영어 두 번을 배정한다. 과거 출처가 바뀌었을 확률을 p라고 할 때 p가 절반을 넘으면 뒤집고 동률이면 과거를 따른다. 같은 입력을 받은 단독·직접 X·직접 Z·RTM 네 경로마다 고정 1회와 고정 2회를 비교한다.
- 기존 후보는 배치에서 1회 점수 차이 m의 절댓값이 가장 작은 한 건만 2회로 재계산한다. 새 후보는 |1−2p|/(1+exp(|m|))가 가장 큰 한 건을 선택한다. 동률이면 배치의 첫 위치를 쓴다. 선택한 출처가 맞을 가능성이 절반에 가까울 때 재계산의 기대 이득이 작다는 가설이다. 점수는 보정된 확률로 가정하지 않는다. 단독 모델이 선택한 공통 위치에서 다시 계산한 경로, 과거만 유지한 1회 경로와 출처 반전도 비교한다.
- 새로운 이력의 정답과 결합하기 전에 출처, 재실행 위치, 모든 예측을 원격에 봉인한다. 주 지표는 절반 복제의 오염 시점에서 32개당 정답 수다. 기존 선택 대비 새 선택의 개선과 직접 X·Z 대비 RTM의 개선은 각각 평균 차이가 양수이며 512개 이력 쌍을 다시 뽑은 4,096회 대응 구간(975905) 하한도 양수일 때만 관찰됐다고 판정한다. 나머지 복제율에서도 평균이 하락하지 않아야 한다. 원래 근거를 복원하면 경로·선택·예측 모두 정확히 복원돼야 한다.
- 이 검사는 실제 SQL을 실행하고 이전 모델 점수를 조회하는 모의 재생이다. 네트워크를 다시 실행한 지연이나 메모리로 해석하지 않는다. 같은 여덟 상황을 재사용하므로 구간은 그 문항을 고정한 이력 변동만 반영한다. 내부 쓰기에 신뢰도를 학습시켰다는 주장도 하지 않는다.

## 상충 보고서 32개에서의 CPU 결과

**고정 2회에서 직접 X가 24개, 반복 전 RTM이 22개, Dory 단독이 20개를 맞혔다.** 각 배치에서 가장 확신이 낮은 한 문항만 다시 계산했을 때 RTM의 정답은 21개였다. 1회에서 틀린 한 건을 고치면서 맞았던 한 건도 틀렸다. 고정 2회 대비 총시간은 13.33% 줄었지만 정답 수 유지 기준을 통과하지 못했다. 가장 적은 정답당 시간은 직접 X의 고정 1회였다.

GB10 CPU에서 같은 한영 8개 상황과 양쪽 출처를 각각 평가했다. 배치당 8건으로 경로마다 네 배치를 측정했다. 배치 시간은 중앙값과 범위, 메모리는 각 CPU 자식 프로세스 전체와 시작 시점 대비 최대 증가량이다. 적응형은 선택과 한 건 재계산 비용을 포함한다. 기존 GPU 서비스와 통합 메모리 대역폭을 공유한다. 훈련·모델 적재·입력 준비는 시간에서 제외했다.

| 반복 | 경로 | 정답 / 32 | 영어·한국어 각 16개 | 총 초 | 배치 초 중앙값 (범위) | 정답당 초 | 피크·증가 MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 1회 | Dory 단독 | 20 | 11·9 | 198.54 | 50.02 (48.13∼50.38) | 9.93 | 17,715.8·1,149.2 |
| 1회 | 직접 X | 22 | 13·9 | 199.21 | 50.09 (48.35∼50.68) | 9.06 | 17,715.9·1,149.3 |
| 1회 | 직접 Z | 21 | 12·9 | 198.28 | 49.80 (48.23∼50.45) | 9.44 | 17,716.0·1,149.4 |
| 1회 | 반복 전 RTM | 21 | 12·9 | 199.55 | 49.89 (49.43∼50.34) | 9.50 | 17,718.6·1,152.0 |
| 2회 | Dory 단독 | 20 | 11·9 | 288.01 | 71.76 (70.61∼73.88) | 14.40 | 17,749.5·1,182.9 |
| 2회 | 직접 X | 24 | 13·11 | 291.94 | 72.98 (71.92∼74.07) | 12.16 | 17,749.5·1,182.9 |
| 2회 | 직접 Z | 20 | 12·8 | 290.28 | 72.28 (72.10∼73.61) | 14.51 | 17,749.9·1,183.3 |
| 2회 | 반복 전 RTM | 22 | 12·10 | 291.69 | 72.83 (72.70∼73.33) | 13.26 | 17,722.7·1,156.1 |
| 선택 | Dory 단독 | 20 | 11·9 | 252.08 | 63.37 (61.58∼63.76) | 12.60 | 17,715.8·1,149.2 |
| 선택 | 직접 X | 22 | 13·9 | 253.48 | 63.59 (62.05∼64.25) | 11.52 | 17,715.9·1,149.3 |
| 선택 | 직접 Z | 20 | 12·8 | 252.69 | 63.53 (61.24∼64.38) | 12.63 | 17,716.0·1,149.4 |
| 선택 | 반복 전 RTM | 21 | 12·9 | 252.82 | 63.31 (62.60∼63.60) | 12.04 | 17,718.6·1,152.0 |

단독과 직접 Z는 정답 수를 유지하며 고정 2회보다 시간과 피크 기준을 만족했다. 단독의 1회도 20개를 맞혔고 직접 Z는 1회에서 21개를 맞혔다. 두 경로 모두 1회보다 나아지지 않았다. RTM은 2회에서 직접 X가 맞힌 24개 중 두 개를 놓쳤고, 직접 X가 틀린 문항을 추가로 맞히지는 못했다. 16번의 개별 재실행은 대응하는 배치의 답과 모두 일치했다.

### 재실행할 문항을 잘 골랐나

| 경로 | 실제 정답 | 무작위 평균 | 실제 이상 조합 / 4,096 | 사후 최선 |
|---|---:|---:|---:|---:|
| Dory 단독 | 20 | 20.000 | 3,648 | 21 |
| 직접 X | 22 | 22.250 | 3,760 | 24 |
| 직접 Z | 20 | 20.875 | 3,936 | 23 |
| 반복 전 RTM | 21 | 21.125 | 3,408 | 23 |

이 32건에서는 확신이 가장 낮은 문항을 고르는 규칙이 어느 경로에서도 무작위 평균을 넘지 못했다. 사후에 고칠 수 있는 문항을 알았다면 네 번의 추가 계산만으로도 각 경로의 2회 정답 수에 도달할 수 있었다. 선택 기준을 개선할 여지가 있다.

[원격 예측 봉인](https://github.com/JDeun/relational-tool-memory/commit/6a75a75da8e8f0b5bd3743d318b4ba22c1fbc04e) · [등록 정보](../research/results/rtm-dory2-cpu-adaptive-85298fa84/adaptive.json) · [예측 및 실측 원본](../research/results/rtm-dory2-cpu-adaptive-85298fa84/adaptive.npz) · [채점](../research/results/rtm-dory2-cpu-adaptive-85298fa84/scores.json) · [검산](../research/results/rtm-dory2-cpu-adaptive-85298fa84/check.json) · [무작위 대조](../research/results/rtm-dory2-cpu-adaptive-85298fa84/retrycontrol.json)

## 출처 신뢰도까지 반영한 재계산 결과

새 SQLite 이력에서 관측 여덟 개를 얻는 조회를 총 294,912회 수행했다. 두 출처 중 어느 쪽을 따를지 고정하고, 새로 구성한 배치에서 재계산할 문항을 다시 골랐다. 아래는 캐시 절반을 복제한 오염 시점의 32건당 평균이다. 95% 구간은 512개 이력 쌍의 변동만 반영한다.

| 경로 | 1회 | 2회 | 확신만 사용 | 출처 신뢰도 반영 | 선택 기준 변경 효과 (95% 구간) |
|---|---:|---:|---:|---:|---:|
| Dory 단독 | 18.505 | 18.536 | 18.257 | 18.321 | +0.064 (+0.024∼+0.105) |
| 직접 X | 19.864 | 21.094 | 20.181 | 20.254 | +0.073 (+0.035∼+0.112) |
| 직접 Z | 19.151 | 18.466 | 18.209 | 18.459 | +0.250 (+0.182∼+0.318) |
| 반복 전 RTM | 19.151 | 19.837 | 18.505 | 18.788 | +0.283 (+0.225∼+0.344) |

**출처가 얼마나 믿을 만한지를 고려하면 네 경로 모두 확신만 사용했을 때보다 개선됐다.** RTM은 32건당 평균 0.503건을 구하고 0.220건을 잃었다. 복제율 0과 1에서도 개선됐다. 그러나 고정 1회보다 0.363건 덜 맞혔다. 신뢰도 반영 후 RTM은 직접 Z보다 0.329건 앞섰고 직접 X보다 1.466건 뒤졌다. 이번 개선은 모든 경로가 공유하는 선택 규칙에서 나왔다. 이 점수 재생으로 모델 내부 쓰기의 고유한 이득이나 실시간 절감을 주장할 수 없다.

독립 검산으로 SQLite 조회 순서·응답·사후확률을 재구성했다. 출처 선택은 절반 복제에서 정상 26.913, 오염 26.097, 수리 후 26.913, 철회 후 26.097개를 맞혔다. 대응 시점의 출처, 재실행 위치와 예측이 모두 일치했다. 이는 같은 증거에서의 재구성 검증이며 실제 장기 운영에서 지속적으로 재학습하는 능력을 측정한 것은 아니다.

[예측 봉인](https://github.com/JDeun/relational-tool-memory/commit/9374b2d7de34762e1c78c6614582075d910159b6) · [조회 정보](../research/results/rtm-dory2-cpu-trust-7a221e54e/measure.json) · [SQL 원본](../research/results/rtm-dory2-cpu-trust-7a221e54e/measure.npz) · [경로 정보](../research/results/rtm-dory2-cpu-trust-7a221e54e/seal.json) · [경로·예측](../research/results/rtm-dory2-cpu-trust-7a221e54e/seal.npz) · [점수와 구간](../research/results/rtm-dory2-cpu-trust-7a221e54e/scores.json) · [검산](../research/results/rtm-dory2-cpu-trust-7a221e54e/check.json)

[조회와 예측 고정](../research/evaluations/rtm_repair_memodaydory_trust.py) · [채점 코드](../research/evaluations/rtm_repair_memodaydory_trustscore.py) · [독립 검산 코드](../research/evaluations/rtm_repair_memodaydory_trustcheck.py)

### 저장한 결과 재현

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
d=research/evaluations/rtm_repair_memodaydory
a=research/results/rtm-dory2-cpu-adaptive-85298fa84
t=research/results/rtm-dory2-cpu-trust-7a221e54e
h=9e43e404ac70a4366f1aa34253d01e280135acfc117b51fc05dc77b5565e7af4
g=af6a6195612ab187c45c761321035e189a64613ebc7133304fe25428b252e58b
python "${d}_adaptivescore.py" "$a" "$h"
python "${d}_adaptivecheck.py" "$a" "$h"
python "${d}_retrycontrol.py" "$a" "$h"
python "${d}_trustscore.py" "$t" "$g" "$a"
python "${d}_trustaudit.py" "$t" "$g" "$a"
```

## 후속 실험 등록 · 두 출처가 달라질 때만 차이를 키울 수 있는가

상충 보고서 시험을 채점한 뒤, 두 출처를 지목한 답이 서로 다른지 추가로 검토했다. [진단 코드](../research/evaluations/rtm_repair_memodaydory_pairdiagnostic.py)는 같은 기록과 질문에서 지목한 출처가 바뀌어도 답이 같은 경우를 센다. 2회 반복 RTM은 16개 한영 질문 중 10개에서 같은 답을 했다. 직접 X는 8개, 단독은 12개였다. 두 출처의 정답이 무조건 반대인 자료에서는 점수에서 두 출처 평균을 빼기만 해도 RTM이 30/32로 올라가지만 직접 Z도 32/32가 된다. 이는 답이 항상 다르다는 자료 특성을 사용한 사후 진단이다. 따라서 두 출처의 정답이 같은 새 자료를 함께 넣어 검증한다.

- [새 자료](../research/evaluations/rtm_repair_memodaydory_relay.py)는 명찰 발급, 음성 중계, 과일 포장, 슬라이드 도구의 여덟 상황이다. 각 상황에서 영어와 한국어, 정답이 다른 쌍과 같은 쌍, 지목한 두 출처를 교차해 64개 입력을 만든다. 같은 쌍은 질문과 무관한 정보만 바뀐다. 정답이 같은 쌍에서 긍정·부정을 상황 기준으로 균등하게 나누고, 두 보고서의 위치와 32쌍의 순서를 섞는다(976001). 유형과 답은 모델에 전달하지 않는다.
- Dory 1회, 기존 직접 X·Z, 기존 RTM 및 각각의 출처 차이 강화 경로 세 개를 비교한다. 출처별 특징을 f와 g라 할 때 새 후보는 f + (f − g)/2를 같은 계수에 넣는다. 두 특징 평균은 보존하고 차이는 두 배로 키운다. RTM은 반복 전 마지막 작업 상태에만 한 번 쓰며 노름 상한 5%를 유지한다. 직접 X와 Z도 같은 변환을 각 보정 앞에 적용한다. 지정 출처만 다른 두 입력을 모든 경로가 함께 계산하며 기존 CPU 학습 계수를 동결한다. 한 쌍이 두 번의 계산을 요구하므로 단일 호출 비용으로 해석하지 않는다.
- 조건별로 네 쌍씩 여덟 배치를 준비한다. 같은 배치에서 일곱 경로를 무작위 순서(976002)로 별도 CPU 자식 프로세스에서 실행한다. 시작 후 피크와 시작 대비 증가량, 배치 중앙값·범위, 총시간과 정답당 비용을 기록한다. 고정 점수에서 두 출처 평균의 절반 또는 전부를 빼는 계산은 별도 사후 대조로 모든 경로에 똑같이 적용한다. 이것은 정확도 대조이고 실제 시간 측정에는 들어가지 않는다.
- 원격 예측 봉인 후 정답을 결합한다. 강화 RTM이 기존 RTM보다 상충 32건에서 두 건 이상 더 맞히고 불변 32건에서 한 건 초과로 잃지 않아야 개선 후보로 남긴다. 직접 계산 네 경로 및 단독 각각보다 전체 정답이 더 많고 정답당 시간과 최대 RSS가 가장 정확한 직접 계산(동률이면 정답당 시간이 짧은 경로)의 1.05배 이하여야 비용을 포함한 우위 후보로 남긴다. 직접 계산의 사후 점수 보정으로 따라잡히는지도 별도로 밝힌다. 소표본이므로 이 기준 통과만으로 제품 성능을 판정하지 않는다.

### 실행과 검산 절차

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/179bbbb33a5687e5c906c0c54970b9df3cf00e5f) · [경로 코드](../research/evaluations/rtm_repair_memodaydory_pair.py) · [채점](../research/evaluations/rtm_repair_memodaydory_pairscore.py) · [검산](../research/evaluations/rtm_repair_memodaydory_paircheck.py) · [원본 보존과 상한 검사](../tests/test_repair_memodaydory_pair.py)

2026-12-24 14:52 KST에 GB10에서 CPU 시험을 시작했다. 전용 경로는 `~/llm/rtm-runtime/dory2-d6a003a0/paired-179bbbb33`다. 실행 당시 별도 vLLM 프로세스가 GPU를 사용하고 있었다. 이 시험은 CUDA를 끄고 CPU 여섯 스레드로 실행한다. GPU 본 시험 R9752는 해당 장치가 빌 때까지 보류한다.

기존 CPU 실험의 `fit.npz`를 그대로 사용한다. 이 자료와 입력 텍스트 `paired.npz`만 전송한다. 모델에 전달되는 문장에는 위치를 섞은 질문과 보고서 쌍, 지목한 출처만 들어간다. 내부 특징 차이 증폭은 보고서 유형이나 정답을 받지 않는다. 입력 파일의 SHA-256은 `aaaf493035fa6040ff17e16b4d44da9edcb38dc0eb014781d6caa27bc0f3331a`다.

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
d=research/evaluations/rtm_repair_memodaydory
python "${d}_pair.py" "$work/paired.npz"
cp research/results/rtm-dory2-cpu-dev-9790f9049/fit.npz "$work/"
tar -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
```

재현 실행은 GB10의 새 작업 폴더에 두 NPZ 파일과 코드 묶음을 복사하고 아래와 같이 시작한다. 기존 실험의 진행 여부는 `compute.log`와 `cpu.lock` 및 56개 측정 파일의 완결 여부로 확인한다. 첫 워밍업은 측정 수에 포함하지 않는다.

```sh
cd "$work"
tar -xzf code.tgz
mkdir out
export PYTHONPATH="$PWD/research/evaluations"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
flock -n "$RTM_RUNTIME/dory2-d6a003a0/cpu.lock" nice -n 12 python -u "$PYTHONPATH/rtm_repair_memodaydory_pair.py" "$DORY_MODEL" "$PWD/out"
```

`out/pair.json`과 `out/pair.npz`를 `research/results/rtm-dory2-cpu-paired-179bbbb33/`에 회수하고 해시를 대조한 뒤 연구 브랜치에 봉인한다. 원격 커밋을 확인한 후에만 아래 채점과 검산을 수행한다.

```sh
out=research/results/rtm-dory2-cpu-paired-179bbbb33
python "${d}_pairscore.py" "$out" "$sealed_json_sha256" > "$out/scores.json"
python "${d}_paircheck.py" "$out" "$sealed_json_sha256" > "$out/check.json"
```

## 추가 등록 · 두 출처를 얼마나 다르게 읽을지 관측으로 정하기

2026-12-24 15:15 KST에 GB10의 64개 입력 실험이 진행 중인 상태에서 등록했다. 작업 상태와 시간 로그만 확인했고 부분 출력과 정답은 열지 않았다. 앞서 등록한 일곱 경로의 물리적 비교와 채택 기준은 유지한다.

직전 신뢰도 기반 재실행은 어떤 문항을 한 번 더 계산할지 고르는 데 도움이 됐다. 그래도 RTM은 고정 1회보다 32건당 0.363건을 덜 맞혔다. 이번에는 이미 양쪽 출처의 점수를 구한 조건에서 **기존 경험을 따를 근거가 약해질수록 두 점수의 차이를 덜 반영하고, 뒤집을 근거가 충분하면 방향을 바꾸는 규칙**을 검증한다.

### 대조군과 자료

- R9668의 세 조회 계획으로 새 이력 512쌍을 SQLite에서 실행한다(976101∼3). 모든 후보가 첫 계획의 동일한 여덟 관측으로 구한 과거 출처 변경 확률 p를 받는다. 오염 복제율은 0·절반·1이고 정상, 오염, 수리, 수리 철회를 기록한다.
- 문항 유형을 사용하지 않고 난수 976104로 32개 점수 쌍의 저장 위치를 섞어 조회 위치와 연결한다. 한 이력에서 양쪽 출처 대응을 서로 바꾼 경우도 함께 계산한다. 과거 선택과 실제 출처는 함께 바뀐다. 두 방향과 쌍둥이 세계를 평균한 뒤 32건당 정답 수를 낸다.
- 과거 출처를 지목했을 때와 반대 출처를 지목했을 때의 Yes−No 점수 차이를 각각 u와 v라고 한다. b=(u+v)/2, d=(u−v)/2일 때 b+g·d가 양수이면 Yes를 고른다. g는 과거 고정 1, 평균 0, 단일 선택 h, 확률 반영 1−2p, 고정 강화 2h, 제안한 신뢰도 강화 2(1−2p)를 쓴다. p가 0.5 이하이면 h=1, 초과이면 h=−1이다. 별도 대조군은 (1−p)tanh(u/2)+p·tanh(v/2)의 부호를 사용한다. 모델 점수가 보정된 확률이라는 가정은 하지 않는다.
- 출력 점수를 결합하는 이 일곱 규칙을 모든 경로에 똑같이 적용한다. 모델 내부 특징 강화와 출력 차이 강화는 별개다. 실제 모델의 추가 실행이나 처리 시간 절감으로 해석하지 않는다.

### 판정과 순서

1. 단독·직접·내부의 원본 점수를 연구 브랜치에 먼저 봉인한다. 그 후 49개 조합의 예측을 전부 저장하고 다시 원격에 봉인한다. **두 번째 원격 반영을 확인한 이후**에만 모델 시험과 추가 이력 시험의 정답을 결합한다. 앞의 채점 명령도 이 순서에 맞춘다.
2. 주 지표는 절반 복제에서 오염 시점의 32건당 평균 정답 수다. 강화 RTM에서 제안 규칙과 고정 강화의 차이를 주 비교로 정한다. 단일 선택과의 차이도 별도로 공개한다. 두 대조 모두 차이가 양수이고 이력 쌍 512개를 복원 추출한 4,096회 대응 구간(976105)의 95% 하한이 양수이며 다른 복제율에서도 평균이 낮아지지 않아야 후보로 남긴다. 모든 복제율에서 불변 16건의 순손실은 평균 0.25건 이하여야 한다. 상충과 불변에서 각각 고친 건수와 잃은 건수를 제시한다.
3. 같은 제안 규칙에서 강화 RTM과 다른 여섯 경로의 차이를 고정해 비교한다. 여섯 비교 모두 위 기준을 통과해야 내부 방식의 우위 후보로 남긴다. 각 재표집에서 여섯 격차의 최솟값도 기록한다. 정상과 수리 후, 오염과 철회 후의 관측·예측은 정확히 일치해야 한다.
4. 세계와 대응 방향을 표본 수에 더하지 않는다. 95% 구간은 정해진 여덟 상황에서 이력 변동만 반영한다. 새 문장이나 실제 사용자에 관한 모집단 검증으로 확대하지 않는다.

### 실행 상태와 봉인 절차

[추가 사전 등록](https://github.com/JDeun/relational-tool-memory/commit/010b434ff3a2651c9d6ed51d8ce93e9d345b16d9) · [SQL 실행 및 예측 코드](../research/evaluations/rtm_repair_memodaydory_modulate.py) · [조회 메타데이터](../research/results/rtm-dory2-cpu-modulation-010b434ff/measure.json) · [조회 원본](../research/results/rtm-dory2-cpu-modulation-010b434ff/measure.npz) · [채점](../research/evaluations/rtm_repair_memodaydory_modscore.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_modcheck.py)

GB10의 물리 측정과 병행해 맥에서 새 SQLite 조회 294,912건을 마쳤다. 조회 자료는 앞선 이력과 별개이며 64개 입력의 정답을 생성하는 함수는 예측 단계에서 호출하지 않는다. 재실행할 때는 새 출력 폴더에서 `python "${d}_modulate.py" capture "$empty_directory"`를 사용한다. 측정 시간은 실행마다 달라지므로 아래 해시는 보관된 자료에만 해당한다.

GB10 측정이 끝나면 `pair.json`과 `pair.npz`를 회수해 처음으로 원격에 봉인한다. 두 파일을 담은 커밋이 원격 브랜치에 반영됐는지 확인하고, 저장한 JSON의 SHA-256을 `sealed_json_sha256`에 지정한 후 아래를 실행한다.

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
d=research/evaluations/rtm_repair_memodaydory
out=research/results/rtm-dory2-cpu-paired-179bbbb33
mod=research/results/rtm-dory2-cpu-modulation-010b434ff
measure=1d8903cd6ca44e6c5fa652e9357cd35ceafb3f8846a7bfcc177bd07bd860bb83
python "${d}_modulate.py" freeze "$mod" "$measure" "$out" "$sealed_json_sha256"
```

이 단계는 두 출처 점수를 같은 질문으로 묶고 관측으로 정해진 49개 예측만 저장한다. `$mod/seal.json`과 `$mod/seal.npz`의 두 번째 원격 반영을 확인한 후에만 위 물리 시험의 채점·독립 검산과 아래 추가 분석을 실행한다. `mod_sha256`은 두 번째 봉인 JSON의 해시다.

```sh
python "${d}_modscore.py" "$mod" "$mod_sha256" "$out" > "$mod/scores.json"
python "${d}_modaudit.py" "$mod" "$mod_sha256" "$out" > "$mod/check.json"
```

[합성 경계 검사](../tests/test_repair_memodaydory_modulate.py)와 [별도 난수의 전체 검산](../tests/test_repair_memodaydory_modaudit.py)으로 과거와 반대 방향의 대칭, p=0.5 동점, 방향 교체, 기준 구간과 예측 변조 검출을 확인한다. 실제 결과를 검산할 때는 [검산 실행 코드](../research/evaluations/rtm_repair_memodaydory_modaudit.py)가 SQLite 조작과 조회 결과, 두 출처를 선택한 방향, 49개 예측의 부호와 이력별 차이 구간을 대조한다.

## 추가 등록 · 같은 두 출처를 읽는 비용 줄이기

2026-12-24 15:45 KST에 물리 시험 진행 중 실행 로그에서 배치별 소요 시간만 확인했다. 두 입력은 같은 보고서를 읽은 뒤 지목할 출처에서 처음 갈라진다. 차이가 나기 전의 동일한 토큰을 두 번 투영하는 비용을 줄일 수 있는지 별도로 검사한다. 현재 진행 중인 64개 입력 시험과 추가 이력 시험의 예측, 정답, 채택 기준은 유지한다.

- 후보는 CPU에서 각 쌍의 같은 앞부분을 한 번만 선형 투영한 뒤 원래 위치로 복원한다. 첫 불일치부터는 뒤쪽 토큰 ID가 다시 같아도 분리하고, 마지막 유효 토큰은 내부 개입을 위해 항상 각각 계산한다. 오른쪽 채움은 투영에서 빼고 인과적 선형 어텐션의 삼각행렬 풀이는 최대 두 시퀀스씩 실행한다. 배치 또는 요청 간에 이전 상태를 보존하지 않는다.
- 고정 경로는 Dory 단독, 직접 X, 직접 Z, 반복 전 RTM이다. 같은 64개 입력과 계수, Dory 1회, FP32, CPU 여섯 스레드를 유지한다. 첫 실험과 다른 시각에 측정한 값만 비교하면 기기 부하가 섞일 수 있어 같은 자리에서 기존 실행과 후보 실행을 모두 측정한다. 여덟 배치마다 경로 네 개와 구현 두 가지를 무작위 순서로 교차한다(976201). 구현별 워밍업 한 건씩은 제외한다. 경로별 자식 프로세스를 분리하고 공통 위치 탐색과 배치 절단을 시간에 포함한다.
- 후보가 축약한 투영 위치 수와 전체 위치 수, 배치 시간, 피크 RSS와 시작 대비 증가량을 기록한다. 먼저 원본·후보의 시간과 모든 점수를 봉인한다. 기존 연구 브랜치에 봉인한 64개 입력의 점수와 이번에 다시 계산한 기존 경로, 이번 기존 경로와 후보의 점수를 각각 비교한다. 둘 다 64개 문항 전부에서 답의 부호가 같고 최대 절대 점수 오차가 0.002 이하여야 동등성 후보로 남긴다.
- 동등성 조건과 함께 경로별 총시간과 최대 추가 RSS가 각각 10% 이상 줄고 전체 피크가 늘지 않아야 비용 개선 후보로 남긴다. 원인 분리를 위해 일부 경로만 성공하면 해당 경로를 별도로 기록한다. 이 시험은 계산량과 메모리 절약을 검증한다. 정확도는 기존 문항의 재현 여부로만 판단하고 새 표본 수로 합산하지 않는다.

### 공통 구간 재현 절차

[비교 사전 등록](https://github.com/JDeun/relational-tool-memory/commit/8889c333f3479544bf4ee06ae33922ecc3f2845a) · [공통 구간 투영](../research/evaluations/rtm_repair_memodaydory_compact.py) · [CPU 계측](../research/evaluations/rtm_repair_memodaydory_compactrun.py) · [비용 판정](../research/evaluations/rtm_repair_memodaydory_compactscore.py) · [검산](../research/evaluations/rtm_repair_memodaydory_compactcheck.py)

하나의 질문에서 지정 출처만 바꾼 두 행을 이웃하게 둔다. 첫 불일치 위치와 두 마지막 토큰 중 가장 이른 위치를 경계로 삼는다. 경계 앞에서는 인과성 때문에 두 행의 입력과 앞선 문맥이 같다. 선형 투영 결과를 원래 순서로 복원한 뒤 합성곱과 어텐션은 각 행에 대해 따로 수행한다. 반복 전 쓰기는 마지막 위치에만 적용한다. 공유 구간의 상태가 바뀌었다면 중단한다. 이번 후보에는 오른쪽 패딩 제거와 삼각행렬 풀이 분할도 함께 들어가므로, 개별 기법의 기여도는 분리할 수 없다.

- [작은 모델의 합성 시험](../tests/test_repair_memodaydory_compact.py)에서 두 반복 깊이의 유효 위치, 마지막 위치 개입, 입력 정정과 원상 복원, 잘못된 재사용 거부를 검사한다. [비용 판정 시험](../tests/test_repair_memodaydory_compactscore.py)에서는 10% 경계와 0 근처의 부호 변화, 실제 토큰과 공유 길이의 일치 여부를 확인한다.
- 위 64개 입력용 `paired.npz`와 동결된 `fit.npz`를 사용한다. 기준 실행과 후보 실행의 모델 가중치는 같은 메모리에 올리되 서로 다른 자식 프로세스에서 측정한다. 총 64개로, 8개 배치 각각에서 두 구현과 네 경로를 실행한다. 입력 인덱스 구성과 투영 결과 복원은 시간에 포함한다. 실행 전에 예측이나 정답 파일은 전송하지 않는다.

```sh
tar -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,compact,compactrun}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
```

새 GB10 폴더에 두 입력과 코드 묶음을 전송한다. 다른 RTM 측정과 함께 실행하지 않는다.

```sh
cd "$work"
tar -xzf code.tgz
mkdir out
export PYTHONPATH="$PWD/research/evaluations"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
flock -n "$RTM_RUNTIME/dory2-d6a003a0/cpu.lock" nice -n 12 python -u "$PYTHONPATH/rtm_repair_memodaydory_compactrun.py" "$DORY_MODEL" "$PWD/out"
```

완료한 `compact.json`과 `compact.npz`를 연구 브랜치에 봉인한 뒤, 아래 명령으로 기준 실행의 원본 점수 재현 여부와 후보의 부호·자원 비용을 확인한다. `sealed_json_sha256`은 기존 64개 입력의 `pair.json` 해시이고 `compact_sha256`은 새 원본의 `compact.json` 해시다.

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
d=research/evaluations/rtm_repair_memodaydory
prior=research/results/rtm-dory2-cpu-paired-179bbbb33
bench=research/results/rtm-dory2-cpu-compact-8889c333f
python "${d}_compactscore.py" score "$bench" "$compact_sha256" "$prior" "$sealed_json_sha256" > "$bench/scores.json"
python "${d}_compactscore.py" verify "$bench" "$compact_sha256" "$prior" "$sealed_json_sha256" > "$bench/check.json"
```

### 공통 구간 시험의 추가 검산

[추가 계산](../research/evaluations/rtm_repair_memodaydory_compactcost.py) · [합성 검증](../tests/test_repair_memodaydory_compactcost.py)

공통 구간 측정이 진행 중일 때 추가한 탐색 분석이다. 진행 로그의 일부 배치 시간은 확인했고, 미봉인 점수는 읽지 않았다. 원래 판정 기준은 그대로 둔다. **공통 구간 원본의 원격 봉인과 본 채점 및 독립 검산이 끝난 뒤에만** 실행한다. 두 구현 각각의 실제 정답 수로 시간을 나눈다. 정답이 없으면 비용은 정의하지 않는다. 답이 바뀌면 교정과 손실을 나누고 등록된 동등성 실패는 유지한다.

```sh
python "${d}_compactcost.py" "$bench" "$compact_sha256" "$prior" "$sealed_json_sha256" > "$bench/cost.json"
```

각 경로에서 같은 8개 배치의 시간 차이에 가능한 256가지 부호를 붙여 차이 합의 절댓값을 비교한다. 네 비교에 Holm 보정을 적용한다. 동시 시스템 부하나 앞선 실행의 영향이 있으면 부호 교환 가정이 깨질 수 있다. 이 계산은 배치별 시간 차이의 일관성을 확인하는 참고 자료다.

## 두 출처를 바꾼 64개 입력의 CPU 결과

**기본 RTM은 단독보다 2개 더 맞혔고, 강화 직접 X보다 2개 덜 맞혔다.** 같은 출처 차이를 입력 특징에서 두 배로 키웠을 때 직접 X는 4개를 더 맞혔으나 RTM은 한 개를 잃었다. 이 변경은 기각한다. 8개 상황의 한영 질문을 변형해 만든 작은 시험이므로 점수 순위를 일반화할 수 없다.

2026-12-24 15:57 KST에 GB10의 56개 배치 측정을 마쳤다. [물리 측정과 예측을 먼저 봉인](https://github.com/JDeun/relational-tool-memory/commit/05759acd20655c68e86f9c56f821957b220753a8)하고 연구 브랜치의 커밋을 확인했다. 앞서 수집한 SQLite 자료와 점수만으로 [추가 예측 49개 조합도 봉인](https://github.com/JDeun/relational-tool-memory/commit/e6c1d77db7ac9442cc182ae9041a75814b7017f9)했다. 두 번째 원격 반영을 확인한 뒤 두 시험의 정답을 결합했다.

[측정 정보](../research/results/rtm-dory2-cpu-paired-179bbbb33/pair.json) · [원본](../research/results/rtm-dory2-cpu-paired-179bbbb33/pair.npz) · [채점](../research/results/rtm-dory2-cpu-paired-179bbbb33/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-paired-179bbbb33/check.json)

| 경로 | 정답 /64 | 상충 /32 | 불변 /32 | 영어·한국어 /32 | 총시간(초) | 배치 중앙값과 범위(초) | 정답당 초 | 피크 RSS(MiB) | 최대 증가(MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dory 단독 | 33 (51.6%) | 17 | 16 | 18·15 | 536.80 | 67.39 (65.02∼68.75) | 16.27 | 18310.0 | 1751.1 |
| 직접 X | 33 (51.6%) | 18 | 15 | 19·14 | 543.06 | 67.67 (65.55∼69.68) | 16.46 | 18309.9 | 1751.0 |
| 직접 Z | 34 (53.1%) | 18 | 16 | 19·15 | 548.21 | 69.05 (65.02∼70.82) | 16.12 | 18309.9 | 1751.0 |
| RTM | 35 (54.7%) | 20 | 15 | 19·16 | 550.17 | 68.88 (65.63∼70.07) | 15.72 | 18310.0 | 1751.1 |
| 강화 직접 X | 37 (57.8%) | 20 | 17 | 19·18 | 552.65 | 69.44 (65.95∼70.87) | 14.94 | 18309.8 | 1750.9 |
| 강화 직접 Z | 29 (45.3%) | 16 | 13 | 14·15 | 549.39 | 69.08 (66.16∼70.58) | 18.94 | 18309.9 | 1750.9 |
| 강화 RTM | 34 (53.1%) | 20 | 14 | 18·16 | 541.80 | 67.88 (65.60∼69.59) | 15.94 | 18309.0 | 1750.1 |

Dory2.0 4B를 FP32로 실행했다. 한 번 반복하고 입력마다 두 후보 토큰의 차이를 읽었다. 각 행은 8개 입력씩 8배치다. 모델 적재와 토큰화, 워밍업은 제외했다. 시간 범위는 배치의 최솟값과 최댓값이다. 메모리는 자식 프로세스별 최대 RSS와 시작 대비 증가량의 최댓값이다. 별도 vLLM 작업과 시스템 메모리 대역폭을 공유할 수 있어 작은 시간 차이는 보수적으로 해석한다.

- 강화 RTM은 상충 20개를 유지했고 불변은 15개에서 14개로 줄었다. 상충에서 최소 두 건을 더 맞히는 기준에 미달했다. 강화 직접 X와 비교하면 피크 메모리는 기준 안에 들었으며 정답당 시간은 6.69% 더 길어 5% 한도를 넘었다.
- 추가로 두 출처의 점수 평균을 절반 뺀 경우 직접 X는 35개, 전부 뺀 경우 직접 Z는 36개를 맞혔다. 단독의 평균을 전부 빼면 38개였다. 이 조작은 두 출력의 부호를 반대로 만들기 쉬워 불변 문항에서 두 출처를 다 맞히기 어렵다. 위 시간과 메모리는 이 점수 조작을 포함하지 않는다.

## 과거 출처에 대한 신뢰도를 조절한 결과

[봉인 정보](../research/results/rtm-dory2-cpu-modulation-010b434ff/seal.json) · [예측](../research/results/rtm-dory2-cpu-modulation-010b434ff/seal.npz) · [채점](../research/results/rtm-dory2-cpu-modulation-010b434ff/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-modulation-010b434ff/check.json)

절반 복제의 오염 단계에서 강화 RTM의 제안 규칙은 32건당 **16.380개**를 맞혔다. 더 믿을 만한 출처 하나를 고르면 16.239개, 그쪽 점수 차이를 고정 두 배로 하면 16.859개였다. 단일 선택과 비교한 이득은 있었으나 고정 강화와 비교하면 상충에서 잃은 답이 많아 **채택 기준에 미달했다**. 같은 제안 규칙을 적용한 강화 직접 X는 17.098개였다.

아래는 강화 RTM에 제안 규칙을 적용한 결과에서 각 대조를 뺀 오염 단계의 평균 정답 수 차이다. 첫 두 행은 같은 강화 RTM의 출력 규칙만 바꿨고, 나머지 여섯 행은 같은 제안 규칙으로 경로를 비교했다. 교정과 손실은 절반 복제에서 각 유형 16건당 평균이다.

| 비교 대상 | 복제 0 | 절반 | 절반의 95% 구간 | 전부 | 상충 교정·손실 | 불변 교정·손실 | 판정 |
|---|---:|---:|---:|---:|---:|---:|---|
| 강화 RTM 고정 강화 | -0.454 | -0.479 | [-0.518, -0.442] | -0.480 | 0.187·0.689 | 0.355·0.332 | 미달 |
| 강화 RTM 단일 선택 | +0.188 | +0.141 | [+0.115, +0.167] | +0.105 | 0.134·0.017 | 0.199·0.175 | 통과 |
| Dory 단독 | -0.358 | -0.334 | [-0.386, -0.282] | -0.265 | 0.998·0.285 | 0.693·1.740 | 미달 |
| 직접 X | -0.116 | -0.010 | [-0.074, +0.055] | +0.099 | 1.522·1.139 | 1.385·1.779 | 미달 |
| 직접 Z | +0.358 | +0.033 | [-0.019, +0.085] | -0.385 | 1.249·0.633 | 0.272·0.854 | 미달 |
| RTM | -0.450 | -0.439 | [-0.467, -0.412] | -0.393 | 0.141·0.168 | 0.168·0.580 | 미달 |
| 강화 직접 X | -0.392 | -0.718 | [-0.817, -0.618] | -1.171 | 2.954·2.425 | 1.475·2.721 | 미달 |
| 강화 직접 Z | +1.561 | +1.531 | [+1.468, +1.595] | +1.515 | 2.001·0.876 | 1.415·1.008 | 통과 |

다음 표는 강화 RTM에 제안 규칙을 쓴 결과다. 출처 적중은 오염 단계에서 관측으로 고른 출처가 맞은 횟수다. 나머지 열은 실제 질문에 맞힌 횟수다. **출처를 맞히더라도 모델이 그 보고서에서 필요한 사실을 읽는 데 실패할 수 있다.**

| 복제율 | 출처 적중 /32 | 정상 | 오염 | 수리 | 철회 |
|---|---:|---:|---:|---:|---:|
| 0 | 26.335 | 16.443 | 16.467 | 16.443 | 16.467 |
| 절반 | 25.999 | 16.443 | 16.380 | 16.443 | 16.380 |
| 전부 | 25.468 | 16.443 | 16.279 | 16.443 | 16.279 |

512쌍의 이력에서 정정 후 예측은 정상 시점과, 정정 철회 후 예측은 오염 시점과 모두 일치했다. 95% 구간은 여덟 상황이 고정된 상태에서 이력 쌍만 복원 추출한 결과다. 같은 모델 점수를 재사용한 분석이며 새로운 모델 호출이나 독립 문항을 추가하지 않았다. 복원은 이 시험의 관측과 예측에 한정된다.

### 출처 선택만으로 고칠 수 있는 범위

[사후 진단 코드](../research/evaluations/rtm_repair_memodaydory_gapbound.py) · [경계 검사](../tests/test_repair_memodaydory_gapbound.py) · [전체 경로별 계산](../research/results/rtm-dory2-cpu-paired-179bbbb33/gapbound.json)

채점 뒤에 원인을 좁히기 위해 64개 입력 각각에서 정답까지 아는 가상의 선택기를 계산했다. 지정된 출처를 기준으로 두 점수의 평균을 b, 차이의 절반을 d라 두고 b + g·d의 부호를 쓴다. 이 식은 g에 관해 선형이므로 구간의 양 끝값이 모두 0 이하이면 Yes를, 모두 양수이면 No를 얻을 수 없다. 구간 안에서 문항마다 g를 자유롭게 선택해도 이 오류는 남는다.

- 두 점수를 섞기만 하면(−1 ≤ g ≤ 1) RTM에서 26개, 강화 RTM에서 28개를 고칠 수 없다.
- 방향을 뒤집고 두 배까지 허용해도(−2 ≤ g ≤ 2) 두 RTM 모두 상충 10개와 불변 14개가 남는다. 이 조건에서 가능한 최고 점수는 40/64다. 강화 직접 X의 같은 상한은 56/64다.
- 지정된 출처를 알고 방향을 유지하면(0 ≤ g ≤ 2) 두 RTM의 상한은 39/64다. 이는 동결된 두 점수와 식에만 적용되는 사후 상한이다. 내부 표현이나 학습을 바꾸면 상한도 바뀐다.

재현 시 위의 봉인 및 검산 절차에서 다음 해시를 쓴다. 마지막 명령은 두 시험의 채점 후 실행한다.

```sh
sealed_json_sha256=9ae16485e0637f2604d5c62ddceacd9557e81ae6d4164fcabed71c5aad952764
mod_sha256=c15a6dfb0b6c9445684218a6730d99e428149921b0b71b395bbbac4798325418
python "${d}_gapbound.py" "$out" > "$out/gapbound.json"
```

### 공통 구간 비용 실험 진행 기록

15:57 KST에 기존 측정이 끝나고 잠금이 해제된 것을 확인한 뒤 GB10의 `~/llm/rtm-runtime/dory2-d6a003a0/compact-8889c333f`에서 다음 CPU 측정을 시작했다. 기존과 같은 입력, 가중치, 반복 수로 네 경로를 교차 측정한다. 이때 GPU는 별도 vLLM 작업이 사용 중이었다. 완료 후 `compute.log`, `cpu.lock`, 워밍업 2개와 배치 64개를 확인하고 `out/compact.json`과 `out/compact.npz`를 회수한다. 공통 구간 재현 절차대로 원격에 먼저 봉인한다.

## 후속 등록 · 한 보고서 쌍에서 두 가지를 묻는 훈련

64개 입력 실험에서 출처를 강조해도 RTM의 상충 정답 수는 그대로였고, 불변 문항에서 하나를 잃었다. 사후 분석에서도 출처 점수만으로 바꾸기 어려운 오류가 남았다. 기존 소규모 훈련에서는 상황마다 질문을 하나만 골랐다. **두 보고서의 차이가 어떤 질문에는 결정적이고 다른 질문에는 무관하다는 점을 같은 훈련 묶음에서 보여주면 내부 쓰기가 나아지는가**를 다음에 검증한다.

- 모델과 특징, 릿지 식, 쓰기 위치와 5% 노름 제한은 고정한다. CPU 전용 훈련에서 기존처럼 R9749의 앞 네 훈련 상황과 각 상황의 언어를 유지한다. 기존은 상황당 한 질문과 보고서 두 쌍이다. 후보는 상황 0∼3의 쌍 번호 0·0·0·3을 골라 두 질문에 같은 두 보고서를 제시한다. 각 질문에서 A와 B를 한 번씩 지목한다. 양쪽 모두 16건에 상충·불변 각 8건, 긍정·부정 각 8건이다. 보고서 쌍의 다양성도 달라지므로 효과를 질문 수 하나에만 귀속하지 않는다.
- 기존 시험과 다른 새 도구 상황 8개에 질문 두 개, 한영 두 언어와 두 출처를 사용한다. 각 상황에서 두 질문은 같은 보고서를 보며, 한 질문에서만 지목한 출처에 따라 정답이 달라진다. NumPy 기본 난수 생성기 976301로 코드 0∼7을 섞는다. 코드의 높은 비트부터 상충 질문 번호, 불변 긍정 여부, 상충 질문의 긍정 출처 번호로 쓴다. 다음 순열로 상황·질문·언어 32쌍을 섞는다. 정답 배열은 채점 때만 만든다. 전송 파일은 훈련용 자료와 질문·보고서 원문, 기존 학습 계수이며 시험 코드와 평가용 비트는 보내지 않는다.
- Dory 1회, 기존 직접 X·Z 및 RTM, 직전 실험에서 가장 높았던 강화 직접 X, 새 훈련을 적용한 직접 X·Z 및 RTM과 강화 직접 X까지 9개를 비교한다. 공통 구간 비용 시험의 채택과 별개로 기존 표준 FP32 CPU 방식만 사용한다. 각 배치에서 9개 경로를 난수 976302로 섞고 독립 자식 프로세스에서 여섯 스레드로 측정한다. 1회 워밍업 뒤 8개 입력씩 8배치다. 총시간과 배치 중앙값·범위, 정답당 시간, 최대 RSS와 시작 대비 최대 증가량을 남긴다. 훈련 계수와 원본 예측을 함께 봉인하고 원격 반영을 확인한 뒤 정답을 결합한다.
- 새 RTM이 기존 RTM보다 두 건 이상 더 맞히고 상충과 불변 중 어느 쪽에서도 감소가 없어야 개선 후보로 남긴다. 단독 및 여섯 직접 경로를 모두 이기고 정답당 시간과 피크 RSS가 최고 직접 계산의 1.05배 이내면 우위 후보로 남긴다. 최고 직접 계산은 정답 수, 총시간이 짧은 순, 경로 번호가 작은 순으로 정한다. 유형별 교정과 손실을 별도로 남긴다. 여덟 상황에서의 탐색이므로 별도 확인이 필요하다.
- GB10에서 동시 모델 측정은 하지 않는다. 공통 구간 시험이 끝났을 때 GPU가 비어 있으면 R9752 본 실험이 우선이다. 이번 훈련은 CPU 연구 후보만 바꾸며 기존 본 실험의 학습 분할, 점수와 채택 기준은 유지한다.

### 두 질문 훈련의 재현 절차

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/4683bbc25e2015b28d6a9579307b50798c060dc8) · [한영 상황](../research/evaluations/rtm_repair_memodaydory_focusdata.py) · [문항 조립](../research/evaluations/rtm_repair_memodaydory_focuspanel.py) · [훈련](../research/evaluations/rtm_repair_memodaydory_focusfit.py) · [실측](../research/evaluations/rtm_repair_memodaydory_focusrun.py) · [채점](../research/evaluations/rtm_repair_memodaydory_focusscore.py) · [검산](../research/evaluations/rtm_repair_memodaydory_focuscheck.py) · [시험](../tests/test_repair_memodaydory_focus.py)

상황별로 보고서 두 개를 고정해 양쪽 질문에 제공한다. 예를 들어 설정값 하나가 달라져도 다른 설정값에 관한 질문의 답은 유지돼야 한다. 출처 A와 B 중 어디를 보라는 지시는 모든 경로에 동일하게 들어간다. 측정용 파일에는 질문, 두 보고서 외의 정보가 없다.

맥에서 실험 자료를 생성하고 훈련 구성과 입력 해시를 확인했다. 합성 시험에서 기존과 새 학습 함수에 같은 자료를 주었을 때 1회 반복 계수가 일치했다. 별도의 작은 무작위 모델로 기울기 계산부터 아홉 경로의 실행까지 확인했다. 채점기는 실제 배정과 다른 난수로 검사했다. 4B 모델을 사용한 이 훈련 실험은 아직 실행하지 않았다.

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_focus
work=$(mktemp -d)
python "${d}_focuspanel.py" "$work"
cp research/results/rtm-dory2-cpu-dev-9790f9049/fit.npz "$work/"
tar -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,focusfit,focusrun}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
```

| 전송 파일 | SHA-256 |
|---|---|
| 훈련 `focus.npz` | `eff825af91a00cb84c52dff11a6b79fc9a6e8863a40f2c31933c394e8b31b83e` |
| 질문 `questions.npz` | `32618f567526ab40cbb2b0e0f47ba4727580edec1f664319889c531aa400867e` |
| 기존 계수 `fit.npz` | `f2e3fcaf8bdff7f22bed2c4fcfa138a341298513b3429afc7fbe4c039f1bff85` |

현재 연구 작업이 없을 때 GB10의 전용 경로 아래 새 폴더 `focus-4683bbc25`로 위 세 파일과 `code.tgz`를 전송한다. 기존 폴더나 잠금이 있으면 먼저 진행 상태를 확인한다. 기존 GPU 본 시험이 시작됐다면 끝날 때까지 기다린다.

```sh
cd "$RTM_RUNTIME/dory2-d6a003a0/focus-4683bbc25"
tar -xzf code.tgz
mkdir out
export PYTHONPATH="$PWD/research/evaluations"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
flock -n "$RTM_RUNTIME/dory2-d6a003a0/cpu.lock" nice -n 12 python -u "$PYTHONPATH/rtm_repair_memodaydory_focusrun.py" "$DORY_MODEL" "$PWD/out" > compute.log 2>&1
```

훈련 4개와 워밍업 1개, 측정 72개를 확인한다. `out/focusfit.npz`, `out/panel.json`, `out/panel.npz`를 함께 회수해 메타데이터와 SHA-256을 대조하고 연구 브랜치에 봉인한다. 원격 반영을 확인하고 `panel_sha256`에 `panel.json`의 SHA-256을 지정한 뒤에만 아래 명령을 실행한다. 다른 CPU에서 고유벡터 부호가 달라질 수 있어 훈련 검산은 기저가 만드는 부분공간과 그 안에서의 선형 변환을 확인한다.

```sh
panel=research/results/rtm-dory2-cpu-focus-4683bbc25
python "${d}_focusscore.py" score "$panel" "$panel_sha256" > "$panel/scores.json"
python "${d}_focusscore.py" verify "$panel" "$panel_sha256" > "$panel/check.json"
```

## 추가 등록 · 기존 경험을 믿기 어려운 질문을 가려낼 수 있는가

직전 시험에서 출처 신뢰도에 따라 두 답변의 점수 차이를 키우는 방식은 고정 강화보다 낮았다. 같은 정보를 이용해 **답을 바꾸지 않고, 추가 확인이 필요한 문항을 따로 분류할 수 있는지** 검토한다. [원래 구상](concept-freeze-v0.3.md)의 관측 독립성(P17)과 판단 유보(P19) 중 최종 답변의 선택만 다룬다. 원인을 발견하거나 유보한 답을 해결했다고 해석하지 않는다.

- 이미 채점한 64개 입력의 [동결된 한 번 반복 점수](../research/results/rtm-dory2-cpu-paired-179bbbb33/pair.json)를 쓴다. 7개 모델 경로 모두 두 출처를 읽었다. 새 SQLite 이력 512쌍을 만들고 R9668의 세 계획을 기록하되 모든 경로가 첫 계획의 같은 8개 응답만 받는다. 복제율 0·절반·전부와 정상·오염·수리·철회, 두 세계와 뒤집은 출처 대응을 사용한다. 난수는 이력 976401, 복제 976402, 실행 순서 976403이다.
- 976404로 32개 문항 쌍의 순서를 섞는다. 출처 변경 확률 p가 절반을 초과하면 과거와 반대 출처를 선택한다. 모든 규칙은 선택한 쪽의 Yes−No 점수 u가 양수일 때만 Yes라고 답한다. 다른 쪽 점수는 v, 신뢰도는 q = max(p, 1−p)다. 각 규칙은 정확히 24개에만 답하고 나머지는 유보한다. 976405로 이력별 독립 순열을 만들어 무작위 선택 및 모든 동점 해소에 사용한다.
- 제안 규칙은 선택한 답의 방향(Yes +1, No −1)에 q·u + (1−q)·v를 곱한 값을 내림차순으로 정렬한다. 점수는 순위 지표로만 쓴다. 대조는 무작위, q만 사용, |u|만 사용, 같은 이력 안에서 q만 섞은 제안 규칙(976406)이다. 섞을 때 선택한 출처와 u, v, 답은 고정한다. 같은 이력에서는 두 세계, 복제율, 단계와 대응 방향에 같은 순열을 쓴다.
- 주 비교는 오염 단계의 기본 RTM에서 제안 규칙과 네 대조가 각각 맞힌 수의 차이다. 단독과 네 직접 경로, 강화 RTM과도 같은 제안 규칙으로 비교한다. 각자 고른 문항과 기본 RTM이 고른 공통 문항에서 모두 확인한다. 공통 문항의 선택에는 추가 모델 출력이 쓰이므로 진단용으로만 쓴다. 언어 및 상충·불변별 응답 건수와 정답 수, 응답·유보 집합의 출처 적중을 공개한다.
- 이력 쌍 안에서 세계와 방향을 먼저 평균한다. 512쌍을 4,096번 복원 추출(976407)해 95% 대응 구간을 구한다. 절반 복제에서 네 대조와의 격차 중 최솟값의 구간 하한이 양수이고 다른 두 복제율에서도 각각 평균 손실이 없어야 선별 개선 후보로 둔다. 내부 우위 후보는 같은 조건을 여섯 경로의 두 비교 방식에도 전부 요구한다. 수리·철회 시 답과 선택 집합이 이전 상태로 모두 복원돼야 한다.
- SQL 자료와 예측 및 선택 집합을 연구 브랜치에 원격 봉인하고 확인한 뒤에만 실제 출처와 정답을 결합한다. 새 이력에 대한 탐색이며 원래 문항은 이미 공개된 여덟 상황이다. 유보 문항도 모델 계산을 마쳤으므로 추론 시간 절감으로 집계하지 않는다. 진행 중인 공통 구간 및 두 질문 훈련 실험의 기준에는 영향을 주지 않는다.

## 32개 중 24개에만 답한 결과

**출처 신뢰도를 반영한 선별은 기각했다.** 절반 복제의 오염 단계에서 기본 RTM은 24건당 12.304개를 맞혔다. 같은 답에서 무작위로 24개를 고르면 12.572개, 선택한 출처의 점수 차이 절댓값으로 고르면 12.642개였다. 신뢰도를 섞은 대조보다 0.042개를 더 맞혔으나 나머지 세 대조에는 모두 뒤졌다.

[등록](https://github.com/JDeun/relational-tool-memory/commit/9fe46512777cb7f32566fab35915f61a58953754) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/5ee26f05612752f045534456ec648c0f681f7b27) · [조회 원본](../research/results/rtm-dory2-cpu-defer-9fe465127/measure.npz) · [예측과 응답 집합](../research/results/rtm-dory2-cpu-defer-9fe465127/seal.npz) · [채점](../research/results/rtm-dory2-cpu-defer-9fe465127/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-defer-9fe465127/check.json) · [사후 진단](../research/results/rtm-dory2-cpu-defer-9fe465127/diagnostic.json)

### 같은 답을 유지할 때의 선별 효과

새 SQLite 이력 512쌍을 사용했다. 아래는 절반 복제에서 기본 RTM의 오염 시점 평균이다. 신뢰도를 섞으면 선택한 출처와 답은 유지되고, 답을 내보낼 순위를 정하는 데 쓰는 신뢰도와 문항의 대응만 달라진다. 격차는 제안 규칙에서 각 행의 정답 수를 뺀 값이다.

| 선별 규칙 | 정답 /24 | 응답 중 출처 적중 /24 | 유보 중 출처 적중 /8 | 격차와 95% 구간 |
|---|---:|---:|---:|---:|
| 무작위 | 12.572 | 19.464 | 6.461 | −0.269 [−0.359, −0.178] |
| 출처 신뢰도 | 12.604 | 19.790 | 6.135 | −0.300 [−0.384, −0.212] |
| 선택한 출처의 점수 차이 절댓값 | 12.642 | 19.438 | 6.487 | −0.338 [−0.375, −0.302] |
| 신뢰도 섞기 | 12.261 | 19.433 | 6.492 | +0.042 [+0.014, +0.070] |
| 신뢰도 가중 | 12.304 | 19.432 | 6.493 | 기준 |

네 격차 중 최소의 대응 구간은 [−0.389, −0.304]였다. 제안 규칙은 상충 11.880건과 불변 12.120건에 답했고 각각 6.374건과 5.930건을 맞혔다. 언어별로는 영어 11.208건과 한국어 12.792건에 답했고 6.105건과 6.199건을 맞혔다. 응답 비율이 다르므로 맞힌 수만으로 언어 능력을 비교하기 어렵다.

### 똑같은 24개로 맞춰 본 경우

| 경로 | 각 경로가 신뢰도로 가중해 고른 24개 | 기본 RTM이 고른 공통 24개 |
|---|---:|---:|
| Dory 단독 | 12.564 | 12.465 |
| 직접 X | 11.895 | 11.625 |
| 직접 Z | 11.667 | 12.304 |
| RTM | 12.304 | 12.304 |
| 강화 직접 X | 12.521 | 13.242 |
| 강화 직접 Z | 11.762 | 11.292 |
| 강화 RTM | 11.994 | 12.304 |

강화 직접 X가 기본 RTM보다 두 비교 모두 앞섰다. 공통 문항에서 기본 RTM과 강화 직접 X의 격차는 −0.938건 [−1.000, −0.877]이었다. 위 구간은 이력 변동만 반영한다. 294,912건의 SQLite 응답과 조회 순서, 신뢰도 계산을 재구성했다. 모든 경로에서 수리 후의 답과 응답 집합은 정상 상태로 돌아갔고 수리를 철회하면 오염 상태로 되돌아왔다.

**사후 분석**에서 신뢰도 가중은 점수 차이 절댓값 기준과 비교해 평균 1.183건을 교체했다. 빠진 문항 중 0.872건을 맞혔고 새로 들어온 문항 중 0.533건을 맞혔다. 빠진 문항은 1.066건이 출처를 바꾸면 예측도 바뀌는 문항이었다. 들어온 문항은 1.178건이 출처를 바꿔도 답이 같았다. 출처를 바꿔도 같은 답을 한다는 이유만으로 답을 믿기는 어렵다. 실제로 응답 집합을 고정하고 정답 출처를 알려 주는 사후 계산에서도 평균이 12.304개에서 12.384개로만 늘었다.

이 추가 실험은 이전에 공개한 점수로 어떤 답을 유보할지 검토했다. 4B 모델을 다시 호출하지 않았고 8개를 유보해도 이미 쓴 추론 비용은 그대로다. CPU 실측은 [64개 입력 결과](#두-출처를-바꾼-64개-입력의-cpu-결과)에 따로 기록했다. 원인 판단 자체의 정확도와 유보 뒤 해결률은 여기서 측정하지 않았다.

### 선택 응답 재현 절차

[선별](../research/evaluations/rtm_repair_memodaydory_defer.py) · [순위 검증](../research/evaluations/rtm_repair_memodaydory_defercheck.py) · [채점](../research/evaluations/rtm_repair_memodaydory_deferscore.py) · [검산](../research/evaluations/rtm_repair_memodaydory_deferaudit.py) · [교체 분석](../research/evaluations/rtm_repair_memodaydory_deferdiag.py) · [합성 시험](../tests/test_repair_memodaydory_defer.py)

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
d=research/evaluations/rtm_repair_memodaydory
prior=research/results/rtm-dory2-cpu-paired-179bbbb33
ans=research/results/rtm-dory2-cpu-defer-9fe465127
seal=c7c904f618ca11f6979c20ebd9c7de723461bb9acd80bbf9cb4650f006be4d16
python -m unittest test_repair_memodaydory_defer
python "${d}_deferscore.py" score "$ans" "$seal" "$prior"
python "${d}_deferscore.py" verify "$ans" "$seal" "$prior"
python "${d}_deferdiag.py" "$ans" "$prior"
```

새 빈 폴더에서는 `python "${d}_defer.py" capture "$work"` 다음에 `python "${d}_defer.py" freeze "$work" "$measure_sha256" "$prior"`를 실행한다. 기존 [측정 정보](../research/results/rtm-dory2-cpu-defer-9fe465127/measure.json)의 해시는 `0393f1cc09f9a5fcdde985a00f37b399721f85b0f34ea5fdba7246f19c29b6d2`이다. 측정 시간은 재실행마다 다르므로 채점기는 위에 봉인한 자료에 고정했다. [선별 정보](../research/results/rtm-dory2-cpu-defer-9fe465127/seal.json)와 원본은 2026-12-24 16:20 KST에 원격 반영을 확인하고 채점했다.

## 훈련 자료에서의 추가 등록 · 질문에 따라 관계 특징의 비중을 바꾸기

출처 신뢰도로 유보 대상을 정했을 때, 출처를 바꾸면 예측도 바뀌는 질문을 많이 제외했다. 질문과 무관한 차이를 줄이는 일을 더 이른 단계에서 시도한다. 출처 두 개의 표현 차이에 답 직전의 상태를 곱해 입력 특징을 바꾼다. 내부 쓰기와 직접 계산에 같은 조작을 적용한다.

- [이전 학습 원본](../research/results/rtm-dory2-cpu-dev-9790f9049/fit.npz)의 앞 네 훈련 상황, 16개 입력만 쓴다. 이미 공개한 [훈련 진단](../research/results/rtm-dory2-cpu-dev-9790f9049/diagnostic.json)의 같은 분할로 기준을 재현한다. 한 번에 한 상황의 4개를 빼고 12개로 학습한다. 1회와 2회 반복은 별도 실험이다. 원본 정답은 알려진 자료이므로 새 평가로 세지 않는다.
- 기존 특징은 답 직전의 단위 벡터 u, 지목한 보고서와 다른 보고서의 차이를 정규화한 벡터 r, 상수 1이다. 같은 질문에서 두 출처의 u를 더한 뒤 단위 벡터로 만든 q를 양쪽에서 공유한다. 후보는 r의 각 성분에 1 + √3072 × |q의 해당 성분|을 곱하고 전체를 다시 단위 벡터로 만든다. 공통 가중 대조는 훈련 6쌍의 q를 더해 정규화한 한 벡터를 쓴다. 기존 특징도 그대로 비교한다. 차원이 같고 훈련 이외의 다른 질문은 참조하지 않는다.
- 직접 X, 직접 Z, 반복 전 RTM의 세 경로에서 세 특징 각각을 기존 릿지 식으로 맞춘다. RTM의 쓰기 기저는 그 분할의 훈련 기울기로만 구한다. 보류 상황에서는 기록된 1차 미분으로 점수 변화를 근사한다. 5% 이동 상한과 전체 비선형 계산을 재현하지 않으므로 후보를 거르는 용도다. 모델 재실행, 속도 개선, 정확도 검증으로 해석하지 않는다.
- 각 상황의 예측을 모아 원격에 고정한 뒤 목표 점수 ±2에 대한 평균제곱오차와 정답 수를 비교한다. RTM 후보가 두 반복 깊이에서 각각 기존·공통 가중 RTM보다 평균제곱오차가 최소 5% 낮고 정답 수가 감소하지 않아야 물리 시험 후보로 둔다. 각 깊이에서 여섯 직접 경로보다도 오차가 낮은지는 따로 기록한다. 기존 두 질문 훈련과 GPU 본 시험은 바꾸지 않는다.

### 질문별 특징 가중 결과

**후보를 기각했다.** 1회 반복의 RTM 근사 오차는 기존보다 3.54% 커졌다. 2회에서 약 1.37% 줄었지만 공통 가중보다 컸다. 두 깊이에서 기본 RTM의 정답 수는 유지했다. 이 변경은 준비한 두 질문 훈련과 GPU 실험에 적용하지 않는다.

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/a1b17b18fc983a8c085800a4a5e233b4966acd38) · [예측 봉인](https://github.com/JDeun/relational-tool-memory/commit/138f83fd34ca0e2eef52a9bf4341d5813e064224) · [기록 정보](../research/results/rtm-dory2-cpu-weight-a1b17b18f/weight.json) · [예측](../research/results/rtm-dory2-cpu-weight-a1b17b18f/weight.npz) · [채점](../research/results/rtm-dory2-cpu-weight-a1b17b18f/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-weight-a1b17b18f/check.json)

아래 각 값은 목표 점수에 대한 평균제곱오차다. 괄호 안은 16개 훈련 문항을 상황별로 빼고 예측한 정답 수다.

| 반복 | 경로 | 기존 | 훈련 공통 가중 | 질문별 가중 |
|---|---|---:|---:|---:|
| 1 | 직접 X | 3.1880 (16) | 3.2722 (16) | 3.2414 (16) |
| 1 | 직접 Z | 1.9587 (16) | 1.9445 (16) | 1.9387 (16) |
| 1 | RTM 1차 근사 | 1.1420 (16) | 1.1805 (16) | 1.1824 (16) |
| 2 | 직접 X | 9.8350 (15) | 10.0506 (16) | 9.9424 (16) |
| 2 | 직접 Z | 4.6056 (16) | 4.4999 (16) | 4.6002 (15) |
| 2 | RTM 1차 근사 | 2.7325 (15) | 2.6862 (15) | 2.6950 (15) |

질문별 RTM 근사는 두 깊이에서 여섯 직접 계산의 평균제곱오차보다 낮았다. 기존 RTM도 그랬다. 정답 수에서 같은 결론을 내릴 수 없다. 예를 들어 2회에서는 직접 Z가 16개를 맞히고 RTM 근사는 15개를 맞혔다. 목표 점수 ±2에 가까운 것과 점수 부호가 올바른 것은 서로 다른 조건이다. RTM 근사는 보류한 입력의 기울기를 사용해 실제 내부 쓰기 후의 변화를 추정했다. 제품 추론에서 쓸 수 있는 점수나 속도 측정으로 보지 않는다.

[예측 코드](../research/evaluations/rtm_repair_memodaydory_weight.py)는 훈련 기울기에서 구한 기저와 학습 계수로 점수를 계산했다. [독립 코드](../research/evaluations/rtm_repair_memodaydory_weightcheck.py)는 훈련 기울기의 특잇값 분해와 훈련·보류 입력 사이의 커널 행렬로 재계산했다. 두 계산의 최대 절대 차이는 8.15×10⁻⁸ 미만이었다. [검사](../tests/test_repair_memodaydory_weight.py)에서 보류한 정답을 바꾸더라도 해당 분할의 예측은 그대로였다.

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
d=research/evaluations/rtm_repair_memodaydory
weight=research/results/rtm-dory2-cpu-weight-a1b17b18f
digest=394b0581c160f85eedd37f3db008bd75521917a66262064facde3006e3d904cc
python -m unittest test_repair_memodaydory_weight
python "${d}_weight.py" "$(mktemp -d)"
python "${d}_weightscore.py" score "$weight" "$digest"
python "${d}_weightscore.py" verify "$weight" "$digest"
```

[채점 프로그램](../research/evaluations/rtm_repair_memodaydory_weightscore.py)은 기존 분할의 점수와 평균제곱오차도 확인한다. 다른 환경에서는 기저 부호와 부동소수점 반올림이 달라질 수 있어 독립 검산 시 점수 차이 허용값을 10⁻⁵로 뒀다.

## 실행 상태와 동시 부하 기록

2026-12-24 16:29 KST의 실행 상태다. 이미 채점한 선별 실험과 훈련 근사 시험은 재실행하지 않는다. 다음 순서는 아래와 같다.

1. GB10의 `compact-8889c333f` CPU 측정이 워밍업 두 건 이후 64개 배치 중 33개를 마쳤다. 원본 예측은 열지 않았다. 경로는 `~/llm/rtm-runtime/dory2-d6a003a0` 아래에 있다.
2. 16:28에 같은 경로의 `train-7f69a019e-01`에 사전 등록된 R9752 훈련용 코드, 참조 예제, R9749 묶음을 준비했다. `once9752.sh`는 한 번만 실행되는 대기 작업이다. `cpu.lock`이 풀리기를 최대 한 시간 기다리고 이전 자료 완결 및 GPU 잠금과 다른 연산의 부재를 확인한다. GPU가 사용 중이면 학습 없이 종료한다. 모델 실행을 겹치지 않는다. 상태는 폴더의 `lock.pid`와 `compute.log`, `out/`에서 확인한다.
3. 공통 구간 측정 완료 후 두 원본의 해시를 대조하고 원격 봉인한다. [기존 검산](#공통-구간-재현-절차)을 마친 후 [정답당 비용 및 배치별 변화](#공통-구간-시험의-추가-검산)를 계산한다. R9752가 완료되면 [본 실험 재현 절차](#재현)에 따라 R9752 이후를 진행한다. GPU가 계속 다른 작업에 쓰이고 대기 프로세스도 종료된 경우 [두 질문 훈련](#두-질문-훈련의-재현-절차)을 CPU에서 이어간다.

### 부하 변동에 따른 비용 검산

GPU 작업은 직접 종료하거나 변경하지 않았다. 16:20에는 별도 vLLM이 실행 중이었고, 16:26에 GPU 연산 프로세스가 보이지 않았다. 16:28에 다른 서버 프로세스가 관측됐다. 그 사이 표준 구현과 공통 구간 구현 모두 배치별 소요 시간이 달라졌다. GB10이 메모리 대역폭을 공유하는 만큼 부하가 원인일 수 있지만 조회 시점 사이의 상태를 전부 알 수는 없다.

일부 배치의 시간 로그를 확인한 뒤 보조 분석을 추가했다. **기존 등록 판정은 여덟 배치를 전부 사용한다.** 별도로 앞 두 배치, 변경이 관측된 때를 포함한 다음 두 배치, 뒤 네 배치의 시간 절감률을 공개한다. 같은 배치에서 양쪽을 함께 뺀 여덟 가지 절감률과 배치별 절감률의 중앙값 및 최솟값도 기록한다. 이 구간은 실행 순서를 나타내며 부하를 통제한 실험군으로 취급하지 않는다.

## 추가 등록 · 직접 보정의 출처 차이를 같은 입력으로 검산하기

2026-12-24 16:46 KST에 공통 구간 시험의 일부 배치별 시간만 확인한 상태다. 직전 7개 경로 중 가장 높았던 강화 직접 X를 이번 4개 경로의 표에서 생략하면 비교가 약해진다. 새 입력을 추가하지 않고, 기존에 공개한 64개 입력에서 선형 보정의 항등식을 확인한다. 비용 시험의 등록 기준은 유지한다.

- 두 출처를 지목한 입력의 단독 점수를 b, 보정한 점수를 d, 보정량을 e = d − b라고 한다. i와 j는 같은 질문의 반대편 출처다. 후보 점수는 dᵢ + (eᵢ − eⱼ)/2다. 직접 X와 Z는 보정 함수가 선형이어서 실수 연산에서는 특징 fᵢ + (fᵢ − fⱼ)/2를 사용한 값과 같다. RTM은 내부 상태 이동의 5% 상한과 뒤쪽 층의 비선형 연산이 있다. 따라서 RTM에 이 식을 사용하면 **출력 보정 대조**가 된다. 내부 쓰기를 강화하는 것과 같다고 가정하지 않는다.
- 기존 7개 경로 자료, 이번 표준 실행 및 공통 구간 실행에서 각각 해당 구현의 점수만으로 계산한다. FP32 원본을 FP64로 변환하고 마지막 축에서만 출처를 교환한다. 기존에 측정한 강화 경로와의 차이, 표준 재측정과 공통 구간 계산 사이의 차이, 답의 부호 변화, 0에 가까운 점수 수를 각각 공개한다. 직접 계산은 기존 물리적 강화와 세 번의 재구성 사이에 답이 같고 각 최대 절대 오차가 0.002 이하여야 일치로 기록한다. 구현 간 오차는 직접 점수 최대 오차의 두 배와 단독 점수 최대 오차의 합을 넘을 수 없다.
- 공통 구간 원본의 원격 봉인을 확인한 뒤 추가로 계산한 세 가지 보정의 예측을 연구 브랜치에 봉인한다. 그 뒤에 정답 수와 상충·불변별 변화를 확인한다. 기존에 채점한 문항에 대한 보조 검산이다. 강화 경로를 이번 CPU 비용 실험에서 직접 실행하지 않았으므로 강화의 지연·메모리는 추정하지 않는다.

### 직접 보정 비교의 재현 순서

[등록](https://github.com/JDeun/relational-tool-memory/commit/1bf5e8286a2e6f2cc51197738a04c101c5b016d0) · [보정 계산](../research/evaluations/rtm_repair_memodaydory_residual.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_residualcheck.py) · [합성 검사](../tests/test_repair_memodaydory_residual.py)

먼저 공통 구간 측정 원본의 원격 반영을 확인하고 다음 명령으로 보조 예측만 만든다. 변수는 [공통 구간 재현 절차](#공통-구간-재현-절차)와 같다. 이때 주 채점은 아직 실행하지 않는다.

```sh
python "${d}_residual.py" freeze "$bench" "$compact_sha256" "$prior"
```

`residual.json`과 `residual.npz`의 두 번째 원격 반영까지 확인한 후에 공통 구간의 주 채점, 독립 검산과 추가 비용 계산을 실행한다. 다음 명령으로 보조 비교를 확인한다. `residual_sha256`은 두 번째 봉인의 JSON 해시다.

```sh
python "${d}_residual.py" score "$bench" "$compact_sha256" "$prior" "$residual_sha256" > "$bench/residual-scores.json"
python "${d}_residual.py" verify "$bench" "$compact_sha256" "$prior" "$residual_sha256" > "$bench/residual-check.json"
```

## 두 출처의 공통 구간을 한 번만 계산한 결과

**RTM의 답 64개를 모두 유지하면서 총시간이 550.64초에서 328.57초로 40.33% 줄었다.** 정답당 비용도 15.73초에서 9.39초로 낮아졌다. 다른 세 경로도 모두 빨라졌다. 이번 결과는 같은 문장의 일부만 다른 입력 두 개를 함께 처리할 때 쓸 수 있는 최적화를 뒷받침한다. RTM이 다른 방식보다 항상 효율적이라는 근거로는 부족하다.

2026-12-24 16:57 KST에 GB10에서 측정을 마쳤다. 워밍업 2건과 본 측정 64건을 확인하고 전송 전후 두 파일의 SHA-256을 대조했다. [CPU 측정 원본](https://github.com/JDeun/relational-tool-memory/commit/49ebdd259e5f25b3dc8de539825adb639b738655)과 [출력 보정 예측](https://github.com/JDeun/relational-tool-memory/commit/2d9c779f85814db13069d0ea25a249ca3c245ee5)의 원격 반영을 차례로 확인한 뒤 정답과 결합했다. 별도 디렉터리에서 보조 예측과 채점·검산 파일 7개를 다시 만들었고 모두 바이트 단위로 일치했다.

[측정 정보](../research/results/rtm-dory2-cpu-compact-8889c333f/compact.json) · [원본](../research/results/rtm-dory2-cpu-compact-8889c333f/compact.npz) · [판정](../research/results/rtm-dory2-cpu-compact-8889c333f/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-compact-8889c333f/check.json) · [정답당 시간과 부하 분석](../research/results/rtm-dory2-cpu-compact-8889c333f/cost.json)

### 처리 시간과 메모리

모델은 Dory2.0 4B, FP32, 1회 반복, CPU 여섯 스레드다. 8개 상황에서 출처만 바꾼 32쌍, 총 64개 입력을 사용했다. 각 구현은 8개 입력씩 8배치로 실행했다. 배치 지연에는 공유 위치 찾기와 원래 순서로 되돌리는 시간이 포함된다. 모델 적재, 토큰화와 워밍업은 제외했다. 피크 RSS는 측정 자식 프로세스가 사용한 최대 상주 메모리다. 최대 증가는 각 배치에서 시작 RSS를 뺀 차이의 최댓값이다.

| 경로 | 구현 | 정답 /64 | 총시간(초) | 8개 입력 배치 중앙값과 범위(초) | 정답당 초 | 피크 RSS(MiB) | 최대 증가(MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Dory 단독 | 표준 | 33 | 512.26 | 65.64 (48.29∼69.68) | 15.52 | 18409.7 | 1840.4 |
| Dory 단독 | 공통 구간 | 33 | 325.98 | 41.30 (34.75∼44.87) | 9.88 | 17291.7 | 722.4 |
| 직접 X | 표준 | 33 | 555.77 | 69.84 (65.83∼71.61) | 16.84 | 18320.6 | 1751.3 |
| 직접 X | 공통 구간 | 33 | 324.69 | 41.78 (29.59∼48.99) | 9.84 | 17292.0 | 722.7 |
| 직접 Z | 표준 | 34 | 523.54 | 67.40 (49.21∼70.25) | 15.40 | 18413.4 | 1844.1 |
| 직접 Z | 공통 구간 | 34 | 335.85 | 42.70 (34.59∼48.04) | 9.88 | 17292.0 | 722.7 |
| RTM | 표준 | 35 | 550.64 | 69.02 (65.58∼71.66) | 15.73 | 18328.5 | 1759.2 |
| RTM | 공통 구간 | 35 | 328.57 | 42.44 (31.28∼48.45) | 9.39 | 17320.2 | 750.9 |

- RTM의 추가 메모리는 57.32% 줄었다. 가중치까지 포함한 피크 RSS는 17.90GiB에서 16.91GiB로 5.50% 줄었다. 모델 가중치의 용량은 그대로다.
- 네 경로 모두 이전 측정과 이번 표준 실행에서 점수가 일치했다. 표준과 공통 구간 실행의 최대 절대 차이는 0.00004429 미만이고 네 경로에서 각각 답이 바뀐 건수는 0건이다. 총시간과 최대 추가 RSS를 각각 10% 이상 줄이면서 피크 RSS가 늘지 않아야 하는 [기존 기준](#공통-구간-재현-절차)을 모두 통과했다.
- 경로별로 선형 투영에 넣은 토큰 위치는 7,808개에서 3,849개로 50.70% 줄었다. 이 중 1,670개는 패딩이고 2,289개는 출처 쌍의 중복 위치였다. 어텐션과 합성곱은 분리했다. 공유, 패딩 제거, 삼각행렬 계산 분할을 함께 적용해 각 요소의 기여도는 구분할 수 없다.

### 배치별 차이와 해석의 범위

시간 절감률은 각 구간에서 표준 실행의 합과 공통 구간 실행의 합으로 계산했다. [동시 부하가 달라진 기록](#부하-변동에-따른-비용-검산)을 반영해 앞 두 배치, 중간 두 배치, 뒤 네 배치를 따로 제시한다.

| 경로 | 총시간 절감 | 추가 RSS 절감 | 더 빠른 배치 /8 | 앞 2개 | 중간 2개 | 뒤 4개 | 한 배치 제외 시 범위 | Holm 보정 p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dory 단독 | 36.36% | 60.75% | 8 | 32.8% | 26.7% | 42.4% | 34.7∼39.1% | 0.03125 |
| 직접 X | 41.58% | 58.73% | 8 | 35.3% | 46.0% | 42.4% | 39.5∼43.1% | 0.03125 |
| 직접 Z | 35.85% | 60.81% | 8 | 35.5% | 23.6% | 41.1% | 33.8∼38.3% | 0.03125 |
| RTM | 40.33% | 57.32% | 8 | 34.1% | 46.4% | 40.3% | 38.2∼42.0% | 0.03125 |

모든 경로에서 여덟 번 모두 빨라졌다. 경로별 부호 교환의 양측 p는 0.0078125였다. 별도 GPU 작업의 변경과 실행 순서가 영향을 줄 수 있어 이 값은 보조 지표다. 단일 질의나 다른 기기에서 같은 절감률이 나온다고 볼 수 없다.

네 경로 중 가장 짧은 총시간은 직접 X의 324.69초였다. 기본 RTM은 두 건을 더 맞혀 정답당 시간이 직접 X보다 4.59% 짧았다. **사후 민감도 점검**으로 한 배치씩 양쪽에서 뺐더니 정답당 시간이 가장 짧은 경로는 여덟 경우 중 여섯 번 RTM, 한 번 직접 X, 한 번 단독이었다. 순위는 문항 구성에 따라 바뀌었다. 아래 강화 직접 계산은 이번에 측정한 네 경로 밖에 있다.

### 강화 직접 계산과 내부 쓰기의 차이

[보정 정보](../research/results/rtm-dory2-cpu-compact-8889c333f/residual.json) · [보정 원본](../research/results/rtm-dory2-cpu-compact-8889c333f/residual.npz) · [유형별 채점](../research/results/rtm-dory2-cpu-compact-8889c333f/residual-scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-compact-8889c333f/residual-check.json)

표의 정답 수는 64개 기준이다. 마지막 행에서 이전 물리 실행은 모델 내부 특징의 차이를 강화했다. 오른쪽 계산 세 열은 기본 RTM의 출력에서만 보정량 차이를 키웠다.

| 강화 방식 | 이전 물리 실행 | 이전 점수로 계산 | 표준 재측정으로 계산 | 공통 구간으로 계산 | 이전 물리 실행 대비 최대 차이 | 공통 구간에서 이전 물리 실행과 다른 답 |
|---|---:|---:|---:|---:|---:|---:|
| 직접 X | 37 | 37 | 37 | 37 | 2.718e-05 | 0 |
| 직접 Z | 29 | 29 | 29 | 29 | 2.035e-05 | 0 |
| RTM 내부 강화와 출력 보정 비교 | 34 | 33 | 33 | 33 | 0.2243 | 1 |

두 직접 계산 모두 세 재구성에서 물리적으로 강화한 이전 점수와 답이 전부 같았다. 강화 직접 X는 정답이 37개로 기본 RTM의 35개보다 두 건 많았다. RTM 출력 보정은 내부 강화와 답이 한 건 달랐고 기본 RTM보다 두 건을 잃었다. 두 방식이 달라지는 이유에는 내부 이동 상한과 이후 비선형 연산, 입력마다 다른 상태가 함께 작용할 수 있다. 이 비교만으로 원인을 분리할 수 없다. 강화 직접 X와 Z에 공통 구간 최적화를 적용했을 때의 시간과 메모리는 측정하지 않았다.

[주 재현 절차](#공통-구간-재현-절차), [보정 봉인 및 재현 순서](#직접-보정-비교의-재현-순서), [추가 비용 검산](#공통-구간-시험의-추가-검산)에 쓰는 해시는 다음과 같다.

```sh
sealed_json_sha256=9ae16485e0637f2604d5c62ddceacd9557e81ae6d4164fcabed71c5aad952764
compact_sha256=d4e5d4185c5247ea2b4c1c0ebbe0482166c52c90cd18f961fd82bc7086a8d52e
residual_sha256=481bf143cad4dd9604ccecda581b39f1870550d6d5cd48736de46daeee0f2c17
```

### 공통 구간 계산 후 정정과 철회

[기존 이력 재생 코드](../research/evaluations/rtm_repair_memodaydory_compactreplay.py)와 [결과](../research/results/rtm-dory2-cpu-compact-8889c333f/replay.json)에서 출처를 바꿀 때의 답과 실제로 응답할 문항의 선택도 확인했다. 이전 두 SQLite 시험에서 기록한 512쌍씩의 이력에 이번 네 경로의 점수를 각각 대입했다. 출처를 해석하는 일곱 규칙에서 바뀐 답은 0건이었다. 24개만 고르는 다섯 규칙에서도 답과 유보 문항이 그대로였다. 관측을 정정하면 정상 단계로, 정정을 철회하면 오염 단계로 모두 복원됐다. 이 검사는 동결한 관측과 점수로 재생한 결과이며 반복 횟수나 독립 표본을 늘리지 않는다.

```sh
python "${d}_compactreplay.py" "$bench" "$compact_sha256" "$prior" > "$bench/replay.json"
```

### 다음 측정 진행 상황

공통 구간 측정이 끝났을 때 GPU에 다른 서버가 실행 중이었다. R9752는 GPU 사용을 감지해 학습을 시작하기 전에 대기 프로세스를 종료했다. 두 잠금 해제와 해당 프로세스의 종료를 확인한 뒤 16:58 KST에 [두 질문 훈련 비교](#두-질문-훈련의-재현-절차)를 GB10의 `focus-4683bbc25`에서 CPU로 시작했다. 등록대로 이 비교에는 기존 표준 구현을 사용한다. 테스트 결과는 전송한 훈련 데이터와 문항의 해시, 훈련 및 추론 자료의 완결 여부와 원격 봉인을 확인한 뒤 집계한다.

## 추가 등록 · 이미 답을 아는 항목으로 새로운 증거의 신뢰도 확인

직전 선별 규칙은 출처에 따라 답이 바뀌는 문항을 많이 제외했다. 이번에는 모든 문항에 답한다. 바뀐 조회 결과가 실제 규칙 변경 때문인지, 잘못된 캐시 때문인지 확인하기 위해 같은 환경에서 정답이 변하지 않는 검사 항목도 함께 읽는다. 원래 구상의 경쟁 가설 구별, 근거에 따른 경험 수정과 복원을 시험한다. 검사용 항목이 실제로 같은 오류 환경을 반영한다는 가정도 검증 대상이다.

### 관측과 대조

- 새 SQLite 이력 512쌍을 만든다. R9668의 기존 생성기와 마찬가지로 한 세계는 실제 변경률이 1/32이고 첫 캐시 오류율이 12/32다. 다른 세계는 두 비율이 뒤바뀐다. 첫 캐시의 대상 응답은 쌍 안에서 같다. 두 번째 캐시의 오류 복제율은 0, 절반, 전부다. 원래 값, 오염, 수리, 수리 철회 순서로 실행한다. 난수는 이력 976501, 복제 976502, 검사 항목 976503, 실행 순서 976504다.
- 각 계획은 SQL을 정확히 8번 호출한다. 비교는 대상 8개를 처음 조회하고 그대로 따르기, R9668 출처 적중 계획으로 8회 조회하기, 검사 항목 3개와 대상 5개를 읽는 방식이다. 이력 고정은 관측을 무시하는 대조다. 세 가지 오류 환경에서 마지막 방식을 각각 실행하므로 실제 측정 경로는 다섯 개다. 모든 모델 경로는 같은 관측, 출처 선택과 문장을 받는다.
- 검사 항목 세 개는 실제 값이 항상 +1이고 시간에 따라 달라질 수 있는 캐시를 통해 읽는다. 셋 모두 +1이면 조회한 대상 다섯 곳에 새 답을 적용하고, 하나라도 다르면 과거 출처를 유지한다. 조회하지 않은 곳은 항상 과거 출처를 쓴다. 검사 오류율은 첫 캐시와 같은 경우, 두 세계와 독립인 경우, 두 세계에서 반대인 경우를 측정한다. 오염 단계의 세 조건은 같은 난수를 쓴다. 정책은 조건 이름, 실제 값이나 오류율을 입력받지 않는다.
- 검사 수는 실제 측정 전에 선택했다. 검사 수 k가 0∼8일 때 두 세계의 검사 실패 횟수 분포 사이의 총변동거리를 V라 하면, 오염 단계에서 과거 출처 유지 대비 이론상 기대 이득은 (8−k) × (11/64) × V건이다. 검사 3개에서 약 0.571건으로 가장 크고 2개에서 약 0.565건이다. 3개인 경우에는 전부 통과할 때만 실제 변경이 더 많은 세계의 가능성이 높다. 이 계산은 생성기의 두 오류율과 독립성에 조건부다.

### 판정과 모델 연결

- 주 지표는 오염 단계에서 32개 중 맞힌 출처 수다. 같은 오류 환경에서 과거 유지, 대상 8개 조회, R9668 출처 계획 대비 차이를 구한다. 절반 복제에서 세 격차 최솟값의 대응 95% 구간 하한이 양수이고 나머지 복제율에서도 각 평균 차이가 음수가 아니어야 조건부 개선 후보로 둔다. 세계를 함께 평균한 뒤 이력 512쌍을 4,096번 복원 추출한다(976505). 독립·반대 환경에서 과거 유지보다 나빠지면 무조건 채택하지 않는다. 수리 전후와 철회 후에는 원래 관측과 예측으로 정확히 돌아와야 한다.
- 출처 선택과 언어 이해를 분리하기 위해 각 조회 위치를 32개 질문 쌍 및 두 방향과 모두 결합한다. 같은 상황의 두 질문과 두 언어는 항상 같은 출처를 받는다. 32개 질문에 대한 평균 정답 수로 환산하고 교차한 경우의 수를 표본 수에 더하지 않는다. 모델 점수, 질문 유형과 정답은 출처 선택에 사용하지 않는다.
- 먼저 기존 7개 물리 경로의 공개된 점수를 사용한다. 두 질문 훈련 9개 경로에도 같은 규칙을 그대로 적용한다. 새 이력의 조회와 출처 선택표를 먼저 연구 브랜치에 봉인한다. 진행 중인 모델의 부분 출력이나 정답은 읽지 않는다. 전체 모델 점수와 출처 선택표 두 원본이 원격에 고정되면 어느 출력을 쓸지 모두 정해진다. 그때만 문항별 정답을 결합한다. 원래 9개 경로의 주 판정은 유지한다.
- 이는 내부 RTM을 바꾸는 시험과 구별되는 공통 대조다. 조회 비용은 맥의 SQLite로 별도 측정하고, 모델 시간과 메모리는 GB10의 원래 물리 측정을 사용한다. 출처가 더 정확해져서 생긴 이득을 RTM만의 개선으로 해석하지 않는다.

### 검사 세 개만으로는 출처를 일관되게 더 잘 고르지 못했다

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/ce0b7ded4daafcbfe42a91d7bfcb7afe30a30c92) · [조회와 선택 봉인](https://github.com/JDeun/relational-tool-memory/commit/d2fca918327fd1995d5e5f7da141f3a8f9e74bbf) · [기존 모델 봉인](https://github.com/JDeun/relational-tool-memory/commit/05759acd20655c68e86f9c56f821957b220753a8) · [조회 정보](../research/results/rtm-dory2-sentinel-ce0b7ded4/capture.json) · [원본](../research/results/rtm-dory2-sentinel-ce0b7ded4/capture.npz) · [일곱 경로 결과](../research/results/rtm-dory2-sentinel-ce0b7ded4/paired-scores.json) · [독립 검산](../research/results/rtm-dory2-sentinel-ce0b7ded4/paired-check.json)

같은 오류 환경의 검사 항목은 과거를 그대로 따르는 것보다 32곳에서 평균 0.571곳 더 맞혔다. 그러나 독립적인 두 번째 캐시를 활용할 수 있을 때는 기존의 적응형 조회가 더 정확했다. **세 대조를 모두 이겨야 하는 사전 기준을 충족하지 못했다.**

| 두 번째 캐시의 오류 복제율 | 과거 유지 | 대상 8개 | 기존 적응형 | 검사 3개와 대상 5개 | 세 대조 대비 최소 차이와 대응 95% 구간 |
|---|---:|---:|---:|---:|---:|
| 0% | 25.415 | 25.415 | 26.227 | 25.986 | −0.240 [−0.307, −0.170] |
| 50% | 25.415 | 25.415 | 25.967 | 25.986 | +0.020 [−0.056, +0.097] |
| 100% | 25.415 | 25.415 | 25.415 | 25.986 | +0.571 [+0.517, +0.628] |

오염 단계에서 검사가 같은 환경을 반영할 때는 과거의 오류 0.886곳을 고치고 0.314곳을 망쳤다. 독립이면 둘 다 0.606곳이었다. 반대이면 0.314곳을 고치고 0.886곳을 망쳐 24.844곳에 그쳤다. 검사가 대상과 오류를 공유한다는 근거가 없는 상황에 이 규칙을 일반화할 수 없다. 수리 뒤에는 대상 8개 조회가 27.089곳으로 검사 방식의 26.478곳보다 정확했다.

맥에서 실행한 SQLite 조회와 판단 61,440회, SQL 491,520건을 독립적으로 재구성했다. 50% 복제 오염 단계에서 경로당 1,024회 측정한 경과 시간 중앙값과 95백분위수는 대상 8개가 13.17·13.91µs, 기존 적응형이 22.92·24.13µs, 같은 환경 검사 방식이 13.58·14.25µs였다. 데이터베이스의 논리적 크기는 12,288바이트다. 이 값으로 프로세스 RSS를 추정하지 않는다. 수리와 수리 철회에서 조회와 선택이 각각 정상과 오염 상태로 모두 복원됐다.

#### 기존 Dory 점수와 결합한 결과

출처 적중이 한 곳 늘면 상충 32건 중 C건을 맞힌 모델에서 32문항당 정답 수가 (C−16)/32만큼 변한다. 모든 문항을 두 방향으로 배치했으므로 출처를 바꾸면 상충 정답 수는 32−C가 되고 불변 정답 수는 같다. 아래는 절반 복제 오염 단계의 평균이다.

| 경로 | 과거 유지 | 기존 적응형 | 같은 환경 검사 | 과거 유지 대비 검사 효과 |
|---|---:|---:|---:|---:|
| Dory 단독 | 16.294 | 16.311 | 16.312 | +0.018 |
| 직접 X | 16.088 | 16.123 | 16.124 | +0.036 |
| 직접 Z | 16.588 | 16.623 | 16.624 | +0.036 |
| RTM | 16.677 | 16.746 | 16.748 | +0.071 |
| 강화 직접 X | 17.677 | 17.746 | 17.748 | +0.071 |
| 강화 직접 Z | 14.500 | 14.500 | 14.500 | 0 |
| 강화 RTM | 16.177 | 16.246 | 16.248 | +0.071 |

기존 RTM과 강화 직접 X는 상충에서 둘 다 20건을 맞혔다. 두 모델은 어떤 공통 출처 정책을 쓰더라도 이 교차 방식에서 같은 폭으로 개선된다. 불변에서 두 건 더 맞힌 강화 직접 X가 환산 후에도 한 건 앞선다. 이 격차를 줄이려면 모델이 문항을 해석하는 방식까지 개선해야 한다. 위 표는 봉인된 문항 점수의 재계산이다. 모델 측정 시간과 메모리는 일곱 경로의 기존 물리 실행에만 해당하며 이력 512쌍이 독립적인 언어 평가 표본을 추가하지 않는다.

#### 검사 항목 실험 재현

[이력 생성](../research/evaluations/rtm_repair_memodaydory_sentinel.py) · [실측](../research/evaluations/rtm_repair_memodaydory_sentinelmeasure.py) · [조회 검산](../research/evaluations/rtm_repair_memodaydory_sentinelcheck.py) · [이론과 교차 검산](../research/evaluations/rtm_repair_memodaydory_sentinelmath.py) · [채점](../research/evaluations/rtm_repair_memodaydory_sentinelscore.py) · [합성 시험](../tests/test_repair_memodaydory_sentinel.py) · [채점 시험](../tests/test_repair_memodaydory_sentinelscore.py)

빈 디렉터리에서 `python "${d}_sentinel.py" "$empty"`로 조회를 다시 측정할 수 있다. 시간에 따라 해시가 달라지므로 아래 명령은 연구 브랜치의 봉인본을 사용한다. 새 두 질문 훈련 비교는 예측 봉인과 주 판정 검산을 마친 뒤에만 마지막 두 줄을 실행한다. 이 보조 비교로 주 판정을 대체하지 않는다.

```sh
s=research/results/rtm-dory2-sentinel-ce0b7ded4
sc=734003c780adbfe284acd035cda0cbeee14ce8e6f3faac4517eb9ce078746c7f
p=research/results/rtm-dory2-cpu-paired-179bbbb33
ps=9ae16485e0637f2604d5c62ddceacd9557e81ae6d4164fcabed71c5aad952764
python "${d}_sentinelscore.py" score "$s" "$sc" "$p" "$ps" > "$s/paired-scores.json"
python "${d}_sentinelscore.py" verify "$s" "$sc" "$p" "$ps" > "$s/paired-check.json"

python "${d}_sentinelscore.py" score "$s" "$sc" "$panel" "$panel_sha256" > "$s/focus-scores.json"
python "${d}_sentinelscore.py" verify "$s" "$sc" "$panel" "$panel_sha256" > "$s/focus-check.json"
```

## 추가 등록 · 질문에 공통인 상태와 출처 차이의 분리

검사 항목 실험에서 RTM과 강화 직접 X는 출처를 고치는 만큼 똑같이 개선됐고 불변 문항의 격차가 남았다. 이전 질문별 가중은 보고서 차이에만 작용했다. 이번에는 출처에 관계없이 두 답이 같이 틀리는 문제를 겨냥해 공통 표현을 바꾼다.

- 이전 CPU 예비 훈련 16행의 4개 상황을 하나씩 제외한다. 질문과 보고서가 같은 A·B 한 쌍의 답 직전 단위 벡터를 각각 uA, uB라 한다. 12개 훈련 행의 평균 μ를 빼고 두 출처에 공통인 부분을 단위 길이로 만든다. 후보의 첫 번째 특징은 unit((uA+uB)/2 − μ) ± (uA−uB)/2이다. A가 더하기다. 길이의 하한은 10⁻¹²이다. 두 출처의 특징 차이는 보존된다. 보고서 차이와 상수 특징은 고정한다. 보류한 쌍 이외의 다른 평가 입력은 참조하지 않는다.
- 대조는 기존 특징, 각 행에서 μ만 빼기, 각 행에서 μ를 빼고 개별 정규화하기다. 직접 X, 직접 Z, 반복 전 RTM에 네 방식을 각각 적용한다. 기존 릿지 식과 랭크 4를 유지하고 1회와 2회는 분리한다. 예비 훈련에서 기록한 미분을 사용한 RTM은 이동 제한 전의 1차 근사다.
- 목표 ±2와의 오차를 한 쌍의 평균과 절반 차이로 나눈다. 두 성분의 평균제곱 합은 전체 평균제곱오차와 같다. 예측을 연구 브랜치에 먼저 봉인한다. 두 반복 깊이 모두에서 후보 RTM이 기존 RTM보다 평균 성분 오차를 5% 이상 줄이고 차이 성분 오차 증가는 5% 이내이며, 전체 오차가 줄고 불변과 상충 각각의 정답 수가 줄지 않아야 후속 후보로 둔다. 개별 정규화와의 차이 및 여덟 직접 대조와의 차이도 보고한다.
- 기존 훈련 자료를 이용한 후보 선별이다. 보류한 입력의 미분은 실제 추론에서 쓸 수 없으며 속도와 메모리 판정에 사용하지 않는다. 두 질문 훈련과 GPU 본 실험은 그대로 진행한다.

### 공통 상태 분리의 훈련 단계 결과

**실제 모델에서 시험할 후보로 남겼다.** RTM 근사의 전체 평균제곱오차가 1회에서 23.56%, 2회에서 5.28% 감소했다. 정답은 각각 16개와 15개로 변하지 않았다. 아래 괄호는 16행 중 맞힌 수다.

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/de8ea5e2e283cd399a42f2aa146250ba954b10e3) · [예측 봉인](https://github.com/JDeun/relational-tool-memory/commit/7dc093b412a1055466649d41ed9283225f24dceb) · [계산](../research/evaluations/rtm_repair_memodaydory_center.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_centeraudit.py) · [시험](../tests/test_repair_memodaydory_center.py) · [원본 정보](../research/results/rtm-dory2-cpu-center-de8ea5e2e/center.json) · [예측](../research/results/rtm-dory2-cpu-center-de8ea5e2e/center.npz) · [채점](../research/results/rtm-dory2-cpu-center-de8ea5e2e/scores.json) · [검산 결과](../research/results/rtm-dory2-cpu-center-de8ea5e2e/check.json)

| 반복 | 경로 | 기존 | 평균 제거 | 개별 정규화 | 공통 상태 분리 |
|---|---|---:|---:|---:|---:|
| 1 | 직접 X | 3.1880 (16) | 3.1929 (16) | 3.6502 (16) | 3.6481 (16) |
| 1 | 직접 Z | 1.9587 (16) | 1.9916 (16) | 1.9386 (16) | 1.6218 (16) |
| 1 | RTM 근사 | 1.1420 (16) | 1.1090 (16) | 0.8742 (16) | 0.8730 (16) |
| 2 | 직접 X | 9.8350 (15) | 9.8354 (15) | 10.9853 (13) | 11.0328 (13) |
| 2 | 직접 Z | 4.6056 (16) | 4.6801 (15) | 4.5360 (16) | 3.8666 (16) |
| 2 | RTM 근사 | 2.7325 (15) | 2.5011 (15) | 2.5842 (15) | 2.5884 (15) |

RTM의 공통 성분 오차는 각각 16.58%와 5.82%, 차이 성분 오차는 43.57%와 3.03% 줄었다. 두 깊이 모두 불변은 8/8을 유지했고 상충은 각각 8/8과 7/8을 유지했다. 여덟 직접 대조 각각보다 근사 오차가 낮지만 2회에서 직접 Z가 한 건 더 맞혔다. 2회에서는 평균만 뺀 RTM의 오차가 후보보다 낮고 개별 정규화도 근소하게 더 좋았다. 내부 쓰기나 쌍별 처리 자체가 우세하다는 증거로 삼지 않는다.

```sh
center=research/results/rtm-dory2-cpu-center-de8ea5e2e
# 예측 재생은 빈 폴더에서 한다. 이후 두 명령은 봉인본 기준이다.
python "${d}_center.py" freeze "$empty"
center_sha256=03627074f7e8b387fe099185f8d9f0e4587eaa85e6312fe4df79f7495e4fede4
python "${d}_center.py" score "$center" "$center_sha256" > "$center/scores.json"
python "${d}_center.py" verify "$center" "$center_sha256" > "$center/check.json"
```

## 후속 등록 · 공통 상태 분리의 실제 내부 쓰기

이번 변경이 1차 근사와 훈련 자료를 벗어나서도 유효한지 검증한다. 진행 중인 두 질문 훈련의 결과는 열지 않았다. 이 측정은 앞선 훈련 자료의 1회 반복분만 사용한다.

- 새 도구 상황 8개를 한영으로 작성한다. 두 보고서의 두 속성 중 하나만 다르고, 질문 두 가지 중 하나만 출처에 따라 답이 달라진다. [두 질문 시험](#두-질문-훈련의-재현-절차)의 코드 배정을 유지하되 NumPy 난수 976601로 코드 0∼7과 32개 질문 순서를 새로 섞는다. 두 출처를 지목한 총 64개 입력이다. 시간 측정 전에 모든 경로의 입력을 같은 방식으로 토큰화한다.
- 계수는 예비 훈련의 16행 전부에서 기존 릿지 방식으로 구한다. 평균은 훈련에서만 계산한다. 기존 5개 경로는 단독, 직접 X와 Z, RTM, 강화 직접 X다. 개별 정규화의 직접 X와 Z, RTM을 비교한다. 공통 상태 분리는 직접 X와 Z, RTM, 강화 직접 X를 측정한다. 마지막 대조는 같은 공통 상태 RTM에서 명시적인 보고서 차이 r만 추론 때 0으로 만든다. 이때 답 직전 상태와 그 차이에도 보고서 정보가 남을 수 있다.
- 위 13개를 GB10 CPU에서 같은 공통 구간 구현으로 비교한다. FP32, 1회 반복, GDP 묶음 크기 2, 스레드 6개다. 워밍업 1회 후 8개 입력씩 8배치에서 경로 순서를 난수 976602로 매번 섞는다. 준비와 쓰기를 포함한 경과 시간, 배치 중앙값과 범위, 95백분위수, 정답당 초, 전체와 추가 피크 RSS를 기록한다. 계수와 예측을 봉인하고 원격 반영을 확인한 뒤에만 채점한다.
- 공통 상태 RTM이 기존 RTM보다 두 건 이상 더 맞히고 상충과 불변 각각에서 감소가 없어야 개선이다. 우위 후보가 되려면 단독, 여덟 개 직접 계산, 개별 정규화 RTM 및 명시적 차이 제거보다 각각 더 많이 맞히고 최고 직접 계산의 정답당 시간과 전체 피크 RSS의 1.05배 이내여야 한다. 최고 직접 경로는 정답 수가 많고 총시간이 짧고 경로 번호가 작은 순서다. 오류가 없었던 출처를 사용한 주 판정과 별도로, 이미 봉인한 검사 항목의 출처 선택에 따른 정정과 복원을 모든 모델 경로에서 재생한다.
- 기존 두 질문 측정이 끝나고 GPU가 비어 있으면 R9752부터 우선한다. 다른 GPU 작업이 계속되는 동안에만 별도 CPU 측정을 시작한다. 본 실험의 경로나 채택 기준은 바꾸지 않는다.

### 공통 상태 실측 재현 절차

[등록](https://github.com/JDeun/relational-tool-memory/commit/298d86319065f31837b5f3eadc23e4e3c592baa4) · [한영 상황](../research/evaluations/rtm_repair_memodaydory_twostate_data.py) · [훈련과 입력 준비](../research/evaluations/rtm_repair_memodaydory_twostate_prepare.py) · [모델 내부 적용](../research/evaluations/rtm_repair_memodaydory_twostate_apply.py) · [측정](../research/evaluations/rtm_repair_memodaydory_twostate_run.py) · [채점](../research/evaluations/rtm_repair_memodaydory_twostate_score.py) · [검산](../research/evaluations/rtm_repair_memodaydory_twostate_check.py) · [입력](../research/results/rtm-dory2-cpu-twostate-298d86319/questions.npz) · [계수](../research/results/rtm-dory2-cpu-twostate-298d86319/weights.npz)

맥에서 계수와 입력 원문을 준비했다. 계산 순서와 라이브러리에 따른 부동소수점 오차를 피하도록 실측은 고정한 계수를 쓴다. [합성 시험](../tests/test_repair_memodaydory_twostate.py)은 별도 난수를 사용해 문항 배정과 채점을 대조한다. [경로 시험](../tests/test_repair_memodaydory_twostate_apply.py)은 모든 경로에서 작은 참조 모델의 전체 계산과 공통 구간 계산을 비교한다.

```sh
export PYTHONPATH=.:tests:research/evaluations:research/runtime
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
tw=research/results/rtm-dory2-cpu-twostate-298d86319
python -m unittest test_repair_memodaydory_twostate test_repair_memodaydory_twostate_apply
work=$(mktemp -d)
python "${d}_twostate_prepare.py" "$work"
tar -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,compact,twostate_apply,twostate_run}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
```

| GB10 전송 자료 | SHA-256 |
|---|---|
| 질문과 보고서 `questions.npz` | `a191b5b7e5dcd5d782df8bcf9048f9d019fb4575c1232ba39f9e8cd4be4d9f83` |
| 1회 반복 계수 `weights.npz` | `3e0dd2347dc4b6ad95c54501524f6ecc883c08fac5309c4b037f9fbc647b4fb4` |
| 이 실행의 코드 묶음 `code.tgz` | `1ff83489510e00add2b13409756ad7fc126b7c49e45d8a06f18e1ecfb6ee99fb` |

2026-12-24 17:30 KST에 GB10의 `twostate-298d86319`에 위 세 파일과 `files.sha256`을 준비하고 검증했다. 재현 시에는 새 폴더에 고정 입력과 코드 묶음을 놓고 해당 묶음의 해시로 검증 파일을 만든다. 압축을 풀고 빈 `out`을 만든다. 측정에 필요한 코드 13개에 시험 정답 생성기와 채점기는 들어 있지 않다.

**이 시점에 실행 중인 측정은 앞선 두 질문 훈련뿐이다.** 그 측정이 끝나면 먼저 원본을 회수하고 연구 브랜치에 봉인한 뒤 주 판정과 검사 항목 재생을 검증한다. GPU가 비었으면 R9752를 우선한다. 다른 서버가 GPU를 사용 중이고 두 연구 잠금이 모두 풀린 경우 아래를 한 번 실행한다. 기존 출력을 덮어쓰지 않는다.

```sh
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/twostate-298d86319"
sha256sum -c files.sha256
test ! -e lock.pid
test ! -e compute.log
test -z "$(ls -A out)"
test -s ../focus-4683bbc25/out/panel.npz
test -s ../focus-4683bbc25/out/panel.json
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
nohup flock -n ../cpu.lock nice -n 12 "$HOME/llm/eval-venv/bin/python" -u "$PYTHONPATH/rtm_repair_memodaydory_twostate_run.py" "$PWD/../checkpoint" "$PWD/out" > compute.log 2>&1 < /dev/null &
echo $! > lock.pid
```

프로세스 종료 및 잠금 해제, 워밍업 한 건과 `batch-*.npz` 104개를 확인한다. `out/twostate.json`과 `out/twostate.npz`를 위의 `$tw`에 회수하고 해시 및 등록 정보를 대조한다. 두 파일을 연구 브랜치에 함께 커밋하고 원격 반영을 확인한다. `tw_sha256`은 JSON 파일의 SHA-256이다. 주 판정 검증이 끝난 뒤 검사 항목의 복원도 검산한다.

```sh
python "${d}_twostate_score.py" score "$tw" "$tw_sha256" > "$tw/scores.json"
python "${d}_twostate_score.py" verify "$tw" "$tw_sha256" > "$tw/check.json"
s=research/results/rtm-dory2-sentinel-ce0b7ded4
sc=734003c780adbfe284acd035cda0cbeee14ce8e6f3faac4517eb9ce078746c7f
python "${d}_sentinelscore.py" score "$s" "$sc" "$tw" "$tw_sha256" > "$s/twostate-scores.json"
python "${d}_sentinelscore.py" verify "$s" "$sc" "$tw" "$tw_sha256" > "$s/twostate-check.json"
```

## 추가 등록 · 과거에 어떤 검사가 유용했는지 배워서 다음 조회를 정하기

직전 검사 항목 세 개는 같은 오류 환경에서 도움이 됐지만, 환경이 반대이면 해가 됐다. 복사본의 오류가 독립인 경우에는 검사 항목에 세 번을 고정해서 쓰는 것도 손해였다. 이번에는 **과거에 검사가 대상의 오류를 잘 알려줬는지**를 정정이 끝난 이력에서 학습한다. 새 관측에 따라 남은 예산을 검사 항목과 두 캐시 사이에서 배분한다.

- 새 이력 512쌍과 대상 32곳을 생성한다. 기존 두 세계, 세 복제율, 세 검사 환경 및 정상·오염·수리·수리 철회를 유지한다. 난수는 이력 976701, 복제 976702, 검사 976703, 과거 자료 976704, 실행 순서 976705다. 각 검사 환경의 과거 8회에서는 첫 캐시의 평범한 대상 세 곳과 검사 세 곳에서 각각 오류가 하나라도 있었는지 기록한다. 과거의 실제 오류는 수리 뒤 확인됐다고 가정한다. 두 오류 유무가 같았던 횟수 0∼8만 사용한다. 회차마다 두 세계를 균등하게 독립으로 뽑는다. 독립 환경의 검사 오류율도 매회 두 값 중 하나를 독립으로 뽑는다. 이 과거 기록은 합성 자료로, 모든 경로에 같은 정보를 허용한다. 현재 결과나 환경 이름을 정책에 주지 않는다.
- 두 오류 유무가 일치할 확률을 각 환경에서 구해 같은 환경·독립·반대의 균등 사전확률을 갱신한다. 이번 조회 중에는 두 세계와 복제율도 균등 사전분포에서 시작한다. 알려진 오류율 1/32과 12/32를 사용한다. 현재 검사값이 각각 독립인 것은 오류율을 고정했을 때다. 검사 세 건이 공유하는 오류율을 적분한 뒤 각 검사값의 주변확률을 다시 곱하지 않는다.
- 각 계획은 SQL을 8번 호출한다. 새 대상, 한 번 본 대상의 두 번째 캐시, 아직 보지 않은 검사 중 하나를 고른다. 검사는 최대 세 번이다. 가능한 답을 모두 분기해 32곳의 기대 출처 적중 수가 최대인 계획을 구한다. 동점이면 새 대상, 기존 답과 일치했던 대상의 복사본, 달랐던 대상의 복사본, 검사 순서로 고른다. 실제 변경의 사후확률이 절반보다 클 때만 과거 선택을 뒤집는다. 대조는 R9668의 적응형 계획, 세 검사 모두 통과 시 대상 다섯 곳의 답을 쓰는 기존 계획, 검사와 대상이 같은 오류 환경이라고 고정한 새 계획이다. 모든 경로가 같은 도구와 과거 자료에 접근할 수 있다.
- 주 비교는 오염 단계에서 두 세계·세 복제율·세 검사 환경을 같은 비중으로 평균한 출처 적중 수다. 세 대조와의 격차 중 최솟값의 대응 95% 구간 하한이 양수이고 세 검사 환경 각각에서 R9668 대비 평균이 음수가 아니어야 후보로 둔다. 난수 976706으로 이력 쌍을 4,096회 복원 추출한다. 복제율과 환경별 손실도 모두 공개한다. 별도 수학적 반증으로 과거에는 같은 환경이었으나 현재는 반대가 된 경우와 그 역방향의 기대 적중 수를 계산한다. 환경이 바뀌었을 때도 과거를 믿어야 한다고 전제하지 않는다.
- 계산 규칙과 조회·선택 원본을 원격 봉인한 뒤 기존 일곱 경로의 모델 점수와 양방향 전수 교차한다. 수리와 수리 철회 모두 조회·선택·예측을 복원해야 한다. 조회 시간에는 정책 탐색표를 만드는 비용을 포함하지 않고, 8회짜리 과거 확보에 필요한 관측도 현재의 8회와 구분한다. 모델별 입력과 처리 비용은 이미 봉인한 일곱 경로의 기록을 사용한다. 새 모델 성능 판정이나 독립된 언어 표본으로 합산하지 않는다. 두 질문 훈련 및 공통 상태 비교에는 기존에 등록한 검사를 그대로 적용한다.

### 과거 검사 이력의 효과

**평균은 개선됐지만 채택 기준에는 미달했다.** 과거 여덟 번의 정정 이력으로 검사 항목과 대상 오류의 관계를 추정하자 가장 강한 대조인 R9668보다 32곳 중 평균 0.055곳을 더 맞혔다. 세 대조에 대한 최소 차이의 대응 95% 구간은 +0.031∼+0.080이었다. 그러나 검사 항목과 대상이 무관한 환경에서는 0.070곳을 덜 맞혔다. 과거를 더 반영하면 항상 더 정확해진다는 가정은 지지되지 않았다.

[등록](https://github.com/JDeun/relational-tool-memory/commit/537b94823ed29f28562fae855a5487e69dea7be1) · [정책과 기록 봉인](https://github.com/JDeun/relational-tool-memory/commit/136daf312b57115e26b689d4c895fecf08ecc403) · [생성 조건과 이론값](../research/results/rtm-dory2-joint-537b94823/joint.json) · [이력과 선택 원본](../research/results/rtm-dory2-joint-537b94823/joint.npz) · [집계](../research/results/rtm-dory2-joint-537b94823/scores.json) · [검산](../research/results/rtm-dory2-joint-537b94823/check.json)

| 오염 단계, 출처 32곳 기준 | 전체 평균 | 검사와 대상의 오류율이 같음 | 무관함 | 반대임 | 8회 조회 중앙값 / 95백분위수 µs |
|---|---:|---:|---:|---:|---:|
| 대상과 복사본만 사용한 R9668 | 25.947 | 25.947 | 25.947 | 25.947 | 23.13 / 25.38 |
| 고정 검사 세 번 | 25.512 | 26.121 | 25.512 | 24.902 | 13.96 / 14.79 |
| 같은 환경으로 고정한 적응형 | 25.535 | 26.143 | 25.535 | 24.927 | 23.38 / 25.63 |
| 과거 여덟 번에서 학습한 적응형 | 26.002 | 26.017 | 25.877 | 26.112 | 24.17 / 26.71 |

| 학습한 정책과 R9668의 적중 수 차이 | 독립 복사본 | 절반 복제 | 전부 복제 |
|---|---:|---:|---:|
| 같은 환경 | −0.065 | +0.014 | +0.264 |
| 무관한 환경 | −0.121 | −0.088 | 0 |
| 반대 환경 | −0.046 | +0.130 | +0.412 |

복사본이 독립적인 경우에는 모든 환경에서 대상 조회에만 예산을 쓴 쪽이 유리했다. 검사에 쓴 횟수는 같은 환경, 무관, 반대 순으로 평균 0.67회, 0.42회, 1.32회다. 정정된 과거 8회에는 환경당 총 48건의 이전 관측이 필요하고, 온라인 시간은 준비된 계획표와 과거 일치 횟수 읽기부터 이번 8회 조회 및 결정까지만 포함한다. 맥에서 실행한 SQLite의 논리 크기는 12,288바이트다. 147,456회 결정과 1,179,648건의 조회를 검산했다. 수리 뒤와 수리 철회 뒤의 관측 순서와 선택, 복원한 모델 예측은 각각 정상·오염 단계와 일치했다.

**오류 관계가 바뀔 때의 위험**도 정수 확률로 계산했다. 복제율을 평균한 기대 적중 수는 과거와 현재 모두 같은 환경일 때 26.014곳이지만, 같은 환경에서 반대 환경으로 바뀌면 25.582곳이다. 반대 관계가 유지되면 26.100곳이지만 그 관계가 뒤집히면 25.275곳이다. 대상과 복사본만 쓰는 대조의 기대 적중 수는 25.940곳이다. 표의 새 이력 실측값과 이론값은 표본 추출로 차이가 난다.

기존 일곱 경로에 같은 선택을 적용했을 때 32문항당 평균은 단독 16.311→16.313, RTM 16.743→16.750, 강화 직접 X 17.743→17.750이다. RTM과 강화 직접 X의 개선량이 모두 0.007문항에 그쳐 모델 간 차이를 줄이지 못했다. SQL 경과 시간은 합성 도구 비용이며, 모델 시간·메모리는 앞선 GB10 물리 시험 기록을 그대로 쓴다.

#### 과거 이력 기반 조회 재현

[계획](../research/evaluations/rtm_repair_memodaydory_jointplan.py) · [독립 확률 검산](../research/evaluations/rtm_repair_memodaydory_jointproof.py) · [측정](../research/evaluations/rtm_repair_memodaydory_jointmeasure.py) · [이력 생성](../research/evaluations/rtm_repair_memodaydory_joint.py) · [조회 검산](../research/evaluations/rtm_repair_memodaydory_jointcheck.py) · [채점](../research/evaluations/rtm_repair_memodaydory_jointscore.py) · [합성 검사](../tests/test_repair_memodaydory_joint.py)

계획표는 13,050개 상태와 과거 조건 조합을 별도 계산으로 대조했다. 새 측정은 빈 디렉터리에서 실행하고, 채점 재현에는 시간까지 고정한 봉인본을 쓴다.

```sh
python "${d}_joint.py" "$empty"
j=research/results/rtm-dory2-joint-537b94823
prior=research/results/rtm-dory2-cpu-paired-179bbbb33
python "${d}_jointscore.py" score "$j" "$prior" > "$j/scores.json"
python "${d}_jointscore.py" verify "$j" "$prior" > "$j/check.json"
```

### 사후 수학 검증 계획

무관한 환경에서 손실이 난 원인이 이번 계획의 계산 오류인지, 8회 예산에서 피할 수 없는 한계인지 구분한다. 관측 가능한 모든 일치 횟수와 조회 분기를 다루고 동률인 행동과 최종 결정을 모두 허용한다. 무관한 환경의 **기대값**이 R9668과 같아야 한다는 제약 아래 같은 환경과 반대 환경에서 얻을 수 있는 최대 이득을 각각 계산한다. 또한 과거 확인 횟수 0·1·2·4·8·16·32·64에서 현재 관계가 유지될 때와 반전될 때의 이론값을 비교한다. 표본에서 본 결과를 설명하기 위한 계산이며 주 판정은 바꾸지 않는다.

### 같은 조회 예산에서 손실 없이 항상 나아질 수 있는가

[정수 최적화](../research/evaluations/rtm_repair_memodaydory_jointbound.py) · [동률과 사후확률 검사](../tests/test_repair_memodaydory_jointbound.py) · [기댓값과 정확한 분수](../research/results/rtm-dory2-joint-537b94823/bound.json)

**이 도구 환경에서는 검사와 대상이 무관할 때의 손실을 정확히 0으로 제한하면, 관계가 같은 환경과 반대인 환경에서도 기대 이득은 0이다.** 관측 예산 8회, 최대 검사 3회, 정해진 오류율, 두 세계와 세 복제율의 균등 평균, 일치 횟수만을 사용하는 조건에서 얻은 결과다. RTM 전체나 다른 도구에 대한 불가능성 결론은 아니다.

1. 과거에 두 오류 유무가 일치할 확률은 같은 환경에서 0.733, 무관한 환경에서 0.512, 반대 환경에서 0.291이다. 세 값 모두 0과 1 사이다. 과거 횟수가 유한하면 가능한 모든 일치 횟수가 무관한 환경에서도 양의 확률을 갖는다. 과거와 현재의 세계는 관계 유형을 조건으로 독립이다.
2. 무관한 환경의 최적값은 R9668의 25.94023369574곳이다. 모든 일치 횟수에서 이 값 이하이므로 무관한 환경의 평균 손실을 0으로 만들려면 각 일치 횟수에서도 최적이어야 한다.
3. 가능한 응답 두 가지와 행동을 모두 열거하고, 먼저 무관한 환경의 기대 적중 수를 최대화한다. 동률에서는 다른 환경의 적중 수를 최대화하거나 최소화했다. 최종 선택의 동점도 같은 순서로 처리했다. 두 환경에서 각각 얻은 상한과 하한 네 개가 모두 정확히 1869190828896612147 / 72057594037927936이었다. 무작위로 섞어도 이 범위를 벗어날 수 없다. 무관한 환경에서 최적이면서 평균 0.651회까지 검사를 쓰는 동률 정책이 있어, 검사를 무조건 금지한 결과로 설명할 수 없다.

과거 자료가 많을수록 관계가 유지될 때는 유리하지만 관계가 뒤집히면 손해가 커질 수 있다. 아래는 시뮬레이션 오차가 없는 기대 출처 적중 수다. 반전 두 열은 과거와 현재 관계가 같다고 가정해 학습한 정책을 다른 환경에서 그대로 썼을 때다.

| 과거 확인 횟수 | 관계 유지 세 환경 평균 | 무관한 환경 유지 | 같은 환경에서 반대로 | 반대 환경에서 같게 |
|---:|---:|---:|---:|---:|
| 0 | 25.9402 | 25.9402 | 25.9402 | 25.9402 |
| 1 | 25.9402 | 25.9402 | 25.9402 | 25.9402 |
| 2 | 25.9406 | 25.9392 | 25.9407 | 25.9325 |
| 4 | 25.9607 | 25.8974 | 25.7580 | 25.6421 |
| 8 | 25.9892 | 25.8535 | 25.5823 | 25.2753 |
| 16 | 26.0194 | 25.8720 | 25.3786 | 25.1362 |
| 32 | 26.0504 | 25.8858 | 25.1797 | 24.9068 |
| 64 | 26.0740 | 25.9237 | 25.0264 | 24.8344 |

관계 유형을 정확히 안다는 조건의 평균 상한도 26.0868곳이다. 같은 양방향 교차에서 기존 RTM의 상충 적중 수는 20/32라서 R9668보다 추가로 맞힐 수 있는 답의 기댓값은 이 상한에서도 32문항당 0.0184개 미만이다. 이 경로의 검사 정책만 계속 조정해도 강화 직접 X와의 1문항 격차는 그대로다. 따라서 다음 모델 비교는 등록한 훈련 구성과 내부 상태 변경의 효과를 구분한다.

```sh
python "${d}_jointbound.py" > "$j/bound.json"
python -m unittest test_repair_memodaydory_jointbound
```

## 추가 등록 · 같은 RTM을 새 상황 두 묶음에서 반복 비교

이전 일곱 경로 시험에서 가장 많이 맞힌 강화 직접 X를 고정 비교 대상으로 둔다. 2026-12-24 17:53 KST에 두 질문 시험의 일부 배치 시간만 확인했고, 예측과 정답은 열지 않았다. 공통 상태 시험은 아직 시작 전이다. 각 후보의 기존 주 판정과 별도로 **이전 RTM과 강화 직접 X의 차이가 새 상황으로 옮겨가는가**를 확인한다.

- 두 질문 훈련 시험과 공통 상태 시험에서 기존 16행 훈련 계수를 공유하는 첫 다섯 경로만 묶는다. Dory 단독, 직접 X·Z, 기존 RTM과 강화 직접 X다. 이전 일곱 경로 표본은 비교 대상을 선정하는 데 썼으므로 합산하지 않는다. 각 원본이 원격에 봉인되고 주 판정 및 독립 검산이 끝난 뒤 계산한다. 첫 8개 상황의 중간 결과와 두 번째 8개를 포함한 결과를 모두 남긴다.
- 상황 하나의 질문 두 개, 두 언어와 두 출처를 항상 한 단위로 유지한다. 두 묶음 각각에서 여덟 상황씩 복원 추출해 기존 RTM과 강화 직접 X 사이의 정답 수 차이에 대한 95% 구간을 계산한다. 기본 난수 976801로 8,192회 추출한다. 상황 하나를 제외했을 때의 차이 범위와 상황별 우세·동률·열세 횟수 및 양측 부호 교환 확률도 기록한다. 작은 합성 표본이고 부호 교환은 대칭 가정을 두므로 이 값만으로 일반화나 우위를 선언하지 않는다.
- 실측 시간과 메모리는 실행 구현 및 동시 부하가 다르므로 묶음별로만 비교한다. 모든 경로의 배치 95백분위수와 여덟 배치 중 같은 배치 하나를 양쪽에서 함께 뺐을 때의 정답당 시간 비율 범위를 계산한다. 각 묶음에서 기존 RTM과 새 RTM을 각각 사전 등록된 가장 정확한 직접 계산과 비교한다. 순위를 다시 골라 바꾸지 않는다.

### 고정 비교의 재현 순서

[등록](https://github.com/JDeun/relational-tool-memory/commit/973b0b3a1bcda273ee6eb9e87d5a7c1e0f19a861) · [반복 비교](../research/evaluations/rtm_repair_memodaydory_repeat.py) · [부호 교환과 재표집 독립 검산](../research/evaluations/rtm_repair_memodaydory_repeatcheck.py) · [합성 시험](../tests/test_repair_memodaydory_repeat.py)

두 질문 시험의 주 판정과 검산이 끝나면 첫 줄을 실행한다. 공통 상태 시험도 주 판정과 검산까지 끝나면 두 번째 줄을 실행한다. 입력 폴더와 해시 변수는 각 실측 재현 절차에서 지정한 값이다. 비용 비율의 분자는 경로 번호 쌍의 왼쪽이다. 0번은 단독, 3번은 기존 RTM, 4번은 강화 직접 X다. 새 RTM은 두 질문 훈련에서 7번, 공통 상태 시험에서 10번이다.

```sh
python "${d}_repeat.py" "$panel" "$panel_sha256" > "$panel/repeat.json"
python "${d}_repeat.py" "$panel" "$panel_sha256" --second "$tw" "$tw_sha256" > "$tw/repeat.json"
```

## 두 질문 훈련의 실제 비교 결과

**같은 두 보고서를 보고 서로 다른 질문에 답하도록 훈련하자 직접 Z는 47개에서 50개로, 내부 RTM은 45개에서 46개로 늘었다.** 새 RTM은 단독보다 하나, 새 직접 Z보다 네 개 덜 맞혔다. 이전 RTM 대비 두 건 이상 개선 기준과 가장 정확한 직접 계산 대비 비용 기준을 통과하지 못했다.

[설계와 절차](#두-질문-훈련의-재현-절차) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/662363e538c39805f5adf6c906e2754d563724fe) · [계수와 훈련 기록](../research/results/rtm-dory2-cpu-focus-4683bbc25/focusfit.npz) · [측정 조건](../research/results/rtm-dory2-cpu-focus-4683bbc25/panel.json) · [측정 원본](../research/results/rtm-dory2-cpu-focus-4683bbc25/panel.npz) · [채점](../research/results/rtm-dory2-cpu-focus-4683bbc25/scores.json) · [검산](../research/results/rtm-dory2-cpu-focus-4683bbc25/check.json) · [상황별 반복 비교](../research/results/rtm-dory2-cpu-focus-4683bbc25/repeat.json)

GB10 CPU의 표준 FP32 구현에서 Dory2.0 4B를 한 번 반복했다. 훈련 기울기 측정 4개, 워밍업 1개, 본 측정 72개를 확인했다. 2026-12-24 18:07 KST에 입력과 출력 원본의 해시를 대조하고 세 원본을 함께 봉인했다. 원격 확인 후에만 정답을 결합했다. `panel_sha256`은 `9951a4aca05fbd2cfe9ad8caa2d4e91c0e55ee994da3b046c37528e5bb1b0df8`이다.

| 경로 | 정답 /64 | 상충 / 불변 | 영어 / 한국어 | 총 초 | 8문항 배치 중앙값 / p95 초 | 정답당 초 | 전체 / 추가 피크 RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dory 단독 | 47 | 24 / 23 | 29 / 18 | 441.48 | 55.31 / 56.27 | 9.393 | 18023.2 / 1355.6 |
| 기존 직접 X | 44 | 21 / 23 | 25 / 19 | 440.62 | 54.76 / 56.55 | 10.014 | 18023.4 / 1355.8 |
| 기존 직접 Z | 47 | 22 / 25 | 28 / 19 | 435.71 | 54.09 / 56.01 | 9.270 | 18023.3 / 1355.8 |
| 기존 RTM | 45 | 21 / 24 | 26 / 19 | 434.40 | 53.96 / 55.94 | 9.653 | 18024.2 / 1356.6 |
| 기존 강화 직접 X | 46 | 22 / 24 | 26 / 20 | 444.74 | 55.60 / 56.79 | 9.668 | 18023.3 / 1355.7 |
| 두 질문 직접 X | 49 | 22 / 27 | 26 / 23 | 437.82 | 54.49 / 56.55 | 8.935 | 18023.3 / 1355.8 |
| 두 질문 직접 Z | 50 | 22 / 28 | 27 / 23 | 441.20 | 55.34 / 55.92 | 8.824 | 18023.2 / 1355.7 |
| 두 질문 RTM | 46 | 21 / 25 | 25 / 21 | 435.74 | 54.34 / 55.57 | 9.473 | 18024.2 / 1356.6 |
| 두 질문 강화 직접 X | 49 | 22 / 27 | 26 / 23 | 440.04 | 55.54 / 55.95 | 8.980 | 18028.8 / 1361.2 |

- 각 유형과 언어는 32개씩이다. 시간은 8개 배치의 추론 구간으로, 모델 적재와 훈련은 제외했다. 배치 p95는 표본 8개를 선형 보간한 기술 통계다. 훈련 기울기 계산은 네 배치 합계 103.92초, 전체 피크 24,750.5MiB, 추가 피크 8,188.1MiB였다. 실행 중 다른 GPU 서버와 메모리 대역폭을 공유할 수 있었다.
- 두 질문 RTM은 기존 RTM의 한국어 불변 오류 두 건을 고쳤고 영어 불변 한 건을 잃었다. 상충 문항은 그대로였다. 직접 Z는 두 질문 훈련으로 상충 한 건과 불변 네 건을 고쳤고 각각 한 건씩을 잃었다. 훈련에 쓴 보고서 조합의 다양성도 바뀌어 질문 개수만의 효과로 단정할 수 없다.
- 두 질문 RTM은 두 질문 직접 Z보다 총시간이 1.24% 짧았다. 전체 피크는 1MiB 미만 차이였지만 정답당 시간은 7.35% 길어 5% 기준을 초과했다. 양쪽에서 같은 배치 하나씩을 빼면 정답당 시간은 2.97∼9.07% 더 길었다.
- 별도로 고정한 비교에서 기존 RTM은 기존 강화 직접 X와 여덟 상황 중 일곱 곳에서 동률이었고 한 곳에서 한 건 뒤졌다. 정답 수 차이의 대응 95% 구간은 −3∼0건, 양측 부호 교환 확률은 1이었다. 한 상황을 뺀 차이는 −1∼0건이었다. 두 번째 묶음까지 기다려 등록한 비교를 마무리한다.

### 정정 복원과 남은 차이

[조회와 결합한 결과](../research/results/rtm-dory2-sentinel-ce0b7ded4/focus-scores.json) · [정정·복원 검산](../research/results/rtm-dory2-sentinel-ce0b7ded4/focus-check.json) · [재현 명령](#검사-항목-실험-재현)

미리 고정한 512쌍의 이력에서 9개 경로의 정정과 철회가 모두 원래 선택과 답으로 복원됐다. 절반 복제 오염 단계에서 검사와 대상의 오류율이 같은 경우, 32문항당 평균 정답 수는 단독 21.997, 새 RTM 22.060, 새 직접 Z 23.872였다. 이는 관측을 달리한 재계산으로, 별도 모델 추론 표본에 더하지 않는다.

**채점 후 오류를 대조한 결과** 새 직접 Z는 새 RTM이 맞힌 46개를 모두 맞히고, 영어 불변 두 개와 한국어 상충·불변 각 한 개를 더 맞혔다. 두 방향을 모두 쓰는 교차에서 출처 적중 수가 S라면 두 모델의 차이는 32문항당 1 + S/32건이다. 따라서 이 표본에서는 같은 출처 선택 규칙을 개선해도 새 RTM이 직접 Z를 앞설 수 없다. 두 보고서에서 공통으로 성립하는 내용을 보존하는 능력을 별도로 확인할 이유다.

### 후속 측정 상태

이전 측정의 종료·원격 봉인·주 판정과 복원 검산을 확인한 뒤에도 GPU를 다른 서버가 사용 중이었다. R9752는 대기 상태다. 연구 잠금 두 개가 비어 있고 기존 작업이 없는 것을 확인한 후 18:08 KST에 [공통 상태 실측](#공통-상태-실측-재현-절차)을 `twostate-298d86319`에서 CPU로 시작했다. 워밍업과 첫 배치가 끝났다. 이전 CPU 표와 실행 구성이 달라 같은 묶음 안에서 비용을 비교한다. 두 번째 원본의 원격 봉인 및 주 판정 이후 [고정 비교](#고정-비교의-재현-순서)의 두 번째 명령도 실행한다.

## 추가 등록 · Dory가 이미 확신한 정답을 보존하는 훈련

기존 CPU 예비 훈련과 두 질문 훈련에서 **Dory 단독은 훈련 16행을 각각 전부 맞혔다.** 두 훈련은 일부 입력을 공유한다. 기존 잔차 학습은 모델이 맞힌 답이라도 목표 점수 ±2를 넘으면 점수를 다시 줄이도록 요구한다. 이미 충분히 맞힌 예가 많은 훈련에서는 과도한 수정에 학습을 쓸 수 있다. 실제 오류 사례가 포함되는 새로운 훈련 묶음을 만들고, 맞힌 답의 점수가 충분하면 추가 수정을 요구하지 않는 방법을 비교한다. 새 묶음에서 실제 오류가 몇 건인지는 측정 전에는 알 수 없다.

### 보정 목표와 수학 검증

- 정답 부호를 s, Dory 점수 차이를 b, 보정량을 f, 보정 후 정답 방향의 점수를 m = s(b+f)라 한다. 기존 방법은 (2−m)², 후보는 max(0, 2−m)²를 최소화한다. m이 2 이상이면 그 예의 오차 항은 0이다. 공통 가중치와 릿지 항 때문에 해당 예의 보정량 자체가 0이 된다는 뜻은 아니다. 추론 시에는 정답이나 정오 여부를 입력하지 않는다.
- 기존과 같은 λ와 기울기 기저를 쓴다. S를 정답 부호 대각행렬, K를 기존 커널로 두면 후보의 쌍대 문제는 α ≥ 0에서 ½αᵀ(SKS+λI)α − (2−Sb)ᵀα를 최소화하는 것이다. 해에서 보정 계수는 Xᵀdiag(Sα)G다. 직접 X·Z도 같은 목적함수로 훈련한다. 원문제 정상 조건과 쌍대의 비음성·상보성, 기저의 정규직교성을 각각 확인한다.
- 우선 [기존 훈련](../research/results/rtm-dory2-cpu-dev-9790f9049/fit.npz)과 [두 질문 훈련](../research/results/rtm-dory2-cpu-focus-4683bbc25/focusfit.npz)의 1회 반복 16행씩에 대해, 한 번에 한 상황 전체를 빼고 나머지 12행에서만 학습한다. 직접 X·Z, RTM의 두 훈련 목표를 비교한다. 보류한 예의 예측을 원격 봉인한 뒤 정답 수, 여유 점수 부족분의 제곱 평균, 목표 ±2에 대한 제곱 오차, 과도한 수정과 불충분한 수정 및 상태 이동량을 확인한다. RTM은 기울기를 이용한 이동 제한 전 1차 근사다. 이미 모두 맞힌 쉬운 훈련에서 정확도 우위를 주장하거나 이 결과로 실제 비교 경로를 고르지 않는다.

### 별도 훈련과 시험

- 이전 훈련·시험의 문장을 재사용하지 않는다. 훈련과 시험에 각각 서로 다른 한영 도구 상황 8개를 작성하고 각 묶음에서 질문 두 개, 언어 두 개, 출처 두 개로 64개 입력을 만든다. [두 질문 훈련](#두-질문-훈련의-재현-절차)과 같은 균형 배정을 쓰며 훈련 난수는 976901, 시험 난수는 976902다. 순서와 관계없이 실제 훈련 64건을 모두 사용한다. 오류가 적게 나와도 다시 뽑지 않는다. 훈련 정답은 훈련에만 사용하고 평가기와 시험 배정 코드를 GB10에 보내지 않는다.
- 훈련 64행의 입력·출력 특징, 기울기와 단독 점수를 GB10 CPU의 표준 FP32 구현으로 4행씩 16번 측정한다. 두 목적함수에 같은 훈련 자료를 쓴다. 훈련 원본을 별도로 봉인한 뒤 계수를 고정한다. 원래 두 질문 훈련에서 나온 16행 계수도 고정 대조로 남긴다. 훈련량과 문항 종류가 함께 달라지므로 16행과 64행 차이로 표본 수만의 효과를 추론하지 않는다.
- 실제 비교는 단독 1개, 기존 두 질문 16행의 직접 X·Z와 RTM 및 강화 직접 X, 새 64행의 기존 목적함수 네 경로, 같은 64행의 후보 목적함수 네 경로, 후보 RTM에서 명시적 보고서 차이만 제거한 경로까지 총 14개다. 전부 같은 공통 구간 구현, FP32 1회 반복, GDP 묶음 크기 2, 스레드 6개로 실행한다. 입력과 출처가 같고 내부 쓰기는 기존 5% 상한을 유지한다. 워밍업 한 번 뒤 배치 8개에서 경로 순서를 매번 난수 976903으로 섞는다. 계수와 입력의 해시를 확인하고 112개 측정을 모두 마친 뒤 예측 원본을 원격에 봉인한다.
- **주 비교는 새 64행에서 학습 목표만 달리한 두 RTM이다.** 후보가 두 건 이상 더 맞히고 상충과 불변 양쪽의 정답 수가 감소하지 않아야 개선으로 본다. 우위 후보가 되려면 단독, 기존 16행 RTM, 9개 직접 대조와 명시적 차이 제거보다 모두 더 많이 맞히고, 최고 직접 대조의 정답당 초와 전체 피크 RSS의 1.05배 이내여야 한다. 직접 대조는 정답 수 내림차순, 총시간과 경로 번호 오름차순으로 정한다. 같은 배치에서 측정한 시간 분포와 전체·추가 피크 메모리, 정정·철회 복원도 확인한다. 복원은 기존에 봉인된 검사 항목 선택표와 두 방향 모두 결합한다.
- 진행 중인 공통 상태 실측 및 GPU 본 실험을 바꾸지 않는다. GB10 모델 측정이 모두 끝난 뒤 GPU가 비면 R9752가 우선이다. 다른 서버가 계속 GPU를 사용할 때 이번 CPU 시험을 이어간다.

### 이미 맞힌 답을 불필요하게 바꾸는지 확인한 결과

**새 손실은 RTM이 확신한 답을 약화시키는 사례를 줄였다.** 두 훈련 묶음 모두 Dory 단독부터 16개를 전부 맞혔다. 직접 계산과 RTM 근사도 모두 16개를 맞혀 이 자료에서 실제 오류 교정 능력은 판정할 수 없었다.

[등록](https://github.com/JDeun/relational-tool-memory/commit/db514a2a152e19db47778d2baf1ddfccb2740a78) · [예측 봉인](https://github.com/JDeun/relational-tool-memory/commit/e71add82a7d81b8bbcf69f87bc59db0765475aac) · [학습식](../research/evaluations/rtm_repair_memodaydory_marginfit.py) · [최적성 검산](../research/evaluations/rtm_repair_memodaydory_margincheck.py) · [상황별 훈련](../research/evaluations/rtm_repair_memodaydory_marginscreen.py) · [시험](../tests/test_repair_memodaydory_marginfit.py) · [입력 정보](../research/results/rtm-dory2-margin-db514a2a1/held.json) · [기록](../research/results/rtm-dory2-margin-db514a2a1/held.npz) · [집계](../research/results/rtm-dory2-margin-db514a2a1/scores.json) · [검산](../research/results/rtm-dory2-margin-db514a2a1/check.json)

각 칸은 기존 제곱 오차에서 후보 제곱 힌지 손실로 바꾼 결과다. 정답 방향의 점수가 2보다 낮은 만큼을 부족분으로 센다. 하락은 2 이상에서 2 미만으로 내려간 건수이고, 상승은 반대로 2 이상이 된 건수다.

| 훈련 | 경로 | 부족분 제곱 평균 | ±2에 대한 제곱 오차 | 하락 | 상승 |
|---|---|---:|---:|---:|---:|
| 예비 | 직접 X | 0.3060 → 0.3203 | 3.1880 → 2.4945 | 2 → 1 | 1 → 1 |
| 예비 | 직접 Z | 0.4179 → 0.3257 | 1.9587 → 2.7499 | 4 → 1 | 1 → 1 |
| 예비 | RTM 근사 | 0.3793 → 0.2836 | 1.1420 → 3.6685 | 4 → 1 | 1 → 1 |
| 두 질문 | 직접 X | 0.0174 → 0.0348 | 3.5678 → 2.1281 | 1 → 0 | 4 → 2 |
| 두 질문 | 직접 Z | 0.1010 → 0.0413 | 1.2797 → 2.2359 | 1 → 1 | 4 → 2 |
| 두 질문 | RTM 근사 | 0.0803 → 0.0658 | 0.7932 → 2.3678 | 3 → 0 | 1 → 1 |

처음부터 2점 이상인 예는 예비 훈련 12건, 두 질문 훈련 11건이었다. RTM의 이동량 평균은 1.048→0.664 및 1.008→0.538로 줄었다. 부족분 제곱 평균도 각각 25.22%, 18.12% 줄었다. 반면 ±2에 대한 제곱 오차는 두 묶음 모두 증가했다. 예비 훈련의 단독 부족분 제곱 평균은 0.2193이라 새 RTM의 0.2836보다도 낮았다. 두 질문 훈련에서는 새 직접 Z가 같은 목표의 RTM보다 부족분이 작았다. 이 결과로 채택 경로를 고르지 않았다.

16개 중 4개씩 제외한 48개 학습 결과에서 원문제의 정상 조건과 기울기 부분공간을 검산했다. 단정밀도 계수의 반올림을 고려했고 정상 조건의 잔차 노름은 최대 1.10×10⁻⁶ 미만이었다. 합성 양의 정부호 행렬의 가능한 활성 집합을 전수 계산한 결과와도 대조했다.

```sh
d=research/evaluations/rtm_repair_memodaydory
ms=research/results/rtm-dory2-margin-db514a2a1
ms_sha256=005ae7a113b80dfabf7ced36fcaa4c473d3f8c302027611f8a60d52a93eae8e9
python "${d}_marginscreen.py" freeze "$empty"
python "${d}_marginscreen.py" score "$ms" "$ms_sha256" > "$ms/scores.json"
python "${d}_marginscreen.py" verify "$ms" "$ms_sha256" > "$ms/check.json"
```

### 오류 교정 실측의 재현 순서

[훈련 상황](../research/evaluations/rtm_repair_memodaydory_mistake_train.py) · [별도 시험 상황](../research/evaluations/rtm_repair_memodaydory_mistake_cases.py) · [문항 조립](../research/evaluations/rtm_repair_memodaydory_mistake_prepare.py) · [훈련 특징 추출](../research/evaluations/rtm_repair_memodaydory_mistake_trainrun.py) · [계수 학습](../research/evaluations/rtm_repair_memodaydory_mistake_fit.py) · [실측](../research/evaluations/rtm_repair_memodaydory_mistake_run.py) · [채점](../research/evaluations/rtm_repair_memodaydory_mistake_score.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_mistake_check.py)

훈련 자료와 시험 자료를 각각 봉인한다. 훈련 자료의 단독 점수에 오류가 없어도 그대로 기록한다. 학습 과정에서 단독이 이미 맞힌 예의 비중과 모델 내부 쓰기가 5% 제한에 걸리는 빈도도 확인한다. 훈련 과정에서 계산하는 RTM 정답 수는 제한을 적용한 1차 근사다. 물리 검증에는 실제 내부 쓰기 후의 Dory 출력을 사용한다.

#### 1. 공통 상태 비교가 끝난 뒤 훈련 특징 추출

[훈련 입력](../research/results/rtm-dory2-cpu-mistake-db514a2a1/training-text.npz) · [시험 입력](../research/results/rtm-dory2-cpu-mistake-db514a2a1/questions.npz) · [훈련 시험](../tests/test_repair_memodaydory_mistake_trainrun.py) · [계수 및 파이프라인 시험](../tests/test_repair_memodaydory_mistake_fit.py) · [경로 시험](../tests/test_repair_memodaydory_mistake_run.py)

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_marginfit test_repair_memodaydory_mistake_trainrun test_repair_memodaydory_mistake_fit test_repair_memodaydory_mistake_run
work=$(mktemp -d)
python "${d}_mistake_prepare.py" "$work"
cmp "$work/training-text.npz" "$mf/training-text.npz"
cmp "$work/questions.npz" "$mf/questions.npz"
cp "$mf/training-text.npz" "$work/train.npz"
tar --no-xattrs -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,mistake_trainrun}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
(cd "$work" && shasum -a 256 code.tgz train.npz > files.sha256)
```

2026-12-24 18:22 KST에 GB10의 `mistake-db514a2a1`에 훈련용 `train.npz`, `code.tgz`, `files.sha256` 세 파일만 전송했다. 훈련 입력 해시는 `ad51a417e418c3f5a6b5703cb92165a0a780d1b868ca0c6e004a2c33481b5461`, 해당 코드 묶음 해시는 `c4d9be07bad4685872efa77fc66890cc22ee758754cd47b4bf052edb2e726358`이다. 검증과 압축 해제, 빈 `out` 생성까지 마쳤다. 새로 실행할 때도 같은 절차를 사용한다. 아직 GB10에서 실행하지 않았다.

기존 공통 상태 비교 104건 완료, 종료, 원격 봉인, 주 판정 및 복원 검산과 고정 비교까지 확인한다. GPU가 비었으면 R9752부터 실행한다. GPU를 다른 서버가 사용 중이고 연구용 잠금이 해제됐다면 아래를 한 번 실행한다.

```sh
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/mistake-db514a2a1"
sha256sum -c files.sha256
test ! -e lock.pid
test ! -e compute.log
test -z "$(ls -A out)"
test -s ../twostate-298d86319/out/twostate.json
test -s ../twostate-298d86319/out/twostate.npz
test "$(find ../twostate-298d86319/out -name "batch-*.npz" -size +0c | wc -l)" -eq 104
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
nohup flock -n ../cpu.lock nice -n 12 "$HOME/llm/eval-venv/bin/python" -u "$PYTHONPATH/rtm_repair_memodaydory_mistake_trainrun.py" "$PWD/../checkpoint" "$PWD/out" ad51a417e418c3f5a6b5703cb92165a0a780d1b868ca0c6e004a2c33481b5461 > compute.log 2>&1 < /dev/null &
echo $! > lock.pid
```

#### 2. 훈련 봉인과 계수 학습

작업 종료 후 `out/part-*.npz` 16건과 `out/train.json`, `out/train.npz`를 확인한다. `out/`의 두 통합 파일을 맥의 `$mf`에 같은 이름으로 회수한다. 입력 파일과 훈련 결과 파일의 이름이 같으므로 상위 폴더의 훈련 입력을 대신 가져오지 않도록 한다. 원격과 로컬 SHA-256, 메타데이터의 등록 및 원본 해시를 대조한다. 두 통합 파일을 함께 커밋하고 원격 반영을 확인한 뒤에만 다음을 실행한다.

```sh
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
train_sha256=$(shasum -a 256 "$mf/train.json" | cut -d " " -f 1)
python "${d}_mistake_fit.py" fit "$mf" "$train_sha256" > "$mf/fit.json"
python "${d}_mistake_fit.py" verify "$mf" "$train_sha256" | cmp - "$mf/fit.json"
shasum -a 256 "$mf"/weights.*; cat "$mf/fit.json"
```

계수 `weights.npz`, 메타데이터 `weights.json`, 학습 점검 `fit.json`을 함께 연구 브랜치에 고정한다. 오류 교정 비교의 훈련 결과로 시험 경로를 추가하거나 빼지 않는다.

#### 3. 14개 경로 측정과 채점

시험 입력 해시는 `23d5a2bcd8319db4d87a595e1f50d1d8058771c0e463d6dae245215571ae13b9`이다. 아래 코드 묶음과 평가 입력 및 계수, 해시 파일만 GB10 훈련 폴더 아래 새 `eval/`에 올린다. `sha256sum -c files.sha256`으로 검증하고 코드를 풀고 빈 `out/`을 만든다. 훈련용 원본이나 정답 생성기는 실행 묶음에 포함하지 않는다.

```sh
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
work=$(mktemp -d)
export COPYFILE_DISABLE=1
cp "$mf/weights.npz" "$mf/questions.npz" "$work/"
tar --no-xattrs -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,compact,mistake_run}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
(cd "$work" && shasum -a 256 code.tgz questions.npz weights.npz > files.sha256)
```

다른 연구가 진행 중이면 대기하고 GPU가 비었으면 본 실험을 우선한다. 다른 서버가 GPU를 사용 중이고 두 연구 잠금이 해제됐으면 다음 명령을 한 번 실행한다.

```sh
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/mistake-db514a2a1/eval"
sha256sum -c files.sha256
test ! -e lock.pid
test ! -e compute.log
test -z "$(ls -A out)"
test -s ../out/train.json
test -s ../out/train.npz
flock -n ../../cpu.lock true
flock -n ../../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
weights_sha256=$(sha256sum weights.npz | cut -d " " -f 1)
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
nohup flock -n ../../cpu.lock nice -n 12 "$HOME/llm/eval-venv/bin/python" -u "$PYTHONPATH/rtm_repair_memodaydory_mistake_run.py" "$PWD/../../checkpoint" "$PWD/out" "$weights_sha256" > compute.log 2>&1 < /dev/null &
echo $! > lock.pid
```

프로세스 종료와 워밍업 1건, 본 측정 112건을 확인한다. `eval/out/mistake.json`과 `eval/out/mistake.npz`를 `$mf`에 함께 회수해 등록 정보와 계수·입력·출력 해시를 대조한다. 두 원본을 연구 브랜치에 봉인하고 원격 확인을 마친 뒤에만 아래 순서로 실행한다.

```sh
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
mistake_sha256=$(shasum -a 256 "$mf/mistake.json" | cut -d " " -f 1)
python "${d}_mistake_score.py" score "$mf" "$mistake_sha256" > "$mf/scores.json"
python "${d}_mistake_score.py" verify "$mf" "$mistake_sha256" > "$mf/check.json"
s=research/results/rtm-dory2-sentinel-ce0b7ded4
sc=734003c780adbfe284acd035cda0cbeee14ce8e6f3faac4517eb9ce078746c7f
python "${d}_sentinelscore.py" score "$s" "$sc" "$mf" "$mistake_sha256" > "$s/mistake-scores.json"
python "${d}_sentinelscore.py" verify "$s" "$sc" "$mf" "$mistake_sha256" > "$s/mistake-check.json"
```

## 보조 등록 · 출처를 바꿔야 할 때만 답을 바꾸는가

앞선 두 질문 시험에서 새 RTM은 출처에 따라 답이 달라져야 하는 질문의 정답 수를 개선하지 못했다. 2026-12-24 18:45 KST 현재 공통 상태 실험의 배치별 시간 일부만 확인했다. 이 실험과 다음 오류 교정 실험에서 아래 진단을 공통으로 적용한다. 기존 두 질문 훈련 시험은 공개된 자료의 사후 비교로 표시한다. 각 실험의 주 판정과 채택 기준을 바꾸지 않는다.

- 문항을 출처 A와 B의 짝으로 복원한다. 각 경로에서 상충 16쌍과 불변 16쌍을 나누어 양쪽을 모두 맞힌 수, 한쪽만 맞힌 수와 양쪽 모두 틀린 수를 센다. 상충인데 같은 답을 하거나 불변인데 답을 바꾸면 반드시 한쪽만 맞힌다.
- 같은 상황과 언어에서 상충일 때만 답을 바꾸는지를 검사한다. 바꿀 때와 유지할 때를 바르게 구분해도 방향이 반대일 수 있다. 출처 두 가지와 질문 두 가지를 모두 맞힌 상황 수도 영어·한국어 각각 8개 중에서 집계한다. 양쪽 언어에서 8개 답을 전부 맞힌 상황과 같은 질문·출처의 번역 간 답 일치도 따로 센다.
- 단독 점수 차이의 절댓값이 2 이상인 입력과 미만인 입력을 나눠 각 경로가 단독의 오류를 고친 수와 원래 정답을 잃은 수를 기록한다. 경계 2는 기존 학습 목표다. 이 구분은 신뢰도가 확률로 보정됐음을 뜻하지 않는다. 1개 답을 평가하기 위해 추가 모델 호출을 수행하지 않으며, 분류 기준에 따라 경로를 다시 고르지 않는다.
- 실제 추론이 끝나고 계수·예측의 원격 반영과 주 판정의 독립 검산을 마친 뒤 결합한다. 한 상황의 8개 답을 서로 독립인 사례로 보지 않는다. 명시적 보고서 차이를 지운 경로에도 보고서와 출처 지시가 들어가고 이동 크기가 달라질 수 있다. 이 대조는 명시적 차이 특징을 지웠을 때의 변화만 보여준다.

### 출처별 답과 정정의 독립 검산

[보조 등록](https://github.com/JDeun/relational-tool-memory/commit/8e616b2c972ec90e13b4a5fafd43d9a481d30831) · [계산](../research/evaluations/rtm_repair_memodaydory_swap.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_swapcheck.py) · [합성 시험](../tests/test_repair_memodaydory_swap.py) · [기존 두 질문 훈련의 사후 분석](../research/results/rtm-dory2-cpu-focus-4683bbc25/swap.json)

실제 자료를 결합하기 전에 합성 자료의 정답 방향 반전, 동점, 번역 불일치, 경계값, 중복 문항 및 집계 변조를 시험했다. 예를 들어 모든 예측을 뒤집으면 상충에만 반응하는 경우는 16/16이지만 정답은 0/64다. 벡터 연산 결과와 문항 번호로 한 건씩 재구성한 결과를 대조한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_swap
panel=research/results/rtm-dory2-cpu-focus-4683bbc25
panel_sha256=9951a4aca05fbd2cfe9ad8caa2d4e91c0e55ee994da3b046c37528e5bb1b0df8
python "${d}_swap.py" "$panel" "$panel_sha256" > "$panel/swap.json"
# 각 패널의 원격 봉인, 주 채점 및 검산 이후에만 해당 명령을 실행한다.
python "${d}_swap.py" "$tw" "$tw_sha256" > "$tw/swap.json"
python "${d}_swap.py" "$mf" "$mistake_sha256" > "$mf/swap.json"
```

기존 두 질문 훈련 시험을 다시 나눠 보면, 단독 점수 차이의 절댓값이 2 이상인 34건에서 모든 경로가 같은 29건을 맞혔다. 나머지 30건에서 단독은 18건을 맞혔다. 두 질문 직접 Z는 단독의 오류 7건을 고치고 정답 4건을 잃었다. 두 질문 RTM은 오류 4건을 고치고 정답 5건을 잃었다. 상충 16쌍의 양쪽을 모두 맞힌 수는 단독 8, 직접 Z 6, RTM 5다. 불변 16쌍에서는 각각 11, 13, 12다. 영어와 한국어에서 모든 답을 맞힌 상황은 세 경로 모두 8개 중 하나뿐이었다. 이 사후 분석은 새 시험 결과에 포함하지 않는다.

## 추가 등록 · 질문과 두 보고서의 관계를 함께 기억하기

[두 질문 훈련의 사후 분석](#출처별-답과-정정의-독립-검산)에서는 출처에 따라 답을 바꿔야 할 때 양쪽을 모두 맞히는 능력이 떨어졌다. 두 보고서가 같으면 질문을 바꿔도 보고서 위치에서 읽은 차이 벡터는 거의 그대로다. 같은 성분끼리 곱하던 [이전 가중](#훈련-자료에서의-추가-등록--질문에-따라-관계-특징의-비중을-바꾸기)에서 더 나아가 질문과 관계의 **모든 성분 조합**을 학습할 수 있게 한다. 비슷한 관계라도 질문 맥락이 다르면 그 부분의 영향을 줄일 수 있는지 본다.

- 오류 교정 실험의 **훈련 64행만** 사용한다. 시험 입력의 상태나 정답은 사용하지 않는다. 훈련 특징의 원격 봉인 및 본래 14개 경로의 계수 고정 후 별도로 수행한다. 원래 물리 시험을 수정하거나 후보 선정에 이 시험의 결과를 사용하지 않는다. 한 상황의 8행을 모두 빼고 56행으로 학습해 여덟 번 순환한다. 답 직전 상태의 단위 벡터 u, 두 보고서의 방향 있는 단위 차이 r, 상수항은 기존과 같다. q는 같은 질문의 두 출처에 대한 u의 평균에서 **훈련 56행**의 u 평균을 빼고 정규화한 벡터다. 영벡터면 중단한다. q는 순수한 질문만을 표현하지 않으며 보고서의 맥락도 담는다.
- 두 행의 내적을 각각 U, R, Q라 할 때 기준 커널은 1 + U + R, 후보는 1 + U + R(1 + Q)/2, 제거 대조는 1 + U다. 제거 대조도 처음부터 다시 학습한다. 후보는 r과 q ⊗ r에 각각 1/√2를 곱해 이어 붙인 특징과 같다. 두 부분의 제곱 노름 합이 1이므로 기준과 같은 크기다. Q가 1, 0, −1일 때 R의 계수는 각각 1, 1/2, 0이다. 출처 순서에 대한 반대칭을 유지한다. 3072²차원 배열을 만들지 않고 내적만 계산한다.
- 직접 X, 직접 Z, 반복 전 RTM 세 경로에서 각 특징을 같은 제곱 힌지 손실로 학습한다. RTM은 훈련 기울기 상위 네 방향과 5% 이동 상한을 쓰고 보류한 행의 기울기로 1차 근사한다. 직접 계산과 내부 쓰기의 커널은 각 경로의 동일한 입력 단계에서 구성한다. 작은 명시적 바깥곱과의 수치 일치, 출처 교환, 학습과 보류의 분리, 정상 조건, 별도 구현으로 보류 점수를 검산한다.
- 원래 훈련 자료의 정답은 이미 사용한 자료다. 이 단계의 보류 예측과 이동량을 따로 원격에 고정한 뒤 집계한다. 후보 RTM이 기준 RTM보다 정답이 두 건 이상 늘고 상충과 불변 각각에서 감소가 없으며 제거 대조보다 더 맞히고 평균 부족분 제곱이 기준 이하이면 후속 실측을 고려한다. 단독과 여섯 직접 경로를 각각 넘는지도 기록한다. 정확도와 상충 쌍의 양쪽 정답, 단독의 정답을 잃거나 오류를 고친 수, 잘린 이동 수를 함께 공개한다. 훈련 내부의 근사 결과로 모델 속도나 실측 우위를 주장하지 않는다.

### 질문과 관계의 결합을 검산하는 순서

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/dd653cef37ab5e75f347a1f0133222099fb76050) · [훈련 및 집계](../research/evaluations/rtm_repair_memodaydory_cross.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_crosscheck.py) · [합성 시험](../tests/test_repair_memodaydory_cross.py)

기준, 결합, 제거의 순서로 기록한다. 훈련 행 i와 j의 특징 내적을 Kᵢⱼ, 정답의 부호를 yᵢ, 단독 점수를 bᵢ라고 한다. gᵢ는 훈련 기울기 상위 네 방향으로 투영한 점수 기울기이며 직접 계산에서는 1이다. 정규화 강도 λ는 훈련 행에서 g의 제곱 노름 평균의 1/10이다. 대각선에 λ를 더한 행렬 Hᵢⱼ = Kᵢⱼ yᵢ yⱼ ⟨gᵢ,gⱼ⟩ + λδᵢⱼ는 양의 정부호다. 두 내적의 곱은 바깥곱의 내적이고 λ가 양수이기 때문이다. 따라서 α ≥ 0 위에서 ½αᵀHα − Σᵢ(2 − yᵢbᵢ)αᵢ의 최솟값을 주는 해는 유일하다. 이동 상한을 적용하기 전 훈련 행의 양의 부족분이 λα와 일치하는지도 확인한다.

합성 시험에서 작은 바깥곱을 명시적으로 만들었을 때와 커널이 일치했고, 상황 하나의 보류 정답을 전부 뒤집어도 해당 상황의 예측은 변하지 않았다. 별도 검산은 특잇값 분해와 비음수 영역으로 투영하는 반복법을 사용한다. 학습 결과와 근사 계산은 배정밀도다. 실제 모델의 단정밀도 쓰기와 동일한 값으로 가정하지 않는다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_cross
# 오류 교정 훈련과 물리 시험용 계수를 원격에 고정한 뒤 새 출력 경로에서 실행한다.
train_sha256=$(shasum -a 256 "$mf/train.json" | cut -d " " -f 1)
python "${d}_cross.py" freeze "$mf" "$train_sha256"
# cross.json과 cross.npz의 원격 봉인을 확인한 뒤에만 실행한다.
cross_sha256=$(shasum -a 256 "$mf/cross.json" | cut -d " " -f 1)
python "${d}_cross.py" score "$mf" "$train_sha256" "$cross_sha256" > "$mf/cross-scores.json"
python "${d}_cross.py" verify "$mf" "$train_sha256" "$cross_sha256" > "$mf/cross-check.json"
```

## 공통 상태 실측과 고정 비교 결과

**새 한영 문항 64개에서 공통 상태 RTM은 단독의 오류 7개를 고쳐 54개를 맞혔다. 가장 정확한 직접 계산은 그 54개와 한국어 상충 문항 하나를 더 맞혔다.** 공통 상태 RTM과 개별 정규화 RTM은 모든 답이 같았다. 기존 RTM 대비 한 건 개선에 그쳐 공통 상태를 따로 분리하는 설계는 채택하지 않았다.

[재현 절차](#공통-상태-실측-재현-절차) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/f46098a9b2014b4ff011927c6907a898da018118) · [측정 조건](../research/results/rtm-dory2-cpu-twostate-298d86319/twostate.json) · [측정 원본](../research/results/rtm-dory2-cpu-twostate-298d86319/twostate.npz) · [주 판정](../research/results/rtm-dory2-cpu-twostate-298d86319/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-twostate-298d86319/check.json) · [출처별 답과 정정](../research/results/rtm-dory2-cpu-twostate-298d86319/swap.json) · [반복 비교](../research/results/rtm-dory2-cpu-twostate-298d86319/repeat.json)

GB10 CPU에서 고정된 Dory2.0 4B를 FP32로 한 번 반복했다. 두 보고서의 공통 구간을 공유하는 동일 구현과 6개 스레드를 썼다. 2026-12-24 18:57 KST에 워밍업 1건과 측정 104건의 완료 및 종료를 확인했다. 두 통합 원본의 SHA-256, 입력·계수·등록 정보를 대조하고 원격 저장을 확인한 뒤 채점했다. `tw_sha256`은 `1138d23869d7d6a80da81a7a8858a0569784eee95e5bccecfde4484790a5ad51`이다.

| 경로 | 정답 /64 | 상충 / 불변 | 영어 / 한국어 | 총 초 | 8문항 배치 중앙값 / p95 초 | 정답당 초 | 전체 / 추가 피크 RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dory 단독 | 47 | 21 / 26 | 24 / 23 | 221.06 | 27.22 / 32.45 | 4.703 | 17102.2 / 539.5 |
| 기존 직접 X | 54 | 26 / 28 | 30 / 24 | 220.06 | 27.22 / 32.06 | 4.075 | 17102.0 / 539.3 |
| 기존 직접 Z | 54 | 25 / 29 | 30 / 24 | 220.53 | 27.54 / 32.28 | 4.084 | 17094.2 / 531.5 |
| 기존 RTM | 53 | 25 / 28 | 30 / 23 | 221.02 | 27.81 / 31.71 | 4.170 | 17119.0 / 556.4 |
| 기존 강화 직접 X | 53 | 26 / 27 | 28 / 25 | 219.42 | 27.18 / 32.00 | 4.140 | 17101.5 / 538.8 |
| 개별 직접 X | 55 | 26 / 29 | 30 / 25 | 223.22 | 28.06 / 32.16 | 4.058 | 17094.3 / 531.7 |
| 개별 직접 Z | 54 | 25 / 29 | 30 / 24 | 219.77 | 27.53 / 31.99 | 4.070 | 17101.5 / 538.8 |
| 개별 RTM | 54 | 25 / 29 | 30 / 24 | 218.10 | 27.04 / 31.43 | 4.039 | 17118.5 / 555.8 |
| 공통 직접 X | 55 | 26 / 29 | 30 / 25 | 217.52 | 27.11 / 31.24 | 3.955 | 17102.1 / 539.5 |
| 공통 직접 Z | 52 | 25 / 27 | 29 / 23 | 221.72 | 28.04 / 32.53 | 4.264 | 17120.8 / 558.2 |
| 공통 RTM | 54 | 25 / 29 | 30 / 24 | 223.19 | 27.28 / 33.10 | 4.133 | 17118.0 / 555.4 |
| 공통 강화 직접 X | 53 | 26 / 27 | 28 / 25 | 221.34 | 27.54 / 31.59 | 4.176 | 17102.1 / 539.5 |
| 공통 RTM에서 r 제거 | 53 | 24 / 29 | 29 / 24 | 218.26 | 27.44 / 31.06 | 4.118 | 17118.4 / 555.7 |

- 공통 직접 X와 개별 직접 X는 같은 55개를 맞혔다. 사전 규칙에 따라 더 빠른 공통 직접 X가 비용 기준이다. 공통 RTM은 이 경로보다 총시간 2.61%, 정답당 시간 4.51%, 전체 피크 15.9MiB가 더 들었다. 정답당 시간과 전체 피크 모두 5% 한도 안이다. 같은 배치 하나씩을 뺀 시간 비율의 증가폭은 2.42∼5.61%였고 여덟 경우 중 세 번은 한도를 넘었다. 단독 대비 총시간은 0.96% 길었고 정답당 시간은 12.12% 줄었다.
- 총시간은 모델 적재·사전 토큰화·훈련을 제외한 여덟 추론 배치의 합이다. p95는 이 여덟 값에서 선형 보간했다. 추가 피크는 각 자식 프로세스의 최대 RSS에서 그 프로세스의 시작 RSS를 뺀 값 중 최대다. 다른 GPU 서버와 통합 메모리 대역폭을 공유할 수 있었다. 앞선 두 질문 시험의 절대 시간과 합치지 않았다.
- 공통 RTM의 개선은 여덟 상황 중 다섯 곳에 걸쳤다. 영어 상충 네 건·불변 두 건과 한국어 불변 한 건을 고쳤고 기존 정답을 잃지 않았다. 기존 RTM 대비 늘어난 것은 한국어 불변 한 건이다. 명시적 r을 제거하면 영어 상충 한 건을 잃었다. 공통 직접 X에 뒤진 한국어 문항도 이 질문의 번역이다. 이 대조만으로 관계 기억의 필요성을 결론 내릴 수 없다.
- 상충 16쌍에서 두 출처를 모두 맞힌 수는 단독 5, 공통 RTM 9, 공통 직접 X 10이었다. 불변 16쌍에서는 각각 13, 14, 14였다. 단독 점수 차이의 절댓값이 2 이상인 35건에서는 모든 경로가 같은 32건을 맞혔다. 2 미만인 29건에서 각각 15, 22, 23건을 맞혔다. 한영으로 전부 맞힌 상황은 세 경로 모두 2/8이었다. 공통 RTM의 이진 답은 기존 직접 Z와도 64건 모두 같았다.

### 정정과 철회를 재생한 결과

[결합 원본](../research/results/rtm-dory2-sentinel-ce0b7ded4/twostate-scores.json) · [복원 검산](../research/results/rtm-dory2-sentinel-ce0b7ded4/twostate-check.json) · [재현 명령](#검사-항목-실험-재현)

이미 고정한 512쌍의 SQLite 이력과 출처별 답을 결합했다. 61,440회 선택에 조회 491,520회를 썼다. 정정 뒤 정상 단계로, 정정 철회 뒤 오염 단계로 13개 경로의 선택과 답이 모두 복원됐다. 복제율 1/2에서 검사와 대상의 오류율이 같을 때 오염 단계의 32문항당 평균은 단독 22.560, 공통 RTM 25.309, 공통 직접 X 25.621이었다. 공통 RTM의 정상·오염·수리·철회 순서는 25.447 → 25.309 → 25.447 → 25.309였다. 이는 고정한 모델 응답을 사용한 출처 선택의 재생이다. 실행 중인 모델의 내부 상태를 되돌리는 기능은 이 계산으로 확인할 수 없다.

### 두 묶음에서 동일한 기존 RTM을 비교한 결과

[고정 비교의 재현 순서](#고정-비교의-재현-순서) · [첫 묶음](../research/results/rtm-dory2-cpu-focus-4683bbc25/repeat.json) · [16개 상황](../research/results/rtm-dory2-cpu-twostate-298d86319/repeat.json)

사전에 정한 두 경로만 비교하면 **기존 RTM 98/128, 기존 강화 직접 X 99/128**이다. 동일한 계수를 쓴 단독과 기존 직접 X·Z는 각각 94, 98, 101건을 맞혔다. 기존 RTM은 강화 직접 X보다 2개 상황에서 앞서고 11개에서 같았으며 3개에서 뒤졌다. 정답 수 차이 −1건의 상황 단위 재표집 95% 구간은 −5∼+3건, 양측 부호 교환 확률은 1이었다. 어느 한 상황을 빼도 차이는 −2∼0건이다. 두 경로의 우열이나 동등성을 확정할 근거는 부족하다. 새 공통 상태 RTM은 이번 여덟 상황에서만 평가했다.

### 다음 시험의 시작 기록

이전 프로세스의 종료와 연구 잠금 해제, 원격 봉인, 검산과 반복 비교를 확인했다. GPU는 다른 서버가 사용 중이었다. 체크포인트의 두 가중치 파일, 설정, 인덱스와 토크나이저의 해시를 재확인하고 오류 교정 훈련과 시험용 텍스트가 등록 원본과 바이트 단위로 일치함을 검증했다. 18:57 KST에 [오류 교정용 훈련 특징 추출](#오류-교정-실측의-재현-순서)을 GB10 CPU에서 시작했다. R9752는 GPU가 비면 우선한다.

## 보조 등록 · 기존 기억을 무시하는 선택만으로 얼마나 개선할 수 있는가

공통 상태 실험에서는 단독의 정답을 하나도 잃지 않았다. 이런 경우에는 언제 어댑터를 끌지 완벽하게 알아도 두 출력 중 하나만 쓰는 방식으로 정답을 더 늘릴 수 없다. 다음 오류 교정 실험에서 이 제한이 반복되는지 본다. 2026-12-24 19:00 KST 현재 오류 교정 훈련의 특징을 추출 중이다. 이전 두 질문·공통 상태 시험에는 사후 분석으로 적용한다.

- 경로는 각 시험의 주 RTM 후보와 가장 정확한 직접 계산 하나씩이다. 각 경로와 단독 중 하나를 선택한다. 주 판정의 동률 해소 규칙을 유지한다. 기준은 같은 시험의 고정된 최고 직접 계산 정답 수다. 원격 예측 봉인과 주 검산 후에만 계산한다. 두 경로의 사용 여부에 정답까지 알려 주는 극단적 상한으로, 실제 정책을 훈련하거나 개별 문항의 선택을 저장하지 않는다.
- 단독으로 돌아갈 수 있는 단위는 답 하나, 같은 언어·질문에서 출처 두 개, 한 질문의 두 언어와 두 출처 네 개, 한 상황 전체 여덟 개로 둔다. 단위마다 단독과 후보의 정답 수 중 큰 값을 더하면 최대 정답 수다. 후보를 계속 사용할 때보다 얼마까지 개선되는지, 최고 고정 직접 계산보다 한 건 이상 더 맞히려면 최소 몇 개 답의 경로를 바꿔야 하는지를 계산한다. 선택 비용을 추정하거나 두 경로를 모두 실행하는 비용을 실측 시간에 더하지 않는다.
- 단위별 이득을 내림차순으로 더하는 방법과, 단독으로 바꾼 개수별로 가능한 최대 정답 수를 계산하는 동적 계획법을 대조한다. 상한은 이미 얻은 답 둘 중 하나를 택할 때에만 성립한다. 중간 세기로 쓰거나 새로운 증거를 얻거나 답 자체를 고치는 설계에는 적용되지 않는다. 모델 실행과 측정의 채택 기준은 유지한다.

### 단독으로 돌아가는 선택의 상한

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/a0e50d90549fbeb7bf740c415a0d6488a702e2cc) · [계산과 검산](../research/evaluations/rtm_repair_memodaydory_revert.py) · [합성 시험](../tests/test_repair_memodaydory_revert.py) · [두 질문 사후 분석](../research/results/rtm-dory2-cpu-focus-4683bbc25/revert.json) · [공통 상태 사후 분석](../research/results/rtm-dory2-cpu-twostate-298d86319/revert.json)

| 측정 묶음과 경로 | 항상 적용 /64 | 답별 상한 | 출처 쌍별 상한 | 한영 질문별 상한 | 상황별 상한 |
|---|---:|---:|---:|---:|---:|
| 두 질문 RTM | 46 | 51 | 51 | 51 | 50 |
| 두 질문 직접 Z | 50 | 54 | 54 | 53 | 52 |
| 공통 RTM | 54 | 54 | 54 | 54 | 54 |
| 공통 직접 X | 55 | 55 | 55 | 55 | 55 |

단위 하나에서 적용 경로가 a개, 단독이 b개를 맞혔다면 선택에 따른 최대 이득은 max(0, b − a)다. 서로 겹치지 않는 단위의 이득을 합하면 상한이며, 각 단위에서 더 많이 맞힌 쪽을 고르면 도달한다. 단위를 합치면 가능한 선택이 줄어 상한은 증가하지 않는다.

두 질문 시험에서 고정 직접 Z의 50건을 넘기려면 RTM이 잃은 다섯 정답을 모두 복구하고 RTM이 고친 네 오류도 그대로 보존해야 했다. 완벽한 판단이 가능해도 단독으로 돌릴 답은 최소 5개, 출처 쌍별로는 8개, 한영 질문별로는 16개였다. 상황 단위로는 동률이 한계였다. 공통 상태 시험에서는 단독이 맞힌 47개를 공통 RTM과 직접 X가 모두 맞혔다. 따라서 **단독으로 돌아가는 선택만 개선해서는 공통 RTM이 직접 X를 따라잡을 수 없다.** 이 한계는 같은 문항과 고정된 두 출력에만 적용된다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_revert
# 각 측정의 원격 봉인과 주 판정 검산이 끝나면 해당 명령을 실행한다.
python "${d}_revert.py" "$panel" "$panel_sha256" > "$panel/revert.json"
python "${d}_revert.py" "$tw" "$tw_sha256" > "$tw/revert.json"
python "${d}_revert.py" "$mf" "$mistake_sha256" > "$mf/revert.json"
```

## 추가 등록 · 내부 쓰기의 크기와 방향이 허용하는 교정 범위

오류 교정 훈련에서 기존 목표와 새 목표의 내부 쓰기가 64행 모두 5% 상한에 걸렸다. 질문과 관계의 결합에서도 세 가지 RTM 근사가 전부 같은 상한에 걸렸다. **방향을 완벽하게 골라도 현재 쓰기 크기로는 고칠 수 없는 오류가 얼마나 되는가**를 훈련 안에서 진단한다. 이미 본 훈련 특징의 사후 분석이며 실행 중인 물리 시험에는 반영하지 않는다.

- 훈련 64행과 상황 하나씩을 제외한 여덟 분할만 사용한다. 답 직전 상태의 노름을 h, 점수 기울기를 g, 훈련 기울기 상위 네 방향의 직교 투영을 P라 한다. 1차 점수에서 5% 쓰기로 움직일 수 있는 최대 절댓값은 0.05 h ‖Pg‖이다. 3072개 방향을 모두 허용하면 0.05 h ‖g‖이다. 코시·슈바르츠 부등식으로 상한을 얻고 투영한 기울기 방향으로 이동해 등호를 확인한다.
- 각 문항에서 양·음 양방향의 최대 이동량만 계산해 원격에 고정한다. 정답 결합 후 단독의 오류 중 최대 복구 수, 상충과 불변의 구분, 전체 최대 정답 수, 목표 점수까지 도달 가능한 수를 낸다. 양성 판정은 점수가 0보다 클 때뿐이다. 기저를 별도로 구해 수치 검산하고 기존 보류 예측이 이 상한을 벗어나지 않는지 점검한다.
- 이 진단은 정답을 안다고 가정한 낙관적 한계다. 실제 내부 쓰기에는 비선형 효과가 있다. 5% 제한을 늘리거나 시험 정답을 활용하지 않는다.

## 오류 교정 훈련과 내부 쓰기의 한계

### 64행에서 계수 고정과 후속 실측 시작

[실행 순서](#오류-교정-실측의-재현-순서) · [훈련 봉인](https://github.com/JDeun/relational-tool-memory/commit/e2c02e617da43ff0f7a7dda133a2f06882bb719f) · [훈련 특징](../research/results/rtm-dory2-cpu-mistake-db514a2a1/train.npz) · [측정 조건](../research/results/rtm-dory2-cpu-mistake-db514a2a1/train.json) · [고정한 계수](https://github.com/JDeun/relational-tool-memory/commit/2523758d3f0cde31afe3e454713fed718ba13ee0) · [계수 검산](../research/results/rtm-dory2-cpu-mistake-db514a2a1/fit.json)

2026-12-24 19:07 KST에 16개 훈련 배치와 종료를 확인했다. `out/train.json`의 SHA-256은 `99f93d08be65ad2f120e49e1833ebc194eedac89bb6bb390c0a78e57b91966d7`이다. 원본 봉인 후 계수를 고정하고 검산 출력이 일치함을 확인했다. 기울기 계산은 합계 549.14초, 전체 피크 RSS 32,867.8MiB, 추가 피크 16,299.1MiB였다.

훈련 64건에서 단독은 44건을 맞혔다. 정답 쪽 점수 차이가 2 이상인 것은 26건이었다. 학습에 사용한 문항에서 직접 X와 Z는 두 손실 모두 62건, 내부 쓰기의 1차 근사는 기존 릿지 52건과 제곱 힌지 48건이었다. 두 RTM 모두 64건 전부에서 쓰기 크기가 상한에 걸렸다. 제한 전 평균 노름은 각각 1.533과 1.893이었다. 이 수치는 새 문항의 정확도와 구분한다.

19:08 KST에 다른 서버가 GPU를 사용하는 것을 확인한 뒤 GB10의 `mistake-db514a2a1/eval`에서 14개 경로 CPU 실측을 한 번 시작했다. 전송한 코드 묶음의 해시는 `2bedfb74503fa3b7c17e1884c50a8493cf8201b62f81e72da4f3c094954ba0bd`, 계수의 해시는 `cf66916ca18f64298945f37ba0417218bdae93ba27481b6a1f8a4ad677e4d227`이다. 워밍업과 첫 측정을 확인했다. 이 시점에 예측을 열지 않았다. 112건 완료 후 원격에 봉인하고 주 채점·검산, [정정 복원](#검사-항목-실험-재현), [출처 변경](#출처별-답과-정정의-독립-검산), [단독 복귀 상한](#단독으로-돌아가는-선택의-상한) 순서로 확인한다.

### 훈련에서 한 상황씩 제외했을 때의 관계 특징

[재현 절차](#질문과-관계의-결합을-검산하는-순서) · [예측 봉인](https://github.com/JDeun/relational-tool-memory/commit/e46e8ebb5675fd2046faf5d9e768b8a7a4def37e) · [보류 예측](../research/results/rtm-dory2-cpu-mistake-db514a2a1/cross.npz) · [집계](../research/results/rtm-dory2-cpu-mistake-db514a2a1/cross-scores.json) · [검산](../research/results/rtm-dory2-cpu-mistake-db514a2a1/cross-check.json)

각 칸의 값은 기준 → 질문과 관계의 결합 → 명시적 관계 특징 없이 재학습한 순서다. RTM은 쓰기 상한을 적용한 기울기 근사다.

| 경로 | 정답 /64 | 상충 /32 | 불변 /32 | 상충 양쪽 정답 /16 | 단독 오류 교정 | 단독 정답 손실 | 부족분 제곱 평균 |
|---|---|---|---|---|---|---|---|
| 직접 X | 42 → 43 → 49 | 19 → 20 → 24 | 23 → 23 → 25 | 5 → 5 → 8 | 11 → 12 → 15 | 13 → 13 → 10 | 3.554 → 3.331 → 2.719 |
| 직접 Z | 39 → 39 → 49 | 17 → 17 → 22 | 22 → 22 → 27 | 5 → 5 → 6 | 6 → 6 → 12 | 11 → 11 → 7 | 3.851 → 3.593 → 2.639 |
| 내부 RTM 근사 | 43 → 44 → 47 | 19 → 20 → 21 | 24 → 24 → 26 | 5 → 6 → 7 | 1 → 2 → 5 | 2 → 2 → 2 | 3.588 → 3.526 → 2.910 |

결합 RTM의 개선은 한 건이었고 단독과 동률이었다. 명시적 관계 특징을 뺀 뒤 다시 학습한 대조가 세 경로 모두에서 더 많이 맞혔다. 등록한 결합 후보는 후속 실측 기준을 충족하지 못했다. 재학습한 대조에도 두 보고서와 지목한 출처의 정보는 남아 있다. 이를 관계 정보 전체가 불필요하다는 결론으로 확대할 수 없다. 72개 학습 문제에서 독립 검산과의 점수 차이는 최대 1.0×10⁻¹³ 이내, 정상 조건 잔차는 최대 6.8×10⁻¹⁴ 이내였다.

### 쓰기 크기를 유지하고 방향만 더 늘릴 때

[등록](https://github.com/JDeun/relational-tool-memory/commit/83688c31fc55d983ac0ba5cdabfe36edcd99e8dc) · [계산](../research/evaluations/rtm_repair_memodaydory_radius.py) · [경계값 시험](../tests/test_repair_memodaydory_radius.py) · [이동량 봉인](https://github.com/JDeun/relational-tool-memory/commit/86987a22c6011e2fd034e6a933b51e56870d3990) · [원본](../research/results/rtm-dory2-cpu-mistake-db514a2a1/radius.npz) · [결과와 검산](../research/results/rtm-dory2-cpu-mistake-db514a2a1/radius-check.json)

| 허용한 방향 | 최대 이동량의 최소 / 중앙 / 최대 | 교정 가능한 상충 / 불변 오류 | 최대 정답 /64 | 정답 쪽 2점 이상 가능 /64 |
|---|---|---|---:|---:|
| 훈련 상위 네 방향 | 0.822 / 1.340 / 1.943 | 7 / 5 | 56 | 37 |
| 전체 3072차원 | 1.109 / 1.651 / 2.763 | 7 / 5 | 56 | 39 |

단독 오류 20개 중 12개만 1차 근사에서 방향을 완벽하게 고르면 고칠 수 있었다. 나머지 8개는 같은 5% 쓰기 한도에서 전체 방향을 허용해도 정답 경계를 넘을 수 없었다. 반면 네 방향에서도 최대 56건과 실제 보류 근사 43∼47건 사이에 차이가 있다. 방향의 수를 늘리기 전에 **학습 때부터 실제 쓰기 제한에 맞춰 방향을 고를 수 있는지** 확인할 이유다. 한 행마다 정답에 유리한 방향을 따로 주는 낙관적인 계산이며 실제 Dory의 비선형 추론에는 이 상한이 보장되지 않는다. 특잇값 분해와 별도 고윳값 분해·직교화로 구한 이동량 차이는 최대 1.4×10⁻¹⁴ 이내였다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_radius
# 등록된 훈련 원본이 있고 radius 결과가 없는 폴더에서 실행한다.
python "${d}_radius.py" freeze "$mf"
# radius.json 및 radius.npz 원격 봉인과 위 cross 예측의 봉인을 확인한 뒤 실행한다.
radius_sha256=$(shasum -a 256 "$mf/radius.json" | cut -d " " -f 1)
python "${d}_radius.py" verify "$mf" "$radius_sha256" > "$mf/radius-check.json"
```

## 추가 등록 · 훈련 단계부터 쓰기 한도를 지키기

이전 [훈련 진단](#오류-교정-훈련과-내부-쓰기의-한계)에서 보류한 64행 모두 쓰기 직전에 이동이 잘렸다. 학습 중에는 큰 이동을 가정했다가 추론에서 잘라 내면 실제로는 고치기 어려운 오류에 계수를 많이 쓸 수 있다. 이번에는 **훈련 행마다 실현 가능한 이동만 허용했을 때 다른 상황의 교정도 좋아지는지** 확인한다. `mistake-db514a2a1`의 훈련 원본만 쓰는 탐색이다. GB10에서 별개로 실행 중인 시험의 계수·경로·판정에는 영향을 주지 않는다.

### 최적화 문제와 대조군

- 이전과 같은 여덟 상황에서 한 번에 한 상황의 8행을 보류한다. 나머지 56행의 반복 전 기울기로 상위 네 직교 방향을 구한다. 그 방향에 투영한 기울기 길이의 제곱평균제곱근을 σ라 한다. RTM의 행별 기울기를 이 네 방향에 투영하고 σ로 나눠 g라 둔다. 직접 X와 직접 Z의 g는 1이다. 후보와 대조 모두 기존 답 직전 특징, 지목한 두 보고서의 방향 있는 차이 r 및 상수항을 쓴다. r을 제거하고 처음부터 재학습한 대조도 같은 훈련 절차를 사용한다. 보류한 기울기는 RTM 점수 변화의 1차 평가에만 쓴다.
- 특징 행렬 F, 단독 점수 b, 정답 부호 y, 계수 W에 대해 v = FW로 둔다. Σᵢ max(0, 2 − yᵢ(bᵢ + gᵢ·vᵢ))²/2 + 0.05 ‖W‖²을 최소화한다. 추가 제약은 훈련 행마다 ‖vᵢ‖ ≤ Rᵢ = 0.05 σ hᵢ다. h는 반복 전 답 위치의 은닉 상태 노름이다. RTM은 v를 σ로 나누고 네 방향으로 복원하므로 원래 상태의 5% 한도를 유지한다. 훈련 분할에서만 계산한 σ로 직접 계산의 점수 이동도 제한한 대조를 둔다. 직접 계산에는 이 물리적 제한이 필요하지 않으므로 기존의 무제한 직접 계산과도 비교한다.
- 각 경로와 특징에서 기존 적합, 기존 적합 후 추론에서만 제한, 훈련 제약과 추론 제한을 모두 적용한 결과를 비교한다. 기존 RTM은 이미 추론에서 제한하므로 앞 두 값이 같다. 보류한 행의 추론에서는 필요하면 반지름 Rᵢ의 구에 투영한다. 훈련 제약은 볼록이고 계수의 제곱항으로 해가 유일하다. 훈련 제약을 두는 것과 제한 밖의 모든 출력을 투영한 뒤 비선형 목적함수를 직접 최적화하는 것은 다르다.
- 학습에서는 제곱 힌지와 구 제약을 각각 분리한 ADMM을 사용한다. 합성 문제에서 해를 확인하고 원문제의 가능해와 쌍대 하한을 독립적으로 검산한다. 훈련에 속한 56행의 이중 계수와 보류 이동량·예측을 연구 브랜치에 원격 봉인한 뒤에만 집계한다. 수치 검산을 통과하지 못한 경우 정확도 비교를 유보한다.
- 주 후보는 r을 포함해 제약을 두고 학습한 RTM이다. 기존 r 포함 RTM보다 정답이 두 개 이상 늘고, 상충·불변 각각에서 감소가 없고, 평균 부족분 제곱이 줄고, r을 제거해 제약을 두고 학습한 RTM과 단독을 각각 넘어야 후속 실측 후보로 둔다. 전체 직접 대조보다도 더 맞히는지는 별도로 기록한다. 단독의 정답을 잃거나 오류를 고친 수와 추론에서 제한에 걸린 행 수도 공개한다. 훈련 자료의 재분할 결과로 새 시험의 정답률, 처리 시간, 메모리를 추정하지 않는다.

### 쓰기 한도를 둔 해의 검산과 재현

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/fee7451801db5dd138948c2e4e64e32e3814ec02) · [최적화](../research/evaluations/rtm_repair_memodaydory_budgetfit.py) · [훈련과 평가](../research/evaluations/rtm_repair_memodaydory_budget.py) · [쌍대 하한](../research/evaluations/rtm_repair_memodaydory_budgetcert.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_budgetcheck.py) · [해석해 시험](../tests/test_repair_memodaydory_budget.py) · [보류와 변조 시험](../tests/test_repair_memodaydory_budget_pipeline.py)

aᵢ = yᵢgᵢ, tᵢ = 2 − yᵢbᵢ, λ = 0.1로 쓴다. 계수를 W = FᵀC 형태로 저장한다. 학습 행의 특징만으로 C를 결정한다. 훈련 행에서 v = FW를 복제해 한쪽에는 제곱 힌지 근접 연산을, 다른 쪽에는 구로의 투영을 적용한다. 같은 F에 두 제약을 모두 걸고 이중 변수를 별도로 갱신한다. ADMM 벌점은 4이며 8회마다 제약과 정상 조건의 잔차를 확인한다. 반복 40,000회까지 수렴하지 않으면 중단한다. 마지막에 행별 한도를 지키도록 필요하면 계수 전체에 같은 축소율을 적용한다.

임의의 음이 아닌 α와 행별 벡터 B에 대해 다음 값은 최적 목적함수의 하한이다.

```text
Wd = Fᵀ(diag(α) A − B) / λ
D  = tᵀα − ‖α‖²/2 − Σᵢ Rᵢ ‖Bᵢ‖ − λ ‖Wd‖²/2
```

양의 부족분 제곱의 절반을 α ≥ 0에서의 최대값으로 바꾸고, 반지름 Rᵢ인 구에서 Bᵢ와의 내적은 Rᵢ ‖Bᵢ‖ 이하임을 사용한 뒤 W에 대해 최소화하면 얻는다. 별도 구현에서 실현 가능한 계수의 목적함수와 이 하한 사이의 차이 G를 정상 조건 및 상보성 항들의 합과 대조한다. 한도 위반이 10⁻¹⁰을 초과하거나 G가 목적함수와 1 중 큰 값의 10⁻⁸을 초과하면 중단한다. 강볼록성으로 계수 오차는 √(2G/λ) 이하이고 추론의 구 투영은 거리를 늘리지 않는다. 이 오차와 보류 특징 및 기울기의 노름을 곱해 답 부호의 수치적 불확실성을 확인한다. 계산은 배정밀도이며 비선형 모델과의 차이는 이 한계에 포함하지 않는다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_budget test_repair_memodaydory_budget_pipeline
# train, cross, radius 원본이 있고 budget 결과가 없는 폴더에서 실행한다.
python "${d}_budget.py" freeze "$mf"
# budget.json과 budget.npz를 함께 원격에 고정한 뒤에 실행한다.
budget_sha256=$(shasum -a 256 "$mf/budget.json" | cut -d " " -f 1)
python "${d}_budget.py" verify "$mf" "$budget_sha256" > "$mf/budget-check.json"
```

**수치 계산 중단 기록**. 첫 실행은 ADMM 벌점 0.5에서 두 번째 분할의 r 제거 직접 X가 40,000회에 도달해 예측 파일을 쓰기 전에 중단됐다. 구 제약에 해당하는 복제 변수의 최대 잔차 1.39×10⁻⁸이 내부 정지 허용값 9.50×10⁻¹¹보다 컸다. 훈련 행의 수렴 여부만 확인해 벌점을 4로 조정했다. 정규화 계수 λ, 실제 쓰기 한도, 목적함수, 허용 오차, 분할과 평가 기준은 그대로다. 같은 소스에서 `rho = 0.5`로 두면 최초 시도를 재현할 수 있다.

### 쓰기 한도를 둔 훈련의 결과

[원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/a199883c836892558117ed8b7de511b8f170b40d) · [실험 조건](../research/results/rtm-dory2-cpu-mistake-db514a2a1/budget.json) · [예측·계수·쌍대 변수](../research/results/rtm-dory2-cpu-mistake-db514a2a1/budget.npz) · [독립 검산과 집계](../research/results/rtm-dory2-cpu-mistake-db514a2a1/budget-check.json)

**주 후보는 채택하지 않았다.** r을 포함한 RTM에서 추론 때 잘린 행이 64개에서 3개로 줄고 부족분 제곱 평균도 3.588에서 3.081로 줄었다. 하지만 새로 고친 오류와 새로 잃은 정답이 한 개씩 늘어 양쪽 모두 43/64였다. 단독은 44/64였다.

각 칸은 기존 적합 → 추론에서만 제한 → 훈련과 추론에서 제한 순서다. RTM은 원래도 추론에서 제한하므로 앞의 두 값은 같은 예측이다. 모든 값은 훈련 내 상황 단위 보류 결과다.

| 경로 | r | 정답 /64 | 상충 /32 | 불변 /32 | 오류 교정 | 정답 손실 | 잘린 행 | 부족분 제곱 평균 |
|---|---|---|---|---|---|---|---|---|
| 직접 X | 포함 | 42 → 45 → 44 | 19 → 21 → 20 | 23 → 24 → 24 | 11 → 10 → 7 | 13 → 9 → 7 | 0 → 29 → 2 | 3.554 → 3.195 → 3.179 |
| 직접 X | 제거 | 49 → 46 → 45 | 24 → 22 → 22 | 25 → 24 → 23 | 15 → 11 → 10 | 10 → 9 → 9 | 0 → 30 → 4 | 2.719 → 2.752 → 2.814 |
| 직접 Z | 포함 | 39 → 41 → 41 | 17 → 18 → 17 | 22 → 23 → 24 | 6 → 5 → 3 | 11 → 8 → 6 | 0 → 20 → 3 | 3.851 → 3.346 → 3.352 |
| 직접 Z | 제거 | 49 → 47 → 45 | 22 → 21 → 21 | 27 → 26 → 24 | 12 → 9 → 8 | 7 → 6 → 7 | 0 → 26 → 2 | 2.639 → 2.690 → 2.771 |
| 내부 RTM 근사 | 포함 | 43 → 43 → 43 | 19 → 19 → 19 | 24 → 24 → 24 | 1 → 1 → 2 | 2 → 2 → 3 | 64 → 64 → 3 | 3.588 → 3.588 → 3.081 |
| 내부 RTM 근사 | 제거 | 47 → 47 → 50 | 21 → 21 → 23 | 26 → 26 → 27 | 5 → 5 → 10 | 2 → 2 → 4 | 64 → 64 → 4 | 2.910 → 2.910 → 2.744 |

제약을 두고 r을 빼서 다시 학습한 **대조**에서 내부 쓰기의 근사 정답 수가 47개에서 50개로 늘었다. 제한 없는 직접 X·Z의 최고치 49개보다 하나 많았다. 이 비교는 주 판정 이후의 탐색이다. 각각의 직접 경로와 대조하면 6개씩 새로 맞히고 5개씩 잃었다. r을 빼도 답 직전 상태에 두 보고서, 지목 출처와 질문이 반영된다. 이 결과만으로 명시적인 관계 기억이나 내부 쓰기의 우위를 주장할 수 없다. 다른 상황에서 실제 모델로 따로 확인한다.

48개 학습 해를 검산했다. 훈련 한도 위반은 0이었다. 원문제와 쌍대 하한 차이는 최대 2.51×10⁻⁹, 상대 차이는 최대 4.77×10⁻¹¹이었다. 독립 재구성에서 최대 점수 차이는 4.18×10⁻¹³ 이내였다. 수치적 최적화 오차로 인한 점수 차이의 상한은 최대 0.000388이고 부호가 불확실한 예측은 없었다. 이 검산은 선형화 오차와 새로운 상황에 대한 불확실성을 줄이지 않는다.

## 추가 등록 · 쓰기 제한을 학습한 내부 보정의 실제 비교

명시적 보고서 차이를 빼고 다시 학습한 대조가 훈련 내부에서 예상보다 잘 작동했다. 이 방향을 **별도의 물리 시험 후보**로 고정한다. 훈련의 기존 주 후보가 실패한 기록을 그대로 둔다. 원래 구상 중 답 직전의 맥락을 이용한 내부 쓰기와 출처에 따른 수정 능력을 시험한다. 명시적인 관계 기억의 가치와 새 원인 발견은 따로 검증해야 한다.

- 새 가상 도구 상황 여덟 곳을 영어·한국어로 작성한다. 같은 보고서 두 개에서 질문 두 개 중 하나의 답만 출처에 따라 변한다. 질문과 출처 지목까지 포함해 64개 입력이다. 기존 오류 교정 시험과 같은 배정 함수를 사용하되 배정 난수는 977101, 실행 순서 난수는 977102다. 같은 상황의 여덟 답을 독립 표본으로 취급하지 않는다. 진행 중인 오류 교정 시험의 출력에 따라 설계를 바꾸지 않는다.
- 오류 교정 실험의 **훈련 64행**만 사용한다. 앞 절의 목적함수와 5% 쓰기 상한을 유지하고, 네 방향 기저와 σ는 64행에서 다시 구한다. 제약 없는 훈련과 제약 훈련을 명시적 r 포함·제거 각각에 적용한다. 직접 X·Z는 제약 없는 조건에서 추론 제한 없이, 제약 훈련 조건에서는 같은 σ를 이용해 추론에서도 제한한다. 과거 RTM도 추론에서는 항상 5%로 제한한다. 제거 경로는 r에 해당하는 입력과 계수를 모두 제외하고 다시 학습한다. 두 보고서와 어느 출처를 따라야 하는지는 공통으로 제공한다.
- 순서는 단독 0, 기존 훈련 r 포함 1∼3과 제거 4∼6, 제약 훈련 r 포함 7∼9와 제거 10∼12다. 세 경로는 직접 X, 직접 Z, 내부 쓰기 순이다. 후보는 12다. 13과 14에서는 후보의 쓰기 벡터만 두 출처의 평균 방향 또는 상대 출처 방향으로 바꾼다. 각 행에서 기존 이동 크기를 유지한다. 대체 방향의 길이가 0이고 원래 이동은 0이 아니면 중단한다. 15와 16은 4와 5의 계수로 두 출처 특징의 평균은 유지하고 그 평균으로부터의 거리를 두 배로 키운 직접 X와 Z다. 출처 간 비교에는 같은 배치에 이미 있는 두 지목을 쓴다. 추가 모델 호출은 허용하지 않는다.
- **주 비교**는 12와 6이다. 제약 훈련으로 2건 이상 늘고 상충·불변 모두 감소가 없어야 한다. 제약을 둔 r 포함 RTM 9와 단독, 직접 대조 10개보다도 더 맞혀야 우위 후보가 된다. 비용은 가장 정확한 직접 대조 대비 정답당 시간과 전체 피크 RSS 모두 1.05배 이내여야 한다. 동률은 총시간, 경로 번호 오름차순으로 푼다. 추가로 12가 13과 14 각각보다 더 맞혀야 출처에 따라 쓰기 방향을 바꾼 효과로 구분한다. 배정한 두 방향 대조가 원래 쓰기와 사실상 같았는지 확인하려고 방향 내적 및 노름 오차도 기록한다. 출처 선택 정정·철회 재생과 출처별 진단 및 단독 복귀 상한은 이전과 같은 방법을 쓴다.
- GB10의 Dory2.0 4B, CPU FP32 한 번 반복, 공통 구간 공유, GDP 묶음 크기 2, 스레드 6개를 유지한다. 워밍업 한 번과 본 측정 8배치 × 17경로를 한 번씩 실행한다. 같은 시간 구간과 메모리 집계, 지연 분포를 사용한다. 방향 진단은 시간 측정 뒤에 집계한다. 계수와 텍스트를 먼저 원격 고정하고 136개 측정 완료와 종료를 확인한 뒤 예측을 봉인한다. 원격 반영과 해시를 확인하기 전에 실제 시험 정답을 열지 않는다. 기존 실험이 끝나고 GPU가 비면 R9752를 우선한다.

### 17개 경로의 재현 순서

[등록](https://github.com/JDeun/relational-tool-memory/commit/f154c418f8c18a7ec60c15b5c8c1c90873769255) · [상황 원문](../research/evaluations/rtm_repair_memodaydory_boundwrite_cases.py) · [입력 준비](../research/evaluations/rtm_repair_memodaydory_boundwrite_prepare.py) · [훈련](../research/evaluations/rtm_repair_memodaydory_boundwrite_fit.py) · [모델 실행](../research/evaluations/rtm_repair_memodaydory_boundwrite_run.py) · [채점](../research/evaluations/rtm_repair_memodaydory_boundwrite_score.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_boundwrite_check.py)

#### 1. 측정 전에 확인할 입력과 계수

[문항](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/questions.npz) · [계수](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/frozen.npz) · [훈련 정보](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/frozen.json) · [검산](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/fit.json) · [계수 시험](../tests/test_repair_memodaydory_boundwrite_fit.py) · [물리 경로 시험](../tests/test_repair_memodaydory_boundwrite_run.py) · [채점과 복원 시험](../tests/test_repair_memodaydory_boundwrite_score.py)

입력 봉인 전 한영 질문과 보고서를 별도 검토했다. 자전거의 잠금 수단은 그 대여에서 실제 사용한 수단으로, 커튼 동작은 다음 예약의 동작으로 명확히 했다. 배정과 난수를 유지했고 예측을 생성하지 않았다. 문장 수정 전후 계수 파일은 바이트 단위로 같았다. 이전 두 질문 훈련·공통 상태 시험과 오류 교정의 훈련·시험 원문과 같은 문장이 없음을 검사했다.

앞선 64행을 다시 사용해 12개 계수 묶음을 얻었다. σ는 1.916636이었다. 제약 학습 여섯 건의 배정밀도 해에서 최대 상대 쌍대 간격은 2.45×10⁻¹¹ 미만이고 한도 위반은 없었다. 단정밀도로 변환한 계수를 대조했으며 추론에서도 크기를 다시 제한한다. 작은 참조 모델에서 공통 구간을 공유하는 계산과 전체 계산이 17개 경로 모두 일치했다. 가상 자료로 동률, 영벡터, 방향 전환, 비용 경계, 상태 복원과 집계 변조까지 점검했다. 이 단계에서 실제 4B 시험 성능은 알 수 없다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
python -m unittest test_repair_memodaydory_boundwrite_fit test_repair_memodaydory_boundwrite_run test_repair_memodaydory_boundwrite_score
temp=$(mktemp -d)
python "${d}_boundwrite_prepare.py" "$temp"
cmp "$bw/questions.npz" "$temp/questions.npz"
python "${d}_boundwrite_fit.py" fit "$temp" > "$temp/fit.json"
python "${d}_boundwrite_fit.py" verify "$temp" | cmp - "$temp/fit.json"
cmp "$bw/frozen.npz" "$temp/frozen.npz"
```

계산 라이브러리에 따라 기저 부호나 반올림이 달라질 수 있다. 실측에는 등록한 질문 `47b5933bcd709e731dae395b53c30e910b7f0ec0958d2b08e9dccab492b6c410`과 계수 `ea39483685d58c90d963d3bad7c314a4a46c26e4fb4702d6b6d3f994f1d71c31`를 쓴다.

#### 2. 전용 폴더 준비와 실행

```sh
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
work=$(mktemp -d)
export COPYFILE_DISABLE=1
cp "$bw/frozen.npz" "$bw/questions.npz" "$work/"
tar --no-xattrs -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,compact,boundwrite_run}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
(cd "$work" && shasum -a 256 code.tgz questions.npz frozen.npz > files.sha256)
```

위의 네 파일만 GB10의 새 실험 폴더에 옮긴다. `sha256sum -c files.sha256`을 실행하고 코드를 풀고 빈 `out`을 만든다. 현재 시험의 배정기·정답·채점기는 전송하지 않는다. 오류 교정 시험의 종료와 예측 원격 봉인, 주 판정과 별도 검산, 정정 복원까지 마친 뒤에만 시작한다. GPU가 비면 본 시험 R9752가 우선이다. 기존 서버가 GPU를 사용 중이고 다른 연구가 없을 때만 아래 CPU 명령을 한 번 실행한다.

```sh
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/boundwrite-f154c418f"
sha256sum -c files.sha256
test ! -e lock.pid
test ! -e compute.log
test -z "$(ls -A out)"
prior=../mistake-db514a2a1/eval
test -s "$prior/out/mistake.json"
test -s "$prior/out/mistake.npz"
test "$(find "$prior/out" -name "batch-*.npz" -size +0c | wc -l)" -eq 112
if ps -p "$(cat "$prior/lock.pid")" >/dev/null; then exit 1; fi
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
nohup flock -n ../cpu.lock nice -n 12 "$HOME/llm/eval-venv/bin/python" -u "$PYTHONPATH/rtm_repair_memodaydory_boundwrite_run.py" "$PWD/../checkpoint" "$PWD/out" ea39483685d58c90d963d3bad7c314a4a46c26e4fb4702d6b6d3f994f1d71c31 > compute.log 2>&1 < /dev/null &
echo $! > lock.pid
```

#### 3. 출처별 측정과 복원 검산

프로세스 종료와 잠금 해제, 워밍업 한 건과 `batch-*.npz` 136개를 확인한다. GB10의 `out/boundwrite.json`과 `out/boundwrite.npz`를 함께 로컬의 `$bw`로 회수한다. 두 파일의 해시를 원격과 대조하고 등록·입력·가중치 정보와 출력 원본 해시가 맞는지 확인한다. 연구 브랜치에 원본 두 개를 함께 올려 원격 반영을 확인한 뒤에만 아래 명령을 실행한다.

```sh
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
bw_sha256=$(shasum -a 256 "$bw/boundwrite.json" | cut -d " " -f 1)
python ${d}_boundwrite_score.py score "$bw" "$bw_sha256" > "$bw/scores.json"
python ${d}_boundwrite_score.py verify "$bw" "$bw_sha256" > "$bw/check.json"
s=research/results/rtm-dory2-sentinel-ce0b7ded4
sc=734003c780adbfe284acd035cda0cbeee14ce8e6f3faac4517eb9ce078746c7f
python ${d}_sentinelscore.py score "$s" "$sc" "$bw" "$bw_sha256" > "$s/boundwrite-scores.json"
python ${d}_sentinelscore.py verify "$s" "$sc" "$bw" "$bw_sha256" > "$s/boundwrite-check.json"
python ${d}_swap.py "$bw" "$bw_sha256" > "$bw/swap.json"
python ${d}_revert.py "$bw" "$bw_sha256" > "$bw/revert.json"
```

방향별 코사인 유사도는 원래 쓰기와 대조 쓰기가 모두 0인 경우 1로 정의한다. 방향 대조의 최대 노름 차이가 10⁻⁵보다 크면 중단한다. 12와 13·14의 답 차이는 해당 쓰기 방향에 대한 민감도다. 출처를 지목하는 문장과 원래 모델의 상태는 이 대조에서도 달라지지 않는다.

### 17개 경로의 준비 상태

[입력과 계수 봉인](https://github.com/JDeun/relational-tool-memory/commit/18fb1fdb2d7c38986ade4dc061dcb694c3051d24). 2026-12-24 19:27 KST에 GB10의 `boundwrite-f154c418f`에 코드 묶음과 질문·계수·해시 파일을 전송해 대조했다. 코드 묶음의 SHA-256은 `7a846daa8d86ded605c2fc9723adabfea04eaa4e6fcbeb4b7ceb3da56a468011`이다. 이전 오류 교정 시험이 진행 중이라 새 폴더는 `out/`을 비워 두고 실행하지 않았다.

## 추가 등록 · 같은 수의 계수로 모델 내부의 반응을 직접 예측하기

제약 학습에서 명시적 r을 제외한 RTM 근사가 50개를 맞히고 직접 X와 Z가 최대 49개를 맞혔다. 그러나 이 내부 쓰기는 24,580개 계수를 사용하고 직접 계산은 3,073개만 사용했다. **같은 수의 계수를 써서 입력에 따른 모델의 반응을 직접 예측하면 그 차이가 남는가**를 조사한다. 앞서 고정한 물리 시험의 경로를 바꾸지 않는다.

- 원격에 고정한 64개 훈련 행과 [제약 학습의 보류 예측·계수](../research/results/rtm-dory2-cpu-mistake-db514a2a1/budget.npz)를 사용한다. 각 상황을 통째로 제외한 분할과 그때의 계수·기저를 그대로 쓴다. r 포함과 제거를 각각 확인한다. 주 비교는 r을 제거한 경로다. 이전 훈련 결과를 보고 세운 후속 가설이며 새로운 시험은 아니다.
- u는 반복 전 답의 단위 상태, F는 u와 선택적 r 및 상수항이다. 보류한 입력에서 움직일 네 좌표 m은 제약을 두고 학습한 계수를 F에 곱한 뒤 원래 단위로 환산하고 반지름 0.05 h의 구에 투영한다. 실제 RTM은 네 좌표에 해당하는 방향을 은닉 상태에 더하지만, 비교할 직접 계산은 단독의 점수 차이 b에 m과 **추정한 네 방향 반응**의 내적을 더한다. 출처가 바뀌면 u도 달라질 수 있다.
- 훈련 56행의 u 행렬 U와 네 방향으로 투영한 기울기 행렬 J를 사용한다. 추정기는 B = Uᵀ (UUᵀ + 0.1 I)⁻¹ J이다. 추론에는 uB를 사용한다. 상수항이나 임계값을 더 학습하지 않는다. 직접 추정기 B는 3,072 × 4개 계수로 내부 쓰기 기저의 크기와 같다. 출처와 질문을 구분하지 않는 훈련 기울기의 평균도 별도 대조로 쓴다. 보류한 행의 실제 기울기는 두 직접 계산 모두에 입력하지 않는다.
- 두 직접 계산의 보류 예측과 좌표를 별도로 봉인한다. 이후 기존 RTM 1차 근사와 정답 수, 상충·불변 정답 수, 단독의 오류 교정과 정답 손실, 근사 답과의 일치 수, 점수 차이의 평균제곱근을 비교한다. 별도 특잇값 분해와 신경망 출력 기울기의 점수 재구성으로 검산한다. 수치 오차를 제외하면 추정 점수 오차는 ‖m‖과 반응 추정 오차 노름의 곱 이하이다.
- 같은 크기 직접 추정기가 r 제거 RTM 근사 이상으로 맞히거나, RTM 근사와 60개 이상 같은 답을 내면서 정답 수 차이가 1개 이내이면 다음 독립 물리 비교의 강한 직접 대조로 남긴다. 시험 중인 14경로와 준비한 17경로에는 추가하지 않는다. 계수 수와 모델 추론에 필요한 매개변수 바이트 수를 비교한다. 학습용 원본과 피크 RSS, 실제 추론 비용은 따로 구분한다.

### 직접 반응 추정 결과

[등록](https://github.com/JDeun/relational-tool-memory/commit/a592b51ac2d86b3f2b9e67c0b162ffef3ad2868b) · [직접 계산](../research/evaluations/rtm_repair_memodaydory_response.py) · [검산](../research/evaluations/rtm_repair_memodaydory_responsecheck.py) · [합성 시험](../tests/test_repair_memodaydory_response.py) · [예측 봉인](https://github.com/JDeun/relational-tool-memory/commit/8c9659cf81640ccf1d17da455cdca62a64b5a11a) · [보류 원본](../research/results/rtm-dory2-cpu-mistake-db514a2a1/response.npz) · [결과](../research/results/rtm-dory2-cpu-mistake-db514a2a1/response-check.json)

**같은 수의 계수를 쓴 직접 추정기는 후속 비교 기준에 들지 못했다.** r을 제외하면 RTM 근사와 64개 중 61개에서 같은 답을 냈으나 정답은 세 개 적었다. 이 비교에서 실제 모델 내부의 응답은 훈련에서 관측한 1차 기울기로 근사했다. 실제 모델이 세 개 더 맞혔다는 뜻은 아니다.

| r | 방법 | 계수 수 | FP32 바이트 | 정답 /64 | 상충 / 불변 | 교정 / 손실 | RTM 근사와 일치 /64 | 근사 점수와의 RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 포함 | 평균 반응 | 24,584 | 98,336 | 45 | 20 / 25 | 5 / 4 | 60 | 0.1713 |
| 포함 | 입력별 추정 | 36,868 | 147,472 | 43 | 20 / 23 | 4 / 5 | 60 | 0.1494 |
| 포함 | 내부 RTM 근사 | 36,868 | 147,472 | 43 | 19 / 24 | 2 / 3 | 64 | 0 |
| 제거 | 평균 반응 | 12,296 | 49,184 | 48 | 21 / 27 | 9 / 5 | 62 | 0.1880 |
| 제거 | 입력별 추정 | 24,580 | 98,320 | 47 | 22 / 25 | 10 / 7 | 61 | 0.1487 |
| 제거 | 내부 RTM 근사 | 24,580 | 98,320 | 50 | 23 / 27 | 10 / 4 | 64 | 0 |

r 제거 시 평균 반응보다 입력별 추정에서 점수 오차가 작아졌지만 정답은 오히려 한 개 줄었다. 사후 대조에서 입력별 추정과 RTM 근사가 달랐던 세 건은 단독이 맞힌 답이었다. 두 상황에 걸쳐 있고 세 건 모두 RTM 근사 점수의 절댓값이 0.23 미만이었다. 비선형 계산으로 이 차이가 바뀔 수 있다. 표의 바이트는 추론에 필요한 계수를 FP32로 저장할 경우의 계산값이다. 본체와 활성값, 보류한 원본, 훈련 기울기는 포함하지 않았다.

보류한 기울기를 바꾸는 합성 시험에서 그 상황의 직접 추정 결과는 변하지 않았다. 독립 특잇값 분해로 계산한 점수와 최대 차이는 1.09×10⁻¹⁴ 이내였고, 같은 이동으로 이전 내부 점수를 복원할 때 최대 차이는 3.57×10⁻¹³ 이내였다. 점수 오차가 이동 노름과 반응 오차 노름의 곱을 넘은 경우는 없었다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_response
# train, budget 원본만 복사해 새 폴더에 예측한다.
temp=$(mktemp -d)
cp "$mf"/{train,budget}.{json,npz} "$temp/"
python "${d}_response.py" freeze "$temp"
# 두 예측 원본의 원격 봉인을 확인한 뒤에만 검산한다.
response_sha256=$(shasum -a 256 "$temp/response.json" | cut -d " " -f 1)
python "${d}_response.py" verify "$temp" "$response_sha256" > "$temp/response-check.json"
```

## 추가 등록 · 보고서 차이를 무시하는 것과 처음부터 빼고 학습하는 것

훈련에 제약을 둔 RTM의 보류 근사는 명시적 보고서 차이 r을 포함하면 43개, 빼고 다시 학습하면 50개를 맞혔다. **경험을 적용할 때 r을 무시하는 것만으로 같은 개선이 가능한가**를 진단한다. 이때 r은 두 보고서의 차이이며 축적한 도구 이력 전체를 뜻하지 않는다.

- [제약 학습](#쓰기-한도를-둔-훈련의-결과)에서 고정한 훈련 내부의 보류 계수와 같은 64행만 쓴다. 새로 학습하지 않는다. 직접 X·Z와 RTM의 1차 근사에서 기존 r 사용 F, 같은 계수에서 r만 0으로 만든 Z, 처음부터 r을 빼고 학습한 R을 비교한다. F와 Z의 추론 제한 전 점수 F₀·Z₀도 저장한다. 모두 단독 점수를 포함한다. 보류 예측을 원격 봉인한 뒤 정답과 결합한다.
- 한 상황과 언어에서 상충 질문의 정답이 긍정인 출처와 부정인 출처를 순서대로 정한다. 두 질문 모두 같은 순서로 긍정 점수와 부정 점수의 차이를 비교한다. 상충 질문의 두 출처 간 점수 차이에서 불변 질문의 두 출처 간 점수 차이를 뺀 값을 D라 하면 다음 항등식이 성립한다.

```text
D(F − R) = D(F₀ − Z₀) + D((F − F₀) − (Z − Z₀)) + D(Z − R)
```

- 차례로 제한 전 r의 효과, 두 경로의 제한 효과 차이, 공통 계수를 유지했을 때와 다시 학습했을 때의 차이다. 같은 출처에서 질문을 바꿔도 r이 같다면 고정한 선형 직접 계산의 첫 항은 0이다. 실제 r의 차이와 이 차이에 따른 수치 상한을 검산한다. RTM은 행별로 기울기가 달라 첫 항이 0일 필요가 없다.
- 상충에서 방향을 정한 점수 차이, 불변에서 불필요한 절대 점수 차이, 각 유형에서 양쪽을 모두 맞힌 쌍의 수, 정답 수와 각 항의 크기를 기록한다. 영어와 한국어를 한 상황 안에서 평균한 뒤 여덟 상황을 평균한다. D만 커졌다는 이유로 개선이라 판정하지 않는다. F와 Z 중 하나를 정답을 알고 선택할 때의 최대 정답 수도 답·출처 쌍·한영 질문·상황별로 계산한다. 선택 상한이 R에 못 미치면 이 고정된 두 경로의 선택만으로는 재학습의 효과를 따라갈 수 없다는 의미다. 검증은 보류 훈련의 사후 진단으로 한정한다.

### 고정된 계수에서 보고서 차이만 무시한 결과

[등록](https://github.com/JDeun/relational-tool-memory/commit/c85a0898242e099f7d92c5b70d0fe58bcdc4553b) · [계산](../research/evaluations/rtm_repair_memodaydory_refit.py) · [교차 내적 검산](../research/evaluations/rtm_repair_memodaydory_refitcheck.py) · [시험](../tests/test_repair_memodaydory_refit.py) · [예측 봉인](https://github.com/JDeun/relational-tool-memory/commit/aad3b57b780529644ac4c72f97eab3be329dbea4) · [원본](../research/results/rtm-dory2-cpu-mistake-db514a2a1/refit.npz) · [결과](../research/results/rtm-dory2-cpu-mistake-db514a2a1/refit-check.json)

**고정된 RTM에서 r을 지우면 43개에서 46개로 늘었지만, r 없이 다시 학습했을 때의 50개에는 미치지 못했다.** r을 지워서 얻은 세 정답은 서로 다른 상황에서 나왔다. 원래 r을 썼을 때 맞혔던 답은 그대로 맞혔다. 따라서 문항별 정답을 미리 알아도 이 고정된 두 답 중에서 고르는 것만으로는 46개가 최대다. 반면 직접 X·Z에서는 추론 때만 지운 쪽이 각각 47개로, 재학습한 경우보다 두 개씩 더 맞혔다.

각 칸은 r 포함 F → 추론에서만 무시 Z → r 없이 재학습 R이다. 마지막 열은 F와 Z를 선택할 수 있는 단위가 답·출처 쌍·한영 질문·상황일 때의 상한이다.

| 경로 | 정답 /64 | 상충 양쪽 /16 | 불변 양쪽 /16 | 상충 점수 차이 | 불변 절대 점수 차이 | 선택 상한 /64 |
|---|---|---|---|---|---|---|
| 직접 X | 44 → 47 → 45 | 5 → 6 → 6 | 11 → 12 → 11 | 1.988 → 2.123 → 2.119 | 0.677 → 0.541 → 0.541 | 47 / 47 / 47 / 47 |
| 직접 Z | 41 → 47 → 45 | 5 → 6 → 5 | 11 → 12 → 11 | 1.864 → 2.185 → 2.089 | 0.889 → 0.547 → 0.517 | 48 / 47 / 47 / 47 |
| RTM 근사 | 43 → 46 → 50 | 5 → 7 → 7 | 11 → 12 → 13 | 2.046 → 2.175 → 2.033 | 0.678 → 0.554 → 0.524 | 46 / 46 / 46 / 46 |

같은 출처에서 질문만 바꿀 때 r의 차이 노름 ‖Δr‖는 X에서 최대 2.90×10⁻⁶ 미만, Z에서는 3.95×10⁻⁶ 미만이었다. 직접 X·Z의 제한 전 첫 항은 절댓값이 각각 최대 5.63×10⁻⁷, 1.70×10⁻⁶ 이내였다. 두 출처의 ‖Δr‖ 합에 r 계수의 노름을 곱한 상한을 모든 경우에 만족했다. 질문이 달라져도 거의 같은 값이 더해지므로, 상충과 불변을 구별하는 데 이 항만으로는 효과가 작았다.

RTM에서 D의 각 항은 절댓값 평균으로 0.0625, 0.0024, 0.1437이었다. 부호를 유지한 평균으로는 0.0186 + 0.0013 + 0.1265 = 0.1464였다. 차이의 큰 부분은 다른 계수를 다시 학습한 효과였다. R은 Z보다 상충의 평균 점수 차이가 작았지만 정답은 네 개 더 많았다. 이 두 경로가 다르게 답한 여덟 건 중 R이 여섯 건, Z가 두 건을 맞혔다. 모든 계산은 같은 훈련 보류 행을 이용했고, 새 모델 호출은 없었다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_refit
temp=$(mktemp -d)
cp "$mf"/{train,budget}.{json,npz} "$temp/"
python "${d}_refit.py" freeze "$temp"
# 예측 두 파일의 원격 고정 후 검산한다.
refit_sha256=$(shasum -a 256 "$temp/refit.json" | cut -d " " -f 1)
python "${d}_refit.py" verify "$temp" "$refit_sha256" > "$temp/refit-check.json"
```

## 추가 등록 · 보고서 차이를 연속적으로 신뢰하면 상한이 달라지는가

직전 훈련 진단은 r을 쓰거나 빼는 두 가지 선택만 고려했다. 내부 쓰기는 크기가 제한되면 방향에 따라 점수가 달라지므로 중간 신뢰도에서 더 나은 답이 나올 수도 있다. 다른 비교와 마찬가지로 [고정된 훈련 원본과 계수](#쓰기-한도를-둔-훈련의-결과)의 상황별 보류 행만 사용한다.

- r에 곱하는 신뢰도 a를 행마다 [0, 1] 전체에서 선택하도록 허용한다. 훈련을 다시 하지 않는다. F와 Z의 제한 전 이동 차이를 w, Z의 제한 전 이동을 v라 하면 점수는 b + g·P(v + aw)다. P는 반지름 R인 구 위와 내부로의 투영이다. 제약 학습의 정규화 좌표와 σ 및 5% 한도를 유지한다. g는 직접 X·Z에서는 1, 내부 RTM 근사에서는 행별로 달라지는 네 좌표의 기울기다.
- 양 끝점, 구 경계와 만나는 지점, 외부 투영 구간의 미분이 0인 지점을 모두 확인한다. 내부는 선형이다. A = w·w, B = v·w, C = v·v, p = g·w, q = g·v라 하면 외부에서 도함수의 부호는 (pC − qB) + a(pB − qA)의 부호와 같다. 따라서 경계의 이차식과 위 일차식의 근 및 양 끝점만으로 최솟값과 최댓값을 구할 수 있다. 상수 이동과 접점도 시험한다.
- 정답을 결합하기 전에 세 경로의 행별 최솟값과 최댓값 및 양 끝점 점수를 봉인한다. 별도 구현은 등간격 격자와 투영의 비팽창성을 사용한다. 간격 1/N에서 임의의 점은 격자점과 최대 1/(2N)만큼 떨어지므로 점수 오차 상한은 ‖g‖ ‖w‖/(2N)이다. 긍정은 0 초과, 부정은 0 이하로 판정하고 이 오차 범위가 경계를 가로지르면 수치적 미확정으로 표시한다.
- 정답을 안다고 가정한 최대 정답 수를 양 끝점만 쓸 때와 비교한다. 특히 RTM 연속 선택 상한이 50개보다 작은지 본다. 이 결론은 고정된 선형화 모델에서 r 전체에 하나의 비음수 신뢰도를 주는 경우로 제한한다. 성분별 가중, 기억 갱신과 전체 비선형 모델은 이 범위 밖이다.

### 연속 신뢰도의 한계

[등록](https://github.com/JDeun/relational-tool-memory/commit/9b1a2b41be3a9f5319f3e01cf021a5f6e8c40c81) · [해석적 최적화](../research/evaluations/rtm_repair_memodaydory_continuous.py) · [격자 검산](../research/evaluations/rtm_repair_memodaydory_continuouscheck.py) · [합성 시험](../tests/test_repair_memodaydory_continuous.py) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/bd1986c593c3d5fde44a0111e7732eb469a3129d) · [이동 범위](../research/results/rtm-dory2-cpu-mistake-db514a2a1/continuous.npz) · [검산 결과](../research/results/rtm-dory2-cpu-mistake-db514a2a1/continuous-check.json)

**정답을 보고 문항마다 최선의 신뢰도를 고를 수 있어도 RTM 근사에서 최대 46/64였다.** 훈련 계수를 다시 구한 경우의 50개에는 네 개 모자랐다. 이는 특정 보고서 차이에 곱하는 하나의 값만 조절하는 방법에 대한 제약이다. 도구 경험의 신뢰도를 배울 가능성 전체를 판정하는 검증은 아니다.

| 경로 | 0 또는 1만 허용 | 0부터 1까지 허용 | 격자 검산의 하한∼상한 | 중간값으로 더 고친 수 |
|---|---:|---:|---:|---:|
| 직접 X | 47 | 47 | 47∼47 | 0 |
| 직접 Z | 48 | 48 | 48∼48 | 0 |
| 내부 RTM 근사 | 46 | 46 | 46∼46 | 0 |

직접 계산은 스칼라를 구간으로 자르므로 양 끝점에서 점수의 범위가 결정된다. RTM의 네 좌표에서는 중간값에서만 정답이 되는 합성 예를 구성해 확인했다. 실제 훈련 보류 행에서는 중간값이 양 끝점의 점수 범위를 최대 0.00420까지 벗어났지만 추가로 정답 경계를 넘은 경우는 없었다. 8,192개 등간격 구간으로 따로 검산했다. 가장 큰 격자 오차 상한은 4.20×10⁻⁵ 미만이었고 부동소수점 오차에 10⁻⁹을 더 허용해도 세 경로 모두 미확정 행이 없었다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_continuous
temp=$(mktemp -d)
cp "$mf"/{train,budget,refit}.{json,npz} "$temp/"
python "${d}_continuous.py" freeze "$temp"
# 두 예측 원본의 원격 반영을 확인한 뒤 실행한다.
continuous_sha256=$(shasum -a 256 "$temp/continuous.json" | cut -d " " -f 1)
python "${d}_continuous.py" verify "$temp" "$continuous_sha256" > "$temp/continuous-check.json"
```

## 추가 등록 · 같은 64행으로 학습한 계수의 두 번째 반복 검증

2026-12-24 19:38 KST 기준 오류 교정 시험의 일부 실행 시간만 확인했다. 이 시험의 예측과 정답을 열지 않았으며 17개 경로 시험은 준비 단계다. 두 시험에서 단독과 세 경로의 계수를 비교해 여섯 개 행렬이 단정밀도에서 전부 정확히 같음을 확인했다. 기존 16행 계수에 대한 [앞선 반복 검증](#두-묶음에서-동일한-기존-rtm을-비교한-결과)과 합치지 않는다.

- 주 비교는 같은 64행의 제곱 힌지로 학습한 **명시적 r 포함 RTM과 직접 X**다. 직접 Z는 별도 참고 대조다. 학습 단계에는 쓰기 제약을 적용하지 않았다. 첫 시험에서 단독·직접 X·직접 Z·RTM은 0·9·10·11이며, 두 번째에서 0·1·2·3이다. 같은 질문을 두 경로에 넣고 결과가 좋은 직접 경로를 사후 선택하지 않는다. 새 제약 학습 후보는 이 묶음에 넣지 않는다.
- 각 시험의 예측 원격 봉인과 독립 검산을 마친 뒤 처음 여덟 상황과 전체 열여섯 상황을 차례로 보고한다. 한영 질문과 두 출처를 한 상황으로 묶어 RTM과 각 직접 계산 사이의 정답 수 차이, 우세·동률·열세, 한 상황 제외 범위, 부호 교환 확률과 묶음별 재표집 구간을 이전 반복 검증과 같은 방식으로 기록한다. 훈련 계수의 동일성과 문항 중복 여부를 재확인한다.
- 시간은 각 시험별로만 비교한다. 각 경로의 8개 배치 정답 수와 전체·추가 피크 RSS, 정답당 시간 비율, 같은 배치 하나를 양쪽에서 제외한 비율 범위와 배치 p95를 대조한다. 실제 경로 채택 기준은 바꾸지 않는다. 첫 묶음의 결과만으로 다음 입력·계수·순서를 수정하지 않는다.

### 64행 계수 반복 검증 재현

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/b11c3dd9195a42166ad513331d3a65668d3d158e) · [경로와 지표](../research/evaluations/rtm_repair_memodaydory_replicate.py) · [집계 시험](../tests/test_repair_memodaydory_replicate.py) · [상황별 통계 검산](../research/evaluations/rtm_repair_memodaydory_repeatcheck.py)

계수 두 묶음의 해시와 공유하는 가중치 여섯 행렬을 확인했다. 정답 수가 0인 경우의 비용 비율은 정의하지 않는다. 각 시험의 원격 봉인과 주 검산이 끝난 다음에 해당 명령만 실행한다. 두 번째 비교는 두 시험의 원본이 모두 필요하다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_replicate
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
mistake_sha256=$(shasum -a 256 "$mf/mistake.json" | cut -d " " -f 1)
python "${d}_replicate.py" "$mf" "$mistake_sha256" > "$mf/replicate.json"
# 17개 경로까지 검산한 뒤 실행한다.
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
bw_sha256=$(shasum -a 256 "$bw/boundwrite.json" | cut -d " " -f 1)
python "${d}_replicate.py" "$mf" "$mistake_sha256" --second "$bw" "$bw_sha256" > "$bw/replicate.json"
```

## 추가 등록 · 출처에 맞는 방향과 공통 방향을 구분하기

보고서 차이 r을 빼고 학습해도 답 직전 상태에는 어떤 출처를 따를지가 담겨 있다. [제약 학습에서 고정한 훈련 보류 예측](#쓰기-한도를-둔-훈련의-결과)을 사용해, r을 뺀 내부 쓰기가 출처마다 다른 방향을 선택해서 도움이 됐는지 진단한다. 기존 14경로 및 17경로 물리 시험의 입력·실행·판정을 바꾸지 않는다.

- 사용 자료는 기존 훈련 64행의 8개 상황별 분할과 [직접 반응 추정에서 봉인한 네 좌표](#직접-반응-추정-결과)다. 각 행의 기울기를 같은 분할의 네 기저에 투영해 1차 점수 변화를 구한다. r 포함·제거 두 훈련에서 기록된 내부 쓰기와 점수부터 재현한다. 새 계수는 학습하지 않는다.
- 같은 질문·언어에 대해 지목한 출처만 다른 이동 벡터를 A, B라 한다. 각 행의 원래 크기를 고정하고 방향을 (1) 자기 방향, (2) 두 벡터의 산술평균 방향, (3) 상대 출처의 방향으로 바꾼다. 대체 방향이 0이고 원래 이동이 0이 아니면 중단한다. 별도 대조로 (4) 평균 크기와 자기 방향, (5) 상대 크기와 자기 방향을 사용한다. (4)와 (5)는 행별 허용량 5%를 다시 적용한다. 허용량을 넘는 방향 변경은 인정하지 않는다.
- r을 빼고 재학습한 경로가 주 비교 대상이다. 원래 방향이 평균 및 상대 방향보다 각각 더 맞히고, 상충 질문의 양쪽을 모두 맞힌 쌍이 각각 더 많고 불변 질문 정답이 감소하지 않을 때에만 출처별 방향의 이득이 일관된 것으로 기록한다. 영어·한국어와 상황별 차이, 교정과 손실, 상충과 불변에서의 쌍별 응답 변화, 방향 유사도와 크기 차이를 함께 집계한다.
- 방향과 크기가 서로 연동될 수 있으므로 교환 결과만으로 인과 기전을 단정하지 않는다. 보류 점수와 이동을 원격 봉인한 뒤에만 정답을 결합한다. 네 좌표 계산과 3,072차원으로 복원한 검산 결과를 대조한다. 실제 모델 내부를 통과시킨 결과는 별도 17경로에서 확인한다.

### 보류한 상황에서 내부 쓰기의 방향과 크기를 바꾼 결과

[등록](https://github.com/JDeun/relational-tool-memory/commit/96eab87c4d52286cf826a18e5482080b34323a13) · [네 좌표의 계산](../research/evaluations/rtm_repair_memodaydory_orient.py) · [전체 차원의 독립 검산](../research/evaluations/rtm_repair_memodaydory_orientcheck.py) · [이동 시험](../tests/test_repair_memodaydory_orient.py) · [판정 시험](../tests/test_repair_memodaydory_orient_score.py) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/60d5465e58f0bb2c9e7d083afe9a5018edfe5e0e) · [원본](../research/results/rtm-dory2-cpu-mistake-db514a2a1/orient.npz) · [집계와 검산](../research/results/rtm-dory2-cpu-mistake-db514a2a1/orient-check.json)

**출처마다 다른 방향을 선택한 효과를 확인하지 못했다.** r을 빼고 훈련한 내부 쓰기의 다섯 경우는 64개 입력 모두에서 동일한 이진 답을 냈다. 지목한 출처 자체는 계속 본체에 입력했다. 아래는 훈련 내부에서 한 상황씩 제외한 1차 근사다.

| r | 원래 방향과 크기 | 평균 방향 | 상대 방향 | 평균 크기 | 상대 크기 |
|---|---:|---:|---:|---:|---:|
| 포함, 정답 /64 | 43 | 44 | 46 | 44 | 45 |
| 포함, 상충 양쪽 정답 /16 | 5 | 5 | 6 | 6 | 7 |
| 포함, 불변 정답 /32 | 24 | 25 | 25 | 24 | 24 |
| 제거, 정답 /64 | 50 | 50 | 50 | 50 | 50 |
| 제거, 상충 양쪽 정답 /16 | 7 | 7 | 7 | 7 | 7 |
| 제거, 불변 정답 /32 | 27 | 27 | 27 | 27 | 27 |

- r을 제거했을 때 두 출처 쓰기의 코사인 유사도 평균은 상충 질문 0.999923, 불변 질문 0.999939였다. 크기 차이의 절댓값 평균도 각각 0.00774, 0.00624였다. 상대 방향으로 바꿔도 점수 변화의 절댓값은 최대 0.01634에 그쳤다. 두 출처에서 시작부터 비슷한 쓰기를 바꾼 셈이다.
- r을 포함했을 때 코사인 유사도는 각각 0.822, 0.818이었다. 상대 방향을 사용하면 원래 방향보다 세 건을 더 맞혔다. 같은 언어와 질문의 두 보고서 사이에서 방향이 달랐다는 사실만으로 그 방향이 유용했다고 말할 수 없다.
- 3,072차원으로 복원한 검산에서 최대 점수 차이는 2.67×10⁻¹⁵ 이내였고 최대 이동 노름 차이는 3.34×10⁻¹⁶ 이내였다. 이 대조는 같은 질문에서 지목한 출처만 바꿨다. 다른 질문이나 상황에 같은 쓰기를 적용해도 되는지는 별도로 판단해야 한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_orient test_repair_memodaydory_orient_score
temp=$(mktemp -d)
cp "$mf"/{train,budget,response}.{json,npz} "$temp/"
python "${d}_orient.py" freeze "$temp"
# 두 원본을 원격에 고정한 뒤에만 실행한다.
orient_sha256=$(shasum -a 256 "$temp/orient.json" | cut -d " " -f 1)
python "${d}_orient.py" verify "$temp" "$orient_sha256" > "$temp/orient-check.json"
```

## 추가 등록 · 새로운 문항의 상태가 필요한가

출처 간에 방향을 바꿔도 r 제거 RTM 근사의 이진 답이 한 건도 변하지 않았다. 이번에는 **새 문항에 맞춰 쓰기를 계산하는 과정이 훈련 문항들의 평균을 쓰는 것보다 유용한지** 분리한다. 같은 훈련 자료에서 이미 고정한 r 제거 제약 계수만 쓴다. 기저와 계수를 다시 학습하지 않는다.

- 8개 분할에서 보류한 여덟 답을 각각 나머지 56개로 학습한 계수로 계산한다. 직접 X·Z와 내부 RTM 모두에 (1) 원래 u, (2) 훈련 56개 u의 평균, (3) 같은 언어의 훈련 28개 u의 평균을 사용한다. u는 각 경로에서 답 직전 상태를 단위 벡터로 정규화한 값이다. 평균 후 다시 정규화하지 않는다. 상수항은 유지한다. 언어는 보류 답의 정답이나 질문 속성 없이 표시 문장의 언어만 사용하며, 세 경로에서 동일하게 제공한다.
- 평균은 이동량을 계산할 때만 바꾼다. 본체가 읽는 질문·보고서·지목한 출처, 행별 단독 점수와 이동 한도, 내부 쓰기의 1차 평가에 사용하는 실제 기울기는 유지한다. 각 평균은 제한 전 훈련 이동을 같은 행들에서 평균한 값과 같아야 한다. 전체 모델의 응답까지 상수로 만드는 실험은 아니다.
- 보류 예측과 이동을 먼저 원격에 고정하고 별도 계산으로 확인한다. 정답 수, 단독 오류 교정과 정답 손실, 상충·불변 및 영어·한국어별 정답 수, 상황별 차이, 원래 경로와의 답 일치도와 점수 차이를 공개한다. 원래 RTM이 두 평균 대조보다 각각 두 건 이상 더 맞히고 상충·불변 어느 쪽에서도 감소가 없어야 새 문항별 이동의 이득으로 남긴다. 두 언어를 따로 쓴 대조와 전체 평균의 차이는 탐색적으로 본다.

### 문항별 보정과 훈련 평균의 차이

[등록](https://github.com/JDeun/relational-tool-memory/commit/402bf2a67fd2b433c9c2b09aee37a758b18a97bd) · [계산](../research/evaluations/rtm_repair_memodaydory_centroid.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_centroidcheck.py) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/28979463201b4bf5be3abbb8ddea150ca0f9a017) · [예측과 이동](../research/results/rtm-dory2-cpu-mistake-db514a2a1/centroid.npz) · [상황별 집계와 검산](../research/results/rtm-dory2-cpu-mistake-db514a2a1/centroid-check.json)

**문항별 내부 쓰기의 이점은 채택 기준을 넘지 못했다.** 문항별 보정은 전체 평균보다 두 건 더 맞혔지만 언어별 평균과 비교하면 한 상황의 영어 상충 한 건만 달랐다. 두 평균 모두보다 두 건 이상 앞서야 했다. 훈련 자료에서 한 상황씩 보류한 1차 근사이며, 본체는 모든 조건에서 원래 문항과 출처를 읽었다.

| 경로 | 보정에 사용한 상태 | 정답 /64 | 고침 / 잃음 | 상충 / 불변 | 영어 / 한국어 | 문항별 답과 일치 /64 | 점수 차이 절댓값 평균 / 최대 |
|---|---|---:|---:|---:|---:|---:|---:|
| 직접 X | 문항별 | 45 | 10 / 9 | 22 / 23 | 25 / 20 | 64 | 0.000 / 0.000 |
| 직접 X | 전체 평균 | 47 | 9 / 6 | 22 / 25 | 26 / 21 | 60 | 0.233 / 0.514 |
| 직접 X | 언어별 평균 | 46 | 9 / 7 | 21 / 25 | 25 / 21 | 61 | 0.197 / 0.476 |
| 직접 Z | 문항별 | 45 | 8 / 7 | 21 / 24 | 25 / 20 | 64 | 0.000 / 0.000 |
| 직접 Z | 전체 평균 | 48 | 9 / 5 | 22 / 26 | 27 / 21 | 59 | 0.270 / 0.665 |
| 직접 Z | 언어별 평균 | 47 | 9 / 6 | 22 / 25 | 26 / 21 | 60 | 0.262 / 0.668 |
| 내부 RTM | 문항별 | 50 | 10 / 4 | 23 / 27 | 27 / 23 | 64 | 0.000 / 0.000 |
| 내부 RTM | 전체 평균 | 48 | 6 / 2 | 21 / 27 | 26 / 22 | 58 | 0.213 / 0.488 |
| 내부 RTM | 언어별 평균 | 49 | 9 / 4 | 22 / 27 | 26 / 23 | 63 | 0.146 / 0.354 |

단독은 44개였다. 직접 계산은 두 경로 모두 문항별 보정보다 전체 평균으로 바꿨을 때 더 많이 맞혔다. 내부 쓰기의 문항별 보정과 전체 평균의 차이는 상황 순으로 0, 0, −1, +1, +1, −1, +2, 0이었다. 같은 언어의 평균으로도 내부 답 63개가 유지됐다고 해서 본체가 출처를 무시했다는 뜻은 아니다. 내부 쓰기를 받는 본체의 상태와 기울기는 계속 문항마다 달랐다. 훈련 이동을 먼저 계산해 평균한 독립 검산과 점수 차이는 최대 4.39×10⁻¹³ 이하였다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_centroid test_repair_memodaydory_centroid_score
temp=$(mktemp -d)
cp "$mf"/{train,budget}.{json,npz} "$temp/"
python "${d}_centroid.py" freeze "$temp"
# 원본과 등록 정보를 먼저 원격에 고정한다.
centroid_sha256=$(shasum -a 256 "$temp/centroid.json" | cut -d " " -f 1)
python "${d}_centroid.py" verify "$temp" "$centroid_sha256" > "$temp/centroid-check.json"
```

## 추가 등록 · 복제 여부를 알려주지 않는 재조회 개입

이전 실험에서 과거의 일치 횟수만으로는 검사와 대상이 무관한 환경에서의 손실을 없애기 어려웠다. 이번에는 **두 번째 캐시에서 어느 요청이 복제를 깰 수 있는지**를 경험하고, 과거에 효과가 있던 요청을 지금도 사용할지 실험한다. 개입 효과는 합성 도구가 정한 가정이다. 현재 GB10의 새 문항·계수·채점은 사용하지 않는다.

- 기존 두 세계와 32곳, 세 복제율(0, ½, 1), 이력 512쌍을 사용한다. 각 조회는 R9668의 출처 최적화 표로 대상과 첫 번째·두 번째 캐시를 고른다. 총 8회, 한 곳당 최대 2회다. 답의 해석도 모든 경로에 같은 R9668 판독기를 고정한다. 두 번째 요청에만 A나 B 키를 붙일 수 있다. 현재 유효한 키는 이력 전체에서 하나다. 맞는 키로 원래 복제된 답을 요청하면 확률 ¾로 독립 캐시의 답을 준다. 틀린 키와 일반 요청은 그대로다. 성공 여부나 정답은 노출하지 않는다. 원래의 두 캐시와 새로고침 추첨은 경로 간에 공유한다.
- 과거 8회에 매회 서로 다른 두 곳에서 A와 B를 각각 한 번씩 시험했다. 과거 비용은 32회 읽기다. 회차마다 오류율 두 값(1/32, 12/32)과 복제율 세 값을 균등 독립 추첨해 두 곳에 공유한다. 각 키에서 첫 번째와 두 번째 답의 불일치 횟수만 비교한다. 더 자주 달랐던 키를 선호하고 동률은 독립 동전으로 정한다. 현재 유효한 키는 과거와 동일, 무관한 새 동전, 반전 세 조건이다. 두 키 모두 효과가 없는 대조도 둔다.
- 일반 요청, 무작위로 고정한 키, 과거 선호 고정, 다른 이력의 선호(무작위 순열), 현재 증거만으로 갱신, 과거와 현재 증거로 갱신을 비교한다. 현재만 쓰는 경로는 같은 무작위 키에서 시작한다. 과거를 쓰는 경로는 과거 선호가 맞을 이론 확률과 유지·무관·반전의 사전 비중 ½·¼·¼로 초기화한다. 두 갱신 경로는 두 세계·세 복제율·두 유효 키의 결합 확률을 관측 때마다 갱신해 재조회 때 현재 확률이 더 큰 키를 쓴다. 동률은 시작 키를 쓴다. 실제 환경 이름은 주지 않는다. 이 비중은 정책 내부 가정이며, 세 환경 성적은 별도로 공개한다.
- 주 판정은 오염 상태에서 두 세계와 세 복제율을 균등 평균한 출처 32곳의 기대 적중 수다. 과거와 현재를 같이 쓰면 유지 환경에서 무작위 고정보다 엄격히 좋아지고, 반전 환경에서 과거 고정보다 엄격히 좋아지고, 무관한 환경에서 무작위 고정보다 나빠지지 않아야 한다. 8회 답의 모든 분기를 열거해 판정한다. 복제율 0 또는 키 효과가 없는 대조에서는 모든 경로의 대상·응답·선택이 일반 요청과 같아야 한다. 수리와 수리 철회의 조회와 예측도 원상 복원해야 한다.
- 난수는 현재 이력 977201, 복제 977202, 과거와 동전·순열 977203, 개입 977204, 실행 순서 977205다. SQLite 실측과 정책을 먼저 원격 봉인한 뒤에만 기대 적중 수와 표본 적중 수, 키 전환, 시간 분포, 저장 크기를 검산한다. 이전 공통 상태 실험 13개 경로의 봉인된 점수와 양방향으로 전수 결합한다. 기존 Dory 호출을 재사용한 합성 도구 비교이며 새로운 언어 성능이나 실측한 결합 지연 시간으로 간주하지 않는다.

### 복제 해제 개입의 결과

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/790cc95b816a9a7309353789a8d08dfae384c235) · [키 선택 규칙](../research/evaluations/rtm_repair_memodaydory_keyplan.py) · [SQLite 개입](../research/evaluations/rtm_repair_memodaydory_key.py) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/af0e147501890a565b64b7c0e1960e93948fd84e) · [조회와 예측 원본](../research/results/rtm-dory2-key-790cc95b8/key.npz) · [전체 이론값·표본·자원·복원](../research/results/rtm-dory2-key-790cc95b8/key-check.json)

**개입 가능한 합성 도구에서 사전 등록한 세 조건은 모두 통과했다. 다만 현재 관측만으로 갱신하는 대조가 두 환경에서 더 좋았다.** 복제된 응답을 독립된 응답으로 바꿀 수 있는 환경을 가정했다. 이전 일치 횟수 실험과 관측 수는 같지만 가능한 요청이 달라졌다. 이 결과로 운영 도구의 캐시 동작이나 RTM의 고유한 우위를 추론할 수 없다.

| 32곳 중 출처 적중 수, 이론 / 표본 | 과거 유지 | 과거와 무관 | 과거 반전 | 8회 조회 중앙값 / p95 / p99, µs |
|---|---:|---:|---:|---:|
| 일반 재조회 | 25.9402 / 25.9378 | 25.9402 / 25.9378 | 25.9402 / 25.9378 | 17.58 / 19.38 / 21.29 |
| 무작위 고정 | 26.0917 / 26.1006 | 26.0917 / 26.1077 | 26.0917 / 26.0846 | 17.63 / 19.69 / 21.17 |
| 과거 선호 고정 | 26.1537 / 26.1556 | 26.0917 / 26.0964 | 26.0297 / 26.0296 | 17.63 / 19.71 / 21.21 |
| 다른 이력의 선호 | 26.0917 / 26.0801 | 26.0917 / 26.0970 | 26.0917 / 26.1051 | 17.63 / 19.71 / 21.17 |
| 현재만 갱신 | 26.1407 / 26.1546 | 26.1407 / 26.1543 | 26.1407 / 26.1361 | 17.63 / 19.75 / 21.29 |
| 과거와 현재로 갱신 | 26.1626 / 26.1654 | 26.1195 / 26.1208 | 26.0764 / 26.0820 | 17.63 / 19.85 / 21.29 |

- 과거 선호가 당시 유효한 키일 확률은 70.47%다. 환경 변화까지 감안한 초기 신뢰도는 55.12%다. 같은 회차의 키 두 개는 오류율과 복제율을 공유하므로 두 불일치 횟수를 독립적인 이항분포로 가정하지 않았다. 다른 이력은 자기 자신을 뽑지 않는 순열로 정했다.
- 사전 조건별 기대 차이는 유지 시 무작위 고정 대비 +0.0709곳, 반전 시 과거 선호 고정 대비 +0.0467곳, 무관할 때 무작위 고정 대비 +0.0278곳이었다. **현재만 갱신**과 비교하면 각각 +0.0219, −0.0643, −0.0212곳이다. 반전 시에는 과거 고정보다 개선했어도 무작위 고정보다 0.0153곳 뒤졌다. 복제율이 ½, 1일 때 반전 환경의 무작위 고정 대비 차이는 −0.0212, −0.0246곳이었다.
- 오염 단계에서 과거와 현재로 갱신한 경로가 한 번이라도 시작 키를 바꾼 비율은 유지 18.36%, 무관 19.40%, 반전 20.90%였다. 실제 유효 키나 성공 여부를 알려주지 않아, **응답이 같다는 관측 하나로 캐시가 복제됐다고 단정할 수 없다**. 키를 쓰지 못하거나 애초에 복제가 없을 때는 대조군과 전 경로의 조회 대상·답·선택이 같았다.
- [정수 분기 계산](../research/evaluations/rtm_repair_memodaydory_keyexact.py)과 [조건부 확률 재귀](../research/evaluations/rtm_repair_memodaydory_keyscore.py)의 기대 적중 수 차이는 최대 7.11×10⁻¹⁵ 이하였다. [독립 검사](../research/evaluations/rtm_repair_memodaydory_keyproof.py)는 255개 분기와 256개 종단에서 키·질의·판독을 확인했다. [메모리 내 재생](../research/evaluations/rtm_repair_memodaydory_keycheck.py)으로 SQL 2,359,296건을 검산했다. 수리 후 정상 상태, 수리 철회 후 오염 상태의 응답·재조회 키·출처 선택이 모두 복원됐다. 같은 선택을 기존 모델 점수에 적용하므로 결합한 예측도 동일하다.
- 경로별 49,152회 측정에서 CPU 시간의 중앙값·p95·p99는 모두 18·20·22µs였다. 계획표의 배열은 총 2,560바이트, SQLite는 12,288바이트, 저장 직전까지 측정 프로세스 전체의 최대 상주 메모리는 82.80MiB였다. 계획표 작성·과거 관측·수리·언어 모델 실행은 8회 조회 시간에서 제외했다. 프로세스 전체 값은 원본 기록용 배열과 여섯 경로를 포함하므로 한 경로의 증가량으로 사용할 수 없다.

#### 기존 공통 상태 모델과 연결

과거와 현재를 같이 쓴 선택을 이미 봉인한 13개 경로와 양방향으로 교차했다. 각 경로가 **동일한 출처 선택**을 받는다. 모든 출처가 맞을 때와 틀릴 때의 정답률로 따로 계산한 값도 확인했다. 표는 32개를 물었을 때 기대 정답 수다.

| 경로 | 과거 유지 | 무관 | 반전 |
|---|---:|---:|---:|
| Dory 단독 | 22.5879 | 22.5812 | 22.5744 |
| 공통 직접 X | 25.6758 | 25.6623 | 25.6489 |
| 공통 RTM | 25.3582 | 25.3461 | 25.3340 |

출처 한 곳을 더 맞히면 이 교차 방식에서 내부 RTM은 기대 정답 0.28125개, 직접 X는 0.3125개가 늘어난다. 따라서 조회 정책만 함께 개선해도 이 표본에서 두 방식의 격차가 줄지는 않는다. 모델별 시간과 메모리는 [기존 실측 표](#공통-상태-실측과-고정-비교-결과)를 사용한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_key test_repair_memodaydory_keyplan \
  test_repair_memodaydory_keyproof test_repair_memodaydory_keyexact
temp=$(mktemp -d)
python "${d}_key.py" freeze "$temp"
# key.json과 key.npz의 원격 봉인을 확인한 뒤에만 채점한다.
key_sha256=$(shasum -a 256 "$temp/key.json" | cut -d " " -f 1)
python "${d}_key.py" verify "$temp" "$key_sha256" > "$temp/key-check.json"
```

## 사후 검증 계획 · 출처 선택만 바꿔서 공통 내부 쓰기가 직접 계산을 넘을 수 있는가

재조회 개입에서 과거 신뢰도를 개선한 효과가 두 언어 경로 모두에 돌아갔다. 이미 확인한 공통 상태의 64답과 개입을 바탕으로 **내부 경로만 더 나은 도구 정책을 갖도록 허용해도** 직접 X를 넘을 수 있는지 계산한다. 이론적 사후 검증이며 신규 언어 표본이나 새로운 가설 채택 시험으로 합산하지 않는다.

- 원래 합성 환경의 한 이력에서 두 세계 중 하나가 선택된다. 이력 사이의 현재 관측을 공유하지 않는다. 세계를 고정하면 32곳의 변화와 도구 오류는 장소 간 독립이다. 한 곳당 최대 두 번, 전체 여덟 번이다. 내부 경로에만 세계, 현재 유효 키, 복제율을 알려 주고 매번 독립된 캐시 응답을 받을 수 있도록 완화한다. 숨은 장소별 정답은 알려 주지 않는다. 과거와 현재를 이용하는 임의의 적응적 선택·중지를 허용한다.
- 한 곳의 첫 조회와 두 번째 조회의 조건부 최대 기대 이득으로 상한을 구하고, 모든 조회 순서에 대한 유한 상태 동적 계획법과 정확한 분수로 대조한다. 추가로 완벽한 응답을 여덟 번 허용한 경우도 구한다. 같은 출처 선택을 두 모델에 공통으로 준 경우와 내부 경로만 유리하게 한 경우를 분리한다.
- 기존 13개 언어 경로에서 맞는 출처와 반대 출처의 정답 수를 원본에서 각각 복원한다. 출처마다 언어 질문과 양쪽 지목을 균등 교차하고, 질문을 보기 전에 출처를 정하는 조건을 유지한다. 직접 X는 일반 R9668 및 현재 증거만으로 키를 갱신하는 경우를 비교한다. 직접 경로의 적중 수를 내리거나 내부 경로의 언어 점수를 바꾸지 않는다. 추정 대신 256개 분기에서 얻은 정확한 분수를 사용한다. 반증되면 출처 선택만 개선하는 가설의 적용 범위와 바꿔야 할 부분을 적는다.

### 여덟 번의 출처 선택만 개선했을 때의 한계

[검증 계획](https://github.com/JDeun/relational-tool-memory/commit/ecf787817f9c2bad3f98a3018ca791690c2ffc30) · [출처별 언어 점수와 상한 계산](../research/evaluations/rtm_repair_memodaydory_keybound.py) · [독립 동적 계획법](../research/evaluations/rtm_repair_memodaydory_keydp.py) · [분수와 13개 경로의 집계](../research/results/rtm-dory2-key-790cc95b8/oracle.json)

**기존 공통 RTM의 언어 응답을 고정하면, 어느 캐시를 믿을지 개선하는 것만으로는 이 합성 시험에서 일반 재조회를 쓰는 공통 직접 X를 넘을 수 없다.** 내부 경로에만 현재 세계와 복제 조건을 알려 주고 매번 독립된 관측을 허용해도 32곳에서 기대 정답 수는 최대 25.5586개다. 일반 재조회를 쓰는 직접 X는 25.6063개다.

#### 조회 정책에 줄 수 있는 가장 유리한 조건

진짜 상태가 바뀔 확률을 q, 한 번의 독립 응답이 틀릴 확률을 e라 한다. 세계를 알면 다른 장소의 응답은 현재 장소에 대한 정보를 추가하지 않는다. 독립된 두 번째 관측을 받을 수 있다면 그 응답을 버리고 첫 답을 복사해 실제 캐시의 모든 복제 조건을 모사할 수 있다. 따라서 매번 독립 응답을 주는 방식으로 상한을 계산할 수 있다.

| 세계 | 새 장소를 한 번 조회한 이득 | 첫 답이 과거와 같을 때 추가 이득 | 다를 때 추가 이득 | 8회의 최대 기대 출처 적중 /32 |
|---|---:|---:|---:|---:|
| q = 1/32, e = 12/32 | 0 | 0 | 0 | 31 |
| q = 12/32, e = 1/32 | 11/32 | 0 | 31/1568 | 22.75 |

- 변화가 드문 세계에서는 두 번 모두 과거와 다르게 답해도 실제로 바뀌었을 확률이 25/304다. 절반에 못 미쳐 과거를 유지하는 쪽이 유리하다. 자주 바뀌는 세계에서는 첫 관측으로 기대 적중률이 20/32에서 31/32로 오른다. 다시 읽는 이득은 첫 관측의 이득보다 작다.
- 매 단계에서 선택할 수 있는 모든 조회의 조건부 이득은 표의 첫 조회 이득 이하다. 서로 다른 여덟 곳을 보면 상한을 달성한다. 두 세계의 평균은 **26.875곳**이다. 조회를 중간에 멈추는 경우까지 허용한 동적 계획법도 같은 분수를 냈다. 관측한 곳의 실제 정답을 매번 알려 주는 더 강한 완화에서는 평균 **27.125곳**이다.

#### 출처 적중 수를 언어 정답 수로 바꾸기

같은 문항에 맞는 출처와 반대 출처를 보여 줬을 때 공통 RTM의 정답은 각각 54개와 36개, 공통 직접 X는 55개와 35개였다. 질문과 지목 방향을 모두 균등 교차하면 출처 적중 수 h에 대해 32개의 기대 정답 수는 RTM이 18 + 18h/64, 직접 X가 17.5 + 20h/64다. 같은 출처를 쓰면 직접 X의 이득은 (h − 16)/32다.

| 직접 X가 사용하는 조회 방식 | 직접 X의 출처 적중 | 직접 X 정답 | 같은 선택의 RTM 정답 | RTM이 동점에 필요한 출처 적중 |
|---|---:|---:|---:|---:|
| 일반 R9668 | 25.9402 | 25.6063 | 25.2957 | 27.0447 |
| 현재 관측으로 키 갱신 | 26.1407 | 25.6690 | 25.3521 | 27.2675 |

실제 정답을 여덟 번 알려 주면 내부 RTM은 최대 25.6289개까지 맞힐 수 있다. 이 극단적인 경우에는 일반 R9668과 비교할 때 역전 가능성이 열리지만, 현재 관측으로 키를 갱신하는 직접 X는 여전히 앞선다. **이 상한은 현재 실측한 공통 상태의 응답, 질문을 보기 전의 출처 선택, 두 세계의 균등 혼합과 8회 예산에 한정된다.** 문항에 따라 필요한 증거를 고르거나 내부 쓰기가 바뀌면 다시 검증해야 한다. 이 결과는 언어 응답 자체를 바꾸는 후속 연구를 계속할 근거다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
d=research/evaluations/rtm_repair_memodaydory
kdir=research/results/rtm-dory2-key-790cc95b8
python -m unittest test_repair_memodaydory_keybound test_repair_memodaydory_keydp
python "${d}_keybound.py" "$kdir"
```

## 추가 등록 · 답 직전 상태에서 지목한 출처를 실제로 바꾼 차이

보고서 위치의 차이 r은 질문에 따라 거의 변하지 않았다. 반대로 답 직전의 상태 u는 질문과 보고서를 이미 함께 읽었지만, 지목한 출처를 바꿔도 그 차이가 작았다. 이번에는 **동일한 입력에서 지목만 A와 B로 바꾼 후 답 직전 상태가 어떻게 달라졌는지**를 내부 쓰기의 입력으로 사용한다. 새 관측을 추가하지 않고 기존의 출처 양쪽 계산을 모두 사용한다. 이 방식은 한 출처만 계산하는 서비스에는 추가 처리가 필요하다.

- 기존 오류 교정 훈련 자료 64행만 사용한다. 이전과 같이 한 상황의 여덟 행씩을 뺀다. 같은 질문·언어의 A, B에 대해 d = uA − uB로 둔다. 그 언어의 나머지 훈련 14쌍에서 d의 평균을 구한다. 후보는 d에서 해당 평균을 빼고 단위 길이로 만든다. A에는 이 벡터를, B에는 부호를 뒤집은 벡터를 u 뒤에 이어 붙인다. 훈련 평균을 쓰지 않고 d만 단위화한 대조도 훈련한다. 차이의 길이가 10⁻¹² 이하이면 중단한다. 말뭉치 순서나 질문 종류는 특징에 넣지 않는다.
- 기존 5% 제약 훈련과 동일하게 특징은 u, 새 차이, 상수항 순서다. 직접 X·Z는 각자의 u를 쓰고 내부 RTM은 X의 u를 쓴다. 기저·상한·손실·규제는 이전 훈련과 같다. 기존 r 사용과 r 제거 재학습을 고정 대조로 쓴다. 새 두 방식 각각에서 훈련한 계수를 그대로 둔 채 보류 시 새 차이만 0으로 만들거나 부호를 바꿔 함께 기록한다. 1차 근사일 뿐 새 문항에 대한 점수로 채택하지 않는다.
- 훈련 전용 점수와 계수를 원격 고정한 뒤 제약과 최적성, 표본 분리, 예측을 독립 검산한다. 주 후보는 같은 언어의 평균을 뺀 내부 RTM이다. 기존 r 제거 RTM보다 정답이 두 건 이상 늘고, 상충 쌍의 두 출처를 모두 맞힌 수가 증가하고, 불변 정답이 유지되거나 늘어야 한다. 기존 두 방식·새 두 방식의 직접 X와 Z 모두보다 더 맞혀야 한다. 차이를 끄거나 반전했을 때 각각보다 두 출처를 모두 맞힌 상충 쌍이 더 많아야 한다. 하나라도 미달하면 이 방식의 추가 실측을 보류한다. 대조군의 성적과 정답 손상도 함께 공개한다.

### 지목한 출처를 바꾼 차이의 훈련 결과

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/1bbd97f9ff27c7d14af09f60f3ca6471ceff48e8) · [특징과 학습](../research/evaluations/rtm_repair_memodaydory_switch.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_switchcheck.py) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/a2da3a3d012a2e7dc5bf323d3a08c0604907423b) · [계수와 예측](../research/results/rtm-dory2-cpu-mistake-db514a2a1/switch.npz) · [판정 및 검산](../research/results/rtm-dory2-cpu-mistake-db514a2a1/switch-check.json)

**실측 후보에서 제외했다.** 기존 오류 교정 훈련에서 상황을 하나씩 제외한 1차 근사 결과다. 언어별 평균을 뺀 새 내부 경로는 64개 중 44개로 단독과 같았고, 이전에 r을 빼고 다시 학습한 경로보다 여섯 개 적었다. 정답을 두 개 고쳤지만 두 개를 잃었다.

| 경로 | 학습에 사용한 출처 특징 | 정답 /64 | 고침 / 잃음 | 상충 / 불변 | 상충 양쪽 정답 /16 | 추론 시 차이 제거 / 반전 정답 |
|---|---|---:|---:|---:|---:|---:|
| 직접 X | 기존 r | 44 | 7 / 7 | 20 / 24 | 5 | 해당 없음 |
| 직접 X | 기존 r 제거 | 45 | 10 / 9 | 22 / 23 | 6 | 해당 없음 |
| 직접 X | 답 직전 차이 | 45 | 6 / 5 | 20 / 25 | 6 | 49 / 48 |
| 직접 X | 언어 평균 제외 | 45 | 5 / 4 | 21 / 24 | 7 | 49 / 47 |
| 직접 Z | 기존 r | 41 | 3 / 6 | 17 / 24 | 5 | 해당 없음 |
| 직접 Z | 기존 r 제거 | 45 | 8 / 7 | 21 / 24 | 5 | 해당 없음 |
| 직접 Z | 답 직전 차이 | 48 | 6 / 2 | 23 / 25 | 8 | 46 / 44 |
| 직접 Z | 언어 평균 제외 | 46 | 5 / 3 | 22 / 24 | 7 | 46 / 43 |
| 내부 RTM | 기존 r | 43 | 2 / 3 | 19 / 24 | 5 | 해당 없음 |
| 내부 RTM | 기존 r 제거 | 50 | 10 / 4 | 23 / 27 | 7 | 해당 없음 |
| 내부 RTM | 답 직전 차이 | 45 | 3 / 2 | 20 / 25 | 6 | 45 / 47 |
| 내부 RTM | 언어 평균 제외 | 44 | 2 / 2 | 20 / 24 | 6 | 44 / 47 |

- 언어별 평균을 뺀 내부 쓰기에서 새 차이 항을 추론할 때만 없애도 **64개 답이 모두 같았다**. 반전하면 정답이 47개로 늘었고 상충 양쪽 정답도 6쌍에서 7쌍으로 늘었다. 반전해도 처음부터 r을 제거한 50개에는 못 미쳤다. 보고서 차이를 답 직전 상태의 차이로 교체하는 것만으로는 유용한 관계를 학습하지 못했다.
- 차이의 최소 길이는 원래 약 0.02447, 언어별 평균을 뺀 뒤 약 0.01293이었다. 48개 적합에서 상한 위반이 없었다. 직접 가중치로 다시 계산한 점수 차이의 최댓값은 1.77×10⁻¹³ 이하였다. 최적화 오차 상한으로 이진 판정을 결정할 수 없는 행은 없었다. 내부 쓰기를 1차로 근사한 오차까지 통제한 것은 아니다.
- 이 시험의 계수와 판단은 현재 진행 중인 14개 경로와 이미 고정한 17개 경로의 입력·채점에 반영하지 않는다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_switch test_repair_memodaydory_switch_score
temp=$(mktemp -d)
cp "$mf"/{train,budget}.{json,npz} "$temp/"
python "${d}_switch.py" freeze "$temp"
# 두 원본을 먼저 원격 고정하고 해시를 확인한다.
switch_sha256=$(shasum -a 256 "$temp/switch.json" | cut -d " " -f 1)
python "${d}_switch.py" verify "$temp" "$switch_sha256" > "$temp/switch-check.json"
```

## 보조 등록 · 정답당 비용 차이가 답의 수와 실행 시간 중 어디에서 왔는가

14개 경로는 진행 중이고 17개 경로는 대기 중이다. 진행 로그에서 일부 배치 시간은 확인했으며 두 시험의 새 답과 정답은 열지 않았다. 이 분석은 주 채택 기준을 바꾸지 않는다. 실측과 봉인·기본 채점·복원 검산을 모두 완료한 뒤 각 시험을 따로 분석한다.

- 14개 시험의 경로 11과 17개 시험의 경로 12를 각각 단독과 해당 시험의 가장 정확한 직접 경로에 비교한다. 직접 경로 동률은 기존처럼 총시간, 경로 번호 순으로 푼다. 정답당 시간 비율을 총시간 비율과 역정답 수 비율의 곱으로 분해한다. 현재 소요 시간에서 직접 경로와 동률 및 5% 한도를 만족하기 위해 필요한 정답 수를 각각 올림으로 구한다. 5%를 맞추기 위해 필요한 시간 단축률과 전체 피크 RSS 단축률은 따로 구한다.
- 전체 및 여덟 번의 배치 하나 제외에서 원래의 직접 경로를 고정한 결과와 남은 배치에서 다시 고른 결과를 구한다. 정답당 시간과 전체 피크의 5% 조건을 동시에 통과한 횟수를 각각 기록한다. 기존 반복 검증의 네 경로와 구별한다. 배치는 상황을 섞은 실행 단위이므로 배치 제거 범위는 문항 일반화의 신뢰구간이 아니다.
- 정답 수가 적지 않고 총시간·배치 p95·전체 피크가 모두 크지 않으며 한 항목 이상 엄격히 우수한 대조가 있는지 확인한다. 가능한 모든 경로 및 단독·직접만을 기준으로 따로 집계한다. 비용과 경계는 정수 및 분수로, 배치 p95는 기존 선형 보간으로 계산한다. 한 번의 관측으로 상시 지연이나 메모리 우위를 선언하지 않는다.

### 비용 분해의 재현 순서

[등록](https://github.com/JDeun/relational-tool-memory/commit/6bf4a3474d0362655123077eb54fe8e4a488e010) · [비용과 자원 경계](../research/evaluations/rtm_repair_memodaydory_breakdown.py) · [합성 경계 검사](../tests/test_repair_memodaydory_breakdown.py)

경로의 총시간·정답 수·전체 피크를 각각 T, H, M으로, 대조의 해당 값을 t, h, m으로 표기한다. 정답당 시간 비율은 (T/t) × (h/H)다. 동점에 필요한 최소 정답 수는 ⌈Th/t⌉, 시간 5% 한도에는 ⌈20Th/(21t)⌉가 필요하다. 이 값이 전체 행보다 크면 시간 단축 없이 그 기준에 도달할 수 없다. 정답 수가 0인 경로와의 정답당 시간 비교는 제외하며 통과로 세지 않는다. 피크 조건 20M ≤ 21m은 따로 확인한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_breakdown
# 14개 경로의 실측 원격 봉인과 주 검산·복원·반복 검증 완료 후
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
mistake_sha256=$(shasum -a 256 "$mf/mistake.json" | cut -d " " -f 1)
python "${d}_breakdown.py" "$mf" "$mistake_sha256" > "$mf/breakdown.json"
# 17개 경로도 그 시험의 봉인과 검산을 모두 마친 뒤 별도로 실행
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
bw_sha256=$(shasum -a 256 "$bw/boundwrite.json" | cut -d " " -f 1)
python "${d}_breakdown.py" "$bw" "$bw_sha256" > "$bw/breakdown.json"
```

## 후속 설계 · 반복층의 기억 행렬에 한 번만 쓰기

[원래 연구 문제](concept-freeze-v0.3.md)와 [공통 응답을 고정한 한계](#여덟-번의-출처-선택만-개선했을-때의-한계)에 따라, 출처를 고른 뒤 **무엇을 어디에 기록하는지** 바꾼다. 지금까지의 쓰기는 답 직전 은닉 상태를 바꿨다. 이번 설계는 한 반복층의 gated delta product(GDP) 안에서 근거가 들어온 시점에 기억 행렬을 바꾼다. 한 번의 정정을 여러 반복에서 새 경험으로 중복해서 쓰지 않는다. 14·17개 경로의 등록 내용과 코드는 바꾸지 않는다.

- 같은 층에 입력된 질의·키·값·게이트를 고정한다. 선택한 토큰의 마지막 갱신 직후, 그 토큰의 읽기 전에 한 헤드의 상태 S에 u wᵀ를 더한다. 이후 토큰마다 u에 해당 감쇠를 곱하고 각 하위 갱신에서 u ← u − β k(kᵀu)를 적용한다. k와 질의 q는 기존 Dory 구현 방식으로 정규화한다. 읽기 차이는 (qᵀu)w/√d 이다. 이 층의 게이트와 정규화 및 다음 층에는 바뀐 읽기를 전달한다. 뒤쪽 비선형 연산의 변화까지 선형이라고 가정하지 않는다.
- 수정할 키의 방향을 그대로 쓰는 대조와, 건드리지 않을 이웃 키에 수직인 부분만 정규화해 쓰는 후보를 나눈다. 후보에서 보호할 방향이나 남은 성분의 길이가 너무 작으면 쓰지 않는다. 수직성은 쓰는 순간에만 보장된다. 이어지는 갱신으로 두 방향이 다시 섞일 수 있다.
- 기존 상태를 따로 다시 계산하지 않기 위해 해당 토큰의 원래 읽기 y = Sᵀq/√d를 사용한다. ‖q‖ ≤ 1이면 √d ‖y‖ ≤ ‖S‖F다. 단위 길이 이하인 u와 길이를 0.05 √d ‖y‖ 이하로 제한한 w를 쓰면 ‖u wᵀ‖F ≤ 0.05 ‖S‖F다. 현재 층의 보수적인 한도이며 이전의 답 직전 상태 5%와 같은 단위가 아니다.
- 우선 합성 텐서와 작은 무작위 Dory에서 실제 행렬을 직접 고친 구현으로 층의 읽기와 최종 출력까지 대조한다. FP64 최대 오차 10⁻⁹, FP32 5×10⁻⁵ 이내, 쓰기 전 영향 없음, 철회 후 원래 출력 복원, 반복과 묶음 처리에서 중복 쓰기 없음, 위치와 크기 위반 차단을 확인한다. 이는 수학과 구현 검증에 한정한다. 실측 성능 판정에는 별도의 독립 사례·같은 관측과 계산을 쓴 직접 대조·비용 측정이 필요하다.

## 오류 교정 14개 경로의 실제 비교 결과

**새 내부 RTM은 Dory 단독의 오답 4개를 고치고 기존 정답 46개를 모두 유지했다. 그러나 학습 목표를 바꾸기 전의 RTM보다 한 건 적게 맞혔고, 가장 정확한 직접 계산보다 일곱 건 뒤졌다.** 두 방법의 총시간은 0.05초 미만 차이였고 RTM의 정답당 시간이 13.98% 길었다. 사전 등록한 오류 교정 후보는 채택하지 않았다.

[등록과 재현](#오류-교정-실측의-재현-순서) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/31f8b9d8c3502c8533f3dbd8821a9723868884cc) · [실행 정보](../research/results/rtm-dory2-cpu-mistake-db514a2a1/mistake.json) · [측정 원본](../research/results/rtm-dory2-cpu-mistake-db514a2a1/mistake.npz) · [판정](../research/results/rtm-dory2-cpu-mistake-db514a2a1/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-mistake-db514a2a1/check.json) · [비용 분해](../research/results/rtm-dory2-cpu-mistake-db514a2a1/breakdown.json) · [배치 제거 재현](#비용-분해의-재현-순서)

2026-12-24 20:17 KST에 GB10에서 워밍업 1회, 본 측정 112회와 프로세스 종료를 확인했다. 동일한 FP32 모델과 CPU 스레드 6개, Dory 반복 1회, GDP 묶음 크기 2, 공통 구간 계산을 썼다. 입력·계수·실행 정보와 두 파일의 해시를 대조하고 원격 반영을 확인한 뒤 채점했다. `mistake.json`의 SHA-256은 `73a8f62f74c30347a49ac205670ab95fc35dcbb9ffc880df4418ded5e6acb1f0`이다.

| 번호 | 경로 | 정답 /64 | 상충 / 불변 | 영어 / 한국어 | 총 초 | 배치 중앙값 / p95 초 | 정답당 초 | 전체 / 추가 피크 RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Dory 단독 | 46 | 24 / 22 | 26 / 20 | 293.31 | 36.28 / 45.99 | 6.376 | 17314.0 / 747.9 |
| 1 | 기존 16행 직접 X | 52 | 27 / 25 | 27 / 25 | 292.12 | 36.34 / 44.42 | 5.618 | 17314.0 / 748.0 |
| 2 | 기존 16행 직접 Z | 53 | 27 / 26 | 29 / 24 | 296.88 | 36.41 / 45.40 | 5.601 | 17314.0 / 748.0 |
| 3 | 기존 16행 내부 RTM | 50 | 25 / 25 | 29 / 21 | 291.47 | 35.99 / 44.16 | 5.829 | 17346.1 / 780.1 |
| 4 | 기존 16행 강화 직접 X | 51 | 27 / 24 | 26 / 25 | 293.06 | 36.17 / 45.47 | 5.746 | 17313.9 / 747.9 |
| 5 | 64행 릿지 직접 X | 56 | 29 / 27 | 29 / 27 | 298.98 | 37.37 / 46.35 | 5.339 | 17314.0 / 748.0 |
| 6 | 64행 릿지 직접 Z | 55 | 25 / 30 | 28 / 27 | 295.42 | 37.09 / 45.06 | 5.371 | 17313.7 / 747.6 |
| 7 | 64행 릿지 내부 RTM | 51 | 26 / 25 | 30 / 21 | 296.28 | 37.07 / 46.07 | 5.810 | 17335.4 / 769.3 |
| 8 | 64행 릿지 강화 직접 X | 57 | 29 / 28 | 30 / 27 | 296.80 | 36.03 / 46.16 | 5.207 | 17314.0 / 747.9 |
| 9 | 64행 힌지 직접 X | 54 | 28 / 26 | 29 / 25 | 291.65 | 35.97 / 45.09 | 5.401 | 17313.9 / 747.8 |
| 10 | 64행 힌지 직접 Z | 55 | 26 / 29 | 28 / 27 | 294.53 | 36.45 / 45.19 | 5.355 | 17314.0 / 748.0 |
| 11 | 64행 힌지 내부 RTM | 50 | 26 / 24 | 29 / 21 | 296.76 | 37.49 / 44.49 | 5.935 | 17335.7 / 769.6 |
| 12 | 64행 힌지 강화 직접 X | 53 | 27 / 26 | 30 / 23 | 292.51 | 37.26 / 44.06 | 5.519 | 17313.9 / 747.8 |
| 13 | 힌지 RTM에서 r 제거 | 50 | 26 / 24 | 29 / 21 | 290.44 | 35.96 / 45.45 | 5.809 | 17342.1 / 776.1 |

- **같은 훈련 자료에서 학습 목표만 교체한 주 비교**는 11 대 7이다. 이미 충분히 확신하는 답의 수정 부담을 줄인 제곱 힌지 후보가 영어 불변 한 건을 잃고 더 고친 답은 없었다. 기존 16행 RTM과도 50개 동률이다. 기존 보고서 차이 r을 추론할 때 지워도 50개였다. 영어 불변 한 건을 더 맞히고 한 건을 잃었다.
- **같은 목표로 학습한 직접 계산**에서는 X가 54개, Z가 55개였다. X와 내부 RTM의 순차이는 한국어 네 건이었다. 최고 직접 경로 8은 동일한 두 출처의 특징 차이를 두 배로 키운 후 릿지로 보정한다. RTM이 이 경로의 오답 두 건을 맞혔지만 정답 아홉 건을 잃었다. 순차이 일곱 건 중 여섯 건이 한국어였다. 상황별로는 4곳 동률, 4곳 열세였다. 이 여덟 상황만으로 언어 전체의 차이라고 단정할 수 없다.
- **비용**은 단독 대비 총시간 +1.17%, 정답당 시간 −6.92%다. 최고 직접 경로와 비교하면 총시간 비율 0.99984에 역정답 수 비율 57/50을 곱해 정답당 시간 비율 1.13982가 나온다. 전체 피크 차이 +21.7MiB는 5% 제한 안이지만 시간은 한도를 넘었다. 현재 시간이라면 최소 55개가 필요하고, 50개를 유지한다면 총시간을 7.88% 이상 줄여야 한다. 배치를 하나씩 제외해도 비용 초과폭은 5.89∼19.79%였다. 직접 경로를 고정하거나 남은 배치에서 다시 골라도 통과는 각각 0/8이었다.
- 경로 1과 12는 정답 수·총시간·p95·전체 피크 네 항목 모두에서 후보보다 좋았다. 경로 8은 가장 많이 맞혔지만 후보보다 배치 p95가 길었다. 총시간은 토큰화 후 여덟 배치의 실행 시간 합이다. 각 배치는 같은 질문의 출처 두 개씩 네 쌍이다. 적재·토큰화·프로세스 생성·파일 저장은 제외했다. 여덟 배치의 p95는 가장 긴 두 값의 보간이다. 한 번의 측정으로 서비스의 단일 요청 지연을 추정할 수 없다.
- 전체 피크는 모든 계수를 적재한 부모에서 분기한 개별 자식의 최고 RSS 중 최댓값이다. 추가 피크는 각 자식의 실행 직전 RSS 대비 증가분 중 최댓값이다. 공유 페이지와 실행 중인 별도 GPU 서버의 영향이 있을 수 있다. 내부 쓰기 계수만의 메모리 크기와 구별한다.

### 오류 교정의 출처 변경과 복원

[출처별 진단](../research/results/rtm-dory2-cpu-mistake-db514a2a1/swap.json) · [단독 복귀 한계](../research/results/rtm-dory2-cpu-mistake-db514a2a1/revert.json) · [사후 언어별 차이](../research/results/rtm-dory2-cpu-mistake-db514a2a1/overlap.json) · [출처 선택의 재생](../research/results/rtm-dory2-sentinel-ce0b7ded4/mistake-scores.json) · [정정 및 철회 검산](../research/results/rtm-dory2-sentinel-ce0b7ded4/mistake-check.json)

상충 16쌍의 양쪽을 맞힌 수는 단독 8, 후보 RTM 10, 최고 직접 계산 13이었다. 불변 16쌍에서는 각각 10, 11, 13이었다. 후보는 단독의 오류를 서로 다른 네 상황에서 하나씩 고쳤다. 단독의 점수 차이 절댓값이 2 미만인 34개에서만 개선했다. 단독 정답을 잃지 않았으므로 정답을 미리 아는 선택기가 매번 단독과 후보 중에서 골라도 상한은 50개다.

앞서 봉인한 512쌍의 이력에서 61,440회 선택과 SQLite 조회 491,520건을 재생했다. 14개 경로 모두 수리 후 정상, 철회 후 오염 단계의 선택과 예측이 복원됐다. 검사와 대상의 오류율이 같고 복제율이 절반인 조건에서 오염된 32곳의 평균 정답은 단독 21.497, 후보 RTM 23.121, 최고 직접 계산 26.057이었다. RTM의 정상·오염·수리·철회 순서는 23.274 → 23.121 → 23.274 → 23.121이었다. 이는 고정한 언어 응답을 사용한 재생이다. 실행 중인 4B 모델의 내부 상태를 직접 되돌렸다는 증거로 사용할 수 없다.

### 같은 64행 계수를 사용한 첫 여덟 상황

[고정 계수 검증](#64행-계수-반복-검증-재현) · [첫 묶음 원본](../research/results/rtm-dory2-cpu-mistake-db514a2a1/replicate.json) · [사후 대조 코드](../research/evaluations/rtm_repair_memodaydory_overlap.py)

두 번째 시험에서도 계수를 동일하게 쓸 네 경로는 단독 46, 직접 X 54, 직접 Z 55, RTM 50이었다. RTM과 직접 X의 상황별 우세·동률·열세는 1·4·3이었다. 차이 −4건의 상황별 부호 교환 확률은 0.375, 재표집 95% 구간은 [−10, +1]이었다. 직접 Z에 대해서는 0·5·3, −5건, 0.25, [−11, −1]이었다. 두 결과는 같은 여덟 상황을 쓴다. 두 번째 시험의 봉인 및 검산이 끝나기 전에는 합산하지 않는다.

```sh
# 위의 주 판정, 반복 검증과 비용 검산을 마친 뒤 추가로 실행한다.
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
python -m unittest test_repair_memodaydory_overlap
python research/evaluations/rtm_repair_memodaydory_overlap.py "$mf" 73a8f62f74c30347a49ac205670ab95fc35dcbb9ffc880df4418ded5e6acb1f0
```

### 쓰기 한도 훈련의 17개 경로 시작

2026-12-24 20:19 KST에 기존 오류 교정 시험의 종료·원격 봉인·채점과 독립 검산을 마쳤다. GPU는 기존 서버에서 사용 중이었고 두 연구 잠금은 해제됐다. [기존에 고정한 17개 경로](#17개-경로의-재현-순서)의 입력과 계수를 다시 확인하고 빈 출력 폴더에서 CPU 실행을 한 번 시작했다. 워밍업 한 건과 첫 본 측정을 확인했다. 앞의 14개 경로 결과에 따라 입력·계수·실행 순서를 수정하지 않았다.

## 반복층 내부 쓰기의 산술 검증

[사전 명세](https://github.com/JDeun/relational-tool-memory/commit/772ba884fc9f3ee11fa95459f24783137867936a) · [벡터 전파](../research/evaluations/rtm_repair_memodaydory_delta.py) · [공통 구간 구현과 결합](../research/evaluations/rtm_repair_memodaydory_inner.py) · [전체 행렬을 쓰는 별도 구현](../research/evaluations/rtm_repair_memodaydory_deltacheck.py) · [무작위 소형 모델의 12개 결과](../research/results/rtm-dory2-inner-772ba884f/arithmetic.json)

**수정한 행렬 전체를 따로 보관하지 않고도 같은 위치에 개입할 수 있었다.** 하나의 GDP 갱신을 S′ = (I − βkkᵀ)S + βkvᵀ로 쓰면, 같은 입력에서 두 상태를 빼는 순간 마지막 항이 없어지고 차이만 왼쪽 행렬을 따라 이동한다. 토큰마다 첫 갱신 전에 감쇠를 한 번 적용한다. 기저 상태에 대한 랭크 1 변화가 그 층에서 랭크 1 이하로 유지되는 이유다. 현재 코드는 합성 검증을 위해 시퀀스의 읽기 차이도 생성하므로 전체 실행의 메모리 절감을 주장하지 않는다.

- 기존 소형 Dory의 고정 난수 가중치와 네 행을 사용했다. FP32·FP64, 반복 1·2회, GDP 묶음 크기 1·2·4의 12가지 조합에서 최종 은닉 상태의 최대 절대 오차가 각각 1.38×10⁻⁶, 1.12×10⁻¹⁵ 미만이었다. 모든 경우 실제 출력이 달라졌고, 개입 이전 위치는 원래 값과 정확히 같았다. 같은 입력을 개입 없이 다시 실행하면 원래 상태가 정확히 재현됐다. 저장된 세션 상태를 실시간으로 수정한 시험은 아니다.
- [국소 검산](../tests/test_repair_memodaydory_delta.py)은 순차·병렬과 미분을 비교한다. [층 연결 시험](../tests/test_repair_memodaydory_inner.py)은 반복을 늘려도 같은 근거를 한 번만 쓰는지, 공유 구간에서 상충하는 쓰기를 거부하는지 검사한다. [크기와 간섭 검사](../tests/test_repair_memodaydory_inner_cap.py)는 실제 행렬의 5% 이내인지 확인하고 반례도 만든다.
- **한 번 수직으로 쓰는 것만으로는 이웃 기억을 계속 보호할 수 없다.** u와 이웃 방향 b가 수직이어도 다음 갱신 뒤 내적은 −β(bᵀk)(kᵀu)다. k가 양쪽 방향과 모두 겹치면 이웃의 읽기까지 달라진다. 이 결과는 새 내부 쓰기의 수학·코드 검증이다. 채점한 14개 경로나 실행 중인 17개 경로에는 이 변경을 적용하지 않았다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest test_repair_memodaydory_delta test_repair_memodaydory_inner test_repair_memodaydory_inner_cap
python research/evaluations/rtm_repair_memodaydory_inner_replay.py
```

## 추가 실험 등록 · 뒤따르는 갱신이 이웃 기억을 바꿀 때

한 번의 수직 투영으로는 나중의 간섭까지 막을 수 없었다. 이번에는 **기저 상태를 건드리지 않고 새 근거가 만든 변화량만 매 갱신 뒤 이웃 방향에 수직으로 되돌리는 방식**을 시험한다. 이 연산은 새 도구 관측을 만들지 않는다. 검증 대상은 Dory의 GDP 한 헤드에 대한 합성 상태 실험이다. 4B 언어 모델의 정확도·비용이나 실제 외부 API 시험으로 해석하지 않는다.

- 두 릴레이 A, B의 과거 부호 ±1을 균등 교차한다. A만 확률 ¼로 바뀌고 B는 유지된다. A에 시험 신호를 한 번 보냈을 때 얻는 관측을 두 부호 모두 열거한다. 과거 신뢰도는 높음·낮음 두 종류로 균등하고, 그에 해당하는 관측 오류율은 1/16과 3/8이다. 현재 오류율이 과거와 같거나, 두 값 중 하나로 독립 추첨되거나, 반대로 바뀌는 세 환경을 따로 채점한다. 경로는 과거 부호·과거 신뢰도·현재의 신호 응답만 본다. 현재 오류율과 실제 변화는 채점에만 사용한다.
- 방향 a = (1,0), b = (r,√(1−r²)), r은 0, ½, ⅞이다. 과거 기억 S의 두 읽기 aᵀS와 bᵀS는 각각 (기존 부호 × h, 1)이다. h는 0.0125, 0.025, 0.0375다. 직교 키로 초기화하고 b와 a를 기록한다. 잘못된 부호를 고칠 때 요청하는 값의 첫 좌표는 관측 부호 × 0.05이고 두 번째는 0이다. 앞서 검산한 보수적 5% 한도를 적용한다. 새 근거를 쓸 기회는 a를 읽는 토큰에서 한 번이다. 이후 길이 0·1·4의 간섭을 준다. 각 단계는 0.98 감쇠, β = ½, 값 0, 키 각도 jπ/8 (j = 0…7)이다. 한 궤적에서는 같은 각도를 유지한다. 두 방향에 대한 최종 읽기의 첫 좌표가 양수이면 +1로 예측한다. 길이와 각도·기억 크기·방향 유사도는 균등 교차한다.
- 대조는 미수정, 과거 신뢰도와 무관하게 불일치 때 항상 쓰는 반복 투영, 신뢰도가 높고 불일치할 때만 쓰는 원래 방향·한 번 투영·반복 투영이다. 세 조건부 경로는 과거 오류율이 유지되면 A가 바뀌었을 사후확률이 절반을 넘을 때만 쓰는 규칙이다. 직접 대조는 이 규칙으로 A를 고치고 B는 그대로 유지하는 단순 판독과, 반복 투영의 변화를 최종 읽기에 직접 더하는 폐쇄형 계산이다. 반복 투영은 원래의 감쇠와 각 하위 갱신 뒤에 이웃 성분만 제거한다. 갱신이 없으면 한 번 투영과 같다.
- 관측의 모든 경우에 대해 예측과 점수를 먼저 고정하고 원격 확인 뒤 환경별 확률을 결합한다. 2,000개 이상의 조합은 독립 표본이 아니므로 유의확률을 내지 않는다. 환경별 A와 B 각각의 정답률, 동시 정답률, 썼을 때 이웃 읽기의 최대 변화, 지목한 채널의 효과, 철회 후 복원을 기록한다. 주 판정은 과거가 유지된 환경에서 한 번 투영보다 반복 투영의 동시 정답률이 높고 A의 정확도가 내려가지 않으며, B의 수정량은 모든 환경에서 10⁻⁹ 이하인지다. 별도 계산의 일치 한도도 10⁻⁹이다. 직접 대조보다 우수한지는 분리해 보고한다. 이 실험이 통과해도 4B에서의 유용성을 보장하지 않는다.

### 이웃을 계속 보호할 때의 정확도

**반복 투영은 이웃 B에 끼치는 영향을 없앴지만 수정 대상 A의 정확도를 떨어뜨려 주 기준을 통과하지 못했다.** 잠재 상태와 관측의 결합 확률을 정수로 합산했다. 3,456가지 입력은 가능한 경우의 수다. 아래 수치는 실제 언어 모델의 표본 정답률과 분리한 합성 릴레이의 기대 정답률이다.

[등록](https://github.com/JDeun/relational-tool-memory/commit/e93e0127305a346c7104b48074bfaea479a18747) · [예측](../research/evaluations/rtm_repair_memodaydory_relayedit.py) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/024014010d085ca70a018dfd5f5cc9f85f4dcbeb) · [입력과 예측 원본](../research/results/rtm-dory2-relayedit-e93e01273/relayedit.npz) · [행렬 재계산](../research/evaluations/rtm_repair_memodaydory_relaycheck.py) · [확률 합산](../research/evaluations/rtm_repair_memodaydory_relaygrade.py) · [판정과 검산](../research/results/rtm-dory2-relayedit-e93e01273/relayedit-check.json)

| 경로 | 신뢰도 유지 시 A / B / 동시 % | 무관할 때 동시 % | 반전 시 동시 % |
|---|---:|---:|---:|
| 미수정 | 71.875 / 93.056 / 66.667 | 66.667 | 66.667 |
| 불일치 시 무조건 반복 투영 | 74.023 / 93.056 / 68.707 | 68.707 | 68.707 |
| 과거가 신뢰할 만하면 원래 방향 | 79.991 / 90.289 / 71.913 | 66.004 | 60.095 |
| 같은 조건으로 한 번 투영 | 78.451 / 92.958 / 72.618 | 67.604 | 62.590 |
| 같은 조건으로 반복 투영 | 78.320 / 93.056 / 72.786 | 67.687 | 62.587 |
| 단순 직접 판독 | 84.375 / 100.000 / 84.375 | 76.563 | 68.750 |
| 반복 투영의 직접 계산 | 78.320 / 93.056 / 72.786 | 67.687 | 62.587 |

- **과거를 믿을 조건**이 맞으면 불일치 때 무조건 쓰는 방식보다 신뢰도를 거친 반복 투영의 동시 정답률이 4.08%p 높다. 반전되면 6.12%p 낮고, 미수정에도 뒤진다. 과거 신뢰도가 높을 때 새 관측을 믿는 규칙은 현재도 그 신뢰도가 유지되는지 확인할 수 없는 상황에서 손해를 낸다.
- 신뢰도 유지 시 한 번 투영에서 반복 투영으로 바꾸면 동시 정답률은 72.618%에서 72.786%로 오르지만 A는 78.451%에서 78.320%로 내려간다. 간섭 0회에는 A가 두 방식 모두 82.292%, 1회에는 80.013%와 80.339%, 4회에는 73.047%와 72.331%다. 쓰기를 한 경우 A의 평균 절대 읽기 변화는 0.02086에서 0.01962로 줄었다. B의 최대 변화는 0.01529에서 3.47×10⁻¹⁸ 이하로 줄었다. 원래 상태가 이미 B를 틀리게 만들었다면 보호만으로는 그 오류를 고치지 못한다.
- 이차원에서 b에 수직인 단위 벡터를 p라 하면 한 단계 뒤 남는 성분은 0.98 × (1 − ½(kᵀp)²)배다. 이 배수를 직접 거듭제곱한 대조와 내부 쓰기의 출력 차이는 최대 1.39×10⁻¹⁷이고 이진 답은 모두 일치했다. 단순 직접 판독은 별도로 기억한 과거 부호를 사용해 B를 항상 보존했고, 세 환경 모두 내부 방식보다 동시 정답률이 높았다. 이 대조가 쓰는 과거 부호는 모든 경로에 동일하게 주었다.
- 직접 행렬 갱신과의 최대 점수 오차는 4.17×10⁻¹⁷ 이하였다. 철회 시 원상 복원 오차는 0이었다. 이웃 변경을 줄이는 연산의 구현은 검증됐지만, 같은 정보의 직접 계산을 능가한다는 증거는 얻지 못했다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_relayedit test_repair_memodaydory_relaycheck test_repair_memodaydory_relaygrade
temp=$(mktemp -d)
python "${d}_relayedit.py" freeze "$temp"
# 두 원본을 먼저 원격에 고정하고 확인한다.
relay_sha256=$(shasum -a 256 "$temp/relayedit.json" | cut -d " " -f 1)
python "${d}_relayedit.py" verify "$temp" "$relay_sha256" > "$temp/relayedit-check.json"
```

## 추가 등록 · 실제 Dory의 반복층에서 근거를 한 번 쓰고 보존하기

[오류 교정 시험](#오류-교정-14개-경로의-실제-비교-결과)에서는 명시적인 보고서 차이를 넣어도 정답 수가 늘지 않았다. [두 릴레이 모의시험](#이웃을-계속-보호할-때의-정확도)에서는 뒤따르는 키 갱신이 수정 대상에 대한 효과까지 줄였다. 새 후보에서는 **선택한 보고서의 값과 이웃 보고서 값의 차이를 기억하고, 다음 토큰에서 Dory의 시간 감쇠만 적용한다.** 단어가 추가되는 것을 반증으로 보지는 않는다. 근거를 바꾸거나 철회할 때는 원래 입력에서 해당 출처 조건으로 다시 계산한다.

- 기존에 고정한 14개·17개 시험의 코드, 입력, 채점, 계수 및 실행 우선순위는 바꾸지 않는다. 별도의 한영 도구 상황 여덟 개, 질문 두 개, 출처 두 개로 새 64행을 구성한다. 질문과 보고서는 두 시험 및 오류 교정 훈련에서 재사용하지 않는다. 시험 배정은 이전과 같은 균형 배정기와 난수 977301을 사용한다. 각 배치의 경로 순서는 난수 977302로 정한다. 배정기·정답표·원문 조합은 로컬에 남겨 두고, 표시할 질문과 보고서만 원격에 보낸다.
- Dory2.0 4B의 반복 블록에 속한 첫 GDP 층, 반복 1회, CPU FP32 스레드 6개, 공통 구간 계산과 GDP 묶음 크기 2를 유지한다. 두 보고서 뒤에 어느 보고서를 지목했는지 처음 달라지는 토큰을 한 번의 쓰기 위치로 한다. 보고서 끝 두 곳의 마지막 하위 갱신 키와 값은 그 층의 합성곱과 SiLU를 지난 뒤 읽는다. 선택한 키 방향을 그대로 쓰거나 이웃 키에 수직 투영한 뒤 정규화한다. 값은 선택한 값에서 다른 값을 뺀 방향이며 길이는 차이 길이와 보수적 5% 한도 중 작은 값이다. 시퀀스별로 같은 근거를 거듭 쓰지 않는다.
- 기저 상태는 기존 GDP 갱신을 모두 수행한다. **보존** 조건에서는 변화량만 별도 랭크 1로 유지하고, 매 시점에 감쇠의 누적 곱을 곱해 그 시점의 질의로 읽는다. 이는 이웃을 계속 보호하면서 이후 키의 간섭을 막는 변경이다. 상태 변화량을 매 토큰 재투영하는 기존 조건도 측정한다. 보존 조건에서 마지막 토큰에만 같은 읽기 차이를 더하는 대조는 중간 토큰을 통한 효과를 구별한다. 이 대조도 모델 안에 개입하므로 독립적인 최종 점수 직접 계산과 구분한다.
- 경로 번호는 0 단독, 1·2·3 기존 64행 릿지 직접 X·Z·강화 X, 4 기존 릿지 RTM, 5 새 키 원래 방향, 6 한 번 보호, 7 반복 보호, 8 마지막 읽기만 보존, 9 전체 보존, 10 값의 부호를 바꾼 보존, 11 전체 보존과 기존 강화 X 점수 보정의 합이다. 5∼10은 새로 학습하지 않는다. 기존 계수는 오류 교정 때 고정한 동일 파일을 사용한다. 11은 기존 직접 계산에 새로운 내부 변화가 더하는 효과를 보기 위한 별도 대조다. 단독·직접·내부가 동일한 언어 정보와 모델 반복 예산을 사용한다.
- 주 비교 9가 7보다 두 건 이상 더 맞히고 상충과 불변 어느 쪽에서도 감소하지 않아야 한다. 9가 8과 10을 각각 넘고 단독과 기존 RTM, 세 직접 대조보다 더 맞혀야 우위 후보로 둔다. 직접 대조 중 정답 수, 총시간, 번호 순으로 가장 좋은 경로 대비 정답당 시간과 전체 피크 모두 1.05배 이내여야 한다. 11과 3의 차이는 탐색적이다. 결과를 보고 11을 주 후보로 바꾸지 않는다.
- 입력·계수를 먼저 원격 고정한다. 워밍업 1건 후 96개 배치를 한 번씩 측정해 원본을 원격 봉인한 뒤 채점한다. 총·배치·정답당 시간, 전체와 추가 메모리, 출처별 정정·철회 재생, 지목 방향별 정답과 고침·손상을 확인한다. 보존과 마지막 읽기의 최종 GDP 읽기 차이가 수치 허용오차 안에서 일치하는지, 쓰기 크기와 활성 위치를 확인한다. 17개 경로의 완료·봉인·검산 이후 GPU가 비면 기존 R9752를 우선한다. 새 CPU 실측은 준비와 독립 검산이 끝나고 연구 장치가 비었을 때만 실행한다.

### 반복층 기억 보존 12개 경로의 재현 순서

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/b6ba311459f4c6fddc2482c764a578dbab6c7edd) · [계수·입력과 구현 고정](https://github.com/JDeun/relational-tool-memory/commit/38f53d0ce48d398c1032389f409ed139ec1aa27a) · [새 문항](../research/evaluations/rtm_repair_memodaydory_pulse_cases.py) · [층 내부 개입](../research/evaluations/rtm_repair_memodaydory_pulse_model.py) · [실행기](../research/evaluations/rtm_repair_memodaydory_pulse_run.py) · [집계](../research/evaluations/rtm_repair_memodaydory_pulse_score.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_pulse_check.py)

2026-12-24 20:35 KST에 GB10의 전용 `pulse-b6ba31145` 폴더에 실행 파일·표시 문장과 해시를 전송하고 기존 오류 교정 계수를 서버 안에서 복사해 대조했다. 이 시점에는 17개 경로 실측이 진행 중이라 새 폴더의 `out/`은 비어 있고 12개 경로는 미실행 상태였다. 체크포인트 설정과 토크나이저만 읽어 확인한 첫 반복 GDP 층은 0부터 세어 14번이며 키 헤드 8개, 값 헤드 96개다. 32쌍 모두 보고서를 지목하는 어절에서 두 입력이 처음 달라졌다. 이 확인 과정에서는 모델 가중치를 읽지 않았다.

#### 1. 표시할 입력과 실측 코드

[표시 문장](../research/results/rtm-dory2-cpu-pulse-b6ba31145/questions.npz)의 SHA-256은 `905c9a4cc2ca67ce9d401033726b9cc49a64912ea871213d8a1866ce9b251914`이다. [기존 계수](../research/results/rtm-dory2-cpu-mistake-db514a2a1/weights.npz)는 `cf66916ca18f64298945f37ba0417218bdae93ba27481b6a1f8a4ad677e4d227`이다. 두 언어의 문장 96개는 훈련과 앞선 두 질문·공통 상태·오류 교정·쓰기 한도 시험에서 사용한 문장과 겹치지 않았다. API·라이브러리·MCP 도구·프레임워크 등이 반환한 내용을 가정한 서술형 문항이며 해당 서비스 자체를 호출한 결과가 아니다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_pulse_model test_repair_memodaydory_pulse_run \
  test_repair_memodaydory_pulse_check test_repair_memodaydory_pulse_score
temp=$(mktemp -d)
python "${d}_pulse_prepare.py" "$temp"
pp=research/results/rtm-dory2-cpu-pulse-b6ba31145
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
work=$(mktemp -d)
export COPYFILE_DISABLE=1
cp "$pp/questions.npz" "$mf/weights.npz" "$work/"
tar --no-xattrs -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,compact,mistake_run,delta,inner,pulse_model,pulse_run}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
(cd "$work" && shasum -a 256 code.tgz questions.npz weights.npz > files.sha256)
cmp "$temp/questions.npz" "$pp/questions.npz"
```

코드 묶음·표시 입력·계수·해시 목록 네 파일만 새 실행 폴더에 놓는다. 사용한 코드 묶음의 SHA-256은 `e782a7c4ca57e9e6f1571abba81dbf0532f08c249a651b832aff9f630c306a25`이다. 묶음을 다시 만들면 파일 시각 등으로 압축 파일의 해시가 달라질 수 있다. 원래 실행 폴더는 덮어쓰지 않는다. 새로 준비할 때는 `sha256sum -c files.sha256`으로 확인하고 `tar -xzf code.tgz` 후 빈 `out`을 만든다.

#### 2. 선행 실측을 마친 뒤 GB10에서 한 번 실행

이전 17개 경로의 프로세스 종료와 두 통합 원본의 원격 봉인, 주 판정·복원·반복 비교 및 비용 검산이 모두 끝나야 한다. GPU를 사용할 수 있으면 R9752가 먼저다. 다른 서버가 GPU를 사용하고 별도 연구가 없을 때 아래 명령을 GB10에서 실행한다. CPU 측정 중에는 다른 연구용 모델을 시작하지 않는다.

```sh
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/pulse-b6ba31145"
sha256sum -c files.sha256
test ! -e lock.pid
test ! -e compute.log
test -z "$(ls -A out)"
prior=../boundwrite-f154c418f
test -s "$prior/out/boundwrite.json"
test -s "$prior/out/boundwrite.npz"
test "$(find "$prior/out" -name "batch-*.npz" -size +0c | wc -l)" -eq 136
if ps -p "$(cat "$prior/lock.pid")" >/dev/null; then exit 1; fi
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" -c "from pathlib import Path; from rtm_repair_memodaydory_core import HASHES,hashlib; base=Path('../checkpoint'); assert all(hashlib.file_digest((base/name).open('rb'),'sha256').hexdigest()==digest for name,digest in HASHES.items())"
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nohup flock -n ../cpu.lock nice -n 12 "$HOME/llm/eval-venv/bin/python" -u "$PYTHONPATH/rtm_repair_memodaydory_pulse_run.py" "$PWD/../checkpoint" "$PWD/out" > compute.log 2>&1 < /dev/null &
echo $! > lock.pid
```

#### 3. 예측 원격 봉인 후 검산

출처 간 차이를 이용한 [보조 예측의 원격 봉인과 검산 순서](#출처-간-차이에-따른-보조-시험의-재현-순서)를 아래 두 원본의 원격 확인과 첫 채점 사이에 적용한다.

워밍업 한 건, 본 측정 96건, 프로세스 종료와 잠금 해제를 확인한다. GB10의 `out/pulse.json`과 `out/pulse.npz`를 로컬의 `$pp`에 함께 회수한다. 양쪽 SHA-256, 실행 등록과 표시 문장·계수·원본 해시를 대조하고 연구 브랜치에 통합 원본 두 개를 먼저 푸시한다. 원격 브랜치의 커밋을 확인한 뒤에만 진행한다.

```sh
pp=research/results/rtm-dory2-cpu-pulse-b6ba31145
pulse_sha256=$(shasum -a 256 "$pp/pulse.json" | cut -d " " -f 1)
python ${d}_pulse_score.py score "$pp" "$pulse_sha256" > "$pp/scores.json"
python ${d}_pulse_score.py verify "$pp" "$pulse_sha256" > "$pp/check.json"
python ${d}_pulse_score.py detail "$pp" "$pulse_sha256" > "$pp/detail.json"
```

8·9번 경로에서 끝 토큰의 GDP 읽기 변화 벡터를 성분별 절대 허용오차 10⁻⁶, 상대 허용오차 10⁻⁵로 비교한다. 크기만 같고 부호가 다른 경우도 거부한다. 9와 11의 점수 차이는 0과 3의 차이와 일치해야 한다. 새 경로의 진단용 벡터 저장과 크기 계산 시간은 원래 실행 시간에 포함하고, 해당 진단 구간을 `trace_ns`로 따로 기록한다. 측정된 비용에는 활성값 확인과 기록을 위한 메모리도 포함된다.

소형 텐서에서 12개 경로와 전체 행렬 재계산, 시간·메모리 경계값, 한 번의 워밍업과 96회 실행을 모사한 검사를 통과했다. 가상 점수로 기존에 봉인된 출처 선택을 결합해 정정과 철회 검산도 확인했다. 이 절의 준비 기록에는 새 4B 실측 결과가 없다.

## 추가 등록 · 바뀐 상태에 과거의 증거가 남아 있을 때

[이웃을 계속 보호한 실험](#이웃을-계속-보호할-때의-정확도)에서 수정한 방향이 약해졌고, 기저 상태 자체가 B를 잘못 읽으면 오답까지 보존됐다. 이번에는 **제일 최근의 근거로 A의 부호를 정한 뒤 읽기 직전에 A와 B가 함께 원하는 부호를 갖는 가장 작은 내부 수정**을 시험한다. 또 상태가 바뀌었다는 신호가 있을 때 과거 정보 중 무엇을 남겨야 할지 분리한다. 이 실험은 [원래 개념](concept-freeze-v0.3.md#3-지식과-불확실성의-경계)의 관측과 가설 구분, 시간적 유효 범위와 정정을 다룬다. 합성 GDP 한 헤드의 유한 확률 실험이며 실제 Dory 4B 실측과 분리한다. 진행 중인 17개와 준비된 12개 경로에는 적용하지 않는다.

### 합성 릴레이의 유효 기간과 여덟 관측

1. 두 릴레이 과거 부호, 과거 검사 신뢰도(높음·낮음), 두 A 검사 사이의 재설정 여부는 독립 균등이다. 첫 A는 과거와 ¾ 확률로 같다. 재설정이 일어나면 새 A를 과거에 대해 같은 확률로 독립 추첨한다. 재설정이 없으면 첫 A가 유지된다. B는 바뀌지 않는다. 실제 초기·최종 A와 현재 신뢰도는 판정에만 쓴다.
2. 예산은 A에 신호를 보낸 두 응답과 정답을 아는 별도 제어 신호 여섯 응답이다. 모두 같은 검사기를 거친다. 현재 검사기가 좋은 상태면 신호를 정확히 보고할 확률은 15/16, 나쁘면 10/16이다. 이 상태는 여덟 번에 걸쳐 고정이고 주어진 상태와 실제 부호에서 잡음은 독립이다. 현재 신뢰도는 과거와 동일·독립 균등·반대인 세 환경을 분리한다. 재설정 표시는 각 응답의 세대가 같은지 나타내는 공통 메타데이터로 추가 조회가 아니다.
3. 과거 신뢰도와 재설정 표시, 두 응답의 과거 A 대비 부호, 여섯 제어 신호 중 맞은 수의 조합 112개를 모두 예측한다. A의 부호는 과거 유지, 재설정을 무시한 완만한 사전확률, 과거를 확신, 현재만 사용, 완만한 사전확률의 다섯 방식으로 정한다. 뒤 네 방식은 가정한 검사기 신뢰도와 첫 A를 주변화해 최종 A의 사후확률이 더 큰 부호를 쓰고 동률이면 과거 A를 유지한다. 좋은 검사기 사전확률은 과거 신뢰도가 높을 때·낮을 때 각각 확신은 1·0, 현재만은 ½·½, 완만한 조건은 ¾·¼이다. 재설정을 반영하면 첫 응답이 검사기 추정에만 기여할 수 있다. 재설정 표시에 오류를 주고 정정 후 다시 철회할 때 처음과 오염 단계가 각각 복원되는지도 확인한다.

### 기억을 읽기 전에 두 부호를 함께 수정하는 시험

- [앞선 합성 릴레이](#추가-실험-등록--뒤따르는-갱신이-이웃-기억을-바꿀-때)의 FP64 초기화·감쇠·키·기저 행렬을 유지한다. 두 과거 부호, 원하는 A의 절대 부호, 유사도 3개, 크기 3개, 간섭 횟수 0·1·4, 각도 8개를 균등 교차한 1,728행이다. 원하는 부호는 다섯 방식의 결정으로 선택한다. 숨겨진 정답으로 선택하지 않는다. 같은 관측과 같은 기저 상태를 공유한다.
- 경로는 미수정, 매 단계 반복 투영, 시간 감쇠만 남기는 보존, 읽기 직전 B 보호, 읽기 직전 동시 수정, 원하는 A와 과거 B를 쓰는 직접 판독 순이다. 앞의 두 즉시 수정은 원하는 A가 과거 A와 다를 때만 0.05를 B에 수직인 방향으로 쓴다. 두 지연 수정은 마지막 간섭 직후의 기저 상태 S를 기준으로 첫 열에만 벡터 z를 더한다. 한도 C는 0.05 × 0.98ⁿ과 0.05 × ‖S‖F 중 작은 값이다. 읽기 직전 B 보호는 현재 A의 부호가 원하는 부호와 다를 때만 그쪽으로 B에 수직인 단위 방향에 C를 곱해 더한다.
- 동시 수정은 a, b를 기존 두 단위 주소, d를 원하는 A 부호, e를 과거 B 부호로 두고 d aᵀ(S₁+z)와 e bᵀ(S₁+z)가 모두 0.0005 이상인 최소 노름 벡터를 구한다. 두 경계가 모두 비활성이거나 한 개 또는 둘 다 활성인 경우를 검사한다. 최소 노름이 C + 10⁻¹²보다 크면 읽기 직전 B 보호로 돌아간다. 두 주소는 마지막 간섭 뒤 이미 주어진 방향이다. 최종 읽기는 기존 정규화와 √2로 나눈 뒤 양수면 +1로 분류한다. 직접 판독에는 같은 상태 결정과 B를 준다. 실측 비용의 등가는 가정하지 않는다.
- 먼저 입력과 모든 부호 결정, 점수, 실제 수정량과 복원값을 원격에 봉인한다. 독립 구현으로 행렬 전체, 제약식 및 부호 결정과 정정·철회를 검산한 뒤에만 환경별 정확도를 구한다. 제약과 읽기 절대 오차 한도는 10⁻⁹이다. 유한 분포의 정확한 확률을 합산하며 조합 수를 독립 표본으로 세지 않는다.
- **주 판정**은 완만한 사전확률에서 동시 수정이 세 환경 각각 보존과 읽기 직전 B 보호보다 두 부호 동시 정답률을 엄격히 높이고, 각 비교에서 A·B 개별 정답률도 낮추지 않는지다. 직접 판독보다 우수한지는 별도로 기록한다. **과거 신뢰의 판정**은 같은 동시 수정에서 재설정 반영이 이를 무시할 때보다 재설정 구간에서 개선되고 나머지 구간은 동등한지, 완만한 사전확률이 과거 확신 및 현재만 사용보다 세 환경의 최저 동시 정답률을 높이는지다. 세 조건을 구분해 보고한다. 정정·철회의 결정 및 예측 복원과 수정 제거 시 기저 복원은 필수다.

### 재설정과 읽기 직전 동시 수정의 결과

**두 기억을 함께 수정하는 방식은 내부 비교 기준을 통과했다. 다만 같은 정보로 부호를 직접 고르는 쪽이 여전히 더 정확했다.** 아래 수치는 제어 신호 여섯 번과 대상 검사 두 번을 가정한 합성 릴레이의 기대 정답률이다. 실제 4B 모델의 언어 성능이나 GB10 실행 시간이 아니다.

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/f41c8a0ddba58caddba73eddc42aa866d968ce21) · [입력과 예측 봉인](https://github.com/JDeun/relational-tool-memory/commit/cbb4fa991bf5d6725257540eeb1eacb00b3f761b) · [예측 원본](../research/results/rtm-dory2-epoch-f41c8a0dd/epoch.npz) · [구현](../research/evaluations/rtm_repair_memodaydory_epoch.py) · [전체 판정](../research/results/rtm-dory2-epoch-f41c8a0dd/epoch-check.json) · [확률 집계](../research/evaluations/rtm_repair_memodaydory_epochgrade.py) · [오류 경로별 검산](../research/evaluations/rtm_repair_memodaydory_epochproof.py)

| 완만한 사전확률을 쓴 경로 | 유지 시 A / B / 동시 정답률 % | 무관 시 동시 % | 반전 시 동시 % |
|---|---:|---:|---:|
| 미수정 | 71.875 / 93.056 / 66.667 | 66.667 | 66.667 |
| 반복 투영 | 78.455 / 93.056 / 72.915 | 72.257 | 71.599 |
| 시간 감쇠만 보존 | 79.386 / 93.056 / 73.757 | 73.010 | 72.264 |
| 읽기 직전 B 보호 | 81.982 / 93.056 / 76.374 | 75.633 | 74.891 |
| 읽기 직전 동시 수정 | 83.631 / 99.316 / 83.240 | 82.294 | 81.347 |
| 같은 결정의 직접 판독 | 84.572 / 100.000 / 84.572 | 83.564 | 82.556 |

- 동시 수정은 B 보호 대비 두 답을 모두 맞힐 확률을 세 환경에서 각각 6.865·6.661·6.457%p 높였다. A와 B 각각의 정확도도 모두 올랐다. 직접 판독보다 1.332·1.270·1.209%p 낮았다.
- 1,728개 배치 조건 중 1,660개는 두 부호의 요구 여유 0.0005를 쓰기 한도 안에서 함께 달성했다. 나머지 68개는 B 보호로 돌아갔다. 이 개수는 기하 조건과 원하는 부호를 균등 교차한 것으로, 실제로 후퇴할 확률은 각 신뢰도와 응답 분포에 따라 달라진다. B가 바뀌지 않는 환경에서 과거 B를 그대로 정답으로 쓸 수 있다는 가정도 중요하다.

| 동시 수정에 사용할 A 결정 | 유지 시 동시 % | 무관 시 동시 % | 반전 시 동시 % | 재설정이 있을 때만 유지 / 무관 / 반전 % |
|---|---:|---:|---:|---:|
| 과거 A 그대로 | 74.421 | 74.421 | 74.421 | 74.421 / 74.421 / 74.421 |
| 재설정 무시 | 79.744 | 79.535 | 79.326 | 75.293 / 74.951 / 74.609 |
| 과거 신뢰도 확신 | 83.763 | 77.488 | 71.213 | 83.069 / 75.754 / 68.439 |
| 현재 검사만으로 신뢰도 추정 | 82.578 | 82.578 | 82.578 | 81.001 / 81.001 / 81.001 |
| 완만한 사전확률 | 83.240 | 82.294 | 81.347 | 82.285 / 80.469 / 78.652 |

- **재설정 여부를 구별하면 도움이 됐다.** 재설정이 있을 때 이전 응답을 새 상태의 직접 증거에서 제외해 세 환경에서 모두 개선했다. 재설정이 없으면 같은 사전확률을 사용한 두 방식은 동률이었다. 검사기 자체는 공통이므로 첫 응답이 검사기 신뢰도 추정에는 여전히 쓰인다.
- **과거 경험에 항상 조금씩 가중치를 주는 규칙은 최악의 경우를 막지 못했다.** 최저 동시 정답률은 과거 신뢰도를 확신할 때 71.213%, 완만하게 반영하면 81.347%, 현재의 검사로만 신뢰도를 추정하면 82.578%였다. 현재 검사만 쓰는 조건도 과거 A·B 부호 자체는 가지고 있다.
- 독립 환경에서 재설정 표시를 반대로 바꾼 후 고치고 다시 철회한 동시 정답률은 82.294 → 77.710 → 82.294 → 77.710%였다. 네 단계의 부호 결정과 두 읽기의 예측을 모두 재생했다. 기존 수정을 제거한 기저 읽기 오차는 2.1×10⁻¹⁷ 이하였다.
- [상태 검산](../research/evaluations/rtm_repair_memodaydory_epochcheck.py)은 전체 행렬과 쌍대 문제를 쓰고 [결정 검산](../research/evaluations/rtm_repair_memodaydory_epochpolicy.py)은 정수로 모든 잠재 부호를 합산했다. 점수 오차는 4.2×10⁻¹⁷ 이하였다. 제어 응답 개수로 묶은 집계와 256가지 오류 패턴을 별개로 합산한 검산에서 540개 조건별 분수가 모두 같았다. 상태·결정·확률 및 변조 검사 18개를 통과했다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_epoch test_repair_memodaydory_epochcheck \
  test_repair_memodaydory_epochpolicy test_repair_memodaydory_epochgrade test_repair_memodaydory_epochproof
ep=research/results/rtm-dory2-epoch-f41c8a0dd
temp=$(mktemp -d)
python "${d}_epoch.py" freeze "$temp"
cmp "$temp/epoch.npz" "$ep/epoch.npz"
python "${d}_epoch.py" verify "$temp" 808599dfea5904cf45d0e1d4fd0ddc45460b9509b8d82d5410f5f27962cd720b > "$temp/epoch-check.json"
cmp "$temp/epoch-check.json" "$ep/epoch-check.json"
```

## 추가 등록 · 두 부호를 동시에 맞힐 수 있는 한도

[동시 수정의 첫 시험](#재설정과-읽기-직전-동시-수정의-결과)에서 68가지 기하 조건은 정해 둔 여유를 만족하지 못했다. **여유를 줄이거나 다른 방향으로 고쳐도 남는 손실**을 계산한다. 같은 합성 자료의 사후 한계 분석이다. 보지 않은 언어 문항에 대한 예측이나 별도 4B 모델 측정으로 세지 않는다.

1. 과거 두 부호, 동일한 여덟 신호, 재설정 표시, 신뢰도 유지·독립·반전 세 환경을 그대로 둔다. 앞서 봉인한 1,728행에서 FP64로 계산한 기저 상태 S, 주소 a와 b, 한도 C, 간섭에 의한 전이 행렬 T를 고정한다. 이 숫자들을 유리수로 읽은 모형만 정확하게 검산한다. 읽기에 첫 열만 쓰므로 임의 행렬 수정을 허용해도 첫 열 밖의 쓰기는 이 문제의 두 답에 기여하지 못한다.
2. 읽기 직전에 한 번 수정할 때 S₁ + z, ‖z‖ ≤ C의 두 부호가 원하는 A와 기존 B일 수 있는지 계산한다. C는 기존과 같이 0.05 × 0.98ⁿ과 0.05 × ‖S‖F 중 작은 값이다. 별도 상한은 첫 간섭 전에 한 번 수정하고 **나중에 나타날 간섭의 방향과 길이를 이미 안다**고 허용해 S₁ + Tz, ‖z‖ ≤ 0.05를 검사한다. 이는 실제 시점에 알 수 없는 정보를 주는 낙관적 대조다. 두 시점 중 자유롭게 한 곳을 고르는 완화도 함께 구한다. 둘을 동시에 사용하는 쓰기는 허용하지 않는다.
3. 희망 부호 두 개를 각각 해당 주소에 곱해 반평면 두 개를 얻는다. 양쪽 여유가 모두 양수인 한도 내 예시로 가능함을 보이고, 여유를 0으로 완화해도 필요한 최소 노름이 한도를 엄격히 넘는 경우에만 불가능 판정을 내린다. 등호 등으로 어느 쪽도 확인할 수 없으면 검산을 중단한다. 작성한 벡터는 유한한 차원에서의 증명용이다.
4. 이전 신뢰도를 모르는 현재 검사 기준의 A 결정과 그 반대 부호 중, B를 유지하면서 가능한 쪽을 고른다. 둘 다 가능하면 현재 검사 결정을 우선하고 둘 다 불가능하면 변경하지 않는다. 세 조건의 실제 벡터·예측과 정정 및 철회의 결과를 먼저 원격에 봉인한다. 이후 독립 환경의 각 관측에서 가능한 부호 중 확률이 큰 것의 질량을 합쳐 상한을 구한다. 같은 관측을 쓰는 직접 판독도 함께 평가한다. 독립 환경의 분포가 유지와 반전의 절반씩이고, 과거 신뢰도 표시에 의존하지 않는 정책이면 세 환경에서 같은 값을 얻으므로 이 상한을 달성하면 세 환경의 최저 성능을 최대화한 것이다. 과거 A와 B 부호를 가릴 필요는 없다.
5. 주 질문은 **읽기 직전 수정의 최선이 직접 판독의 최선에 도달하는가**이다. 한 번의 수정 시점을 자유롭게 고르는 완화도 별도 판정한다. 최초 여유 0.0005를 적용한 현재 검사 경로에서 최악의 동시 정답률이 얼마나 회복되는지, 같은 최적 부호를 모든 조합에서 쓰기 위해 각 시점의 한도가 최소 몇 배여야 하는지를 함께 계산한다. 이 한도 비교는 기하 진단이며 실제 모델의 한도 변경은 없다. 기존 실험의 실행·평가 순서와 사전 기준은 유지한다.

### 두 부호의 최소 수정량과 최악의 환경에서의 상한

**이 두 릴레이를 하나의 고정된 2차원 상태에 쓰는 조건에서는 방향을 최적으로 바꿔도 같은 정보의 직접 판독에 도달하지 못한다.** 뒤에 올 간섭을 미리 알려 주고 두 시점 중 더 유리한 곳을 고르게 해도 차이가 남았다. 실제 언어 모델 전체, 여러 기억 슬롯 또는 다른 읽기 방식에 대한 상한은 아니다.

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/5e630f5baf6dcdc49a168e80fc382864746ae32f) · [예측과 수정 벡터 봉인](https://github.com/JDeun/relational-tool-memory/commit/2bfa8e85bfcab04845e180f727af640362011fad) · [구현](../research/evaluations/rtm_repair_memodaydory_cone.py) · [고정한 행렬과 예측](../research/results/rtm-dory2-cone-5e630f5ba/cone.npz) · [유리수 검산](../research/evaluations/rtm_repair_memodaydory_conecheck.py) · [상한 검산](../research/evaluations/rtm_repair_memodaydory_coneproof.py) · [결과](../research/results/rtm-dory2-cone-5e630f5ba/cone-check.json)

| 허용한 한 번의 수정 | 원하는 두 부호에 도달하지 못하는 경우 / 1,728 | 최악의 환경에서 달성 가능한 최고 동시 정답률 | 모든 부호 조합을 위한 한도 배수의 하한 |
|---|---:|---:|---:|
| 읽기 직전 | 68 | 82.6428% | 7.276배 |
| 나중의 키를 알고 간섭 전에 수정 | 54 | 82.3649% | 2.875배 |
| 나중의 키를 알고 두 시점 중 한 곳을 선택 | 42 | 82.9100% | 2.875배 |
| 직접 판독 | 0 | 83.8793% | 해당 없음 |

- **판정 근거**는 도달 가능한 두 부호의 집합이다. 저장한 FP64 행렬의 각 원소를 유리수로 변환해, 가능한 경우 양쪽 여유가 엄격하게 양수인 한도 내 벡터를 검산했다. 불가능한 경우에는 여유를 0으로 낮춘 두 반평면까지의 제곱 거리가 한도의 제곱보다 큼을 확인했다. [계산 코드](../research/evaluations/rtm_repair_memodaydory_conegrade.py)는 각 경우의 최소 노름과 한도 비율 중 최댓값을 구한다. 마지막 열은 특정 최악 조건까지 모두 만족하기 위한 수학적 하한이다. 실측 모델의 한도를 늘리자는 권고가 아니다.
- **세 환경에 대한 최저 성능의 상한**은 독립 환경에서만 최적인 정책의 기댓값을 넘을 수 없다. B는 그대로이고 각 기하 조건은 실제 A와 독립이다. 따라서 가능한 A 부호에 대응하는 두 확률 질량 중 더 큰 값을 취하면 된다. 둘 다 불가능하면 0이다. 이 선택은 과거 신뢰도 표시에 의존하지 않아 세 환경에서 모두 그 상한을 달성했다. [직전 시험](#재설정과-읽기-직전-동시-수정의-결과)의 정수 계산과 별도로 112가지 관측에서 최적성을 확인했다. 불가능한 기하 조건의 수가 적어도 그 조건에서 많이 요구되는 답을 놓치면 기대 정확도가 더 낮을 수 있다.
- **방향 변경의 한계**가 분명했다. 여유 0.0005를 제거해도 읽기 직전의 68경우는 모두 남았다. 실패 시 반대 부호의 가능성도 따져 82.5778%에서 82.6428%로 0.0651%p 회복했다. 직접 판독과의 차이는 1.2364%p이고, 미래를 알려 주고 시점까지 선택하게 해도 0.9692%p다. 다음에는 같은 두 주소를 두고 방향을 재조정하는 대신 읽기에 사용할 기억의 표현을 바꿀 근거가 있다.
- 재설정 표시 정정과 철회에서 읽기 직전 수정은 82.6428 → 78.2144 → 82.6428 → 78.2144%였다. 세 환경과 네 경로에서 각각 복원됐다. 재계산한 기저 상태의 최대 절대 오차는 4.45×10⁻¹⁶ 미만이었다. 재현과 변조 검사 15개를 통과했다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_cone test_repair_memodaydory_conecheck \
  test_repair_memodaydory_coneproof test_repair_memodaydory_conegrade
cg=research/results/rtm-dory2-cone-5e630f5ba
temp=$(mktemp -d)
python "${d}_cone.py" freeze "$temp"
cmp "$temp/cone.npz" "$cg/cone.npz"
python "${d}_cone.py" verify "$temp" 2b1182de07fec6550d43ffd4da3d7cd8f5c72f17622b94445542caa77bc232bd > "$temp/cone-check.json"
cmp "$temp/cone-check.json" "$cg/cone-check.json"
```

## 추가 등록 · 같은 크기의 기억에서 두 주소를 분리하는 경우

[고정한 두 주소의 쓰기 한도](#두-부호의-최소-수정량과-최악의-환경에서의-상한)에서 정답까지 갈 수 없는 기하가 있었다. 이번에는 이미 있는 두 주소를 가장 가까운 직교 쌍으로 바꿔 두 기억이 서로 덜 간섭하도록 한다. **개별 기록을 처음 저장할 때부터 이 주소 쌍을 쓸 수 있어야 한다.** 기존 상태의 읽기만 갑자기 바꾸는 경우와 같지 않다. 새 합성 기하를 사용하고 여덟 관측과 과거·현재 신뢰도 환경은 [재설정 시험](#합성-릴레이의-유효-기간과-여덟-관측)과 같다. 기존 4B 실험은 변경하지 않는다.

- 두 과거 부호와 원하는 A의 부호, 두 원래 주소의 코사인 r ∈ {¼, ¾, 15/16}, 높이 h ∈ {1/64, 2/64, 3/64}, 간섭 n ∈ {0, 2, 5}, 시작 방향 8개를 교차한다. 방향 a는 (1,0), b는 (r, √(1−r²))다. 원래 주소 행렬 Q와 (QQᵀ)⁻¹ᐟ² Q를 비교한다. 두 경우 초기 S의 첫 열은 각 주소로 과거 A, B를 읽도록 선형식을 푼 뒤 길이를 √2 h로 맞춘다. 두 번째 열은 (1,0)이다. 초기에 두 방식의 행렬 크기와 노름은 같다. 첫 열의 정규화로 읽기 크기는 달라질 수 있다.
- t = 0 … n−1에서 간섭 방향은 (2j + 1 + 2t)π/16이고 j = 0 … 7이다. 각 단계에서 k는 이 방향의 단위 벡터를 √1.000001로 나눈 값이고 S ← 0.98 (I − kkᵀ/2) S다. 두 방식의 공통 한도는 0.05 × 0.98ⁿ과 두 최종 상태 노름의 5% 중 최솟값이다. 방향을 바꾼 경로에 더 큰 예산을 주지 않는다.
- 이전처럼 현재 여덟 검사로 검사기의 신뢰도를 추정하고 A의 부호를 정한다. 첫 열에 한 번만 벡터를 더해 원하는 A와 과거 B의 부호에 대해 각각 정규화 전 0.0005 이상의 여유를 갖도록 한다. 기본 수정은 기존 두 방향, 오차를 고려한 수정은 두 방향을 각각 ±π/32씩 돌린 네 방향을 모두 만족하는 최소 노름 벡터를 쓴다. 최대 허용량 + 10⁻¹²를 넘으면 네 방향에서 두 방향으로, 두 방향도 불가능하면 미수정으로 돌아간다.
- 실제 읽기는 원래 방향 또는 각 주소를 별도로 ±π/32씩 틀어 주는 네 조합이다. 쓰기는 어느 조합으로 읽을지 모른다. 정규화와 분류 기준은 앞선 릴레이와 동일하다. 원래 주소와 직교 주소 각각 미수정·기본 수정·오차 고려 수정, 같은 결정의 직접 판독 등 일곱 경로를 봉인한다. 직접 판독은 주소 자체를 사용하지 않으므로 주소의 흔들림에 영향을 받지 않는다. 어느 경로에도 새 부호나 신뢰도 정답을 더 주지 않는다.
- **주 판정**은 오차를 고려한 두 수정끼리 비교해 직교 주소가 오차 없는 경우와 오차 네 조합 중 최저 동시 정답률에서 원래 주소를 모두 엄격히 넘는지다. 보조 판정은 직교 주소에서 오차 고려가 기본 수정의 네 조합 최저 동시 정답률을 높이고 정상 조건은 유지하는지다. 직접 판독 차이와 개별 정확도도 보고한다. 두 부호 정정·철회와 수정 제거 시 기저 읽기의 복원을 검산한다. 경로별 정답률과 별도로 원래 표현으로부터 두 주소를 다시 계산하는 비용과 상태 저장량을 구분한다. 처리 시간의 해석은 합성 연산으로 한정한다.

### 주소 분리와 읽기 오차의 결과

**두 기억의 주소를 분리하자 동시에 맞히는 비율이 높아졌다. 개선은 주로 B의 정답을 보존한 덕분이었다.** 오차를 고려한 조건에서 원래 주소 대비 직교 주소의 정상 A 정답률은 0.2293%p 떨어졌고 B는 2.3571%p 올랐다. 두 답이 모두 맞아야 하는 목적에 대한 결과다.

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/444d4a810c967257272c104a1bbce57224c77d97) · [예측 봉인](https://github.com/JDeun/relational-tool-memory/commit/545d56a0f55ea61a924737c3edc4cc47400cc6ac) · [주소와 수정 구현](../research/evaluations/rtm_repair_memodaydory_frame.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_framecheck.py) · [답변 원본](../research/results/rtm-dory2-frame-444d4a810/frame.npz) · [판정 코드](../research/evaluations/rtm_repair_memodaydory_framegrade.py) · [조건별 결과](../research/results/rtm-dory2-frame-444d4a810/frame-check.json)

| 표현과 수정 | 정상 A / B / 동시 정답률 % | 읽기 오차 네 조건 중 최저 동시 % |
|---|---:|---:|
| 원래 주소 미수정 | 69.7917 / 85.4167 / 58.8542 | 56.9444 |
| 원래 주소 기본 | 81.4583 / 97.3049 / 79.6246 | 66.4659 |
| 원래 주소 오차 고려 | 81.4583 / 97.3049 / 79.6246 | 78.9128 |
| 직교 주소 미수정 | 71.1806 / 92.3611 / 65.4514 | 64.5833 |
| 직교 주소 기본 | 81.2290 / 99.6620 / 81.1422 | 72.1355 |
| 직교 주소 오차 고려 | 81.2290 / 99.6620 / 81.1422 | 80.4184 |
| 같은 결정의 직접 판독 | 83.8793 / 100.0000 / 83.8793 | 83.8793 |

- 두 주소를 바꾸면 오차를 고려한 수정의 정상 동시 정답률이 1.5177%p, 네 오차 조합 중 최저가 1.5056%p 올랐다. 직교 주소 안에서 오차를 고려하면 기본 수정 대비 정상 정답률을 유지하면서 최저가 8.2830%p 올랐다. 주·보조 판정을 통과했다. 그러나 직접 판독에 각각 2.7370%p, 3.4608%p 뒤졌다.
- 1,728개 조건 중 원래 주소는 기본 1,540개, 오차 고려 1,514개에서 해당 여유를 확보했다. 직교 주소는 각각 1,594개와 1,482개였다. 조건을 충족하기 어려울 때는 사전에 정한 대로 기본 수정이나 미수정으로 돌아갔다. 직교 주소라고 해서 개별 방향의 수정이 모두 쉬워지지는 않는다.
- 현재 검사만으로 신뢰도를 추정해 유지·독립·반전 세 환경의 기댓값이 같았다. 재설정 표시를 바꾸고 수리한 뒤 철회하면 직교 주소 오차 고려 경로의 정상 동시 정답률은 81.1422 → 77.0917 → 81.1422 → 77.0917%였다. 1,260개 조건별 분수는 별도로 계산한 개별 신호 궤적과 일치했다. 수정 제거 시 두 읽기의 최대 절대 오차는 7×10⁻¹⁸ 이하였다. 검사 11개를 통과했다.
- [맥의 단일 NumPy 연산 측정](../research/results/rtm-dory2-frame-444d4a810/frame-cost.json)에서 FP64 주소 1,728쌍의 단순 복사는 중앙값 2.542μs, p95 2.708μs였다. [직교화](../research/evaluations/rtm_repair_memodaydory_framecost.py)는 27.708μs와 28.583μs였다. 각각 다섯 번 준비한 후 101회씩 순서를 바꿔 측정했다. 두 주소의 저장 공간은 쌍당 32바이트로 같고, 원래 주소도 남기면 32바이트가 추가된다. 시간 측정과 별도로 한 호출에서 추적한 할당 피크는 55,392바이트와 111,168바이트였다. 이는 주소 배열을 만드는 동안의 수치이며 전체 프로세스나 Dory의 추론 지연·메모리로 해석할 수 없다.
- 새로운 합성 조건에서는 두 부호가 어느 주소에 속하는지 알고 있다. 실제 반복층에서 이 위치를 알아내고, 원래 언어 표현에 손상을 주지 않고 두 방향을 분리할 수 있을지는 별도 문제다. 기존 17개와 12개 경로를 바꾸지 않았다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_frame test_repair_memodaydory_framecheck test_repair_memodaydory_framegrade
frd=research/results/rtm-dory2-frame-444d4a810
temp=$(mktemp -d)
python "${d}_frame.py" freeze "$temp"
cmp "$temp/frame.npz" "$frd/frame.npz"
python "${d}_frame.py" verify "$temp" 8bbcfc2dc4befb5220861bbfe82ae20cc18971f839e455971dfc72b999d90e79 > "$temp/frame-check.json"
cmp "$temp/frame-check.json" "$frd/frame-check.json"
python "${d}_framecost.py" > "$temp/frame-cost.json"
```

## 쓰기 한도를 적용한 17개 경로의 실제 결과

**한영 64문항에서 Dory 단독 59개, 내부 RTM 후보 61개, 최고 직접 계산 62개였다.** 후보가 단독의 오답 세 개를 고치고 기존 정답 한 개를 잃었다. 직접 계산과의 정답당 시간 및 전체 메모리 차이는 사전 기준 5% 이내였다. 훈련 방법을 바꾸기 전보다 한 개 더 맞히는 데 그쳐 두 개 개선이라는 기준에는 미달했다. 이번 후보를 채택하지 않았다.

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/f154c418f8c18a7ec60c15b5c8c1c90873769255) · [재현 순서](#17개-경로의-재현-순서) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/34b791d4564d08b8e3b42a901509e3feafc99c93) · [실행 정보](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/boundwrite.json) · [원본](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/boundwrite.npz) · [판정](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/check.json) · [오류 대조](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/overlap.json) · [비용 분해](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/breakdown.json)

2026-12-24 21:23 KST에 GB10 CPU의 워밍업 한 건, 본 측정 136건과 프로세스 종료를 확인했다. Dory2.0 4B의 FP32 구현, 스레드 6개, 반복 한 번과 GDP 묶음 크기 2를 공통으로 썼다. 해시와 사전 등록값을 대조하고 원격 반영을 확인한 뒤 채점했다. 실행 정보의 SHA-256은 `313ba0ba49fd1776eb9ad9c2bb3ce967f14d2a1c072cf8f7313bd2bbbd75f2e2`이다. 아래 r은 명시적 보고서 차이 특징이다. r을 제거해도 두 보고서와 출처 선택 문장은 그대로 모델에 제공했다. 직접 계산에도 공통 모델 실행 시간이 포함된다.

| 번호 | 경로 | 정답 /64 | 상충 / 불변 | 영어 / 한국어 | 총 초 | 배치 중앙값 / p95 초 | 정답당 초 | 전체 / 추가 피크 RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Dory 단독 | 59 | 28 / 31 | 31 / 28 | 225.72 | 27.92 / 31.18 | 3.826 | 17021.3 / 448.2 |
| 1 | 기존 직접 X | 60 | 30 / 30 | 32 / 28 | 224.92 | 27.80 / 30.75 | 3.749 | 17021.2 / 448.1 |
| 2 | 기존 직접 Z | 59 | 30 / 29 | 32 / 27 | 226.04 | 28.10 / 31.01 | 3.831 | 17021.2 / 448.1 |
| 3 | 기존 RTM | 60 | 30 / 30 | 32 / 28 | 219.34 | 27.17 / 32.00 | 3.656 | 17012.3 / 439.2 |
| 4 | 기존 r 제거 직접 X | 59 | 30 / 29 | 32 / 27 | 221.49 | 27.56 / 30.32 | 3.754 | 17021.2 / 448.1 |
| 5 | 기존 r 제거 직접 Z | 60 | 30 / 30 | 32 / 28 | 223.87 | 27.41 / 30.91 | 3.731 | 17021.2 / 448.1 |
| 6 | 기존 r 제거 RTM | 60 | 30 / 30 | 32 / 28 | 223.98 | 27.33 / 31.05 | 3.733 | 17013.9 / 440.8 |
| 7 | 제약 직접 X | 62 | 30 / 32 | 32 / 30 | 217.41 | 27.52 / 30.83 | 3.507 | 17021.3 / 448.2 |
| 8 | 제약 직접 Z | 61 | 30 / 31 | 32 / 29 | 222.51 | 27.69 / 31.09 | 3.648 | 17021.3 / 448.2 |
| 9 | 제약 RTM | 61 | 30 / 31 | 32 / 29 | 227.07 | 28.25 / 30.43 | 3.722 | 17013.9 / 440.9 |
| 10 | 제약 r 제거 직접 X | 61 | 30 / 31 | 32 / 29 | 226.02 | 27.58 / 31.15 | 3.705 | 17021.1 / 448.0 |
| 11 | 제약 r 제거 직접 Z | 61 | 30 / 31 | 32 / 29 | 222.36 | 27.39 / 30.33 | 3.645 | 17021.4 / 448.3 |
| 12 | 제약 r 제거 RTM | 61 | 30 / 31 | 32 / 29 | 222.71 | 27.32 / 30.57 | 3.651 | 17014.1 / 441.0 |
| 13 | 후보의 평균 방향 | 61 | 30 / 31 | 32 / 29 | 224.28 | 27.95 / 30.61 | 3.677 | 17012.1 / 439.0 |
| 14 | 후보의 상대 출처 방향 | 61 | 30 / 31 | 32 / 29 | 224.49 | 27.42 / 30.90 | 3.680 | 17013.9 / 440.8 |
| 15 | 기존 r 제거 강화 X | 59 | 30 / 29 | 32 / 27 | 221.96 | 27.19 / 30.42 | 3.762 | 17021.4 / 448.3 |
| 16 | 기존 r 제거 강화 Z | 59 | 30 / 29 | 32 / 27 | 226.25 | 27.82 / 31.54 | 3.835 | 17021.1 / 448.0 |

### 쓰기 방향의 효과와 비용

- **주 비교**인 12와 6에서 상충 문항은 30개로 같고 불변만 30개에서 31개가 됐다. 9·10·11·12·13·14는 이진 답이 64개 모두 같았다. r을 빼고 재학습하거나 쓰기 방향을 바꾼 이득을 분리하지 못했다. 원래 방향과 평균·상대 방향의 평균 코사인 유사도는 0.999971과 0.999884였다. 대조 방향 자체가 거의 같았으므로 방향이 중요하지 않다는 결론도 뒷받침하지 않는다.
- **실수한 위치**는 모두 단독의 점수 차이 절댓값이 2 미만인 27행에서 바뀌었다. 후보는 영어 상충·한국어 상충·한국어 불변에서 각 한 개를 고치고 한국어 불변 한 개를 잃었다. 7은 후보 정답 전체와 USB 저장 위치를 묻는 한국어 불변 한 건을 추가로 맞혔다. 나머지 37행에서 0·7·12는 모두 36개였다. 출처를 바꿔도 두 답을 다 맞힌 쌍은 상충 16쌍에서 단독 12, 후보 14, 직접 14였고 불변 16쌍에서 15, 15, 16이었다. [출처별 검산](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/swap.json)
- **소요 시간**은 12가 단독 대비 전체 1.33%, 정답당 4.57% 짧았다. 7 대비 전체 2.44%, 정답당 4.12% 길었다. 7과의 전체 피크 차이는 −7.18MiB였다. 최고 직접 계산을 고정하거나 다시 골라도 한 배치씩 빼면 8번 중 6번만 비용 기준을 통과했다. 차이는 정답당 +1.40∼5.37%였다. 마지막 배치에서만 후보가 6.25초 더 걸렸고 그 배치를 제외하면 총시간이 오히려 0.95초 짧다. 속도 우위를 결론 내리지 않는다.
- 시간 분포는 경로마다 8개 배치에서 구했다. p95는 개별 요청의 지연이 아니다. 전체 피크는 각 자식 프로세스의 최고 RSS 중 최댓값이고 추가 피크는 각 자식의 실행 직전 RSS 대비 증가분 중 최댓값이다. 별도 GPU 서버의 실행 프로세스가 측정 도중 달라졌다. 서버를 변경하지 않았으며 시간이나 메모리 차이의 원인을 특정할 수 없다.

### 모든 경로가 함께 놓친 질문

[단독 복귀 상한](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/revert.json) · [사후 분석 코드](../research/evaluations/rtm_repair_memodaydory_envelope.py) · [부호와 시간 검산](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/envelope.json)

17개 경로가 모두 틀린 두 행은 한국어 상충 질문이었다. 녹음 시간이 1분인 보고서 B의 답은 모두 음수(−2.375∼−0.815)였고 한 마디에 네 박자라고 쓴 보고서 A에 세 박자인지 묻자 모두 양수(+0.357∼+2.053)였다. 출처를 반대로 바꾸면 각각 같은 부호가 맞았다.

정답을 미리 알고 행마다 가장 유리한 경로를 고른다고 가정해도 RTM 3·6·9·12만으로는 61개, 단독과 후보 중에서 고르면 62개, 17개 전체에서도 62개까지다. 가중치가 음수가 아니고 합이 1인 같은 행의 점수 평균은 최솟값과 최댓값 사이에 있어 이 두 오류를 고칠 수 없다. **이 관찰은 고정한 점수의 선택과 평균에 한정된다.** 다른 출처와의 차이, 언어 표현, 새 도구 증거를 이용하는 교정까지 배제하지 않는다.

### 두 시험에서 같은 계수를 쓴 128개 입력

[반복 검증 재현](#64행-계수-반복-검증-재현) · [두 묶음 결과](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/replicate.json) · [첫 여덟 상황](#같은-64행-계수를-사용한-첫-여덟-상황)

기존 힌지 학습의 동일 계수에 한정해 오류 교정 시험 0·9·10·11과 이번 0·1·2·3을 합쳤다. **단독 105/128, 직접 X와 Z 각각 114/128, RTM 110/128**이었다. 새 후보 12와 7을 이 비교에 섞지 않았다.

- 상황 16개에서 RTM이 직접 X보다 더 맞힌 곳은 2개, 동률 10개, 덜 맞힌 곳 4개였다. 차이 −4건의 상황별 부호 교환 확률은 0.40625이고 재표집 95% 구간은 [−10, +2]였다. 직접 Z와는 1·12·3, −4건, 0.5, [−11, +1]이었다. 우열을 확정할 자료는 부족하다.
- 동일 계수 RTM의 정답당 시간은 첫 묶음의 직접 X·Z보다 각각 9.89%·10.83% 길었고, 둘째 묶음에서는 2.48%·4.58% 짧았다. 실행 시점·문항 길이와 배치가 달라 두 시험의 시간을 한 수치로 합치지 않았다.

### 쓰기 한도 시험의 정정과 철회

[출처 선택 재생](../research/results/rtm-dory2-sentinel-ce0b7ded4/boundwrite-scores.json) · [독립 검산](../research/results/rtm-dory2-sentinel-ce0b7ded4/boundwrite-check.json)

512개 합성 이력에서 61,440회 선택, SQLite 491,520건을 재생했다. 검사기와 대상의 신뢰도가 연동되고 복제율이 절반일 때 후보의 32곳 평균 정답 수는 정상 28.084 → 오염 27.869 → 수리 28.084 → 철회 27.869였다. 오염 시 단독은 27.245, 7은 28.369였다. 17개 경로에서 정정과 철회 후 선택 및 답이 복원됐다. 이 결과는 저장된 언어 점수로 확인했다. 실제 배포 중인 세션의 메모리 변경을 시험한 것은 아니다.

```sh
# 주 판정과 반복 검증, 비용 분해까지 마친 뒤 실행한다.
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
bw_sha256=313ba0ba49fd1776eb9ad9c2bb3ce967f14d2a1c072cf8f7313bd2bbbd75f2e2
python -m unittest test_repair_memodaydory_overlap test_repair_memodaydory_envelope
python "${d}_overlap.py" "$bw" "$bw_sha256" > "$bw/overlap.json"
python "${d}_envelope.py" "$bw" "$bw_sha256" > "$bw/envelope.json"
```

### 12개 경로의 반복층 기억 보존 시험 시작

2026-12-24 21:25 KST에 앞선 CPU 실측의 봉인과 검산을 마치고 두 잠금과 기존 서버를 확인했다. GPU는 별도 서버가 사용 중이어서 R9752를 보류했다. [이전에 준비한 입력과 기존 계수](#반복층-기억-보존-12개-경로의-재현-순서)와 체크포인트를 검증하고 빈 출력 폴더에서 한 번만 시작했다. 워밍업과 첫 본 측정을 확인했다. 이 실행은 앞의 17개 경로와 별도이며 해당 시험 결과에 따라 조건을 바꾸지 않았다.

## 추가 등록 · 지목한 출처를 바꿔도 점수 부호가 같을 때

[17개 경로에서 모두 놓친 두 질문](#모든-경로가-함께-놓친-질문)은 지목한 보고서를 바꾸면 점수는 움직였으나 답은 바뀌지 않았다. 새 가설은 **출처에 따른 차이가 충분히 클 때만 두 점수에서 공통 성분을 빼면, 두 답이 같이 쏠리는 오류가 줄어든다**는 것이다. 이 분석은 출처를 바꿔 본 두 입력이 이미 있을 때 쓰는 출력 보정이다. 내부 RTM의 단독 성과로 포함하지 않는다.

- 12개 경로의 원래 주 판정·코드·계수·입력·실측 순서를 유지한다. 진행 중인 시험의 원본과 정답을 열기 전 이를 별도 보조 분석으로 등록한다. 기존 17개 경로의 오류를 확인한 뒤 세운 가설이므로 그 문항을 새 시험 성적으로 사용하지 않는다. 추가 연산은 맥에서만 한다.
- 같은 질문과 같은 두 보고서에서 지목한 출처만 다른 점수를 x, y라 한다. 각 경로 자체의 두 점수만 사용해 m = (x+y)/2, d = (x−y)/2를 구한다. |x−y| ≥ ln 3이면 (d, −d)로, 아니면 원래 점수로 예측한다. 이 기준은 원래 두 토큰의 로짓 차이라면 두 출처의 상대 오즈가 세 배에 해당하는 고정값이다. 직접 보정 등을 거친 점수에 확률 보정을 가정하지 않는다. 다른 문항·언어·경로의 점수는 참조하지 않는다.
- 각 경로에 원래 점수, 위 조건부 보정, 항상 공통 성분 제거, 조건이 거짓일 때만 (m, m)을 쓰고 참일 때 (d, −d)를 쓰는 대조, 조건이 참일 때만 차이의 부호를 반대로 쓰는 대조를 적용한다. 추가 관측이나 모델 호출은 없다. 입력이 두 개 준비되는 기존 비용은 사라지지 않는다.
- 주 보조 비교는 경로 9의 조건부 보정과 원래 9다. 정답이 두 개 이상 늘고, 상충 쌍의 두 답을 모두 맞힌 수가 증가하고, 불변 정답 수가 줄지 않으며, 차이 반전 대조보다 더 맞히는지 본다. 단독과 세 직접 경로에 같은 보정을 적용했을 때보다 높은지는 분리한다. 다른 경로에 이득이 나더라도 주 후보를 바꾸지 않는다. 보정한 정답 수에 물리 시험 시간을 그대로 붙여 정답당 비용을 주장하지 않는다.
- 물리 시험 두 원본의 원격 봉인 확인 후, 정답을 열기 전에 추가 계산한 점수도 별도 원격 봉인하고 확인한다. 물리 시험의 score, verify, detail 검산을 마친 뒤에 보조 결과를 채점한다. 정답률·수정·손상과 출처 간 점수 차이가 두 답을 구분할 수 있는지를 확인한다.

### 출처 간 차이에 따른 보조 시험의 재현 순서

[보조 분석 등록](https://github.com/JDeun/relational-tool-memory/commit/b14204f66381378e6e3462b240cb0ad7157b17d4) · [변환과 집계](../research/evaluations/rtm_repair_memodaydory_pairbias.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_pairbiascheck.py)

[반복층 기억 보존 실측의 3단계](#반복층-기억-보존-12개-경로의-재현-순서)에서 `pulse.json`과 `pulse.npz`의 원격 반영을 확인한 뒤, 아직 정답을 열지 않은 상태에서 아래 보조 예측을 별도로 만든다. 이 계산은 물리 경로에 손대지 않는다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_pairbias test_repair_memodaydory_pairbiascheck
pp=research/results/rtm-dory2-cpu-pulse-b6ba31145
pulse_sha256=$(shasum -a 256 "$pp/pulse.json" | cut -d " " -f 1)
pb=research/results/rtm-dory2-pairbias-b14204f66
mkdir "$pb"
python ${d}_pairbias.py freeze "$pp" "$pulse_sha256" "$pb"
shasum -a 256 "$pb/pairbias.json" "$pb/pairbias.npz"
```

`pairbias.json`과 `pairbias.npz` 두 파일도 연구 브랜치에 푸시하고 커밋이 원격 브랜치에 반영됐는지 확인한다. 물리 시험의 기존 세 명령을 이 시점에 한 번 실행하고 마지막에 보조 검산을 붙인다.

```sh
pp=research/results/rtm-dory2-cpu-pulse-b6ba31145
pulse_sha256=$(shasum -a 256 "$pp/pulse.json" | cut -d " " -f 1)
python ${d}_pulse_score.py score "$pp" "$pulse_sha256" > "$pp/scores.json"
python ${d}_pulse_score.py verify "$pp" "$pulse_sha256" > "$pp/check.json"
python ${d}_pulse_score.py detail "$pp" "$pulse_sha256" > "$pp/detail.json"
pb=research/results/rtm-dory2-pairbias-b14204f66
pb_sha256=$(shasum -a 256 "$pb/pairbias.json" | cut -d " " -f 1)
python ${d}_pairbias.py verify "$pp" "$pulse_sha256" "$pb" "$pb_sha256" > "$pb/check.json"
```

현재 준비 기록에는 인위적인 점수로 변환·동률·변조 검출을 확인한 결과만 있다. 이 보조 분석은 쌍으로 준비된 점수에 의존하므로 단일 요청의 추론 개선을 직접 보여 주지 않는다.

## 수학 검증 등록 · 질문이 선택한 보고서의 본문을 다시 읽기

[17개 경로의 공통 오답](#모든-경로가-함께-놓친-질문)에서 원래 쓰기와 다른 출처의 쓰기 방향은 거의 같았다. 두 보고서 끝의 한 위치만을 기준으로 삼으면 어떤 부분이 질문의 답인지를 구분하기 어려울 수 있다. 이번에는 **질문을 다 읽은 뒤 모델의 마지막 질의가 각 보고서 본문에 주는 가중치로 두 기록을 나눠 읽고, 검사에서 지목한 보고서 쪽으로 옮긴다.** 이 단계에서 확인하는 것은 계산의 정확성이다. 측정 중인 12개 경로나 기존 출력 보정에 적용하지 않는다.

- 전체 어텐션 층의 헤드 하나를 생각한다. 답 직전 위치가 각 보고서 본문에 주는 소프트맥스 확률 질량을 p와 q로 둔다. 두 본문의 조건부 가중평균 값 벡터는 각각 u와 v다. 첫 번째가 지목한 출처다. 두 보고서의 총질량 p+q와 두 본문 바깥의 확률은 그대로 둔다. 바뀐 첫째 질량이 t이면 이 헤드의 변화량은 (t−p)(u−v)다. t = p+q, 0, (p+q)/2, p로 두어 지목한 출처·반대 출처·균등 배분·무개입을 구분한다. 원래 확률을 나누지 않고 각 본문 내부에서 따로 소프트맥스를 계산한다.
- 질의 벡터는 원래 모델의 것을 쓴다. K와 V가 여러 질의 헤드에 공유돼도 답 직전 한 행만 다시 계산한다. 출처 이름·지시문·질문·채움 토큰은 어느 보고서의 본문에도 넣지 않는다. 본문 안에서는 원래 질의가 정한 상대 가중치를 보존한다. 한쪽에서 다른 쪽으로 옮기는 확률이 작으면 변화도 작다. 양쪽이 같은 값을 주면 개입하지 않는다.
- 헤드별 변화를 이어 붙여 출력 선형 사상의 가중치와 해당 층의 잔차 게이트를 적용한다. 기존 출력에 편향이 들어 있으므로 변화량에는 편향을 더하지 않는다. 바뀌지 않은 층 출력 중 답 직전 벡터 노름의 5% 이내로 줄인 뒤 한 번만 더한다. 따로 두는 직접 대조는 동일한 변화량을 저장해 두고, 원래 모델의 마지막 정규화 직전 상태에 이를 더한 경우의 최종 점수를 직접 구한다. 중간층의 변화에 나머지 층이 어떻게 반응했는지 분리하기 위함이다. 두 경우 모두 선택된 출처는 같은 외부 이력에서 오며 새 관측을 만들지 않는다.
- Dory와 같은 연산을 갖춘 작은 무작위 텐서에서 독립적인 전체 확률 재배치·직접 행렬 계산과 부동소수점 오차를 대조한다. FP64는 10⁻¹⁰, FP32는 10⁻⁵의 절대 오차를 허용한다. 앞선 위치와 무개입 복원, 각 질의에 대한 두 본문의 경계, 한 번의 쓰기, 지목 변경, 반대 방향 및 균등 대조의 관계도 확인한다. 어떤 가중치에도 새로 맞추지 않는다. 실제 4B에서 어느 층을 선택할지와 채택 기준은 현재 시험이 끝난 뒤 결과를 확인하고 따로 사전 등록한다.

### 본문 어텐션의 독립 검산 결과

[수학 검증 등록](https://github.com/JDeun/relational-tool-memory/commit/79251dfe0145ad9b2ede789cc06fe5c06f22677a) · [본문 경계](../research/evaluations/rtm_repair_memodaydory_routespans.py) · [실제 쓸 변화량](../research/evaluations/rtm_repair_memodaydory_route.py) · [확률을 직접 바꾸는 대조](../research/evaluations/rtm_repair_memodaydory_routecheck.py) · [전체 시퀀스 검산](../research/evaluations/rtm_repair_memodaydory_routeaudit.py) · [48개 산술 확인](../research/results/rtm-dory2-route-79251dfe0/arithmetic.json)

작은 무작위 가중치에서 전체 확률을 재배치한 구현과 마지막 질의 하나에서 변화량만 구한 구현의 점수를 비교했다. FP32와 FP64 각각에서 입력·반복·출력 구간의 한 층씩, 네 가지 배분, 내부 쓰기와 마지막에서 직접 계산하는 두 위치를 교차했다. 실제 질문 정답이나 4B 가중치를 사용하지 않았다.

| 정밀도 | 비교 수 | 점수 최대 오차 | 출처별 확률 질량 최대 오차 | 쓰기 벡터 성분 최대 오차 |
|---|---:|---:|---:|---:|
| FP32 | 24 | 3.58×10⁻⁷ | 4.48×10⁻⁸ | 2.24×10⁻⁸ |
| FP64 | 24 | 2.95×10⁻¹⁵ | 1.67×10⁻¹⁶ | 7.29×10⁻¹⁷ |

각 정밀도에서 개입 18건은 원래 점수를 바꾸고 무개입 6건은 그대로 유지했다. 개입을 끄면 48건 모두 원래 점수가 정확히 복원됐다. 출처를 바꿔도 두 본문이 끝난 뒤에만 쓸 수 있고, 질문 직전까지 같은 토큰을 공유하는 쌍도 서로 다른 방향으로 수정할 수 있다. 확률 질량 보존은 잔차 변화의 길이를 제한하기 전의 계산에 해당한다. 각 헤드가 보는 입력이나 상대 확률은 출처 지목에 따라 이미 달라질 수 있다.

서로 다른 언어의 모의 토큰 경계, 선택 반전, 확률이 0으로 반올림되는 경우, 질의 헤드가 공유하는 키, 서로 다른 길이의 채움, 출력 편향, 5% 제한과 복원 등 17개 검사를 통과했다. **이 시험은 계산 일치성만 확인했다.** 출처 선택이 틀리면 잘못된 본문을 더 강하게 반영할 수도 있다. 실제 성능과 시간·메모리 비용은 별도 실측으로 판단한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest test_repair_memodaydory_route test_repair_memodaydory_routeaudit \
  test_repair_memodaydory_routecheck test_repair_memodaydory_routespans
python research/evaluations/rtm_repair_memodaydory_routereplay.py
```

## 반복층 기억 보존 12개 경로의 실제 결과

**보존형 RTM은 64개 모두에서 점수를 바꿨지만 답은 한 개도 바꾸지 못했다.** Dory 단독과 후보가 각각 54개, 가장 정확한 직접 계산이 53개를 맞혔다. 직접 계산보다 한 건 더 맞힌 차이는 단독에서 이미 나왔다. 이 후보는 채택하지 않았다.

[실측 사전 등록과 재현](#반복층-기억-보존-12개-경로의-재현-순서) · [원본 봉인](https://github.com/JDeun/relational-tool-memory/commit/edd2b83204cb1ba3f31e4210b28f5c363af4d4ae) · [실행 정보](../research/results/rtm-dory2-cpu-pulse-b6ba31145/pulse.json) · [점수·시간·벡터](../research/results/rtm-dory2-cpu-pulse-b6ba31145/pulse.npz) · [판정](../research/results/rtm-dory2-cpu-pulse-b6ba31145/scores.json) · [검산](../research/results/rtm-dory2-cpu-pulse-b6ba31145/check.json) · [비용·복원·경로별 비교](../research/results/rtm-dory2-cpu-pulse-b6ba31145/detail.json)

2026-12-24 22:09 KST에 GB10에서 워밍업 1건, 본 측정 96건, 종료와 잠금 해제를 확인했다. Dory2.0 4B FP32, 반복 1회, CPU 스레드 6개와 GDP 묶음 크기 2를 공통으로 사용했다. 표시 입력·계수·체크포인트 및 원본 해시를 확인하고 실제 측정, 보조 예측 순으로 원격에 봉인한 뒤 채점했다. 실행 정보의 SHA-256은 `86264271ec3e004d605c0ab056bb13502f8b55dc9bdfaafa0164b45734f0d128`이다.

| 번호 | 경로 | 정답 /64 | 상충 / 불변 | 영어 / 한국어 | 총 초 | 배치 중앙값 / p95 초 | 정답당 초 | 전체 / 추가 피크 RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Dory 단독 | 54 | 28 / 26 | 30 / 24 | 213.89 | 26.83 / 29.61 | 3.961 | 17142.2 / 471.4 |
| 1 | 직접 X | 53 | 29 / 24 | 30 / 23 | 217.77 | 28.18 / 30.49 | 4.109 | 17142.2 / 471.4 |
| 2 | 직접 Z | 52 | 28 / 24 | 28 / 24 | 219.65 | 27.01 / 31.17 | 4.224 | 17142.1 / 471.3 |
| 3 | 강화 직접 X | 50 | 27 / 23 | 30 / 20 | 216.75 | 26.97 / 29.89 | 4.335 | 17142.1 / 471.3 |
| 4 | 기존 릿지 RTM | 54 | 28 / 26 | 29 / 25 | 218.50 | 27.82 / 29.50 | 4.046 | 17138.7 / 467.9 |
| 5 | 원래 방향 | 54 | 28 / 26 | 30 / 24 | 217.02 | 26.79 / 30.68 | 4.019 | 17128.3 / 457.5 |
| 6 | 한 번 투영 | 54 | 28 / 26 | 30 / 24 | 217.77 | 26.77 / 31.23 | 4.033 | 17127.8 / 457.1 |
| 7 | 반복 투영 | 54 | 28 / 26 | 30 / 24 | 213.40 | 26.37 / 29.84 | 3.952 | 17128.8 / 458.1 |
| 8 | 마지막 읽기 보존 | 54 | 28 / 26 | 30 / 24 | 218.92 | 28.01 / 30.15 | 4.054 | 17143.0 / 472.2 |
| 9 | 전체 보존 | 54 | 28 / 26 | 30 / 24 | 219.97 | 27.55 / 31.56 | 4.073 | 17143.1 / 472.3 |
| 10 | 부호 반전 | 54 | 28 / 26 | 30 / 24 | 217.88 | 27.05 / 30.80 | 4.035 | 17148.9 / 478.1 |
| 11 | 전체 보존과 강화 직접 X | 50 | 27 / 23 | 30 / 20 | 217.52 | 27.78 / 30.38 | 4.350 | 17143.2 / 472.4 |

- **내부 신호와 답**을 구분했다. 7에서 9로 바꾸면 마지막 GDP 읽기 변화의 노름 중앙값이 0.000151에서 0.000894로 약 5.93배가 됐다. 8과 9의 마지막 읽기 변화 벡터는 성분까지 같았다. 9의 단독 대비 점수 변화 절댓값은 중앙값 0.00569, 최대 0.04896이었다. 5∼10의 이진 답은 모두 단독과 같았다. 4는 세 개를 고치고 세 개를 잃었다. 11도 3과 정답 수와 이진 답이 같았다. 9와 단독 중에서만 고르면 정답 상한은 54개다.
- **비용**에서 9는 1보다 총시간이 1.01% 길고 정답당 시간은 0.86% 짧았다. 전체 피크 차이는 +0.89MiB였다. 한 배치씩 뺀 8건 모두 5% 기준을 통과했다. 단독보다 총시간과 정답당 시간은 모두 2.84% 길었다. 9의 벡터 진단 구간 0.014초가 총시간에 포함된다. 지연 분포는 요청 64개를 묶은 8개 배치 기준이다. 전체·추가 RSS는 자식 프로세스의 최고 상주 메모리와 실행 직전 대비 증가분의 최댓값이다. 별도 GPU 서버가 계속 실행 중이었다.
- **정정과 철회**는 저장한 언어 점수와 512개 합성 이력으로 검산했다. SQLite 조회 491,520건에 대해 12개 경로 모두 수리와 철회 후 기존 선택·예측이 복원됐다. 검사기와 대상의 신뢰도가 연동되고 응답 절반이 복제된 조건에서 9의 32곳 평균 정답은 24.929 → 24.745 → 24.929 → 24.745개였다. 단독도 같았다. 실시간 고객 세션을 되돌린 성과로 해석하지 않는다.

### 출처 간 점수 차이를 반영한 보조 판정

[별도 등록과 재현 순서](#출처-간-차이에-따른-보조-시험의-재현-순서) · [두 번째 원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/acb5268f0f01e1c6c518c6107b70af00cb3f634e) · [변환 전제](../research/results/rtm-dory2-pairbias-b14204f66/pairbias.json) · [변환한 점수](../research/results/rtm-dory2-pairbias-b14204f66/pairbias.npz) · [독립 판정](../research/results/rtm-dory2-pairbias-b14204f66/check.json)

- 9에서 두 출처 점수 차이가 ln 3 이상이었던 경우는 상충 16쌍 중 14쌍, 불변 16쌍 중 4쌍이었다. 공통 성분을 조건부로 빼면 상충은 28→30개, 불변은 26→24개로 바뀌었다. 세 개를 고치고 세 개를 잃었다. 두 답을 모두 맞힌 쌍도 각각 12→14쌍과 12→9쌍이었다. 보조 판정에 실패했다. 단독에 같은 보정을 쓰면 55개였다.
- 무조건 공통 성분을 제거한 9는 **상충 문항에서는 32개 모두 맞혔지만 불변 문항에서는 16개만 맞혔다.** 두 보고서 중 어느 쪽이 질문에 더 긍정적인지 순서를 정하는 능력과, 질문이 실제로 그 차이에 관한 것인지 알아내는 능력을 따로 시험할 근거다. 실제 고객 환경에 모든 질문이 쌍으로 들어온다고 가정할 수 없고, 이 보정은 두 점수가 이미 있는 경우에만 성립한다.
- 보조 예측의 실행 정보 SHA-256은 `68ba4107a5b5953ce29200c6214a4402d2552f4122684123f054aafcced758f0`이다. 변환한 정답률에는 물리 경로 실측 비용을 그대로 적용하지 않는다. 원본의 점수 변화는 다음처럼 검산한다.

```sh
python - <<'PY'
import numpy as np
with np.load('research/results/rtm-dory2-cpu-pulse-b6ba31145/pulse.npz') as f:
    s = f["scores"].astype(np.float64)
change = np.abs(s[9] - s[0])
print(np.count_nonzero(change), np.median(change), change.max())
print(((s[5:11] > 0) != (s[0] > 0)).sum(axis=(1, 2, 3)))
print(np.count_nonzero((s[11] > 0) != (s[3] > 0)))
PY
```

## 추가 등록 · 마지막 질의에서 선택한 기록의 본문을 읽는 14개 경로

[반복층 보존 후보](#반복층-기억-보존-12개-경로의-실제-결과)는 내부 신호가 커져도 64개 중 어느 답도 바꾸지 못했다. 점수만 비교하면 상충 쌍의 순서는 잘 맞혔지만 불변을 구분하지 못했다. 새 후보는 **질문 전체가 주어진 답 직전의 질의를 이용해 보고서 본문 두 곳의 읽기 비중을 조정**한다. 키나 값 자체를 다시 학습하지 않는다. 두 기록을 같은 제목이나 마지막 토큰으로 대표하지 않고 각 본문 안에서 원래 질의가 준 상대 비중을 이용한다. 계산식은 앞서 [검산한 질량 재배치](#수학-검증-등록--질문이-선택한-보고서의-본문을-다시-읽기)를 쓴다. 지정 출처와 실제로 신뢰할 출처가 다를 때의 위험도 확인한다.

- 새 한영 도구 상황 여덟 개를 작성한다. 질문 2개와 보고서 지목 2개로 언어당 32행이며 기존과 같은 균형 배정을 사용한다. 질문 배정 난수 977601, 실행 순서 난수 977602를 고정한다. 각 배치에서 14개 경로를 한 번씩 순서를 섞어 측정한다. Dory2.0 4B, CPU FP32 6스레드, 공유 구간 계산, 반복 1회, GDP 묶음 크기 2, 5% 쓰기 상한을 적용한다. 기존 실측과 같은 체크포인트와 이미 고정한 두 계수 파일을 사용한다. 보고서 본문과 지목 문장 경계의 토큰 검사는 모델 호출 전 공통으로 한다. 외부 서비스에 접속하지 않는다.
- 0∼4는 앞선 시험과 같이 단독, 릿지 직접 X·Z·강화 X, 릿지 RTM이다. 5와 6은 쓰기 한도 시험의 7번 직접 X와 12번 RTM이다. 7·8·9는 각각 0부터 세어 19·33·42번 전체 어텐션 층에서 지목한 쪽으로 한 차례 옮긴다. 19는 첫 반복 블록 안의 첫 전체 어텐션이고 33은 마지막, 42는 반복 블록 뒤의 전체 어텐션이다. **주 후보는 8**이다. 10은 33번 층에서 균등하게, 11은 반대 출처로 옮긴다. 12는 같은 층의 동일한 변화량을 이용해 원래 모델의 마지막 정규화에서 직접 판독한다. 13은 직전 시험의 9번 GDP 전체 보존을 그대로 재측정한다.
- 주 후보 8이 13보다 정답이 두 건 이상 많고 상충·불변 모두 줄지 않아야 한다. 8은 단독, 직접 대조 1·2·3·5·12, 기존 RTM 4·6, 균등과 반대 방향 10·11보다 각각 더 맞혀야 한다. 최고 직접 대조는 정답 수 내림차순, 총시간과 번호 오름차순으로 정한다. 이에 비해 정답당 시간과 전체 피크 RSS가 모두 1.05배 이내여야 한다. 7과 9는 위치 효과를 보는 탐색 경로다. 주 후보를 사후 교체하지 않는다.
- 8과 12는 답 직전의 개입 벡터를 성분별로 비교한다. 8·10·11·12의 개입 전 확률 질량이 일치하는지 확인한다. FP32의 성분별 절대 오차 10⁻⁶, 상대 오차 10⁻⁵까지 허용한다. 모든 경로에서 출력 점수, 총시간과 배치 지연, 자식 프로세스의 전체·추가 피크 RSS를 수집한다. 진단값의 저장은 시간 측정 뒤에 한다. 새로운 출처를 조회하지 않고 기존 이력에 대한 수리·철회 재생도 검산한다.
- 입력과 구현을 원격에 고정한다. 워밍업 한 건 및 112회 측정과 종료를 확인한다. 통합 원본 두 건을 회수해 원격 봉인 및 확인을 마친 뒤 채점한다. 12개 경로의 주 판정과 보조 검산을 완료했다. 다른 프로세스가 GPU를 사용할 때만 이 CPU 시험을 시작하고, 연구용 모델은 한 번에 한 개만 실행한다.

### 마지막 질의 14개 경로의 재현 순서

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/9c89de8342345abb39b950f6a2a3fed62e710dad) · [구현과 입력 고정](https://github.com/JDeun/relational-tool-memory/commit/e37d7a29d47429a7265ce989156330d570e7233d) · [문항](../research/evaluations/rtm_repair_memodaydory_route_cases.py) · [본문 위치 검사](../research/evaluations/rtm_repair_memodaydory_routespans.py) · [층 내부 개입](../research/evaluations/rtm_repair_memodaydory_route.py) · [실행](../research/evaluations/rtm_repair_memodaydory_route_run.py) · [채점](../research/evaluations/rtm_repair_memodaydory_route_score.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_route_check.py)

2026-12-24 22:18:54 KST에 GB10에서 시작했다. 직전 시험의 종료와 봉인을 확인했다. GPU는 별도 서버가 사용 중이었고 연구 잠금 두 개가 모두 비어 있었다. CPU만 사용하며 GPU 본 실험은 보류했다. 지목 문장의 A와 B가 토큰에서 구별됐고, 64행의 본문 범위와 토큰이 일치했다. 4B 모델 가중치는 한 벌을 공유한다. 13은 직전 후보의 GDP 개입을 그대로 사용하고 7∼12는 새 방식으로 읽는다. 실행 전 로컬 테스트 386개와 R9749∼R9751 검사를 통과했다.

#### 1. 입력과 실행 파일

96개 문장은 기존 여섯 묶음의 문장과 겹치지 않는다. 양쪽 언어의 API·MCP·라이브러리·프레임워크 보고서는 가상이다. 입력·고정 계수·코드 압축 파일의 SHA-256은 다음과 같다.

| 파일 | 해시 |
|---|---|
| [questions.npz](../research/results/rtm-dory2-cpu-route-9c89de834/questions.npz) | `f8a933bb86d5039e6b54855fa5dcdbe6ef1abe4a7b47cf01d12f1a088c4b0485` |
| [weights.npz](../research/results/rtm-dory2-cpu-mistake-db514a2a1/weights.npz) | `cf66916ca18f64298945f37ba0417218bdae93ba27481b6a1f8a4ad677e4d227` |
| [frozen.npz](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/frozen.npz) | `ea39483685d58c90d963d3bad7c314a4a46c26e4fb4702d6b6d3f994f1d71c31` |
| code.tgz | `7a0977a85d2f422b68b7d68e1b1e6ff1fdd872bf01603ac7904326e24a921c94` |

코드 압축 파일에는 파일 시각도 들어가므로 다시 묶을 때 해시가 달라질 수 있다. 계수 두 개는 GB10에 있던 파일을 복사했다. 동일한 입력의 사본을 별도로 준비하고 실제로 전송한 파일은 코드, 질문, 해시 목록 세 개다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dy=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_route{,audit,check,spans,_run,_cases,_check,_score}
temp=$(mktemp -d)
python ${dy}_route_prepare.py "$temp"
rr=research/results/rtm-dory2-cpu-route-9c89de834
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
cmp "$temp/questions.npz" "$rr/questions.npz"
work=$(mktemp -d)
export COPYFILE_DISABLE=1
cp "$rr/questions.npz" "$mf/weights.npz" "$bw/frozen.npz" "$work/"
tar --no-xattrs -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,compact,mistake_run,delta,inner,pulse_model,pulse_run,boundwrite_run,route,routespans,route_run}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
(cd "$work" && shasum -a 256 code.tgz questions.npz weights.npz frozen.npz > files.sha256)
```

#### 2. 입력만 먼저 검사한 뒤 실측

새 폴더에서만 실행한다. 저장된 결과를 검산할 때는 3단계로 바로 간다. 앞선 실험이 모두 끝났고 GPU를 다른 서비스가 사용하며 연구 실행이 없을 때만 진행한다.

```sh
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/route-9c89de834"
test ! -e out
cp ../pulse-b6ba31145/weights.npz ../boundwrite-f154c418f/frozen.npz .
sha256sum -c files.sha256
tar -xzf code.tgz
mkdir out
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" "$PYTHONPATH/rtm_repair_memodaydory_route_run.py" "$PWD/../checkpoint" "$PWD/out" --preflight
test -z "$(ls -A out)"
echo token-marks-verified
date
nvidia-smi --query-compute-apps=pid,name --format=csv
nvidia-smi --query-gpu=utilization.gpu --format=csv
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/route-9c89de834"
sha256sum -c files.sha256
test ! -e lock.pid
test ! -e compute.log
test -z "$(ls -A out)"
prior=../pulse-b6ba31145
test -s "$prior/out/pulse.json"
test -s "$prior/out/pulse.npz"
test "$(find "$prior/out" -name "batch-*.npz" -size +0c | wc -l)" -eq 96
if ps -p "$(cat "$prior/lock.pid")" >/dev/null; then exit 1; fi
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" -c "from pathlib import Path; from rtm_repair_memodaydory_core import HASHES,hashlib; base=Path('../checkpoint'); assert all(hashlib.file_digest((base/name).open('rb'),'sha256').hexdigest()==digest for name,digest in HASHES.items())"
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -e lock.pid; test ! -e compute.log
nohup flock -n ../cpu.lock nice -n 12 "$HOME/llm/eval-venv/bin/python" -u "$PYTHONPATH/rtm_repair_memodaydory_route_run.py" "$PWD/../checkpoint" "$PWD/out" > compute.log 2>&1 < /dev/null &
echo $! > lock.pid
```

#### 3. 원격 봉인과 검산

워밍업 1건과 `batch-*.npz` 112건, 통합 파일 생성, 프로세스 종료, 잠금 해제를 확인한다. GB10의 `out/route.json`과 `out/route.npz`를 로컬의 `$rr`에 함께 회수한다. 두 장치에서 파일 해시를 대조하고, 실행 정보가 가리키는 사전 등록·체크포인트·표시 입력·두 계수·원본을 확인한다. **통합 원본 두 파일을 연구 브랜치에 올리고 원격 커밋을 확인하기 전에는 점수와 정답을 열지 않는다.** 별도 가설의 파생값을 봉인할 때는 이 단계와 아래 첫 채점 사이에 처리한다.

```sh
dy=research/evaluations/rtm_repair_memodaydory
rr=research/results/rtm-dory2-cpu-route-9c89de834
route_sha256=$(shasum -a 256 "$rr/route.json" | cut -d " " -f 1)
python ${dy}_route_score.py score "$rr" "$route_sha256" > "$rr/scores.json"
python ${dy}_route_score.py verify "$rr" "$route_sha256" > "$rr/check.json"
python ${dy}_route_score.py detail "$rr" "$route_sha256" > "$rr/detail.json"
```

8과 12의 3,072차원 개입 벡터와 8·10·11·12의 24개 헤드별 원래 확률 질량을 검사한다. 개입이 5% 상한에 걸린 행 수와 실제 쓴 길이를 기록한다. 상한에 걸린 경우 본문 간 비중을 목표 방향으로 일부만 옮긴 것이다. 총시간은 8회 배치를 합친 값이며, 공통 입력 전처리·모델 로딩·자식 프로세스 생성·측정 파일 저장은 제외한다. 개입과 진단값을 계산하는 비용은 포함한다. 메모리는 배치별 자식 프로세스에서 관측한 최고 RSS와 시작 직전 대비 증가량을 각각 비교한다.

## 별도 진단 등록 · 출처를 바꿀 때 답이 달라져야 하는 질문의 구별

직전 [공통 점수 보정](#출처-간-점수-차이를-반영한-보조-판정)에서는 어느 보고서가 더 긍정적인지 잘 맞혀도, 출처를 바꾸면 답이 바뀌는 질문을 잘 구별해야 실제로 이득이 났다. 새 14개 경로를 그대로 두고 다음 진단을 별도 등록한다. 아직 새 측정의 점수나 답을 열지 않았다. 새 모델 호출과 정답에 따른 문턱 조정은 없다.

보고서 A와 B를 각각 지목한 질문에서, 경로 $j$의 긍정 점수와 부정 점수 차이를 $s_{j,A},s_{j,B}$라고 둔다. $d_j=s_{j,A}-s_{j,B}$를 계산한다. 8은 지목한 쪽으로 읽기를 옮기고 11은 반대쪽으로 옮긴다. 지목 문장을 고정하면서 실제 읽는 쪽만 바꾼 효과를 두 지목에서 평균하면

$$
T=\tfrac12[(s_{8,A}-s_{11,A})+(s_{11,B}-s_{8,B})]=(d_8-d_{11})/2.
$$

두 방향에서 평균한 지목 문장 효과는 $B=(d_8+d_{11})/2$다. $T+B=d_8$이고 $B-T=d_{11}$이다. 이 식은 네 번의 출력에 관한 항등식이다. 쓰기 상한과 지목에 따라 바뀌는 모델 상태 때문에 $T$에는 지목과 무관한 절대적인 인과 효과라는 해석을 붙이지 않는다.

- 32쌍을 **정답을 모른 채** $|T|$의 크기로 정렬하는 것이 상충 16쌍과 불변 16쌍을 구별하는 데 유리한지 본다. 대조는 단독·직접 5종·주 후보·균등·반대에서 각각 얻은 $|d_j|$ 및 $|B|$다. 계산 순서는 $T,B,d_0,d_1,d_2,d_3,d_5,d_8,d_{10},d_{11},d_{12}$다. 언어를 섞은 256개 상충·불변 조합과 각 언어의 64개 조합에서 높은 쪽에 1점, 동률에 반점을 주어 평균한 AUROC를 보고한다. 같은 상황과 언어 안에서 두 질문을 비교한 16개 결과도 따로 보고한다.
- 주 진단이 유망하려면 $|T|$의 전체 AUROC가 $|d_0|$, $|d_8|$ 및 최고 직접 방식보다 모두 높아야 한다. 영어와 한국어 모두에서 $|d_0|$와 $|d_8|$ 중 높은 값 이상이어야 한다. 추가로 상충 16쌍 중 A의 정답이 긍정일 때 $T>0$, B가 긍정일 때 $T<0$인 쌍의 수와 0인 수를 보고한다. 표본 수는 상황 8개이며 256개를 독립 관측으로 세지 않는다.
- 14개 실측 원본 봉인 후에만 11개 부호 있는 점수 차이를 저장한다. 파생값도 원격 봉인하고 확인한 후 원래 주 판정과 검산을 마치고 이 진단을 채점한다. 두 경로 8과 11을 모두 요구하므로 실행 비용은 두 경로 총시간을 더하고 순차 실행 피크 RSS 중 큰 값을 쓴다. 상충 여부의 순위 진단은 64행 정답률과 별개이며 8번 후보의 채택 판정을 바꾸지 않는다.

### 지목 문장과 읽은 출처를 분리하는 진단의 재현 순서

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/3f192bbaff45c117387d751d5133c7b368812347) · [부호 있는 점수 차이와 순위](../research/evaluations/rtm_repair_memodaydory_factor.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_factorcheck.py) · [주 실험 재현](#마지막-질의-14개-경로의-재현-순서)

두 지목별 읽기 효과를 독립된 식으로 다시 계산한다. 방향과 크기를 분리하기 위해 부호 있는 원본 차이를 먼저 보존한다. 지목을 바꿔도 답이 그대로여야 하는 질문에서 내부 읽기의 영향이 강하면 순위 성능이 낮아질 수 있다. 이 진단은 경험 중 어느 부분이 질문과 관련 있는지를 측정한다. 정보 출처가 실제로 믿을 만한지까지 판단하는 검사는 아니다.

1. 14개 경로의 원본 두 건을 원격에서 확인한 직후, **정답을 열기 전에** 아래 명령으로 11개 차이를 봉인한다. 주 실험의 채점 파일이 이미 있으면 새로 봉인할 수 없다. 기존 결과를 검산할 때는 저장된 원본과 파생값을 사용한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
dy=research/evaluations/rtm_repair_memodaydory
rr=research/results/rtm-dory2-cpu-route-9c89de834
fr=research/results/rtm-dory2-factor-3f192bbaf
route_sha256=$(shasum -a 256 "$rr/route.json" | cut -d " " -f 1)
mkdir "$fr"
python ${dy}_factor.py freeze "$rr" "$route_sha256" "$fr"
```

2. `factor.json`과 `factor.npz`를 별도 커밋으로 원격 연구 브랜치에 올려 확인한다. 이후에만 [주 실험 3단계](#마지막-질의-14개-경로의-재현-순서)의 `score`, `verify`, `detail`을 마친다. 아래 명령은 주 판정을 다시 검산하고 나서 두 번째 봉인을 확인한 값으로 진단한다.

```sh
factor_sha256=$(shasum -a 256 "$fr/factor.json" | cut -d " " -f 1)
python ${dy}_factor.py verify "$rr" "$route_sha256" "$fr" "$factor_sha256" > "$fr/check.json"
```

상충과 불변을 비교하는 순서, 언어별 순서, 같은 상황에서의 비교, 동률, 방향과 0점 수를 각각 검산한다. 순차 비용은 두 경로의 모델 실측을 합산한 것으로 순위를 계산하는 후처리 비용은 제외된다. 8과 11의 결과를 두 통계량에서 같이 사용하므로 두 번 합산하지 않는다. 가상 양언어 문항의 점수로 파일 변조와 봉인 순서를 검사하고, 기존 합성 SQLite 이력과 결합해 14개 경로의 정정·철회 검산부터 11개 차이의 순위 진단까지 확인했다.

```sh
python -m unittest test_repair_memodaydory_factor{,check,archive,replay}
```

## 수학 검증 등록 · 두 보고서에서 같은 항목끼리만 읽기 비중을 옮기기

[공통 점수를 제거한 실험](#출처-간-점수-차이를-반영한-보조-판정)은 상충과 불변에서 반대 효과가 났다. 같은 답을 주는 기록이라도 보고서 하나를 통째로 강조하면 그 안에서 질문과 무관한 항목의 비중이 달라질 수 있다. [원래 개념의 조건부 결합과 정정](concept-freeze-v0.3.md#2-개념-구조)에 맞춰, 서로 대응하는 항목끼리만 비중을 옮길 때 지킬 수 있는 성질과 한계를 계산한다. **이 검사는 대응을 이미 아는 합성 텐서에 한정한다.** 지금 진행 중인 14개 경로의 모델·입력·판정에는 손대지 않는다.

### 전체 읽기와 항목별 읽기의 차이

한 헤드에서 두 보고서가 각 항목에 부여한 확률 질량을 $p_i,q_i$, 각 본문 구간의 조건부 값 벡터를 $u_i,v_i$라 두자. 항목은 서로 겹치지 않고 본문을 모두 덮는다. $P=\sum_i p_i$, $Q=\sum_i q_i$는 양수다. 지목한 출처로 옮길 비율을 $\alpha_i$라고 하면 원래 출력에 더할 값은

$$
\Delta = \sum_i [\alpha_i(p_i+q_i)-p_i]\,(u_i-v_i).
$$

각 항목이 원래 받은 양은 그대로 유지한다. 양쪽 값이 같으면 그 항목은 바뀌지 않는다. 일반적으로 원래 읽기를 복원하려면 헤드별로 $\alpha_i=p_i/(p_i+q_i)$를 써야 한다. 두 질량이 모두 0이면 어떤 비율이든 변화가 없다. 실제 복원 검사는 쓰기 전 입력을 보존하고 개입을 끈 뒤 읽기를 다시 계산한다.

모든 항목의 비율이 $\alpha$로 같을 때 항목별 출력 $F$와 기존 보고서 전체 출력 $W$를 비교한다. $a_i=p_i/P$, $b_i=q_i/Q$, $g_i=\alpha Q u_i-(1-\alpha)P v_i$라 두면

$$
F-W=\sum_i(b_i-a_i)g_i,\qquad
\|F-W\|_2\le \tfrac12\sum_i|b_i-a_i|\,\max_{i,j}\|g_i-g_j\|_2.
$$

첫 식은 두 가중합을 빼서 얻는다. 둘째 식은 양의 계수와 음의 계수의 절댓값 합이 같아 각각 정규화하면 두 볼록결합의 차이가 되므로 성립한다. 항목이 두 개면 등호가 성립한다. 이 한도는 출력 투영이나 잔차 한도를 적용하기 전의 값이다. 전체 방식이 두 항목의 비중을 다르게 매긴 쪽을 택하는 것이 오히려 유리한 예도 검사한다.

### 사전 고정한 검산 범위

- CPU에서 무작위 질의·키·값만 만든다. NumPy 난수 977801, 배치 2개, 질의 헤드 4개, 키 그룹 수 1·2, 차원 3·8, 항목 수 2·3, 비율 0·½·1·항목마다 다름, FP32·FP64를 교차한 64개 구성이다. 같은 구성의 네 비율과 두 정밀도에는 같은 난수를 쓴다. 두 출처의 항목 대응을 하나씩 순환해 어긋나게 만든 대조도 포함한다. 부호를 정하는 언어 정답이나 4B 가중치는 읽지 않는다.
- 두 출처의 원래 항목별 질량, 대응이 맞을 때와 어긋날 때의 변화 벡터, 전체 읽기의 변화 벡터 및 철회 후 원래 읽기를 저장해 원격에서 확인한다. 별도 구현으로 모든 토큰의 확률을 재구성해 변화 벡터, 항목별 합과 구간 밖 확률 보존을 확인한다. 최대 절대 오차는 FP32에서 $10^{-5}$, FP64에서 $10^{-10}$으로 제한한다. 원본을 다시 읽었을 때는 같은 정밀도에서 완전히 일치해야 한다. 비율이 공통일 때만 위의 차이와 한도도 검사한다.
- 두 항목의 스칼라 대조는 $P=Q=1/2$, $a_1,b_1$ 각각 0.1∼0.9를 0.1씩, $\alpha$는 0·½·1, 네 항목 값은 각각 −2·−1·1·2로 둔다. 62,208개 조합을 정수 산술로 검산한다. 두 방식이 읽기 부호를 바꾸는 경우, 양쪽의 항목별 값이 같을 때 원래 출력을 바꾸는 경우 및 옳은 대응만으로 부호 보존을 보장할 수 없는 반례를 기록한다. 양수만 양의 판정으로 센다. 이 유한 격자에서 바뀐 부호 수는 정확도가 아니다.

### 항목별 읽기 보존의 검산 결과

[등록](https://github.com/JDeun/relational-tool-memory/commit/4e1dfe050e4d7b462cbe1ff40278ac4a7e1c707f) · [코드 고정](https://github.com/JDeun/relational-tool-memory/commit/26c999928e662ef278198dc7aab48b4dd3dd0abb) · [합성 원본 봉인](https://github.com/JDeun/relational-tool-memory/commit/8879d7b59ec7690abafb3ed8825833e6519c8cf4) · [설정](../research/results/rtm-dory2-field-4e1dfe050/field.json) · [행별 값](../research/results/rtm-dory2-field-4e1dfe050/field.npz) · [검산 결과](../research/results/rtm-dory2-field-4e1dfe050/check.json)

**대응하는 항목의 값 벡터가 양쪽에서 모두 같을 때는 항목별 읽기가 원래 출력을 보존했다.** 항목의 이름이나 문장만 같은 경우에는 이 성질을 보장할 수 없다. 문맥을 거친 값 벡터가 달라질 수 있기 때문이다. 질문에 불필요한 항목까지 옮기는 위험도 남았다.

| 스칼라 대조 | 경우의 수 | 항목별 방식의 출력 변화 / 부호 변화 | 전체 방식의 출력 변화 / 부호 변화 | 두 방식의 부호 불일치 |
|---|---:|---:|---:|---:|
| 두 항목의 값이 출처 간 각각 같음 | 3,888 | 0 / 0 | 1,728 / 304 | 304 |
| 위 경우를 포함한 전체 | 62,208 | 54,072 / 12,540 | 39,992 / 10,360 | 6,492 |

두 방식이 서로 다른 부호를 낸 6,492개 중 항목별 방식만 원래 부호를 바꾼 경우가 4,336개, 전체 방식만 바꾼 경우가 2,156개였다. 두 항목에 대한 차이의 한도는 62,208개 모두에서 정확히 등호가 됐다. 분모를 40으로 통일한 정수 계산을 별도 배열 연산으로 대조했다.

예를 들어 두 보고서의 전체 비중은 같고 각 보고서 안에서 첫 항목 비중이 90%, 10%라고 하자. 첫 출처의 값은 (1, −2)이며 이쪽으로 비중을 모두 옮긴다.

- 둘째 출처도 (1, −2)라면 원래 읽기 −0.50이 항목별 방식에서는 그대로고 전체 방식에서 +0.70으로 바뀐다.
- 둘째 출처가 (1, 1)이면 원래 +0.85가 항목별 방식에서 −0.50, 전체 방식에서 +0.70이 된다. 첫 항목을 묻고 양쪽에서 같은 값을 줘도 둘째 항목의 차이가 부호를 바꿀 수 있다. **항목끼리 대응시키는 것만으로는 어느 항목이 질문과 관련 있는지 결정되지 않는다.**

[합성 실행](../research/evaluations/rtm_repair_memodaydory_fieldtrial.py)은 한 출처의 항목만 순환해서 대응을 어긋나게 만든 경우까지 계산했다. 64개 구성 모두에서 대응을 틀리면 변화 벡터의 한 성분 이상이 0.00001 넘게 달라졌다. 원래 질의·키·값으로 다시 읽으면 64개 모두 처음과 비트 수준에서 일치했다. 이는 원본에 쓰지 않는 함수의 복원 성질이다. 지속적으로 바뀌는 서비스 메모리의 복원 성능은 따로 평가해야 한다.

[항목별 계산](../research/evaluations/rtm_repair_memodaydory_field.py)을 [전체 토큰 확률 재구성](../research/evaluations/rtm_repair_memodaydory_fieldcheck.py)과 대조했다. 최대 절대 오차는 FP32에서 2.31×10⁻⁷, FP64에서 1.12×10⁻¹⁵ 이내였다. 공통 비율 48개 구성에서 차이의 식과 상한을 검사했고, 그중 두 항목을 쓴 24개에서 등호를 확인했다. 항목별 비율이 다른 나머지 16개에서는 평균 비율 ½로 전체 보고서 대조를 계산했고 공통 비율 수식 검산에서 제외했다.

이 시험은 합성 헤드의 계산 검증이다. 4B 모델에서 실험한 14개 경로의 선택이나 판정은 변경하지 않는다. 항목의 대응과 관련성을 자동으로 찾는 능력, 4B에서의 정답률 및 비용은 검증하지 않았다.

#### 항목별 읽기의 재현

[독립 검산 실행기](../research/evaluations/rtm_repair_memodaydory_fieldproof.py) · [두 항목 정수 산술](../research/evaluations/rtm_repair_memodaydory_fieldgrid.py)

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dy=research/evaluations/rtm_repair_memodaydory
fld=research/results/rtm-dory2-field-4e1dfe050
temp=$(mktemp -d)
python -m unittest test_repair_memodaydory_field{,check,grid,proof}
python ${dy}_fieldtrial.py "$temp"
cmp "$fld/field.npz" "$temp/field.npz"
python ${dy}_fieldproof.py "$fld" 6bf2b0029a2b78056d970ff20f2b90d4c0fb09ed3682fd103dc07a5c59d77205 > "$temp/check.json"
cmp "$fld/check.json" "$temp/check.json"
```

같은 로컬 환경에서 구성을 다시 생성해 원본 두 파일과 검산 결과의 바이트 일치를 확인했다. 다른 환경에서는 PyTorch나 NumPy 버전에 따라 파일이 달라질 수 있다. 저장된 원본만 검산할 때는 재생성과 첫 번째 비교를 생략한다.

## 보조 분석 등록 · 서로 다른 평가 묶음에서 같은 계수로 재현되는가

가장 잘 맞힌 직접 경로를 묶음마다 다시 고르면 하나의 고정된 방법이 낼 결과와 다를 수 있다. 기존 오류 교정·쓰기 한도·반복층 보존 실험의 결과는 이미 알려져 있다. 14개 경로 실측이 진행 중일 때, 새 정답이나 점수 확인에 앞서 다음 비교를 고정한다. **기존 결과와 새 결과의 일관성을 살피는 분석**이다. 새 문항이나 추가 모델 호출은 없으며 원래 주 판정은 그대로 둔다.

| 고정한 방법 | 묶음과 경로 번호 순서 | 합계 |
|---|---|---:|
| 단독, 릿지 직접 X, 직접 Z, 강화 X, 릿지 RTM | 오류 교정 0·5·6·8·7, 반복층 보존 0·1·2·3·4, 마지막 질의 0·1·2·3·4 | 24개 상황, 192행 |
| 단독, 제약을 둔 직접 X, 보고서 차이를 뺀 제약 RTM | 쓰기 한도 0·7·12, 마지막 질의 0·5·6 | 16개 상황, 128행 |
| 단독, 첫 GDP 변화 보존 | 반복층 보존 0·9, 마지막 질의 0·13 | 16개 상황, 128행 |

- 각 행에서 마지막 방법을 앞의 모든 방법과 하나씩 비교한다. 같은 묶음을 여러 분석에 쓰므로 세 행의 표본 수를 더하지 않는다. 두 파일의 원격 봉인과 11개 점수 차이의 별도 원격 봉인 및 주 판정·보조 검산이 끝난 후에만 이 분석을 실행한다.
- 체크포인트, 1회 반복, CPU 6스레드 및 원래 고정한 파일 해시를 확인한다. 한 상황의 두 질문·두 언어·두 지목을 함께 묶어 8개 답의 정답 수 차이를 한 단위로 본다. 정답 수, 상충·불변, 언어, 고친 수·잃은 수, 상황별 승·무·패, 한 상황을 뺄 때 총 차이의 범위를 보고한다. 조건부 참고값으로 각 상황에서 양쪽 방법을 바꿔도 된다고 가정하면 부호를 뒤집는 모든 경우 중 관측한 절대 차이 이상이 나오는 비율을 구한다. 0인 차이도 분모에 포함한다. 인위적으로 만든 상황에서 교환 가능성이 보장되지 않고 대조도 여러 개다. 이 수치를 상용 성능이나 채택의 검정으로 쓰지 않는다.
- 시간과 메모리는 측정 시각·길이·서버 부하와 진단 기록 비용이 다를 수 있어 묶음별로만 본다. 정답당 시간, 측정 배치 8개의 중앙값·p95, 최대 전체·추가 RSS를 기록한다. 마지막 질의의 주 후보 8과 기존 보존 경로 13은 서로 다른 방법이라 합치지 않는다.

## 마지막 질의 14개 경로의 실측 결과

**보고서 전체를 지목한 쪽으로 더 읽게 한 RTM은 채택하지 않았다.** Dory 단독과 33번 층 주 후보가 같은 53개를 맞혔다. 최고 직접 계산은 57개, 기존 릿지 RTM과 제약 RTM은 각각 56개였다. 후보는 단독이 이미 맞힌 답을 유지했지만 틀린 답도 전부 유지했다.

[등록과 재현 순서](#마지막-질의-14개-경로의-재현-순서) · [실측 원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/56ee77b8c62bf3387b0dcef14c5ec19b11e97c30) · [실행 정보](../research/results/rtm-dory2-cpu-route-9c89de834/route.json) · [원본](../research/results/rtm-dory2-cpu-route-9c89de834/route.npz) · [채점](../research/results/rtm-dory2-cpu-route-9c89de834/scores.json) · [검산](../research/results/rtm-dory2-cpu-route-9c89de834/check.json) · [비용과 정정 복원](../research/results/rtm-dory2-cpu-route-9c89de834/detail.json)

2026-12-24 23:15 KST에 GB10에서 워밍업 1건과 본 측정 112건, 프로세스 종료와 잠금 해제를 확인했다. 입력과 고정 계수, 등록 정보, 두 원본의 SHA-256을 두 장치에서 대조했다. 물리 원본과 11개 점수 차이를 순서대로 원격에 봉인해 확인한 뒤 채점했다. Dory2.0 4B FP32, CPU 6스레드, 반복 1회, GDP 묶음 크기 2의 동일 조건이다. 별도 GPU 서버가 실행 중이었다. 배치당 여덟 입력, 경로당 여덟 배치다. 피크는 각 자식 프로세스의 최대 RSS와 실행 직전 대비 최대 증가량이다.

| 번호 | 경로 | 정답 /64 | 상충 / 불변 | 영어 / 한국어 | 총 초 | 배치 중앙값 / p95 초 | 정답당 초 | 전체 / 추가 피크 RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Dory 단독 | 53 | 27 / 26 | 26 / 27 | 237.26 | 29.11 / 32.87 | 4.477 | 17247.7 / 578.0 |
| 1 | 릿지 직접 X | 56 | 27 / 29 | 27 / 29 | 238.34 | 30.10 / 31.69 | 4.256 | 17241.9 / 572.2 |
| 2 | 릿지 직접 Z | 57 | 29 / 28 | 28 / 29 | 234.21 | 28.98 / 32.53 | 4.109 | 17238.7 / 569.0 |
| 3 | 강화 직접 X | 55 | 27 / 28 | 26 / 29 | 234.23 | 29.24 / 32.29 | 4.259 | 17242.4 / 572.7 |
| 4 | 릿지 RTM | 56 | 28 / 28 | 28 / 28 | 237.53 | 29.96 / 32.07 | 4.242 | 17232.7 / 563.0 |
| 5 | 제약 직접 X | 57 | 28 / 29 | 28 / 29 | 239.34 | 29.64 / 32.40 | 4.199 | 17242.2 / 572.5 |
| 6 | 제약 RTM | 56 | 28 / 28 | 28 / 28 | 237.05 | 29.19 / 33.31 | 4.233 | 17232.3 / 562.6 |
| 7 | 19번 층 지목 | 53 | 27 / 26 | 26 / 27 | 236.39 | 29.91 / 31.86 | 4.460 | 17243.7 / 574.0 |
| 8 | 33번 층 지목 · 주 후보 | 53 | 27 / 26 | 26 / 27 | 236.57 | 29.23 / 31.97 | 4.464 | 17239.1 / 569.4 |
| 9 | 42번 층 지목 | 53 | 27 / 26 | 26 / 27 | 235.17 | 29.37 / 31.48 | 4.437 | 17244.5 / 574.8 |
| 10 | 균등 | 54 | 28 / 26 | 27 / 27 | 235.92 | 29.15 / 32.36 | 4.369 | 17247.8 / 578.1 |
| 11 | 반대 | 54 | 28 / 26 | 27 / 27 | 239.06 | 30.03 / 31.98 | 4.427 | 17247.8 / 578.1 |
| 12 | 동일 벡터 직접 판독 | 53 | 27 / 26 | 27 / 26 | 236.64 | 29.99 / 31.59 | 4.465 | 17245.5 / 575.8 |
| 13 | GDP 보존 | 53 | 27 / 26 | 26 / 27 | 237.77 | 29.44 / 32.40 | 4.486 | 17248.1 / 578.4 |

- **벡터와 출력**에서 8·12의 개입 벡터 차이와 8·10·11·12의 개입 전 확률 질량 차이는 최대 0이었다. 8은 64행 모두 점수를 바꿨지만 부호는 유지했다. 단독 대비 점수 변화 절댓값 중앙값은 0.01617이었다. 변화가 결정 경계인 0 쪽으로 가장 많이 향한 행도 원래 거리의 18.80%만 이동했다. 쓰기 상한에 걸린 행은 3개였다. 위치만 달리한 7·9도 단독과 같은 답이었다. 12는 한 건을 고치고 한 건을 잃었다.
- **비용**에서 2와 5는 모두 네 건을 고치고 오답을 새로 만들지 않았다. 사전 규칙상 더 빠른 2가 최고 직접 대조다. 8은 2 대비 총시간 +1.01%, 정답당 시간 +8.63%, 전체 피크 +0.44MiB였다. 피크는 허용 범위였지만 정답당 시간은 기준을 넘었다. 2를 고정하고 배치를 하나씩 뺀 정답당 비용 차이도 +6.86∼+10.20%였다. 대조를 다시 골라도 통과한 경우는 없었다.
- **한계**로 14개 모두 놓친 행이 6개였다. 8과 단독 중에서 고르는 최선의 선택도 53개가 한도다. 단위 변환 같은 질문 자체의 오류도 있어 출처 지목만으로 모든 답이 개선된다고 기대할 근거가 없다.
- **정정·철회**는 봉인한 점수에 512개 합성 이력의 SQLite 조회 491,520건을 결합해 검산했다. 14개 경로 모두 수리와 철회 후 해당 단계의 선택과 예측이 복원됐다. 8에서 출처를 반대로 골랐을 때는 31개만 맞혔다. 실서비스 세션의 롤백 검증과는 범위가 다르다.

### 지목 문장과 본문 개입을 분리한 결과

[재현 순서](#지목-문장과-읽은-출처를-분리하는-진단의-재현-순서) · [두 번째 원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/806e94ce4a068e515d29122ca0410edb224fca60) · [설정](../research/results/rtm-dory2-factor-3f192bbaf/factor.json) · [부호 있는 차이](../research/results/rtm-dory2-factor-3f192bbaf/factor.npz) · [검산](../research/results/rtm-dory2-factor-3f192bbaf/check.json)

같은 질문에서 A와 B를 지목한 원래 점수 차이의 절댓값은 상충과 불변에서 중앙값이 각각 4.6704와 0.6029였다. 반면 실제 읽기 방향을 바꿔 얻은 T의 절댓값은 각각 0.0509와 0.0476이었다. **출처를 지목한 원래 두 입력에는 질문과 관련된 차이가 나타났으나, 보고서 전체의 읽기 비율을 바꿔 얻은 효과에서는 두 종류가 잘 구별되지 않았다.** 절댓값으로 순위를 정하고, 동률은 반점으로 처리했다.

| 통계량 | 전체 AUROC | 영어 / 한국어 | 같은 상황·언어에서 상충이 더 큰 수 | 상충 방향 정답 |
|---|---:|---:|---:|---:|
| T | 0.4922 | 0.4219 / 0.5156 | 8/16 | 12/16 |
| B | 0.9141 | 0.9375 / 0.9063 | 16/16 | 15/16 |
| d0 | 0.9141 | 0.9375 / 0.9063 | 16/16 | 15/16 |
| d1 | 0.9336 | 0.9531 / 0.9219 | 16/16 | 15/16 |
| d2 | 0.8906 | 0.8750 / 0.8906 | 14/16 | 15/16 |
| d3 | 0.8750 | 0.9688 / 0.7656 | 15/16 | 15/16 |
| d5 | 0.9023 | 0.9219 / 0.8906 | 16/16 | 15/16 |
| d8 | 0.9063 | 0.9375 / 0.8750 | 15/16 | 15/16 |
| d10 | 0.9141 | 0.9375 / 0.9063 | 16/16 | 15/16 |
| d11 | 0.9141 | 0.9375 / 0.8906 | 15/16 | 15/16 |
| d12 | 0.8906 | 0.8750 / 0.8906 | 15/16 | 14/16 |

T의 AUROC 0.4922는 단독 0.9141, 주 후보 0.9063과 최고 직접 대조의 순위 성능에 못 미쳤다. 두 경로 8과 11을 순차로 쓰는 T와 B의 공통 비용은 총 475.63초, 전체 / 추가 피크 17,247.8 / 578.1MiB다. T는 비용을 더 쓸 근거를 보이지 못했다. 같은 상황·언어 안에서 비교한 수에는 별개의 두 질문이 필요하므로 단일 질문을 받을 때의 정책으로 사용할 수 없다.

### 세 묶음에서 반복한 고정 대조

[비교 사전 등록](https://github.com/JDeun/relational-tool-memory/commit/c3d90f4259e062467e753314d73b943161ad0557) · [분석 코드](../research/evaluations/rtm_repair_memodaydory_fixedcompare.py) · [상황 단위 검산](../research/evaluations/rtm_repair_memodaydory_cluster.py) · [묶음별 결과와 자원](../research/results/rtm-dory2-cpu-route-9c89de834/fixed.json)

**기존 릿지 RTM은 192개에서 단독보다 8개 더 맞혔고 직접 X보다 4개 적게 맞혔다.** 차이는 상황 24개를 단위로 봐야 한다. 릿지 RTM이 단독보다 잘한 상황은 9개, 같은 상황은 14개, 부진한 상황은 1개였다. 언어별로는 RTM 영어 87·한국어 74개, 직접 X는 86·79개였다. 시험 중 일부의 결과가 이미 알려진 상태였으므로 새 독립 검증으로 간주하지 않는다.

| 내부 방식 | 비교 대상 | 정답 수 내부 / 대조 | 고친 수 / 잃은 수 | 상황 승 / 무 / 패 | 한 상황 제외 시 순증 | 양측 부호 순열 비율 |
|---|---|---:|---:|---:|---:|---:|
| 제약 | 단독 | 117 / 112 | 6 / 1 | 5 / 10 / 1 | 3∼6 | 0.1875 |
| 제약 | 제약 직접 X | 117 / 119 | 0 / 2 | 0 / 14 / 2 | -2∼-1 | 0.5000 |
| GDP 보존 | 단독 | 107 / 107 | 0 / 0 | 0 / 16 / 0 | 0∼0 | 1.0000 |
| 릿지 | 단독 | 161 / 153 | 11 / 3 | 9 / 14 / 1 | 6∼10 | 0.0762 |
| 릿지 | 직접 X | 161 / 165 | 6 / 10 | 4 / 15 / 5 | -5∼-2 | 0.4922 |
| 릿지 | 직접 Z | 161 / 164 | 7 / 10 | 2 / 17 / 5 | -4∼-2 | 0.4531 |
| 릿지 | 강화 직접 X | 161 / 162 | 9 / 10 | 5 / 14 / 5 | -4∼1 | 1.0000 |

제약과 GDP 보존은 각각 128개이며 릿지와 표본 일부가 겹친다. 제약 RTM은 제약 직접 X보다 두 건 적었고 16개 상황 중 더 맞힌 상황은 없었다. 제약 RTM은 명시적 출처 차이를 제외하고 직접 X는 사용한다. GDP 보존과 단독은 128개에서 개별 답도 모두 같았다. 실행 환경과 개입 관련 진단 비용이 달라 서로 다른 묶음의 시간을 더하지 않았다. 양측 부호 순열 비율은 상황별 교환 가능성을 가정한 참고값이다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dy=research/evaluations/rtm_repair_memodaydory
route_sha256=3446649e36cb6e4a76d9707f6ad5253d0989da8d6e6e7f1c7a8659add425906f
factor_sha256=1132bd62c0548a954568303b0e4c252b1ba558aaedb0a6abc8b00180f0c6e8a5
temp=$(mktemp -d)
python ${dy}_fixedcompare.py "$route_sha256" "$factor_sha256" > "$temp/fixed.json"
cmp "$temp/fixed.json" research/results/rtm-dory2-cpu-route-9c89de834/fixed.json
```

## 추가 등록 · 같은 질문에서 지목만 바꾼 두 내부 상태의 차이

[14개 경로](#마지막-질의-14개-경로의-실측-결과)에서 보고서 전체를 다시 읽은 효과로는 상충과 불변을 구별하기 어려웠다. 반면 같은 질문에서 지목만 바꾼 두 응답의 점수 차이는 AUROC 0.9141이었다. 이번에는 **보고서 전체의 주의를 옮기지 않고 지목에 따라 이미 갈라진 답 직전의 두 상태를 이용한다.** 지목에 별 반응이 없으면 개입을 줄인다. 출처가 실제로 맞는지는 이전처럼 개입 이력의 별도 문제다. 새 시험이 이력을 새로 관측하거나 언제나 두 출처의 정답이 다르다고 가정하지 않는다.

- 새로운 한영 8개 상황, 64개 입력을 사용한다. 질문 배정 난수 978001, 배치 안 경로 순서 난수 978002다. 앞선 7개 묶음 문장과 중복되지 않아야 한다. GB10 Dory2.0 4B FP32, CPU 6스레드, GDP 묶음 2, 반복 1회, 쌍의 공통 구간 공유, 동일한 두 계수 파일을 유지한다. 같은 질문과 본문에서 A·B 지목만 교체한 두 입력은 전 경로에서 같이 처리하고 시간과 메모리에 모두 포함한다. 다른 질문이나 번역문을 함께 참조하지 않는다.
- 0∼6은 직전 실험과 동일하다. 7은 직전 주 후보인 33번 층 본문 개입을 유지한다. **8이 주 후보**다. 0부터 세어 마지막 전체 어텐션인 42번 층의 출력에서 다음 수식을 적용한다. 9는 위치만 48번 층으로 바꾼 탐색 대조, 10은 42번 층에서 항상 적용, 11은 같은 층에서 부호를 반대로 쓴다. 12는 8과 같은 변화 벡터를 구하되 원래 출력을 끝까지 계산한 후 최종 정규화 직전에 한 번 더한다. 추가 모델 호출은 없다.
- 답 직전의 두 상태 $h_A,h_B$에서 기준 모델의 마지막 정규화와 Yes·No 판독 가중치로 중간 점수 $m_A,m_B$를 얻는다. 이는 최종 점수를 미리 본 값이 아니다. $d=(h_A-h_B)/2$, $C=0.05\min(\|h_A\|,\|h_B\|)$, $r=|m_A-m_B|$라 놓는다. $g=r/(r+\ln 3)$이며 $\ln 3$은 이전 보조 시험에서 고정한 차이 기준이다. $d$를 길이 $C$ 이내로 자른 뒤 $g$를 곱한 벡터를 A에는 더하고 B에서는 뺀다. 평균 상태를 보존한다. 10만 $g=1$을 쓴다. $d=0$이면 아무것도 쓰지 않는다.
- 13·14·15는 각각 단독·릿지 직접 Z·릿지 직접 X의 최종 점수에서 같은 $g$를 계산해 $m_A+g(m_A-m_B)/2$와 $m_B+g(m_B-m_A)/2$를 직접 출력한다. 이 대조들도 각각 처음부터 모델을 실행해 시간을 잰다. 중간 상태와 별개로 최종 점수만 보정해도 가능한 개선인지 비교한다.
- 8은 7보다 정답이 2개 이상 늘고 상충과 불변이 모두 감소하지 않아야 한다. 단독, 직접 1·2·3·5·12·13·14·15, 기존 내부 4·6, 항상 개입과 부호 반전 10·11을 각각 정답 수에서 이겨야 한다. 최고 직접 대조는 정답 내림차순, 총시간과 번호 오름차순으로 정한다. 그 대조 대비 정답당 시간과 전체 피크 RSS가 각각 105% 이내여야 한다. 9는 주 후보로 바꾸지 않는다.
- 8·10·11·12의 벡터를 저장한다. 쌍별 반대 방향, 8과 12의 동일성, 11과의 반전, 10과의 배율, 직접 13∼15의 재계산을 FP32 절대 오차 $10^{-6}$, 상대 오차 $10^{-5}$ 안에서 확인한다. 주 실험 중 비교 기준은 바꾸지 않는다. 구현과 질문을 원격에 고정하고 워밍업 1회 및 본 측정 128회 종료 후 원본 두 건을 원격에 봉인해 확인한 뒤에만 채점한다. 출처 선택과 정정·철회 검사, 시간 분포, 전체 및 추가 RSS도 검산한다.

### 같은 질문의 두 상태를 비교하는 16개 경로의 재현 순서

[등록](https://github.com/JDeun/relational-tool-memory/commit/a558ca5caf4721889dbcc2773ca31b98f8ff0611) · [문장과 구현 고정](https://github.com/JDeun/relational-tool-memory/commit/b77c489975b07df4502b9112c2999925b6267614) · [문항](../research/evaluations/rtm_repair_memodaydory_contrast_cases.py) · [내부 개입](../research/evaluations/rtm_repair_memodaydory_contrast_model.py) · [실행기](../research/evaluations/rtm_repair_memodaydory_contrast_run.py) · [채점](../research/evaluations/rtm_repair_memodaydory_contrast_score.py) · [검산](../research/evaluations/rtm_repair_memodaydory_contrast_check.py)

2026-12-24 23:22:42 KST에 GB10에서 한 번 시작했다. 선행 경로 112건의 종료, 두 차례의 원격 봉인, 주 판정과 보조 검산을 마쳤다. 기존 서버가 GPU를 사용하고 있었으며 연구 잠금 두 개는 비어 있었다. 실제 입력을 읽는 토크나이저와 두 계수의 사전 검사가 통과한 뒤 CPU로만 실행했다. GPU 훈련은 계속 보류했다.

합성 텐서로 36개 정밀도·위치·개입 조건에서 구간 공유 구현과 별도 구현의 점수, 방향, 크기와 신뢰 계수를 비교했다. 마지막 층에서의 직접 판독 일치, 예외 후 상태 해제, 부호 반전, 0인 상태, 정정과 철회 검사도 통과했다. 로컬 회귀 검사 452개와 R9749∼R9751을 확인했다. 아직 새 4B 경로 결과를 채점하지 않았다.

#### 1. 입력 준비

문장 96개는 지난 일곱 묶음에 쓴 672개 문장과 겹치지 않는다. API, MCP, 라이브러리, 프레임워크에 관한 한영 보고서는 가상이다. 모델은 16개 경로에서 한 번에 한 배치만 실행한다. 모든 시간에는 한 질문에 대한 두 지목의 계산이 포함된다. 단일 지목 요청의 지연으로 해석하지 않는다.

| 입력 | SHA-256 |
|---|---|
| [questions.npz](../research/results/rtm-dory2-cpu-contrast-a558ca5ca/questions.npz) | `7f81cac66c17a70795f6a76c52ed263859d1015bb3761c372f24cbff72731e28` |
| [weights.npz](../research/results/rtm-dory2-cpu-mistake-db514a2a1/weights.npz) | `cf66916ca18f64298945f37ba0417218bdae93ba27481b6a1f8a4ad677e4d227` |
| [frozen.npz](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/frozen.npz) | `ea39483685d58c90d963d3bad7c314a4a46c26e4fb4702d6b6d3f994f1d71c31` |
| code.tgz | `7bb4987dde37e63c7e613a6b09f2b83eccd0f26010912eb56acdfc1453625557` |

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dy=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_contrast_{cases,model,run,check,score}
temp=$(mktemp -d)
python ${dy}_contrast_prepare.py "$temp"
rr=research/results/rtm-dory2-cpu-contrast-a558ca5ca
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
cmp "$temp/questions.npz" "$rr/questions.npz"
work=$(mktemp -d)
export COPYFILE_DISABLE=1
cp "$rr/questions.npz" "$mf/weights.npz" "$bw/frozen.npz" "$work/"
tar --no-xattrs -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,compact,mistake_run,delta,inner,pulse_model,pulse_run,boundwrite_run,route,routespans,contrast_model,contrast_run}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
(cd "$work" && shasum -a 256 code.tgz questions.npz weights.npz frozen.npz > files.sha256)
```

코드 압축 파일은 다시 만들 때 파일 시각에 따라 해시가 달라질 수 있다. GB10의 새 폴더에 코드 묶음, 질문, 해시 목록을 옮겼고 기존 계수 두 건은 서버에서 복사했다. 문항 배정이나 채점 코드는 실측에 쓰지 않는다.

#### 2. 비어 있는 실행 폴더에서만 진행

```sh
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/contrast-a558ca5ca"
test ! -e out
cp ../route-9c89de834/weights.npz ../route-9c89de834/frozen.npz .
sha256sum -c files.sha256
tar -xzf code.tgz
mkdir out
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" "$PYTHONPATH/rtm_repair_memodaydory_contrast_run.py" "$PWD/../checkpoint" "$PWD/out" --preflight
test -z "$(ls -A out)"
echo token-marks-verified
date
nvidia-smi --query-compute-apps=pid,name --format=csv
nvidia-smi --query-gpu=utilization.gpu --format=csv
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/contrast-a558ca5ca"
sha256sum -c files.sha256
test ! -e lock.pid
test ! -e compute.log
test -z "$(ls -A out)"
prior=../route-9c89de834
test -s "$prior/out/route.json"
test -s "$prior/out/route.npz"
test "$(find "$prior/out" -name "batch-*.npz" -size +0c | wc -l)" -eq 112
if ps -p "$(cat "$prior/lock.pid")" >/dev/null; then exit 1; fi
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" -c "from pathlib import Path; from rtm_repair_memodaydory_core import HASHES,hashlib; base=Path('../checkpoint'); assert all(hashlib.file_digest((base/name).open('rb'),'sha256').hexdigest()==digest for name,digest in HASHES.items())"
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -e lock.pid; test ! -e compute.log
nohup flock -n ../cpu.lock nice -n 12 "$HOME/llm/eval-venv/bin/python" -u "$PYTHONPATH/rtm_repair_memodaydory_contrast_run.py" "$PWD/../checkpoint" "$PWD/out" > compute.log 2>&1 < /dev/null &
echo $! > lock.pid
```

#### 3. 원본을 원격에 봉인한 뒤 검산

워밍업 한 건, 본 측정 128건과 통합 원본, 잠금 해제 및 프로세스 종료를 확인한다. GB10의 `out/contrast.json`과 `out/contrast.npz`를 로컬 `$cc`에 회수한다. 양쪽에서 해시와 실행 정보, 등록 번호, 고정 입력과 체크포인트를 확인한다. **두 파일을 먼저 원격 연구 브랜치에 커밋·푸시해 확인한 뒤에만** 다음 명령을 순서대로 실행한다. 사전에 봉인할 추가 진단은 현재 없다.

```sh
dy=research/evaluations/rtm_repair_memodaydory
cc=research/results/rtm-dory2-cpu-contrast-a558ca5ca
contrast_sha256=$(shasum -a 256 "$cc/contrast.json" | cut -d " " -f 1)
python ${dy}_contrast_score.py score "$cc" "$contrast_sha256" > "$cc/scores.json"
python ${dy}_contrast_score.py verify "$cc" "$contrast_sha256" > "$cc/check.json"
python ${dy}_contrast_score.py detail "$cc" "$contrast_sha256" > "$cc/detail.json"
```

시간과 최대 상주 메모리는 직전 경로와 같은 범위에서 기록한다. 공통 입력 준비, 모델을 처음 불러오는 시간, 자식 프로세스 생성, 파일 저장은 제외한다. 모델 내부에서 두 점수를 판독하고 변화량과 진단값을 계산한 시간은 포함한다.

## 수학 검증 등록 · 출처 지목의 점수 차이만 키워서 바꿀 수 있는 답

[지목만 바꾼 두 상태 비교](#같은-질문의-두-상태를-비교하는-16개-경로의-재현-순서)의 13∼15번은 최종 점수 차이를 키운다. 그 차이가 클 때 더 강하게 반응하도록 함수를 바꾼다면 어떤 답까지 바꿀 수 있는지 계산한다. 16개 경로를 측정하는 동안 합성 수학 검증을 먼저 한다. 현재 실측에 새 후보·학습·채점 기준을 추가하지 않는다. 이후의 실측 상한은 **답을 알고 계산한 진단**으로만 기록한다.

한 질문에서 A와 B를 지목했을 때의 점수가 $x,y$이고 증폭 계수가 $0\le g\le1$이면 두 점수는 다음과 같다.

$$
x'=x+g(x-y)/2,\qquad y'=y-g(x-y)/2.
$$

두 값의 평균은 고정되고 차이는 원래의 $1+g$배다. 양수일 때만 긍정이다. 처음부터 두 답이 다르면 그 부호를 바꾸지 못한다. 두 답이 같아도 평균에서 멀어지는 두 방향 중 한쪽만 0을 건널 수 있다. 0에서 시작하거나 0으로 끝나면 부등호의 방향도 중요하다.

- 저장된 FP32 입력을 정확한 이진 유리수로 바꿔 0, 1, 그 사이에서 새 점수가 0인 모든 경계와 인접 경계의 중점을 검사한다. 열린 구간 안에서는 두 부호가 일정하다. 동점은 별도 검사한다. 같은 질문의 두 지목은 항상 하나의 계수를 공유한다.
- 무개입, 모든 질문에 공통인 계수, $|x-y|$가 클수록 작아지지 않는 계수, 질문별로 자유로운 계수를 차례로 비교한다. 단조 조건에서는 같은 차이에 같은 계수를 써야 한다. 차이별로 묶어 계수의 순서를 보존하며 정답 수를 최대로 하는 동적 계획법을 쓴다. 이 네 값의 순서를 확인하고, 별도의 방법으로 각각 다시 검산한다.
- 합성 대조에서 점수는 각각 −5·−3·−1·0·1·3·5 중 하나다. 두 질문의 점수 네 개와 가능한 정답 부호 네 개의 38,416개 조합을 모두 검사한다. 정확히 동률인 경우와 아주 작은 부동소수점 수도 따로 시험한다. 합성 격자에는 실제 문항, 언어 모델 상태, 도구 응답이 없다.
- 실측 128건이 모두 끝나고 원본을 원격에 봉인해 확인한 뒤, 원래의 채점·독립 검산·정정과 철회 검사가 모두 끝난 경우에만 후속 계산을 한다. 고정된 시작 점수 0·2·1의 32쌍을 각각 사용한다. 정해진 직접 경로 13·14·15와 비교하고, 8·10·12가 각 질문에서 자유로운 증폭으로도 만들 수 없는 답을 낸 쌍 수 및 그 쌍에서 고친 수와 잃은 수를 센다. **표현할 수 없다는 사실 자체는 개선이 아니다.** 이 상한은 임의의 직접 계산이나 내부 RTM 전체에 적용되지 않는다. 사후 분석의 계산 시간을 물리 경로의 시간에 합산하지 않는다.

### 두 지목의 점수 차이를 키우는 방법의 수학 검산

[등록](https://github.com/JDeun/relational-tool-memory/commit/becf60f96199b7388a0f2decb4770d7e1b99ec9f) · [계산 코드 고정](https://github.com/JDeun/relational-tool-memory/commit/8b17ba5946f64942b2094c3d284e0c8f953c0f60) · [경계별 계산](../research/evaluations/rtm_repair_memodaydory_gain.py) · [이분 매칭 검산](../research/evaluations/rtm_repair_memodaydory_gaincheck.py) · [합성 격자 전체 집계](../research/results/rtm-dory2-gain-becf60f96/grid.json)

**두 질문에서 출처별 점수 차이가 같아도 하나는 증폭해야 하고 다른 하나는 그대로 둬야 할 수 있다.** 예를 들어 두 질문 모두 A와 B의 점수가 (5, 1)이라면 차이는 4다. 계수가 ½ 이상일 때 B 점수만 0 이하로 내려간다. 첫 질문의 정답이 긍정·부정이고 둘째가 긍정·긍정이면 차이만 보는 같은 함수로는 네 개 중 세 개까지 맞힌다. 질문마다 어느 답이 맞는지 안다면 네 개가 가능하다. 이 경우는 점수 차이 외의 정보가 왜 필요할 수 있는지 보여 준다.

| 계수 허용 범위 | 4개 모두 도달 가능한 조합 | 앞 단계보다 정답 상한이 높아진 조합 |
|---|---:|---:|
| 0 고정 | 2,401 | 해당 없음 |
| 공통 계수 하나 | 3,529 | 8,064 |
| 점수 차이의 크기에 따라 단조 증가 또는 유지 | 3,593 | 256 |
| 쌍별 독립 선택 | 3,721 | 512 |

네 답의 정답 조합을 모두 넣은 38,416건에서 세 계산을 대조했다. 빈도는 이 격자의 정의에 따라 달라진다. **실제 언어 모델의 문항 정확도나 단조 함수의 학습 성능을 추정할 수 있는 표본은 아니다.**

1. 모든 부호가 일정한 구간과 경계를 따로 계산했다. 차이가 같은 질문은 묶고, 차이가 작은 묶음부터 각 계수 이하에서 가능한 앞 묶음들의 최대 정답 수를 더했다.
2. 정답을 늘리는 경계를 통과하면 다른 정답을 잃는 경계도 반드시 통과해야 하는 경우에 두 경계를 연결했다. 서로 충돌하지 않는 요청은 필요한 하한의 누적 최댓값을 택하면 동시에 만족시킬 수 있다. 같은 경계에서는 엄격 부등호와 등호 포함 여부를 구분한다. 이 이분 그래프의 최대 매칭 크기만큼은 요청을 포기해야 하며 그 수로 충분하다. 이렇게 계산한 값이 모두 첫 방법과 일치했다.
3. 이 정수 격자에만 한정하면 구간 안의 경계는 ½뿐이다. 0, ¼, ½, ¾, 1의 조합을 별도 정수 연산으로 전수 대조해 정답 수 분포를 확인했다. 극소수와 경계·동률 처리 및 실측 자료를 조기에 읽지 못하도록 막는 검사는 합성 입력으로 진행했다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
dy=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_gain{,audit,check}
temp=$(mktemp -d)
python ${dy}_gain.py grid > "$temp/grid.json"
cmp "$temp/grid.json" research/results/rtm-dory2-gain-becf60f96/grid.json
```

#### 16개 경로의 주 검산 이후에만 실행하는 추가 진단

[16개 경로 재현 순서](#같은-질문의-두-상태를-비교하는-16개-경로의-재현-순서)의 원본 봉인과 `score`, `verify`, `detail` 순서를 유지한다. 모든 검산을 마친 뒤 같은 실행 정보 해시로 아래 명령을 사용한다. `outside`는 원래 점수 쌍에서 계수 하나로 만들 수 없는 이진 답 쌍과 그 안의 수정·손실 수다. 직접 경로 자체에 이런 사례가 있으면 실수 연산과 FP32 반올림의 차이부터 확인한다. 추가 진단으로 예측을 교체하지 않는다.

```sh
cc=research/results/rtm-dory2-cpu-contrast-a558ca5ca
contrast_sha256=$(shasum -a 256 "$cc/contrast.json" | cut -d " " -f 1)
python ${dy}_gain.py audit "$cc" "$contrast_sha256" > "$cc/gain.json"
```

## 같은 질문의 두 상태를 비교한 16개 경로의 결과

**주 후보는 출처에 따라 정답이 달라져야 하는 입력 한 건을 고쳤고 정답을 유지해야 하는 입력 두 건을 잃었다.** Dory 단독 51/64, 주 후보 50/64, 기존 제약 RTM과 최고 직접 계산은 각각 52/64였다. 비용 기준을 통과했지만 정확도 기준에 미달해 주 후보를 채택하지 않았다.

[등록과 재현 순서](#같은-질문의-두-상태를-비교하는-16개-경로의-재현-순서) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/441710576bcc845e4fabf55f58626d4bc0d63ad8) · [실행 정보](../research/results/rtm-dory2-cpu-contrast-a558ca5ca/contrast.json) · [원본](../research/results/rtm-dory2-cpu-contrast-a558ca5ca/contrast.npz) · [채점](../research/results/rtm-dory2-cpu-contrast-a558ca5ca/scores.json) · [검산](../research/results/rtm-dory2-cpu-contrast-a558ca5ca/check.json) · [비용과 복원](../research/results/rtm-dory2-cpu-contrast-a558ca5ca/detail.json)

2026-12-25 00:19 KST에 워밍업 한 건, 본 측정 128건, 통합 원본, 프로세스 종료와 잠금 해제를 확인했다. 질문과 계수, 등록 정보와 두 원본의 해시를 대조했다. 원격 커밋을 확인한 뒤 채점, 독립 검산, 세부 검산을 차례로 실행했다. Dory2.0 4B FP32, GB10 CPU 6스레드, GDP 묶음 2, 한 번의 반복을 썼다. 별도 GPU 서버가 실행 중이었다.

| 번호 | 경로 | 정답 /64 | 상충 / 불변 | 영어 / 한국어 | 총 초 | 배치 중앙값 / p95 초 | 정답당 초 | 전체 / 추가 피크 RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Dory 단독 | 51 | 25 / 26 | 27 / 24 | 209.83 | 25.76 / 28.73 | 4.114 | 17112.8 / 439.2 |
| 1 | 릿지 직접 X | 46 | 24 / 22 | 24 / 22 | 206.61 | 25.58 / 28.19 | 4.492 | 17113.1 / 439.4 |
| 2 | 릿지 직접 Z | 47 | 23 / 24 | 25 / 22 | 206.08 | 25.20 / 28.83 | 4.385 | 17113.0 / 439.3 |
| 3 | 강화 직접 X | 48 | 26 / 22 | 24 / 24 | 206.91 | 25.61 / 27.85 | 4.311 | 17113.1 / 439.4 |
| 4 | 릿지 RTM | 51 | 24 / 27 | 26 / 25 | 206.93 | 25.92 / 27.65 | 4.057 | 17109.9 / 436.2 |
| 5 | 제약 직접 X | 51 | 26 / 25 | 27 / 24 | 210.12 | 26.19 / 29.04 | 4.120 | 17112.9 / 439.3 |
| 6 | 제약 RTM | 52 | 25 / 27 | 27 / 25 | 210.40 | 26.36 / 28.16 | 4.046 | 17109.7 / 436.0 |
| 7 | 33번 본문 지목 | 51 | 25 / 26 | 27 / 24 | 210.46 | 26.34 / 28.23 | 4.127 | 17113.9 / 440.2 |
| 8 | 42번 조건부 · 주 후보 | 50 | 26 / 24 | 27 / 23 | 208.58 | 26.33 / 27.84 | 4.172 | 17114.9 / 441.2 |
| 9 | 48번 조건부 | 49 | 26 / 23 | 27 / 22 | 208.32 | 26.21 / 28.00 | 4.251 | 17115.0 / 441.3 |
| 10 | 42번 항상 | 50 | 26 / 24 | 27 / 23 | 210.23 | 26.16 / 28.15 | 4.205 | 17114.5 / 440.8 |
| 11 | 42번 반전 | 46 | 21 / 25 | 24 / 22 | 207.73 | 26.05 / 27.81 | 4.516 | 17115.0 / 441.3 |
| 12 | 동일 벡터 직접 판독 | 51 | 27 / 24 | 28 / 23 | 210.12 | 26.41 / 27.80 | 4.120 | 17114.8 / 441.1 |
| 13 | 단독 점수 증폭 | 52 | 26 / 26 | 28 / 24 | 212.52 | 26.37 / 28.98 | 4.087 | 17112.9 / 439.2 |
| 14 | Z 점수 증폭 | 48 | 24 / 24 | 26 / 22 | 212.67 | 26.85 / 28.63 | 4.431 | 17112.8 / 439.1 |
| 15 | X 점수 증폭 | 49 | 27 / 22 | 26 / 23 | 204.85 | 25.13 / 27.84 | 4.181 | 17113.1 / 439.4 |

- **처리 비용**은 8이 13에 비해 총시간이 1.86% 짧고 정답 하나당 시간이 2.07% 길었다. 전체 피크는 2.07MiB 더 높았다. 13을 고정하고 한 배치씩 제외한 정답당 시간 차이는 +0.57∼+3.40%로 여덟 번 모두 한도 이내였다. 피크는 자식 프로세스 RSS의 최댓값과 실행 직전 대비 증가량의 최댓값이다. 배치당 여덟 입력, 경로당 여덟 배치로 p95는 소표본 추정이다. 모델 적재와 공통 입력 준비, 프로세스 시작, 파일 저장을 제외했다.
- **개입의 크기**는 8의 계수 중앙값 0.7485, 반차가 쓰기 한도를 넘은 입력 52개였다. 64개 모두 점수를 바꿨고 답은 세 개만 바뀌었다. 8과 12의 벡터 차이, 8과 11의 합, 쌍별 벡터 합의 최대 절댓값은 0이었다. 10과 배율 비교 오차는 최대 $5.79\times10^{-8}$ 미만, 직접 13∼15의 점수 검산 오차는 $4.17\times10^{-7}$ 미만이었다. 10과 8의 정답 수는 같아도 서로 한 건씩 더 맞혔다.
- **정정과 철회**는 SQLite로 재현한 512개 합성 이력의 조회 491,520건을 봉인한 16개 경로의 응답과 결합해 검산했다. 이력의 정정과 철회 뒤 예상한 선택과 답이 복원됐다. 반대로 출처를 고르면 주 후보는 30개만 맞혔다. Dory의 반복은 추가 관측으로 세지 않았다. 실제 고객 세션이나 GPU 실행의 검증 범위는 아니다.

### 증폭만으로 재현할 수 있었던 답

[진단 등록](https://github.com/JDeun/relational-tool-memory/commit/becf60f96199b7388a0f2decb4770d7e1b99ec9f) · [재현 명령](#16개-경로의-주-검산-이후에만-실행하는-추가-진단) · [상한과 재현 불가 사례](../research/results/rtm-dory2-cpu-contrast-a558ca5ca/gain.json)

앞선 세 검산을 마치고 나서 계획한 진단을 실행했다. 두 점수의 평균을 고정하고 차이를 1∼2배로 늘리는 경우다. 아래 공통·단조·자유 상한은 **정답을 알고 계수를 고른 사후 최대치**다. 나머지 두 열은 실측이다.

| 출발 점수 | 원래 정답 수 | 고정한 방식의 실측 | 공통 상한 | 단조 상한 | 쌍별 자유 상한 |
|---|---:|---:|---:|---:|---:|
| 0 단독 | 51 | 13에서 52 | 52 | 53 | 53 |
| 2 직접 Z | 47 | 14에서 48 | 49 | 49 | 49 |
| 1 직접 X | 46 | 15에서 49 | 50 | 51 | 51 |

8과 10의 답은 32쌍 모두 단독 점수에 쌍마다 다른 증폭률을 적용해 재현할 수 있는 범위에 있었다. 같은 계수로 모든 답을 재현했다는 뜻은 아니다. 12는 그 범위 밖 한 쌍에서 단독의 오답 하나를 고쳤다. 직접 13·14·15는 각자 해당 출발점의 범위 밖으로 나간 쌍이 없었다. 직접 Z를 출발점으로 삼으면 8·10·12가 범위 밖인 쌍은 각각 6·4·4개, 직접 X에서는 7·6·6개였다.

추가로 봉인한 결과에서 실패 원인을 살폈다. 8이 맞힌 답은 13도 전부 맞혔다. 6과 13은 동점이지만 서로 네 건씩 더 맞혔다. 6은 아홉 건을 모두 부정에서 긍정으로 바꿔 다섯 건을 고치고 네 건을 잃었다. 42번과 48번, 최종 판독에서 A와 B의 상대적 순서는 32쌍 모두 일치했다. 단순히 층별 순서가 일치한다는 사실만으로 불변 손실을 거를 수 없다. 전 경로가 같이 놓친 입력은 다섯 개였다. 여덟 상황에서 질문과 언어, 지목을 바꾼 실험으로 일반 도구에 대한 우위가 입증되지는 않았다.

```sh
python - <<'PY'
import numpy as np
from rtm_repair_memodaydory_contrast_prepare import TEST
from rtm_repair_memodaydory_mistake_prepare import targets
y=targets(TEST)[0].reshape(32,2)
with np.load('research/results/rtm-dory2-cpu-contrast-a558ca5ca/contrast.npz') as f:
    s=f['scores'].reshape(16,32,2)
    d=f['diag'].reshape(5,32,2,6)[...,0]
ok=(s>0)==y
print('common errors',(~ok.any(0)).sum())
for a,b in [(8,13),(6,13),(6,0),(8,0),(8,10),(8,12)]:
    print(a,b,(ok[a]&~ok[b]).sum(),(ok[b]&~ok[a]).sum(),((s[a]>0)!=(s[b]>0)).sum())
print('equal gap signs',np.all(np.sign(np.diff(d[:2],axis=2))==np.sign(np.diff(s[0],axis=1))))
print('changed',np.unique(np.stack([s[0]>0,s[6]>0],-1)[ok[0]!=ok[6]],axis=0))
print('prior both no',((s[0]<=0).all(-1)[(ok[0]!=ok[8]).any(-1)]))
PY
```

## 추가 등록 · 두 지목에서 중간 판독이 같은 답을 지지할 때

[16개 경로의 결과](#같은-질문의-두-상태를-비교한-16개-경로의-결과)에서 차이를 키우는 것만으로 불변 문항 두 개를 잃었다. 이제 **제약 RTM의 기존 쓰기 이후에 두 출처가 같은 답을 지지하는지에 따라 차이를 줄이거나 키운다.** 과거에 맞춰 둔 계수는 그대로 쓰고 이번 질문에서의 두 판독을 이용한다. 중간 판독의 일치가 실제 두 보고서의 의미 일치를 보장하지는 않는다. 새로 관측한 출처 이력이나 독립된 증거로도 세지 않는다.

- 새로운 한영 8개 상황, 질문 2개, 언어 2개, 지목 2개로 64개 입력을 만든다. 질문 배치 난수 978301, 경로 순서 난수 978302다. 문장은 앞선 여덟 묶음과 겹치지 않아야 한다. GB10 CPU, Dory2.0 4B FP32, 6스레드, GDP 묶음 크기 2, 1회 반복, 쌍의 공통 구간 공유를 유지한다. 모든 경로에서 한 질문에 A와 B 지목을 함께 계산한다. 다른 질문이나 번역문에서 정보를 가져오지 않는다. 추가 모델 호출이나 훈련은 없다.
- 0∼6은 직전과 동일하다. 7은 직전 주 후보인 42번 층의 조건부 증폭이다. **8이 유일한 주 후보**다. 6의 제약 RTM을 그대로 실행하다가 42번 층의 출력에서 지목만 바뀐 두 상태의 중간 점수 $m_A,m_B$를 읽는다. $a=-\tanh(m_A/2)\tanh(m_B/2)$를 쓴다. 같은 부호면 차이를 줄이고 다른 부호면 키운다. 한쪽이 0이면 개입하지 않는다. 확률의 보정이나 두 판독의 독립성을 가정하지 않는다.
- $d=(h_A-h_B)/2$를 길이 $0.05\min(\|h_A\|,\|h_B\|)$ 이내로 자른 뒤 $a$를 곱한다. 그 변화를 A에는 더하고 B에서는 뺀다. 한도는 각 개입 지점에 별도로 적용한다. 기존 RTM의 초기 쓰기와 42번 층 수정량을 합해 5%라고 해석하지 않는다. 9는 초기 RTM을 뺀다. 10은 6에 직전 7의 음수가 아닌 계수를 사용한다. 11은 8의 계수 부호만 반전한다. 12는 6에 8의 벡터를 마지막 정규화 직전에만 더한다.
- 직접 13·18·19는 각각 0·2·1에 직전 최종 점수 증폭을 적용한다. 14·15·16·17은 각자 모델을 처음부터 거쳐 0·5·6·2의 점수 $s$에 같은 42번 층의 부호 계수로 $s'_A=s_A+a(s_A-s_B)/2$와 대칭인 B 계산을 적용한다. 16만 초기 RTM이 있고 8과 42번 층 계수가 같다. 12와 16은 혼합 경로로 분리한다. 이전 실험의 계산 결과를 재사용하지 않으며 진단 계산도 시간에 포함한다.
- 8은 7보다 두 건 이상 더 맞히면서 상충과 불변에서 각각 정답 수를 유지하거나 개선해야 한다. 단독, 직접 1·2·3·5·13·14·15·17·18·19, 기존 내부 4·6, 추가 대조 9·10·11·12·16 모두보다 정답이 많아야 한다. 직접 대조 중 정답 수 내림차순, 총시간과 번호 오름차순으로 고른 경로 대비 정답당 시간과 전체 피크 RSS는 각각 105% 이내여야 한다. 다른 후보를 대신 채택하지 않는다.
- 7∼12 및 14∼17의 중간 점수, 부호 계수, 5% 한도, 원래 반차 길이와 실제 변화량을 기록한다. 14∼17의 변화량은 계산만 한 값이다. 해당 입력의 벡터와 공통 중간 판독, 부호 반전, 크기 제한, 직접 계산 재현을 FP32 상대 오차 $10^{-5}$, 절대 오차 $10^{-6}$ 안에서 검산한다. 경로별 지연 분포와 전체·추가 RSS, 정정과 철회 뒤의 복원을 기록한다. 구현과 입력을 먼저 원격에 고정하고 워밍업 1건과 본 측정 160건을 마친 뒤 원본 두 건을 원격에 봉인해 확인한 다음에만 채점한다.

### 부호에 따라 차이를 조절하는 20개 경로의 재현 순서

[등록](https://github.com/JDeun/relational-tool-memory/commit/3f9fbb85e31caef3a2bcd7ac76ec5ec6826e882f) · [문장과 구현 고정](https://github.com/JDeun/relational-tool-memory/commit/ee82df07e03e3ad07ce79375b49b4866a97cda82) · [문항](../research/evaluations/rtm_repair_memodaydory_agree_cases.py) · [내부 개입](../research/evaluations/rtm_repair_memodaydory_agree_model.py) · [실행기](../research/evaluations/rtm_repair_memodaydory_agree_run.py) · [채점](../research/evaluations/rtm_repair_memodaydory_agree_score.py) · [검산](../research/evaluations/rtm_repair_memodaydory_agree_check.py)

2026-12-25 00:28:15 KST에 GB10에서 한 번 시작했다. 앞선 128건의 종료와 원격 봉인, 주 판정과 증폭 상한 검산을 마쳤다. 기존 서버가 GPU를 사용하고 있었으며 연구 잠금 두 개는 비어 있었다. 실제 입력을 읽는 토크나이저와 두 계수의 사전 검사가 통과한 뒤 CPU로만 실행했다. GPU 훈련은 계속 보류했다.

실제 42번 위치를 포함한 합성 모델에서 각 층을 한 번만 지나는지 확인했다. FP32 및 FP64에서 공통 구간을 공유하지 않는 독립 계산과 내부 개입, 부호 반전, 읽기 직전 보정을 비교했다. 직접 계산의 보정 전 점수가 0·5·6·2와 같은지도 확인했다. 합성 실행기의 160개 배치 및 워밍업, 독립 채점, 조작한 입력 거부를 시험했다. 전체 검사에서 테스트용 토크나이저를 해제할 때 PyTorch의 지연 로딩 모듈이 초기화돼 오류가 났다. 해당 모듈만 원상 복구하도록 테스트를 고친 뒤 486개 검사와 R9749∼R9751을 통과했다. 아직 새 4B 결과를 채점하지 않았다.

#### 1. 입력 준비

문장 96개는 지난 여덟 묶음에 쓴 768개 문장과 겹치지 않는다. API, MCP, 라이브러리, 프레임워크에 관한 한영 보고서는 가상이다. 모델은 20개 경로에서 한 번에 한 배치만 실행한다. 모든 시간에는 한 질문에 대한 두 지목의 계산이 포함된다. 단일 지목 요청의 지연으로 해석하지 않는다.

| 입력 | SHA-256 |
|---|---|
| [questions.npz](../research/results/rtm-dory2-cpu-agree-3f9fbb85e/questions.npz) | `1c9bf72f7a4f34fedea73e8c0077b4ec4907f6dcd68a679b536ba0e6a2bd44d0` |
| [weights.npz](../research/results/rtm-dory2-cpu-mistake-db514a2a1/weights.npz) | `cf66916ca18f64298945f37ba0417218bdae93ba27481b6a1f8a4ad677e4d227` |
| [frozen.npz](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/frozen.npz) | `ea39483685d58c90d963d3bad7c314a4a46c26e4fb4702d6b6d3f994f1d71c31` |
| code.tgz | `bae372acee1da03e77971a2a363dcfa5c71207ddd33804f80d333d4ed12e5e4a` |

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dy=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_agree_{cases,model,run,check,score}
temp=$(mktemp -d)
python ${dy}_agree_prepare.py "$temp"
rr=research/results/rtm-dory2-cpu-agree-3f9fbb85e
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
cmp "$temp/questions.npz" "$rr/questions.npz"
work=$(mktemp -d)
export COPYFILE_DISABLE=1
cp "$rr/questions.npz" "$mf/weights.npz" "$bw/frozen.npz" "$work/"
tar --no-xattrs -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,compact,mistake_run,delta,inner,pulse_model,pulse_run,boundwrite_run,route,routespans,contrast_model,agree_model,agree_run}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
(cd "$work" && shasum -a 256 code.tgz questions.npz weights.npz frozen.npz > files.sha256)
```

코드 압축 파일은 다시 만들 때 파일 시각에 따라 해시가 달라질 수 있다. GB10의 새 폴더에 코드 묶음, 질문, 해시 목록을 옮겼고 기존 계수 두 건은 서버에서 복사했다. 문항 배정이나 채점 코드는 실측에 쓰지 않는다.

#### 2. 비어 있는 실행 폴더에서만 진행

```sh
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/agree-3f9fbb85e"
test ! -e out
cp ../contrast-a558ca5ca/weights.npz ../contrast-a558ca5ca/frozen.npz .
sha256sum -c files.sha256
tar -xzf code.tgz
mkdir out
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" "$PYTHONPATH/rtm_repair_memodaydory_agree_run.py" "$PWD/../checkpoint" "$PWD/out" --preflight
test -z "$(ls -A out)"
echo token-marks-verified
date
nvidia-smi --query-compute-apps=pid,name --format=csv
nvidia-smi --query-gpu=utilization.gpu --format=csv
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/agree-3f9fbb85e"
sha256sum -c files.sha256
test ! -e lock.pid
test ! -e compute.log
test -z "$(ls -A out)"
prior=../contrast-a558ca5ca
test -s "$prior/out/contrast.json"
test -s "$prior/out/contrast.npz"
test "$(find "$prior/out" -name "batch-*.npz" -size +0c | wc -l)" -eq 128
if ps -p "$(cat "$prior/lock.pid")" >/dev/null; then exit 1; fi
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" -c "from pathlib import Path; from rtm_repair_memodaydory_core import HASHES,hashlib; base=Path('../checkpoint'); assert all(hashlib.file_digest((base/name).open('rb'),'sha256').hexdigest()==digest for name,digest in HASHES.items())"
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -e lock.pid; test ! -e compute.log
nohup flock -n ../cpu.lock nice -n 12 "$HOME/llm/eval-venv/bin/python" -u "$PYTHONPATH/rtm_repair_memodaydory_agree_run.py" "$PWD/../checkpoint" "$PWD/out" > compute.log 2>&1 < /dev/null &
echo $! > lock.pid
```

#### 3. 원본을 원격에 봉인한 뒤 검산

워밍업 한 건, 본 측정 160건과 통합 원본, 잠금 해제 및 프로세스 종료를 확인한다. GB10의 `out/agree.json`과 `out/agree.npz`를 로컬 `$cc`에 회수한다. 양쪽에서 해시와 실행 정보, 등록 번호, 고정 입력과 체크포인트를 확인한다. **두 파일을 먼저 원격 연구 브랜치에 커밋·푸시해 확인한 뒤에만** 다음 명령을 순서대로 실행한다. 직전 묶음의 보조 진단은 이번 연구에 사용하지 않는다.

```sh
dy=research/evaluations/rtm_repair_memodaydory
cc=research/results/rtm-dory2-cpu-agree-3f9fbb85e
agree_sha256=$(shasum -a 256 "$cc/agree.json" | cut -d " " -f 1)
python ${dy}_agree_score.py score "$cc" "$agree_sha256" > "$cc/scores.json"
python ${dy}_agree_score.py verify "$cc" "$agree_sha256" > "$cc/check.json"
python ${dy}_agree_score.py detail "$cc" "$agree_sha256" > "$cc/detail.json"
```

시간과 최대 상주 메모리는 직전 경로와 같은 범위에서 기록한다. 공통 입력 준비, 모델을 처음 불러오는 시간, 자식 프로세스 생성, 파일 저장은 제외한다. 모델 내부에서 두 점수를 판독하고 변화량과 진단값을 계산한 시간은 포함한다.

## 수학 검증 등록 · 같은 쓰기의 방향을 바꿔 본 효과

[20개 경로](#부호에-따라-차이를-조절하는-20개-경로의-재현-순서)의 주 후보와 혼합 대조는 같은 제약 RTM에서 출발해 같은 중간 계수를 사용한다. 한쪽은 42번 층의 상태를 바꾸고, 다른 쪽은 최종 점수의 차이를 직접 조절한다. 점수 차이만으로 설명할 수 있는 부분과 두 답이 함께 움직이는 부분을 구분한다. 진행 중인 예측, 후보, 채택 기준에는 손대지 않는다.

- 같은 질문의 A·B 지목 두 점수를 벡터로 묶는다. $x$는 강도 0인 6, $p$와 $n$은 42번 층에서 서로 반대인 벡터를 적용한 8과 11, $d$는 초기 RTM을 유지하고 최종 점수를 보정한 16이다. 42번 층 이후의 계산을 모두 포함한 결과다. $x$와 $d$에도 초기 RTM은 있다.
- $o=(p-n)/2-(d-x)$, $e=(p+n)/2-x$로 두면 $d+o+e=p$다. $o$는 부호를 바꾸면 방향도 바뀌는 효과에서 최종 점수 보정분을 뺀 값이고, $e$는 두 방향에 공통으로 남는 변화다. 계수를 반대로 쓴 직접 계산은 $2x-d$로 정의한다. 미분이나 무한소 근사가 아니다.
- $M(v)$는 두 점수의 평균을 양쪽에 쓴 벡터다. 순서대로 $M(o)$, $o-M(o)$, $M(e)$, $e-M(e)$를 쓴다. 각 방향의 변화가 두 지목에서 같은 쪽으로 나타났는지와 두 지목의 차이를 바꿨는지를 분리한다. 처음과 끝 외에 임의의 성분만 더한 점수는 실제로 실행한 모델의 출력으로 해석하지 않는다.
- $d$에서 출발해 네 성분을 더하는 24개 순서에서 성분별로 오답을 고친 횟수와 새로 틀린 횟수를 센다. 24로 나눈 순기여는 샤플리 값이다. 두 지목 각각의 순기여 합은 8과 16의 정답 차이와 정확히 같아야 한다. 부분합이 0이면 부정이다. 정답을 알기 전후에 계수를 바꾸지 않는다.
- 로컬에서는 8개 점수가 각각 −1·0·1인 모든 조합과 두 정답의 가능한 부호를 함께 다룬다. 총 $3^8 \times 4=26{,}244$건이다. 이진 유리수를 공통 분모의 정수로 바꿔 구한 16개 부분집합의 판정과 가중 기여를 유리수 덧셈 및 직접 순열 검산과 대조한다. 처음과 끝의 답이 같아도 중간 합에서 서로 상쇄되는 수정과 손실이 있는지 확인한다. 실제 문항이나 모델 입력은 사용하지 않는다.
- 물리 결과는 기존 원격 봉인과 주 검산 세 단계를 모두 마친 뒤에만 같은 기록으로 진단한다. 별도 모델 호출이나 예측 선택 없이 전체·상충·불변별로 8과 16의 변경과 네 성분의 수정·손실을 기록한다. 각 성분만 따로 켠 답을 대신 제출하지 않는다. 이 분해는 두 고정 경로 간 차이를 설명하는 한 방식이며 임의의 직접 계산을 넘는다는 증거로 쓰지 않는다.

### 합성 점수에서 네 성분을 분해한 검산 결과

[등록](https://github.com/JDeun/relational-tool-memory/commit/0f230a89a1da2df2ee6691e378c5aecb3c2d9806) · [부분집합 판정 원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/ee0d94ffa5054b2d13aa9f8795641a3e189180cf) · [정수 계산](../research/evaluations/rtm_repair_memodaydory_parity.py) · [유리수와 순열 검산](../research/evaluations/rtm_repair_memodaydory_paritycheck.py) · [재현 코드](../research/evaluations/rtm_repair_memodaydory_parityaudit.py) · [실행 정보](../research/results/rtm-dory2-parity-0f230a89a/subsets.json) · [부호 원본](../research/results/rtm-dory2-parity-0f230a89a/subsets.npz) · [검산 결과](../research/results/rtm-dory2-parity-0f230a89a/grid.json)

**합성 검산 26,244건에서 두 계산이 모두 일치했다.** 6,561개 점수 조합에서 먼저 정답을 쓰지 않고 부분집합별 판정 16개를 봉인했다. 이후 두 지목에 가능한 정답 네 가지를 붙여 검산했다. 정수 계산은 어느 성분보다 먼저 적용하는 다른 성분의 수가 0·1·2·3개일 때 해당 부분집합을 거치는 순서가 각각 6·2·2·6개라는 점을 이용한다. 별도 구현에서는 정확한 유리수로 24개 순서를 직접 확인했다.

지목 하나를 한 행으로 보면 처음과 끝 답이 같은 행은 7,290개였다. 이 중 6,048개에서는 중간에 한 번 이상 답이 달라졌다가 돌아오는 순서가 있었다. 정답 조합을 네 번씩 세는 검산 파일에는 각각 29,160개와 24,192개로 기록했다. 예를 들어 두 지목 모두 $x=p=d=0$, $n=-4$이면 두 공통 성분은 +2와 −2다. +2를 먼저 적용하는 12개 순서에서 부정이 긍정으로 바뀌었다가 부정으로 돌아온다. 이때 고침 또는 손실 횟수 하나만 보면 처음과 끝이 같다는 사실을 놓친다.

각 지목에서 정답의 순변화와 네 성분의 순기여 합이 일치했다. 반대 방향 끝점도 $2x-d-o+e=n$으로 정확히 복원했다. 동률과 매우 작은 값의 상쇄, 지목 순서 교환, 조작한 판정 거부를 포함한 로컬 회귀 검사 501건과 R9749∼R9751 검사를 통과했다. 위 빈도는 정수 격자에서 가능한 조합을 센 것이며 Dory 실측 빈도로 해석하지 않는다. 24개 순서도 독립 표본으로 세지 않는다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
dy=research/evaluations/rtm_repair_memodaydory
pp=research/results/rtm-dory2-parity-0f230a89a
python -m unittest test_repair_memodaydory_parity{,check,audit}
temp=$(mktemp -d)
python ${dy}_parityaudit.py capture "$temp"
cmp "$temp/subsets.json" "$pp/subsets.json"
cmp "$temp/subsets.npz" "$pp/subsets.npz"
python ${dy}_parityaudit.py grid "$pp" 44718b6a11b53dbfd6524671e278648ee78c2b544b5f7550f1b92d6305b14d85 > "$temp/grid.json"
cmp "$temp/grid.json" "$pp/grid.json"
python - <<'PY'
from pathlib import Path
import numpy as np
p=Path("research/results/rtm-dory2-parity-0f230a89a")
with np.load(p / "subsets.npz",allow_pickle=False) as f:
    a=f["predictions"]
same=a[:,0]==a[:,-1]
cancel=same & (a!=a[:,0:1]).any(axis=1)
assert (int(same.sum()),int(cancel.sum()))==(7290,6048)
print(a.shape,int(same.sum()),int(cancel.sum()))
PY
```

#### 20개 경로의 주 검산을 마친 뒤 실행할 보조 분해

[20개 경로의 재현 순서](#부호에-따라-차이를-조절하는-20개-경로의-재현-순서)에 따른 실측 원본의 원격 봉인 확인과 `score`, `verify`, `detail` 세 단계를 모두 마친 뒤에만 아래 명령을 사용한다. 앞서 저장한 세 결과와 실행 정보 해시, 세부 검산 재현 결과가 일치해야 한다. 네 성분의 분자 순서는 홀수 응답 잔차의 공통부·차이부, 짝수 응답의 공통부·차이부다. 각 분자를 24로 나눠 읽는다. `fixedFrom16`과 `lostFrom16`은 실측한 두 경로의 답을 바로 비교한 횟수라서 나누지 않는다.

```sh
dy=research/evaluations/rtm_repair_memodaydory
cc=research/results/rtm-dory2-cpu-agree-3f9fbb85e
agree_sha256=$(shasum -a 256 "$cc/agree.json" | cut -d " " -f 1)
python ${dy}_parityaudit.py physical "$cc" "$agree_sha256" > "$cc/parity.json"
```

## 수학 검증 등록 · 배치 안에서 실행 순서에 따라 시간이 달라지는 경우

[20개 경로 실측](#부호에-따라-차이를-조절하는-20개-경로의-재현-순서)은 같은 배치 안에서 경로를 무작위 순서로 한 번씩 실행한다. 경로마다 여덟 번씩 측정한다. 앞서 등록한 한 배치 제외 검산과 별개로 **앞쪽과 뒤쪽의 소요 시간이 체계적으로 다르다고 가정할 때 어떤 크기의 차이가 있어야 시간 비교가 뒤집히는지** 계산한다. 새 경로를 돌리거나 실측값과 채택 기준을 변경하지 않는다.

- 경로 수를 $m$, 실행 위치를 $r=0,\dots,m-1$, 해당 위치의 관측 시간을 $t$로 둔다. 가상의 시간은 $t[1+s_b\delta(2r-m+1)/(m-1)]$다. $0\le\delta<1$이고 같은 배치에서는 모든 경로에 같은 기울기 $-1\le s_b\le1$을 쓴다. 모든 배치에서 기울기를 공유한 경우와 배치마다 기울기를 달리할 수 있는 경우를 비교한다. 양 끝의 조정 폭이 각각 $\delta$다. 이 식은 실제 속도 변화의 추정치나 신뢰구간이 아니다.
- 주 후보 8을 단독 0, 초기 쓰기 6, 같은 계수로 최종 점수만 바꾼 16 및 등록한 최고 직접 계산과 비교한다. 직접 계산의 정답 수가 공동 1위면 해당 경로들도 별도로 기록한다. 실측에서 고른 대조 번호를 바꾸지 않는다. 각 경로의 정답 수와 최대 RSS도 그대로 둔다.
- 두 경로의 총시간을 $T_A,T_B$, 정답 수를 $h_A,h_B$라 한다. 총시간 차이, 정답당 시간 차이, 정답당 시간 105% 한도의 부호를 각각 $T_A-T_B$, $h_BT_A-h_AT_B$, $20h_BT_A-21h_AT_B$로 판단한다. 정답이 없는 경로가 있으면 정답당 비교는 정의하지 않는다. 0은 동점이고 105% 한도에서는 통과다. 최대 RSS의 105% 한도는 별도다.
- 각 식에 $m-1$을 곱한 상수항을 $C$, 배치별 기울기 항의 정수 계수를 $L_b$라 하면 가능한 구간은 $C\pm\delta W$다. 기울기를 공유하면 $W=|\sum L_b|$, 독립이면 $W=\sum|L_b|$다. $W>0$이면 동점에 처음 도달하는 경계는 $|C|/W$다. 경계가 1 이상이면 허용 구간에서 뒤집히지 않는다. $W=0$이면 원래 부호가 유지된다. 1%와 5%에서 가능한 부호도 기록한다.
- 합성 검산은 세 경로, 두 배치에서 각 두 경로의 서로 다른 위치 6가지, 두 시간에 각각 1·2·3, 비교식 양의 정수 가중치에 각각 1·2·3을 사용한다. 전체 $6^2 \times 3^4 \times 3^2=26{,}244$건에서 직접 열거한 기울기 양 끝의 최솟값·최댓값과 대조한다. 별도로 여덟 배치와 큰 정수, 동률과 정확한 한도를 시험한다.
- 실제 시간과 경로 순서는 원본의 원격 봉인과 세 단계의 검산, 앞서 등록한 부호 반전 분해를 모두 마친 다음에만 대조한다. 합성 시험에 실측 기록을 사용하지 않는다. 소요 시간만의 민감도이며 앞선 경로가 다음 경로에 남긴 영향, 시간의 비선형 변화, 배치 간 변화까지 보정하지 않는다.

### 실행 순서 민감도의 합성 검산 결과

[등록](https://github.com/JDeun/relational-tool-memory/commit/37d6c158fb0e749567071bf66377c25214076a63) · [계수 원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/664bdf42b30722d65ad261e33320bccbe70fcb6e) · [정수 계산](../research/evaluations/rtm_repair_memodaydory_skew.py) · [부호 전수 검산](../research/evaluations/rtm_repair_memodaydory_skewcheck.py) · [재현 코드](../research/evaluations/rtm_repair_memodaydory_skewaudit.py) · [실행 정보](../research/results/rtm-dory2-skew-37d6c158f/linear.json) · [계수 원본](../research/results/rtm-dory2-skew-37d6c158f/linear.npz) · [검산 결과](../research/results/rtm-dory2-skew-37d6c158f/grid.json)

합성 격자 26,244건 모두에서 정수식과 모든 기울기 방향을 열거한 결과가 일치했다. 두 기울기 모형의 구간 폭이 같은 경우는 13,122건이었다. 모든 배치의 기울기가 고정되면 영향이 완전히 상쇄되지만 서로 다른 기울기를 허용하면 상쇄되지 않는 경우는 2,110건이었다. 허용 범위에서 배치별 기울기를 달리할 때만 양쪽 부호가 가능한 경우는 7,954건이었다. 이 중 378건은 원래 동점이었고 7,576건은 처음에 차이가 있었다. 수치는 합성 격자의 구성에 따른 개수라 실제로 뒤집힐 확률을 뜻하지 않는다. 로컬 회귀 검사 516건과 R9749∼R9751도 통과했다.

예를 들어 다섯 경로를 두 배치에서 실행하고 비교 대상 A와 B가 첫째와 마지막 자리를 서로 바꾼다고 하자. A가 두 번 모두 11초, B가 두 번 모두 10초라면 총시간 차이는 2초다. 두 배치 기울기가 같으면 차이가 변하지 않는다. 기울기를 달리하면 가능한 차이가 $2\pm42\delta$초가 된다. 양 끝을 각각 1%까지 바꿔도 A가 더 느리지만 5%에서는 −0.1∼4.1초가 가능하다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
dy=research/evaluations/rtm_repair_memodaydory
sk=research/results/rtm-dory2-skew-37d6c158f
python -m unittest test_repair_memodaydory_skew{,check,audit}
temp=$(mktemp -d)
python ${dy}_skewaudit.py capture "$temp"
cmp "$temp/linear.json" "$sk/linear.json"
cmp "$temp/linear.npz" "$sk/linear.npz"
python ${dy}_skewaudit.py grid "$sk" 1eaff28eece81d1cd0816c8edbac4c55e57581d739ec594edb484be212ca47ed > "$temp/grid.json"
cmp "$temp/grid.json" "$sk/grid.json"
```

#### 부호 반전 분해 뒤의 시간 검산

[기존 검산과 부호 분해](#20개-경로의-주-검산을-마친-뒤-실행할-보조-분해)를 모두 마친 뒤 아래 명령을 실행한다. `touch`는 동점 경계의 분자와 분모이고 기울기 영향이 없으면 비어 있다. `at1pct`와 `at5pct`는 각각 구간 양 끝의 부호다. 두 값이 −1과 +1이면 해당 조정 범위 안에서 순서가 바뀔 수 있다. 한쪽 끝이 0이면 동점에 도달할 수 있다. 정답당 비용 한도에서는 위쪽 끝이 0이면 한도 이내다. 모든 비교는 후보 8에서 대조 경로를 빼는 방향이다.

```sh
dy=research/evaluations/rtm_repair_memodaydory
cc=research/results/rtm-dory2-cpu-agree-3f9fbb85e
agree_sha256=$(shasum -a 256 "$cc/agree.json" | cut -d " " -f 1)
python ${dy}_skewaudit.py physical "$cc" "$agree_sha256" > "$cc/skew.json"
```

## 두 지목의 중간 판독 부호를 사용한 20개 경로의 결과

**중간 판독에서 같은 답이 나와도 두 보고서가 같은 결론을 지지한다고 볼 수 없었다.** 답이 달라야 하는 16쌍 중 7쌍에서 두 중간 점수가 같은 부호였다. 주 후보는 차이를 줄이면서 초기 RTM이 맞혔던 두 건을 잃었다. 64개 중 Dory 단독과 초기 RTM은 각각 53개, 주 후보는 51개, 최고 직접 계산은 57개였다. 정확도와 정답당 시간 모두 기준 미달로 주 후보를 채택하지 않았다.

[등록과 재현 순서](#부호에-따라-차이를-조절하는-20개-경로의-재현-순서) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/c95c66c802351f35a69c219af2f73d696e690d4e) · [실행 정보](../research/results/rtm-dory2-cpu-agree-3f9fbb85e/agree.json) · [원본](../research/results/rtm-dory2-cpu-agree-3f9fbb85e/agree.npz) · [채점](../research/results/rtm-dory2-cpu-agree-3f9fbb85e/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-agree-3f9fbb85e/check.json) · [자원과 복원](../research/results/rtm-dory2-cpu-agree-3f9fbb85e/detail.json)

2026-12-25 01:45 KST 워밍업 한 건, 본 측정 160건, 통합 원본, 프로세스 종료와 연구 잠금 해제를 확인했다. 양쪽 장치의 해시와 실행 정보를 확인하고, 원본 두 건의 원격 커밋을 확인한 뒤에만 채점과 검산을 실행했다. Dory2.0 4B FP32, GB10 CPU 6스레드, 한 번의 반복, GDP 묶음 크기 2다. 별도 서버가 GPU를 사용하고 있었다. 한영 가상 도구 상황 8개에서 질문, 언어, 지목을 바꾼 결과다.

| 번호 | 경로 | 정답 /64 | 상충 / 불변 | 영어 / 한국어 | 총 초 | 배치 중앙값 / p95 초 | 정답당 초 | 전체 / 추가 피크 RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Dory 단독 | 53 | 24 / 29 | 29 / 24 | 229.20 | 27.77 / 34.29 | 4.325 | 17263.8 / 590.1 |
| 1 | 릿지 직접 X | 54 | 27 / 27 | 28 / 26 | 228.81 | 27.52 / 34.45 | 4.237 | 17263.4 / 589.7 |
| 2 | 릿지 직접 Z | 56 | 28 / 28 | 29 / 27 | 230.03 | 27.69 / 34.27 | 4.108 | 17263.5 / 589.8 |
| 3 | 강화 직접 X | 52 | 25 / 27 | 28 / 24 | 226.67 | 27.04 / 33.82 | 4.359 | 17263.3 / 589.5 |
| 4 | 릿지 RTM | 52 | 23 / 29 | 27 / 25 | 227.97 | 26.87 / 34.79 | 4.384 | 17242.7 / 569.0 |
| 5 | 제약 직접 X | 52 | 24 / 28 | 28 / 24 | 233.21 | 27.38 / 34.89 | 4.485 | 17263.5 / 589.8 |
| 6 | 제약 RTM | 53 | 25 / 28 | 27 / 26 | 226.45 | 27.44 / 34.28 | 4.273 | 17249.0 / 575.2 |
| 7 | 42번 조건부 증폭 | 53 | 25 / 28 | 28 / 25 | 229.23 | 27.10 / 34.56 | 4.325 | 17263.6 / 589.9 |
| 8 | 제약 RTM과 부호 조절 · 주 후보 | 51 | 23 / 28 | 26 / 25 | 229.28 | 28.11 / 33.81 | 4.496 | 17247.0 / 573.3 |
| 9 | 초기 쓰기 없는 부호 조절 | 54 | 24 / 30 | 28 / 26 | 226.41 | 26.90 / 34.40 | 4.193 | 17264.0 / 590.3 |
| 10 | 제약 RTM과 양의 증폭 | 56 | 28 / 28 | 29 / 27 | 227.47 | 27.97 / 34.02 | 4.062 | 17244.0 / 570.3 |
| 11 | 8의 방향 반전 | 53 | 25 / 28 | 29 / 24 | 228.32 | 27.74 / 33.96 | 4.308 | 17247.3 / 573.6 |
| 12 | 6과 최종 벡터 합산 | 53 | 24 / 29 | 28 / 25 | 227.95 | 27.55 / 34.15 | 4.301 | 17244.0 / 570.3 |
| 13 | 단독 최종 증폭 | 56 | 27 / 29 | 30 / 26 | 226.51 | 26.59 / 34.11 | 4.045 | 17266.3 / 592.6 |
| 14 | 단독 점수 부호 조절 | 55 | 25 / 30 | 29 / 26 | 229.07 | 28.08 / 34.65 | 4.165 | 17264.1 / 590.4 |
| 15 | 제약 X 점수 부호 조절 | 54 | 27 / 27 | 29 / 25 | 231.31 | 27.11 / 34.13 | 4.284 | 17266.5 / 592.8 |
| 16 | 6의 점수 부호 조절 | 52 | 24 / 28 | 27 / 25 | 233.76 | 28.27 / 34.66 | 4.495 | 17244.0 / 570.2 |
| 17 | Z 점수 부호 조절 | 54 | 26 / 28 | 28 / 26 | 231.94 | 27.23 / 35.15 | 4.295 | 17256.6 / 582.9 |
| 18 | Z 최종 증폭 | 57 | 29 / 28 | 29 / 28 | 227.96 | 27.42 / 33.75 | 3.999 | 17263.8 / 590.1 |
| 19 | X 최종 증폭 | 52 | 27 / 25 | 27 / 25 | 229.89 | 26.94 / 34.83 | 4.421 | 17263.8 / 590.1 |

### 상충에서 잃은 두 답

- **8과 6**을 비교하면 32쌍 중 22쌍에서 차이를 줄이고 10쌍에서 키웠다. 불변 16쌍 중 15쌍과 상충 16쌍 중 7쌍에서 줄였다. 상충 16쌍 모두에서 42번 층과 6의 최종 판독은 정답이 긍정인 쪽에 상대적으로 높은 점수를 주었다. 두 점수가 모두 양수였던 두 쌍에서 6의 최종 점수 +0.295와 −0.091이 각각 8에서 −0.057과 +0.008로 바뀌며 오답이 됐다. 나머지 62개 답은 같았다.
- **10과 6**을 비교하면 같은 초기 RTM 뒤에 차이를 키우기만 한 10이 상충 세 건을 고쳤다. 불변 한 건을 고치고 한 건을 잃었다. 10은 56/64로 18보다 하나 적었고 정답당 4.062초로 18의 3.999초보다 길었다. 사전 지정한 후보는 8로 유지했다. 8은 18 대비 한 건을 더 맞히고 일곱 건을 잃었다. 전 경로가 놓친 답은 두 건이었다.
- **방향과 크기**는 주 후보의 64개 입력 모두에서 개입이 있었고 46개에서 반차가 5% 한도를 넘어서 잘렸다. 8과 12·16의 벡터 일치, 8과 11의 반전, 쌍별 합에서 최대 절댓값 오차는 0이었다. 부호 계수 재계산 오차는 최대 $7.68\times10^{-8}$ 미만, 최종 점수 보정 검산 오차는 최대 $4.41\times10^{-7}$ 미만이었다.
- **정정과 철회**는 512개 합성 이력의 SQLite 조회 491,520건과 20개 경로의 봉인된 언어 응답을 결합했다. 정정과 철회 뒤 각 단계의 출처 선택과 예측이 복원됐다. 출처를 반대로 골랐을 때 8은 37개를 맞혔다. 내부 계산을 새 관측으로 세지 않았다. 고객 환경의 복원이나 GPU 학습을 검증한 범위는 아니다.

### 내부 쓰기와 최종 보정의 차이

[부호 반전 분해 재현](#20개-경로의-주-검산을-마친-뒤-실행할-보조-분해) · [분해 결과](../research/results/rtm-dory2-cpu-agree-3f9fbb85e/parity.json)

초기 쓰기와 중간 계수를 맞춘 16은 52개, 8은 51개였다. 두 경로가 서로 다른 답을 낸 단 한 건은 상충 문항에서 8의 손실이었다. 사전 등록한 분해의 24개 순서 모두에서 부호 반전에 따라 달라지는 잔차의 차이 성분이 이 손실을 설명했다. 나머지 세 성분에서 고침과 손실은 모두 0이었다. 이는 두 경로의 점수에 대한 수학적 분해다. 24개의 독립된 실험이나 특정 내부 기제의 인과 증명으로 해석하지 않는다.

### 비용과 실행 순서의 영향

[시간 검산 재현](#부호-반전-분해-뒤의-시간-검산) · [민감도 결과](../research/results/rtm-dory2-cpu-agree-3f9fbb85e/skew.json)

8은 18보다 총시간이 0.58% 길었고 정답당 시간이 12.41% 길었다. 전체 피크는 16.75MiB 낮았지만 시간 한도를 넘었다. 8의 총시간을 유지하면 5% 한도에 들려면 55개 이상 맞혀야 했다. 한 배치씩 빼고 대조를 18로 고정해도 정답당 시간 차이는 +9.45∼+17.08%였다. 대조를 다시 고르는 경우에도 여덟 번 모두 자원 기준을 통과하지 못했다.

배치마다 서로 다른 기울기를 허용했을 때 양 끝의 실행 시간을 약 0.86% 조정하면 8과 18의 총시간은 동점에 닿을 수 있었다. 정답당 105% 한도에 닿으려면 약 9.84%가 필요했다. 가정한 1%와 5%에서 총시간 순위는 바뀔 수 있지만 정답당 비용 판정은 유지됐다. 모든 배치에서 같은 기울기를 쓰면 두 폭 모두 총시간 순위도 유지됐다. 실제 교란 크기를 이 값으로 추정하지 않는다. 경로별 8개 배치에서 각각 8개 입력을 처리했다. 지연은 배치 단위이고 RSS는 자식 프로세스의 최대치와 측정 직전 대비 최대 증가량이다. 적재, 공통 입력 준비, 프로세스 생성과 파일 기록은 제외했다.

다음은 추가로 확인한 부호와 변경 수를 재현한다.

```sh
python - <<'PY'
import numpy as np
from rtm_repair_memodaydory_agree_prepare import TEST
from rtm_repair_memodaydory_mistake_prepare import targets
y,c,_=targets(TEST)
with np.load('research/results/rtm-dory2-cpu-agree-3f9fbb85e/agree.npz') as f:
    s=f['scores']
    d=f['diag'][1].reshape(8,4,2,6)
ok=(s>0)==y
print('directions', ((d[c,0,0]>d[c,1,0])==y[c,0]).sum(),((s[6,c,0]>s[6,c,1])==y[c,0]).sum())
print('all wrong',(~ok.any(0)).sum())
for j,k in [(8,6),(8,16),(8,18),(10,6),(10,18),(10,8),(9,0)]:
    print(j,k,[(int((ok[j,m]&~ok[k,m]).sum()),int((~ok[j,m]&ok[k,m]).sum())) for m in [c,~c]])
for m in [c,~c]:
    print('contract/expand',[(d[m,0,1]*sign>0).sum().item() for sign in (-1,1)])
for b,i,j in np.argwhere(ok[6]!=ok[8]):
    print('changed 6->8',bool(c[b,i]),bool(ok[8,b,i,j]),int(j),d[b,i,:,0].tolist(),s[6,b,i].tolist(),s[8,b,i].tolist())
PY
```

## 추가 등록 · 지목한 보고서의 본문만 따로 읽을 때

[직전 실측](#상충에서-잃은-두-답)에서 42번 층 판독이 같은 부호인 상충 사례에서도 어느 쪽 점수가 더 높은지는 유효했다. 차이를 줄이면 이 신호를 잃을 수 있었다. **양의 증폭을 고정하고, 두 기록을 같은 문맥에서 읽는 대신 각자 지목된 내용만 읽으면 상충과 불변 모두에서 더 정확해지는지** 확인한다. 질문에 무관한 보고서의 내용이 섞여 문제가 생겼다는 것은 아직 가설이다.

- 새 한영 가상 도구 상황 8개, 64개 입력을 쓴다. 질문 배치 난수 978601, 경로 순서 난수 978602다. 앞선 아홉 묶음과 같은 문장은 제외한다. GB10 CPU의 Dory2.0 4B FP32, 6스레드, GDP 묶음 크기 2, 반복 한 번, 인접 두 지목의 공통 구간 공유와 앞서 고정한 두 계수 파일을 유지한다. 지목 순서에 따라 별도 학습하지 않는다. 다른 질문이나 번역에서 답을 빌리지 않는다.
- 모든 경로가 같은 원래 토큰과 A·B 지목 한 쌍에서 출발한다. 분리 경로는 A 지목의 첫 보고서 앞부분과 두 번째 본문 뒤의 지시·질문을 공통으로 쓰고 가운데에는 각 행에서 선택한 본문만 옮긴다. 따라서 동일한 A 표기를 쓴 단일 기록 두 개가 된다. 답은 원래 지목 순서로 되돌려 사용한다. 이 처리에는 위치와 길이, 지목 표기 변화도 포함된다. 분리 자체의 개선을 내부 RTM 효과와 구분하기 위해 같은 분리를 적용한 단독과 직접 계산을 둔다.
- 두 본문과 질문은 쌍 단위로 모두 주어진다. 두 지목의 순전파를 한 번씩만 계산한다. 분리해도 같은 질문의 상대 지목은 버리지 않는다. 직접 X·Z가 쓰는 두 본문 끝 상태의 차이는 분리한 두 행에서 각자 본문의 끝을 찾아 계산한다. 표준 입력에서도 기존과 동일하게 한 행에서 두 본문의 끝을 쓴다. 새 본문 선택, 토큰 이동, 위치 갱신, 판독과 진단 계산 시간을 포함한다. 공통 토큰화와 독립 토큰 대조는 모델 실행 전에 한 번만 한다.
- **기존 두 보고서 경로**는 0∼6을 유지한다. 7은 직전 주 후보 8, 10은 초기 제약 RTM 뒤 양의 증폭이다. 13은 단독 최종 증폭, 18은 직전 최고인 Z 최종 증폭이다.
- **분리 경로의 유일한 주 후보 8**은 10과 같은 초기 제약 RTM과 42번 층 양의 증폭을 쓴다. 두 상태 반차를 두 노름 중 작은 값의 5%로 제한하고 $g=|m_A-m_B|/(|m_A-m_B|+\ln 3)$를 곱해 한쪽에 더하고 다른 쪽에서 뺀다. 초기 쓰기의 한도는 별도로 유지한다. 9는 초기 쓰기 제거, 11은 방향 반전, 12는 같은 벡터를 마지막 정규화 직전에만 합산한다. 14는 분리 단독, 15는 분리 초기 RTM, 16은 15의 최종 점수 반차에 8과 같은 $g$를 곱해 최종 점수만 조정한다. 17·19·20은 분리 직접 X·Z·제약 X다. 21·22는 14·19의 최종 점수로 증폭률을 정해 최종 점수를 보정한다. 23은 분리한 상태에서 7의 부호 조절을 쓴다.
- 8은 7보다 정답 두 건 이상 늘고 상충과 불변 각각 감소가 없어야 한다. 0 및 직접 1·2·3·5·13·14·17·18·19·20·21·22, 기존 내부 4·6·10, 분리 대조 9·11·12·15·16·23을 각각 이겨야 한다. 직접 대조 중 정답 수 내림차순, 총시간과 번호 오름차순으로 고른 경로 대비 정답당 시간과 전체 피크 RSS는 각 105% 이내여야 한다. 다른 후보로 대체하지 않는다.
- 질문과 본문 토큰을 독립 인코딩과 대조한다. 원래 길이와 분리 후 길이, 7∼12·16·23의 중간 점수, 계수, 쓰기 한도와 벡터를 저장한다. 8·11·12·16의 동일한 중간 상태 판독, 변화 방향과 동일성, 23과의 배율, 직접 보정을 FP32 상대 오차 $10^{-5}$, 절대 오차 $10^{-6}$ 안에서 검산한다. 시간 분포, 최대·추가 RSS, 정정과 철회 후 선택과 예측 복원을 확인한다. 입력과 구현 원격 고정 후 워밍업 한 건과 본 측정 192건이 끝나면 원본을 먼저 원격에 봉인하고 확인한 뒤 채점한다.

### 지목한 본문을 분리하는 24개 경로의 재현 순서

[등록](https://github.com/JDeun/relational-tool-memory/commit/0024e98d99b57d855415b4a9b96afd224099cebf) · [문장과 구현 고정](https://github.com/JDeun/relational-tool-memory/commit/68f4a5b09f536bb197ea5cc84933b1d8460a09d5) · [문항](../research/evaluations/rtm_repair_memodaydory_isolate_cases.py) · [본문 선택](../research/evaluations/rtm_repair_memodaydory_isolate_tokens.py) · [내부 개입](../research/evaluations/rtm_repair_memodaydory_isolate_model.py) · [실행기](../research/evaluations/rtm_repair_memodaydory_isolate_run.py) · [채점](../research/evaluations/rtm_repair_memodaydory_isolate_score.py) · [검산](../research/evaluations/rtm_repair_memodaydory_isolate_check.py)

2026-12-25 01:53:35 KST에 GB10에서 한 번 시작했다. 앞선 160건의 종료와 원격 봉인, 주 판정과 두 보조 검산을 마쳤다. 기존 서버가 GPU를 사용하고 있었으며 연구 잠금 두 개는 비어 있었다. 분리한 64개 토큰열을 독립 토큰화와 대조하고 두 계수의 사전 검사를 마친 뒤 CPU로만 실행했다. GPU 훈련은 계속 보류했다.

합성 모델의 단일 보고서 처리 11가지를 공유 없는 계산과 FP32·FP64로 비교했다. 같은 접두부, 본문 길이가 다를 때의 위치, 지목 순서 교환, 다른 질문의 입력을 바꿨을 때 같은 쌍의 출력 보존, 초기 쓰기·역방향·최종 벡터·직접 계산, 예외 뒤 상태 해제도 검사했다. 로컬 회귀 검사 544건과 R9749∼R9751을 확인했다. 아직 새 4B 경로를 채점하지 않았다.

#### 1. 입력 준비

문장 96개는 지난 아홉 묶음에 쓴 864개 문장과 겹치지 않는다. API, MCP, 라이브러리, 프레임워크에 관한 한영 보고서는 가상이다. 모델은 24개 경로에서 한 번에 한 배치만 실행한다. 모든 시간에는 한 질문에 대한 두 지목의 계산이 포함된다. 단일 지목 요청의 지연으로 해석하지 않는다.

| 입력 | SHA-256 |
|---|---|
| [questions.npz](../research/results/rtm-dory2-cpu-isolate-0024e98d9/questions.npz) | `d325e0e2767939f66c5a7ca576e20428da2778758c19f538820a2efcd0a29990` |
| [weights.npz](../research/results/rtm-dory2-cpu-mistake-db514a2a1/weights.npz) | `cf66916ca18f64298945f37ba0417218bdae93ba27481b6a1f8a4ad677e4d227` |
| [frozen.npz](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/frozen.npz) | `ea39483685d58c90d963d3bad7c314a4a46c26e4fb4702d6b6d3f994f1d71c31` |
| code.tgz | `6c01cf151daa4c8507d868e5b479d8a13594bef3c4fdd0af793e89cd0d82c52e` |

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dy=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_isolate_{cases,tokens,model,run,check,score}
temp=$(mktemp -d)
python ${dy}_isolate_prepare.py "$temp"
rr=research/results/rtm-dory2-cpu-isolate-0024e98d9
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
cmp "$temp/questions.npz" "$rr/questions.npz"
work=$(mktemp -d)
export COPYFILE_DISABLE=1
cp "$rr/questions.npz" "$mf/weights.npz" "$bw/frozen.npz" "$work/"
tar --no-xattrs -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,compact,mistake_run,delta,inner,pulse_model,pulse_run,boundwrite_run,route,routespans,contrast_model,agree_model,isolate_model,isolate_tokens,isolate_run}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
(cd "$work" && shasum -a 256 code.tgz questions.npz weights.npz frozen.npz > files.sha256)
```

코드 압축 파일은 다시 만들 때 파일 시각에 따라 해시가 달라질 수 있다. GB10의 새 폴더에 코드 묶음, 질문, 해시 목록을 옮겼고 기존 계수 두 건은 서버에서 복사했다. 문항 배정이나 채점 코드는 실측에 쓰지 않는다.

#### 2. 비어 있는 실행 폴더에서만 진행

```sh
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/isolate-0024e98d9"
test ! -e out
cp ../agree-3f9fbb85e/weights.npz ../agree-3f9fbb85e/frozen.npz .
sha256sum -c files.sha256
tar -xzf code.tgz
mkdir out
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" "$PYTHONPATH/rtm_repair_memodaydory_isolate_run.py" "$PWD/../checkpoint" "$PWD/out" --preflight
test -z "$(ls -A out)"
echo token-marks-verified
date
nvidia-smi --query-compute-apps=pid,name --format=csv
nvidia-smi --query-gpu=utilization.gpu --format=csv
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/isolate-0024e98d9"
sha256sum -c files.sha256
test ! -e lock.pid
test ! -e compute.log
test -z "$(ls -A out)"
prior=../agree-3f9fbb85e
test -s "$prior/out/agree.json"
test -s "$prior/out/agree.npz"
test "$(find "$prior/out" -name "batch-*.npz" -size +0c | wc -l)" -eq 160
if ps -p "$(cat "$prior/lock.pid")" >/dev/null; then exit 1; fi
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" -c "from pathlib import Path; from rtm_repair_memodaydory_core import HASHES,hashlib; base=Path('../checkpoint'); assert all(hashlib.file_digest((base/name).open('rb'),'sha256').hexdigest()==digest for name,digest in HASHES.items())"
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -e lock.pid; test ! -e compute.log
nohup flock -n ../cpu.lock nice -n 12 "$HOME/llm/eval-venv/bin/python" -u "$PYTHONPATH/rtm_repair_memodaydory_isolate_run.py" "$PWD/../checkpoint" "$PWD/out" > compute.log 2>&1 < /dev/null &
echo $! > lock.pid
```

#### 3. 원본을 원격에 봉인한 뒤 검산

워밍업 한 건, 본 측정 192건과 통합 원본, 잠금 해제 및 프로세스 종료를 확인한다. GB10의 `out/isolate.json`과 `out/isolate.npz`를 로컬 `$cc`에 회수한다. 양쪽에서 해시와 실행 정보, 등록 번호, 고정 입력과 체크포인트를 확인한다. **두 파일을 먼저 원격 연구 브랜치에 커밋·푸시해 확인한 뒤에만** 다음 명령을 순서대로 실행한다. 직전 묶음의 보조 진단은 이번 연구에 사용하지 않는다.

```sh
dy=research/evaluations/rtm_repair_memodaydory
cc=research/results/rtm-dory2-cpu-isolate-0024e98d9
isolate_sha256=$(shasum -a 256 "$cc/isolate.json" | cut -d " " -f 1)
python ${dy}_isolate_score.py score "$cc" "$isolate_sha256" > "$cc/scores.json"
python ${dy}_isolate_score.py verify "$cc" "$isolate_sha256" > "$cc/check.json"
python ${dy}_isolate_score.py detail "$cc" "$isolate_sha256" > "$cc/detail.json"
```

시간과 최대 상주 메모리는 직전 경로와 같은 범위에서 기록한다. 공통 입력 준비, 모델을 처음 불러오는 시간, 자식 프로세스 생성, 파일 저장은 제외한다. 분리 경로가 실제로 본문을 선택해 토큰을 옮기고 위치를 갱신하는 시간과 모델 내부에서 두 점수를 판독하고 개입 및 진단값을 계산하는 시간은 포함한다. 이때 유효 토큰 합의 감소가 실제 시간이나 전체 RSS의 같은 비율 감소를 뜻하지 않는다.

## 수학 검증 등록 · 같은 수의 잘못된 지목이 어느 상황에 몰리는가

[본문을 분리하는 실험](#지목한-본문을-분리하는-24개-경로의-재현-순서)에서 잘못된 출처를 선택하면 다른 본문으로 판단을 바로잡을 기회도 줄어들 수 있다. **오래된 기억이 가리키는 출처를 잘못 신뢰한 상황 수가 같아도 어느 상황에서 틀렸는지에 따라 내부 RTM과 직접 계산의 순위가 달라지는지** 확인한다. 진행 중인 모델 및 채택 기준은 변경하지 않는다.

- 두 경로의 A·B 지목에 대한 답을 고정한다. 상황 $n$개 중 $k$개를 골라 해당 상황 안의 모든 질문·언어에서 A와 B의 예측만 서로 교환한다. 실제 정답과 나머지 상황은 그대로 둔다. 두 모델은 같은 상황에서 함께 잘못된 출처를 사용해야 한다. 다른 질문과 언어의 점수를 가져오지 않는다. 지목 단계의 공통 오류를 가정한 재생이며 새로운 도구 관측을 만들지 않는다.
- 같은 쌍의 두 정답이 같으면 지목을 교환해도 정답 수의 합이 같다. 다른 정답이면 원래 $h$개를 맞힌 쌍이 $2-h$개를 맞힌다. 상황별 변화량을 두 경로에서 계산해, 지목이 틀린 상황을 하나 더 포함하는 경우와 포함하지 않는 경우의 정답 수 쌍별 빈도를 누적한다. $k$별 전체 마스크 수는 $\binom{n}{k}$다. 두 모델의 정답 수 차이의 최솟값과 최댓값은 상황별 상대 변화량 중 작은 순서 및 큰 순서로 각각 $k$개를 더해 독립 검산한다.
- 시간은 두 지목을 모두 계산한 동일한 전체 실측값 $T_A,T_B$를 유지한다. 정답 수를 $H_A,H_B$라 할 때 $H_A>H_B$인 경우와 동점인 경우를 구분한다. 둘 다 정답이 한 개 이상일 때만 $20T_AH_B\le21T_BH_A$를 정답당 시간 한도 통과로 센다. 정확도 우위와 시간 한도를 동시에 만족한 수도 계산한다. 하나라도 정답이 0이면 비용 비교에서 통과시키지 않는다. 이 계산에 재조회 비용은 들어가지 않고 RSS는 고정한다.
- 합성 시험은 상황 두 개에 각각 상충 한 쌍과 불변 한 쌍을 둔다. 두 경로에 가능한 16개 이진 답의 $2^{16}$가지 조합을 모두 저장한다. 쌍의 정답은 상충에서 긍정·부정, 불변에서 부정·부정이다. 두 총시간은 각각 21·20으로 고정해 비용 경계를 포함한다. 합성 판정을 원격에 봉인해 확인한 뒤 모든 조합에서 실제로 예측을 바꾸는 독립 구현과 분포, 우위, 비용을 대조한다. 극단적인 시간과 여덟 상황도 별도로 시험한다.
- 물리 시험은 원본 두 건을 원격에 봉인해 확인하고 원래 세 단계 검산을 마친 뒤에만 실행한다. 8 대 10·14·15·16·22 및 원래 최고 직접 대조, 14 대 0, 22 대 18의 비교를 사전 지정한다. 중복 대조는 한 번만 센다. 여덟 상황에서 가능한 256개 마스크는 민감도 계산에 쓰는 경우의 수다. 관측 이력 256개나 실제 발생 빈도가 아니다. 이 보조 진단으로 어떤 출처를 선택할지 사후에 학습하지 않는다.

### 공통 출처 오류를 두 상황에 배치한 합성 검산

[등록](https://github.com/JDeun/relational-tool-memory/commit/1554339938319a22d18c4467b51c0104d7c46553) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/8c85f94cfb63ce23b957fdbfcee3f9743e1341e7) · [분포 계산](../research/evaluations/rtm_repair_memodaydory_stale.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_stalecheck.py) · [재현 코드](../research/evaluations/rtm_repair_memodaydory_staleaudit.py) · [가정](../research/results/rtm-dory2-stale-155433993/stale.json) · [이진 판정](../research/results/rtm-dory2-stale-155433993/stale.npz) · [합성 검산 결과](../research/results/rtm-dory2-stale-155433993/grid.json)

**두 상황 중 한 곳에서만 잘못된 출처를 사용하더라도 어떤 상황에서 잘못됐는지에 따라 우세한 경로가 바뀔 수 있다.** 가능한 이진 판정 65,536가지에서 두 방법이 계산한 정답 수의 결합분포와 비용 판정이 일치했다. 한 상황만 바꿀 때 다음 세 현상을 확인했다. 각 행의 조건은 서로 겹칠 수 있다.

| 같은 한 건의 출처 오류를 첫째 상황 또는 둘째 상황에 두었을 때 | 해당 조합 수 |
|---|---:|
| 두 경로의 정답 수 차이가 달라짐 | 47,616 |
| 동점 없이 정답 수 순위가 뒤집힘 | 22,348 |
| 첫 경로가 정답 수 우위와 정답당 시간 한도를 동시에 만족하는지 달라짐 | 30,180 |

예를 들어 두 경로가 불변 질문은 모두 맞히고 상충 질문에서는 각자 한 상황만 완벽히 맞히고 나머지는 두 지목 모두 틀린다고 하자. 서로 다른 상황을 맞히면 어느 쪽이든 처음에는 6/8이다. 첫 경로가 맞힌 상황에서만 지목을 뒤집으면 4 대 8, 다른 상황에서만 뒤집으면 8 대 4가 된다. 각 모델에 유리한 상황을 별도로 선택하지 않아도 순위가 바뀐다.

합성 격자의 경우의 수를 실제 모델의 오류 확률로 해석하지 않는다. 시간은 21과 20으로 고정했으므로 양쪽의 정답 수가 양수이면 동률이 정확히 비용 한도다. 정답 수가 0인 경우는 한도 통과에서 제외한다. 별도 테스트에서 두 경로의 정답 수 우위와 비용 통과가 서로 다른 오류 배치에서만 나타나는 경우도 검산했다. 여덟 상황과 정확한 동점, 큰 정수, 지목 순서, 손상된 기록 거부를 포함해 로컬 검사 560건과 R9749∼R9751 검사가 통과했다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
dy=research/evaluations/rtm_repair_memodaydory
st=research/results/rtm-dory2-stale-155433993
python -m unittest test_repair_memodaydory_stale{,check,audit}
temp=$(mktemp -d)
python ${dy}_staleaudit.py capture "$temp"
cmp "$temp/stale.json" "$st/stale.json"
cmp "$temp/stale.npz" "$st/stale.npz"
python ${dy}_staleaudit.py grid "$st" 430b853c7c2d2451a62db9e0d19dbf0ef40bf2be92f4d06e4a93d0ebd8c95e9e > "$temp/grid.json"
cmp "$temp/grid.json" "$st/grid.json"
python - <<'PY'
import numpy as np
with np.load("research/results/rtm-dory2-stale-155433993/stale.npz") as f:
    answers = f["predictions"]
truth = np.array([[True,False],[False,False]])
gaps, joint = [], []
for situation in [0,1]:
    pred=answers.copy()
    pred[:,:,situation]=answers[:,:,situation,...,::-1]
    a,b=(pred==truth).sum((2,3,4)).T
    gaps.append(a-b)
    joint.append((a>b) & (b>0) & (20*21*b<=21*20*a))
print((gaps[0]!=gaps[1]).sum(), (gaps[0]*gaps[1]<0).sum(), (joint[0]!=joint[1]).sum())
PY
```

#### 24개 경로의 주 검산 뒤에만 실행할 출처 오류 재생

[24개 경로 재현 순서](#지목한-본문을-분리하는-24개-경로의-재현-순서)에서 원격 봉인과 `score`, `verify`, `detail`을 모두 마친 뒤 아래 명령을 실행한다. 모든 지목이 정확할 때와 반대일 때의 결과가 주 검산의 양 끝과 맞아야 한다. `gap`은 같은 상황을 바꿨을 때 첫 경로에서 둘째 경로를 뺀 정답 수 차이의 범위다. `joint`는 같은 오류 배치에서 정답 수 우위와 시간 한도를 동시에 충족한 횟수다. 원래 최고 직접 계산과 주 후보의 번호는 고정한다.

```sh
dy=research/evaluations/rtm_repair_memodaydory
cc=research/results/rtm-dory2-cpu-isolate-0024e98d9
isolate_sha256=$(shasum -a 256 "$cc/isolate.json" | cut -d " " -f 1)
python ${dy}_staleaudit.py physical "$cc" "$isolate_sha256" > "$cc/stale.json"
```

## 지목한 보고서의 본문을 분리한 24개 경로의 결과

**주 후보 8은 61/64로 Dory 단독보다 7건, 최고 직접 계산보다 1건 더 맞혔다.** 최고 직접 계산과 답이 다른 것은 상충 한 건뿐이었다. 총시간은 직접 계산보다 0.62% 길었고 정답당 시간은 1.03% 짧았다. 다만 초기 RTM을 유지하고 마지막에 점수만 조정한 16과 답이 전부 같았고, 같은 벡터를 마지막에 더한 12가 62건을 맞혔다. 42번 층에 쓸 필요가 있다는 증거를 얻지 못해 사전 기준대로 8을 채택하지 않았다.

[등록과 재현](#지목한-본문을-분리하는-24개-경로의-재현-순서) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/33e5d14eb4a45f5bd238fd5d6e6b39644cd1793d) · [실행 정보](../research/results/rtm-dory2-cpu-isolate-0024e98d9/isolate.json) · [원본](../research/results/rtm-dory2-cpu-isolate-0024e98d9/isolate.npz) · [채점](../research/results/rtm-dory2-cpu-isolate-0024e98d9/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-isolate-0024e98d9/check.json) · [자원과 복원](../research/results/rtm-dory2-cpu-isolate-0024e98d9/detail.json)

2026-12-25 03:11 KST에 GB10에서 워밍업 1건, 본 측정 192건과 두 통합 원본, 프로세스 종료와 잠금 해제를 확인했다. 양쪽 장치에서 원본 해시와 입력, 계수, 실행 정보를 대조했다. `isolate.json`의 SHA-256은 `329f7fabd52fd78a2e74842454571a5976010cc4b3ce0748dd085a781fad4089`다. 두 파일의 원격 봉인을 확인하고 채점, 독립 검산, 상세 검산, 공통 출처 오류 재생 순서로 진행했다.

한영 가상 도구 상황 8개에 질문 둘, 언어 둘, 지목 둘을 적용했다. Dory2.0 4B FP32, CPU 6스레드, GDP 묶음 크기 2, 모델 반복 1회다. 인접 두 지목의 공통 구간을 공유했다. 외부 서버가 GPU를 사용 중이어서 GPU 훈련은 보류했다.

| 번호 | 경로 | 정답 /64 | 상충 / 불변 | 영어 / 한국어 | 총 초 | 배치 중앙값 / p95 초 | 정답당 초 | 전체 / 추가 피크 RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Dory 단독 | 54 | 25 / 29 | 28 / 26 | 212.43 | 26.48 / 28.84 | 3.934 | 17116.6 / 438.6 |
| 1 | 릿지 직접 X | 54 | 25 / 29 | 28 / 26 | 213.27 | 26.46 / 29.25 | 3.949 | 17116.4 / 438.3 |
| 2 | 릿지 직접 Z | 56 | 27 / 29 | 29 / 27 | 212.81 | 26.76 / 29.05 | 3.800 | 17116.6 / 438.5 |
| 3 | 강화 직접 X | 56 | 27 / 29 | 29 / 27 | 213.75 | 27.31 / 28.58 | 3.817 | 17116.5 / 438.4 |
| 4 | 릿지 RTM | 57 | 27 / 30 | 29 / 28 | 211.19 | 26.69 / 29.18 | 3.705 | 17111.8 / 433.8 |
| 5 | 제약 직접 X | 55 | 26 / 29 | 28 / 27 | 212.80 | 26.86 / 29.20 | 3.869 | 17116.6 / 438.6 |
| 6 | 제약 RTM | 57 | 28 / 29 | 30 / 27 | 212.71 | 27.28 / 28.58 | 3.732 | 17112.9 / 434.9 |
| 7 | 기존 부호 조절 | 59 | 29 / 30 | 31 / 28 | 213.87 | 27.17 / 29.67 | 3.625 | 17113.5 / 435.4 |
| 8 | 분리 RTM 양의 증폭 · 주 후보 | 61 | 30 / 31 | 32 / 29 | 176.82 | 22.58 / 23.57 | 2.899 | 17004.7 / 326.6 |
| 9 | 분리 증폭만 | 59 | 29 / 30 | 31 / 28 | 177.71 | 22.68 / 23.73 | 3.012 | 17022.4 / 344.3 |
| 10 | 기존 RTM 양의 증폭 | 57 | 29 / 28 | 31 / 26 | 212.90 | 27.23 / 28.42 | 3.735 | 17130.9 / 452.9 |
| 11 | 분리 방향 반전 | 59 | 27 / 32 | 29 / 30 | 175.94 | 22.37 / 23.58 | 2.982 | 17004.8 / 326.7 |
| 12 | 분리 최종 벡터 합산 | 62 | 31 / 31 | 32 / 30 | 177.94 | 22.26 / 24.45 | 2.870 | 17004.7 / 326.7 |
| 13 | 단독 최종 증폭 | 58 | 29 / 29 | 31 / 27 | 212.07 | 27.03 / 28.38 | 3.656 | 17116.3 / 438.2 |
| 14 | 분리 단독 | 58 | 28 / 30 | 30 / 28 | 176.28 | 22.07 / 23.72 | 3.039 | 17054.4 / 376.3 |
| 15 | 분리 RTM | 59 | 28 / 31 | 30 / 29 | 176.60 | 21.94 / 24.29 | 2.993 | 17004.8 / 326.7 |
| 16 | 분리 RTM 점수 보정 | 61 | 30 / 31 | 32 / 29 | 174.61 | 21.97 / 23.19 | 2.862 | 17004.8 / 326.7 |
| 17 | 분리 직접 X | 59 | 28 / 31 | 31 / 28 | 175.47 | 21.80 / 23.83 | 2.974 | 17053.3 / 375.3 |
| 18 | Z 최종 증폭 | 57 | 29 / 28 | 31 / 26 | 213.09 | 27.45 / 28.26 | 3.738 | 17116.5 / 438.4 |
| 19 | 분리 직접 Z | 59 | 28 / 31 | 32 / 27 | 174.45 | 22.15 / 23.27 | 2.957 | 17017.6 / 339.5 |
| 20 | 분리 제약 X | 60 | 29 / 31 | 31 / 29 | 175.73 | 22.28 / 23.46 | 2.929 | 17021.7 / 343.7 |
| 21 | 분리 단독 최종 증폭 | 60 | 30 / 30 | 32 / 28 | 176.22 | 22.32 / 23.65 | 2.937 | 17054.6 / 376.6 |
| 22 | 분리 Z 최종 증폭 | 59 | 29 / 30 | 32 / 27 | 174.43 | 22.18 / 23.23 | 2.956 | 17053.4 / 375.3 |
| 23 | 분리 RTM 부호 조절 | 60 | 28 / 32 | 30 / 30 | 176.81 | 21.94 / 24.18 | 2.947 | 17004.7 / 326.7 |

### 본문을 고른 효과와 내부 쓰기의 효과

- **입력 분리**만 해도 단독은 54개에서 58개로 늘었다. 14는 0에 비해 상충 3건과 불변 3건을 고치고 불변 2건을 잃었다. 같은 양의 증폭을 쓰는 8은 10보다 상충 1건과 불변 3건을 더 맞혔고 잃은 답은 없었다. 본문을 선택할 때 지목 기호와 길이, 토큰 위치도 달라져 이 차이를 방해 문장 제거만으로 설명할 수는 없다.
- **초기 RTM과 중간 쓰기**를 나누면 14에 초기 쓰기만 더한 15는 1건, 중간 쓰기만 더한 9도 1건, 둘을 함께 쓴 8은 3건 늘었다. 8은 15에서 상충 2건을 고쳤다. 8은 직전 주 후보 7보다 상충과 불변에서 하나씩 더 맞혔다. 7과 8은 입력과 증폭 규칙이 모두 다르다.
- **중간과 마지막 쓰기**를 비교하면 12가 15의 상충 3건을 고쳤다. 8과 16이 둘 다 놓치고 12가 고친 한국어 입력 한 건에서, 정답은 긍정이었고 15의 점수 −0.760이 8에서 −0.428, 16에서 −0.296, 12에서 +0.160이 됐다. 이 지목에 대한 42번 층의 판독은 +1.29였다. 앞선 판독의 유용한 성분을 최종 판독에 얼마나 보존할 수 있을지 다음에 시험한다. **12와 16도 초기 RTM을 썼다.** 두 경로로 초기 쓰기의 필요성까지 판단할 수 없다.
- **산술 검산**에서 8은 64개 입력 모두에 쓰기가 있었고 32개에서 상태 반차가 5% 한도에 걸렸다. 8과 11·12·16의 부호를 감안한 벡터 성분 차이와 쌍별 합의 최대 절댓값은 0이었다. 계수 오차는 최대 $9.05\times10^{-8}$ 미만이었다. 직접 계산과 16의 최종 점수를 배정밀도로 다시 계산해 답의 부호도 확인했다. 저장한 벡터끼리의 일치와 한도는 검산했지만, 이 원본에는 벡터를 만들기 전의 3,072차원 상태가 없어 그 방향을 독립적으로 다시 구할 수는 없다.

### 분리 후 시간과 메모리

유효 토큰 합은 4,258개에서 3,010개로 29.31% 줄었다. 단독 14의 총시간은 0보다 17.02% 짧았고 8은 10보다 16.95% 짧았다. 원래 입력에서도 두 보고서가 공통 구간에 있어 일부 선형 연산을 공유했다. 지목별 분리로 입력이 짧아지면서 공유할 수 있는 접두부도 달라졌다. 시간 절약의 큰 부분이 단독에서도 재현됐다.

8은 20보다 전체 피크 RSS와 최대 추가 RSS가 각각 17.04 MiB 작았다. 정답당 시간과 전체 피크 RSS는 둘 다 105% 이내였다. 한 배치씩 빼고 20에 고정하면 정답당 시간 차이는 −1.81∼+0.93%였다. 대조 경로를 다시 고르는 경우에도 여덟 번 모두 자원 기준을 통과했다. 8의 정답당 시간은 12보다 1.00%, 16보다 1.27% 길었다.

지연은 경로별 8개 배치에서 측정한 값이며 한 배치는 지목 8개다. p95는 이 8개 값의 보간이다. 분리와 진단 시간은 포함하고 모델 적재, 공통 토큰화, 프로세스 생성, 저장 시간은 제외했다. 전체 RSS는 공유 가중치를 포함한 자식 프로세스의 피크이며 추가 RSS는 측정 직전 대비 최대 증가량이다. 어댑터 파일 크기나 독립 요청의 지연을 추정한 값은 아니다.

### 지목 하나가 잘못되면 뒤집히는 우위

[공통 오류 재현](#24개-경로의-주-검산-뒤에만-실행할-출처-오류-재생) · [256가지 배치의 검산](../research/results/rtm-dory2-cpu-isolate-0024e98d9/stale.json)

512개 합성 이력과 SQLite 조회 491,520건을 재생해 정정과 철회 뒤 출처 선택과 예측이 복원되는지 확인했다. 24개 경로에서 복원을 확인했다. 다음은 별도로 두 경로가 **같은 상황에서 함께** 잘못된 출처를 선택했다고 가정한 민감도다. 한 상황의 모든 질문과 언어에서 지목을 바꾸고 원래 정답과 시간을 유지했다.

| 앞 경로 − 뒤 경로 | 올바른 지목 | 한 상황 오류 시 차이 범위 | 한 상황 오류에서 정답 수 우위와 비용 동시 통과 /8 | 여덟 상황 모두 오류 |
|---|---:|---:|---:|---:|
| 8 − 10 | 4 | 2∼4 | 8 | 2 |
| 8 − 14 | 3 | 1∼3 | 8 | -1 |
| 8 − 15 | 2 | 0∼2 | 6 | -2 |
| 8 − 16 | 0 | 0 | 0 | 0 |
| 8 − 22 | 2 | 0∼2 | 7 | 0 |
| 8 − 20 | 1 | -1∼1 | 7 | -1 |
| 14 − 0 | 4 | 2∼4 | 8 | -2 |
| 22 − 18 | 2 | 2 | 8 | 2 |

8과 20의 차이는 첫째 상황 하나에서만 생겼다. 어느 한 상황을 바꾼 여덟 경우 중 일곱 경우에는 8이 앞서지만 바로 그 상황에서 틀리면 20이 앞선다. 네 상황에서 지목을 바꾸면 70가지 중 35가지에서만 8이 앞섰다. 전부 반대로 고르면 8은 33개, 20은 34개였다. 8과 16은 어느 배치에서도 동률이었다. 오래된 출처를 언제 믿어야 할지를 모델이 학습한 결과로 해석할 수 없다. 256가지는 오류를 배치하는 방법이며 독립 실험이나 실제 오류 확률로 세지 않는다.

다음은 각 비교에서 고친 답과 잃은 답, 점수 부호를 확인한 추가 계산이다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
python - <<'PY'
import numpy as np
from rtm_repair_memodaydory_isolate_prepare import TEST
from rtm_repair_memodaydory_mistake_prepare import targets
y,c,en=targets(TEST)
with np.load('research/results/rtm-dory2-cpu-isolate-0024e98d9/isolate.npz') as f:
    s=f['scores'].astype(float)
    d=f['diag'][1].reshape(8,4,2,6).astype(float)
ok=(s>0)==y
print('all wrong',(~ok.any(0)).sum())
for j,k in [(8,7),(8,10),(23,7),(8,14),(8,15),(15,14),(8,16),(8,12),(8,20),(8,21),(9,14),(8,9),(14,0),(12,15),(12,20),(20,15),(12,21)]:
    print(j,k,[(int((ok[j,m]&~ok[k,m]).sum()),int((~ok[j,m]&ok[k,m]).sum())) for m in [c,~c]])
for j,k in zip([0,2,14,19,15],[13,18,21,22,16]):
    gap=s[j]-s[j,...,::-1]
    g=d[...,1] if j==15 else abs(gap)/(abs(gap)+np.log(3))
    assert np.array_equal(s[j]+0.5*g*gap>0,s[k]>0)
print('zero', (s==0).sum())
for b,i,j in np.argwhere((~ok[[8,12,20,15]]).any(0)):
    print('errors',b,i,j, bool(c[b,i]),bool(en[b,i]), bool(y[b,i,j]),d[b,i,:,0:2].round(2).tolist(),s[[8,12,15,16,20,21],b,i,j].round(3).tolist())
PY
```

## 추가 등록 · 같은 쓰기를 마지막 층 직전까지 미루기

[지목 본문 분리 실측](#본문을-고른-효과와-내부-쓰기의-효과)에서 42번 층 개입과 최종 점수 보정은 64개 답이 모두 같았다. 같은 벡터를 마지막 정규화 직전에 더하자 한국어 상충 한 건이 더 맞았다. **42번 층에서 얻은 차이 신호를 마지막 한 층만 통과시키면 즉시 쓰기와 최종 판독을 모두 이길 수 있는지** 새 자료에서 시험한다. 뒤쪽 비선형 계산이 유용한 신호를 약화시킨다는 설명은 가설로 둔다.

- 독립된 한영 가상 도구 상황 8개, 두 질문과 두 지목을 조합해 64개 입력을 만든다. 이전 열 묶음과 문장 중복을 금지한다. 배정 난수 978901, 경로 순서 난수 978902다. GB10 CPU FP32, Dory2.0 4B, 6스레드, GDP 묶음 크기 2, 반복 한 번과 기존 두 계수를 유지한다. 다른 질문이나 번역문을 참조하지 않으며 추가 모델 실행은 없다. 같은 질문의 두 지목 모두 계산한다.
- [0∼23](#추가-등록--지목한-보고서의-본문만-따로-읽을-때)은 직전의 입력 분리와 대조군을 그대로 사용한다. 24∼29도 같은 원래 입력에서 출발해 지목한 본문만 분리한다. 모든 층 번호는 0에서 시작한다.
- **유일한 주 후보 24**는 8과 같은 초기 RTM을 사용한다. 42번 층 직후의 두 상태 반차를 그때의 작은 노름의 5%로 자르고, 두 중간 점수 차이의 절댓값을 그 값과 $\ln 3$의 합으로 나눈 계수를 곱한다. 이렇게 만든 벡터를 보관했다가 50번 층 직후에 한 번 더해 51번 층과 최종 판독을 거친다. 50번 층에서 한도나 계수를 다시 계산하지 않는다. 8은 즉시 쓰고 12는 최종 판독에 더한다.
- 25는 초기 쓰기 없이 같은 지연을 사용하고 26은 24의 방향만 반대로 쓴다. 27은 초기 쓰기 없이 같은 벡터를 최종 판독에만 더하고 28은 27에 20의 제약 직접 X 보정량을 더한다. 29는 20의 두 최종 점수를 이용해 21과 같은 방식으로 그 차이를 증폭한다. 27∼29에서는 모델의 중간 상태가 바뀌지 않는다.
- 24는 8보다 정답 두 건 이상 늘고 상충과 불변 각각 감소가 없어야 한다. 단독 0, 직접 대조 1·2·3·5·13·14·17·18·19·20·21·22·27·28·29, 기존 내부 4·6·7·10, 분리 대조 9·11·12·15·16·23·25·26 각각보다 정답 수가 많아야 한다. 최고 직접 대조는 정답 내림차순, 총시간과 번호 오름차순으로 선정한다. 이 경로 대비 정답당 시간과 전체 피크 RSS가 각각 105% 이내여야 한다. 이후 다른 후보를 주 후보로 바꾸지 않는다.
- 24∼28은 42번 층에서 개입하기 전 실제 상태를 따로 저장한다. 벡터 방향과 크기를 상태로부터 재구성하고 24·26과 8·12, 25·27·28과 9를 비교한다. 28과 29의 점수 보정, 기존 대조의 일치, 유효 토큰, 정답 및 자원 판정과 정정·철회 뒤 선택과 예측 복원을 검산한다. FP32 검산은 상대 오차 $10^{-5}$, 절대 오차 $10^{-6}$를 유지한다. 28의 직접 보정량을 독립적으로 구할 때에는 20과 14 점수를 뺄 때 생기는 반올림 오차도 기록해 구분한다.
- 문장과 구현을 원격 고정하고 워밍업 1건과 본 측정 240건을 한 차례 실행한다. 직접 보정, 내부 개입과 상태 추출, 본문을 고르는 시간은 포함하고 파일 저장은 제외한다. 원본 두 건을 먼저 원격에 봉인하고 확인한 다음에만 채점과 검산을 순서대로 진행한다. 이전 묶음의 보조 진단은 적용하지 않는다.


### 쓰기를 마지막 층 직전까지 미루는 30개 경로의 재현 순서

[등록](https://github.com/JDeun/relational-tool-memory/commit/46f0282212a97e5d473454a020ed6afab85e9540) · [문장과 구현 고정](https://github.com/JDeun/relational-tool-memory/commit/4ce87fe8800fb3c395f47711b81533496cb03562) · [문항](../research/evaluations/rtm_repair_memodaydory_holdback_cases.py) · [본문 선택](../research/evaluations/rtm_repair_memodaydory_isolate_tokens.py) · [내부 개입](../research/evaluations/rtm_repair_memodaydory_holdback_model.py) · [실행기](../research/evaluations/rtm_repair_memodaydory_holdback_run.py) · [채점](../research/evaluations/rtm_repair_memodaydory_holdback_score.py) · [검산](../research/evaluations/rtm_repair_memodaydory_holdback_check.py)

2026-12-25 03:18:28 KST에 GB10에서 한 번 시작했다. 앞선 192건의 종료와 원격 봉인, 주 판정과 공통 출처 오류 검산을 마쳤다. 기존 서버가 GPU를 사용하고 있었으며 연구 잠금 두 개는 비어 있었다. 분리한 64개 토큰열을 독립 토큰화와 대조하고 두 계수의 사전 검사를 마친 뒤 CPU로만 실행했다. GPU 훈련은 계속 보류했다.

52개 층의 합성 모델에서 각 층을 한 번씩 지났고, 42∼49번 층의 출력은 초기 RTM만 적용한 경우와 같았다. 50번 층 뒤 답 위치에만 벡터를 더했다. FP32와 FP64에서 공통 구간을 공유하지 않은 별도 구현과 다섯 가지 새 판독을 비교했다. 모의 실행에서 워밍업 한 건, 본 측정 240건과 진단 배열을 확인했다. 모든 경로의 벡터 좌표를 똑같이 옮겨도 노름이나 경로별 비교로는 발견하기 어려운 오류를, 저장한 상태로부터 방향을 다시 구해 탐지하는 검사를 추가했다. 검산 테스트에서 모의 파일 읽기가 다른 모듈의 파일 읽기까지 가로챘다. 적용 범위를 테스트 폴더로 한정했고 로컬 검사 585건과 R9749∼R9751을 통과했다. 아직 새 4B 경로의 성능은 판정하지 않았다.

#### 1. 입력 준비

문장 96개는 지난 열 묶음에 쓴 960개 문장과 겹치지 않는다. API, MCP, 라이브러리, 프레임워크에 관한 한영 보고서는 가상이다. 모델은 30개 경로에서 한 번에 한 배치만 실행한다. 모든 시간에는 한 질문에 대한 두 지목의 계산이 포함된다. 단일 지목 요청의 지연으로 해석하지 않는다.

| 입력 | SHA-256 |
|---|---|
| [questions.npz](../research/results/rtm-dory2-cpu-holdback-46f028221/questions.npz) | `0d5acad92c9d54080ceb65f84537afdfe1132d286ac9bf637860b0a629f12d6a` |
| [weights.npz](../research/results/rtm-dory2-cpu-mistake-db514a2a1/weights.npz) | `cf66916ca18f64298945f37ba0417218bdae93ba27481b6a1f8a4ad677e4d227` |
| [frozen.npz](../research/results/rtm-dory2-cpu-boundwrite-f154c418f/frozen.npz) | `ea39483685d58c90d963d3bad7c314a4a46c26e4fb4702d6b6d3f994f1d71c31` |
| code.tgz | `8ed72d1a40d6bf606a3ac00f6db04189aaa241fe69da3eb0b946029c2223bc69` |

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dy=research/evaluations/rtm_repair_memodaydory
python -m unittest test_repair_memodaydory_holdback_{cases,model,run,check,score}
temp=$(mktemp -d)
python ${dy}_holdback_prepare.py "$temp"
rr=research/results/rtm-dory2-cpu-holdback-46f028221
mf=research/results/rtm-dory2-cpu-mistake-db514a2a1
bw=research/results/rtm-dory2-cpu-boundwrite-f154c418f
cmp "$temp/questions.npz" "$rr/questions.npz"
work=$(mktemp -d)
export COPYFILE_DISABLE=1
cp "$rr/questions.npz" "$mf/weights.npz" "$bw/frozen.npz" "$work/"
tar --no-xattrs -czf "$work/code.tgz" research/evaluations/rtm_repair_memodaydory_{core,model,pilot,fit,data,train,read,pair,compact,mistake_run,delta,inner,pulse_model,pulse_run,boundwrite_run,route,routespans,contrast_model,agree_model,isolate_model,isolate_tokens,holdback_model,holdback_run}.py research/evaluations/rtm_{regex_alert,prefix_locks}.py
(cd "$work" && shasum -a 256 code.tgz questions.npz weights.npz frozen.npz > files.sha256)
```

코드 압축 파일은 다시 만들 때 파일 시각에 따라 해시가 달라질 수 있다. GB10의 새 폴더에 코드 묶음, 질문, 해시 목록을 옮겼고 기존 계수 두 건은 서버에서 복사했다. 문항 배정이나 채점 코드는 실측에 쓰지 않는다.

#### 2. 비어 있는 실행 폴더에서만 진행

```sh
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/holdback-46f028221"
test ! -e out
cp ../isolate-0024e98d9/weights.npz ../isolate-0024e98d9/frozen.npz .
sha256sum -c files.sha256
tar -xzf code.tgz
mkdir out
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" "$PYTHONPATH/rtm_repair_memodaydory_holdback_run.py" "$PWD/../checkpoint" "$PWD/out" --preflight
test -z "$(ls -A out)"
echo token-marks-verified
date
nvidia-smi --query-compute-apps=pid,name --format=csv
nvidia-smi --query-gpu=utilization.gpu --format=csv
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
set -e
cd "$HOME/llm/rtm-runtime/dory2-d6a003a0/holdback-46f028221"
sha256sum -c files.sha256
test ! -e lock.pid
test ! -e compute.log
test -z "$(ls -A out)"
prior=../isolate-0024e98d9
test -s "$prior/out/isolate.json"
test -s "$prior/out/isolate.npz"
test "$(find "$prior/out" -name "batch-*.npz" -size +0c | wc -l)" -eq 192
if ps -p "$(cat "$prior/lock.pid")" >/dev/null; then exit 1; fi
flock -n ../cpu.lock true
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH="$PWD/research/evaluations" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$HOME/llm/eval-venv/bin/python" -c "from pathlib import Path; from rtm_repair_memodaydory_core import HASHES,hashlib; base=Path('../checkpoint'); assert all(hashlib.file_digest((base/name).open('rb'),'sha256').hexdigest()==digest for name,digest in HASHES.items())"
flock -n ../../rtm-ordered-gpu.lock true
test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -e lock.pid; test ! -e compute.log
nohup flock -n ../cpu.lock nice -n 12 "$HOME/llm/eval-venv/bin/python" -u "$PYTHONPATH/rtm_repair_memodaydory_holdback_run.py" "$PWD/../checkpoint" "$PWD/out" > compute.log 2>&1 < /dev/null &
echo $! > lock.pid
```

#### 3. 원본을 원격에 봉인한 뒤 검산

워밍업 한 건, 본 측정 240건과 통합 원본, 잠금 해제 및 프로세스 종료를 확인한다. GB10의 `out/holdback.json`과 `out/holdback.npz`를 로컬 `$cc`에 회수한다. 양쪽에서 해시와 실행 정보, 등록 번호, 고정 입력과 체크포인트를 확인한다. **두 파일을 먼저 원격 연구 브랜치에 커밋·푸시해 확인한 뒤에만** 다음 명령을 순서대로 실행한다. 이번에는 24∼28의 42번 층 상태를 사용해 검산한다. 직전 묶음의 별도 출처 오류 재생은 이번 원본에 적용하지 않는다.

```sh
dy=research/evaluations/rtm_repair_memodaydory
cc=research/results/rtm-dory2-cpu-holdback-46f028221
holdback_sha256=$(shasum -a 256 "$cc/holdback.json" | cut -d " " -f 1)
python ${dy}_holdback_score.py score "$cc" "$holdback_sha256" > "$cc/scores.json"
python ${dy}_holdback_score.py verify "$cc" "$holdback_sha256" > "$cc/check.json"
python ${dy}_holdback_score.py detail "$cc" "$holdback_sha256" > "$cc/detail.json"
```

시간과 최대 상주 메모리는 직전 경로와 같은 범위에서 기록한다. 공통 입력 준비, 모델을 처음 불러오는 시간, 자식 프로세스 생성, 파일 저장은 제외한다. 분리 경로가 실제로 본문을 선택해 토큰을 옮기고 위치를 갱신하는 시간과 모델 내부에서 두 점수를 판독하고 개입 및 진단값을 계산하는 시간은 포함한다. 이때 유효 토큰 합의 감소가 실제 시간이나 전체 RSS의 같은 비율 감소를 뜻하지 않는다.

모의 30개 경로의 채점부터 상세 복원까지 아래처럼 별도로 실행했다. 상태로부터 다시 구한 벡터의 최대 성분 오차는 $9.55\times10^{-9}$ 미만이었다. 합성 입력에 보관된 출처 선택 이력을 결합한 검산이며 새 모델의 정답이나 점수는 사용하지 않는다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
python - <<'PY'
from test_repair_memodaydory_holdback_score import example
from rtm_repair_memodaydory_holdback_score import detail,evaluate,diagnostics,io
import numpy as np
raw,(yes,c,e,order)=example()
print('synthetic direction error',diagnostics(raw)['maxDirectionError'])
summary=evaluate(raw,yes,c,e)
layout=np.arange(32).reshape(8,4)
d=detail(raw,yes,layout,summary,io.ROOT/'rtm-dory2-sentinel-ce0b7ded4')
assert d['crossing']['reproduced'] and d['crossing']['restored'] and d['replay']['restored'] and d['crossing']['arms']==30
print('synthetic detail and replay ok')
PY
```

## 보조 검증 등록 · 같은 방향의 최종 보정으로 여섯 답을 설명할 수 있는가

[본문 분리 시험](#본문을-고른-효과와-내부-쓰기의-효과)에서 즉시 쓰기와 마지막 점수 보정은 답이 전부 같았다. 새 시험에서는 쓰는 위치에 따라 답이 달라져도 여전히 **마지막에 한 방향으로 더하는 양의 차이**로 설명할 수 있는지 판별한다. 진행 중인 [30개 경로](#쓰기를-마지막-층-직전까지-미루는-30개-경로의-재현-순서)의 실행, 채택 기준과 주 후보를 바꾸지 않는다.

- 초기 RTM은 그대로 둔다. 최종 판독에서 예와 아니오의 출력 가중치 차이에 마지막 정규화의 채널별 계수를 곱한 벡터를 $q$라 한다. 정규화 분모는 항상 양수다. 따라서 두 지목의 상태에 같은 벡터를 서로 반대 방향으로 더한 후의 판정은 $(u+tv>0,\ w-tv>0)$로 쓸 수 있다. 여기서 $u,w$는 두 상태와 $q$의 내적, $v$는 한쪽 보정 벡터와 $q$의 내적이다. 추가로 점수 상수를 더하는 경로는 이 식에서 제외한다. 이 식은 일반 실수에서의 부호만 비교하며 0은 부정으로 판정한다.
- 관측 순서는 15·12·8·11·24·26이다. 초기 쓰기만 한 15와 최종 합산 12의 배율을 각각 0과 1로 둔다. 즉시 쓰기와 반대 쓰기에는 $a,-a$, 늦은 쓰기와 반대 쓰기에는 $b,-b$를 대응시킨다. $a,b$는 음수가 아니다. 회귀나 정답으로 계수를 고르지 않고 가능한 모든 크기 관계를 확인한다. 같은 질문의 두 지목에만 같은 크기를 적용한다.
- $a,b,1$을 순서대로 적되 양수 값의 서로 다른 크기를 작은 순서대로 1부터 빈틈없이 번호로 바꾼다. 0은 그대로 둔다. 등호를 포함한 경우를 모두 검사한다. 각 순서에서 $t$가 같으면 답도 같아야 하고, $t$가 커질 때 한 지목은 비감소, 다른 지목은 비증가여야 한다. 두 방향 중 하나로 가능하면 충분하다. 각 지목의 문턱은 서로 독립적으로 놓을 수 있기 때문이다.
- **합성 시험**은 여섯 쌍의 모든 이진 답 $2^{12}$가지에 대해 크기 순서별 가능 여부를 기록한다. 첫 비트부터 각 경로의 A·B 순으로 놓는다. 원격 봉인을 확인한 뒤 별도의 정수 내적 열거와 대조한다. 서로 다른 배율이 $m$개이면 한 방향에서 각 지목별 문턱 위치가 $m+1$개이고, 양방향에 공통인 상수 출력 네 가지가 있다. 따라서 그 열에서 가능한 경우는 $2(m+1)^2-4$개다.
- 실제 판정은 본 실측 원본의 원격 봉인과 세 단계 검산이 모두 끝난 뒤에만 실행한다. 양쪽 지목의 총 12개 답을 모두 쓰는 경우와 15·12만, 15·12·8·11만, 15·12·24·26만 쓰는 경우를 구분한다. 각 질문과 언어 쌍에 배율을 따로 허용할 때 재현 불가한 쌍의 수와 전체 32쌍에 공통 배율을 쓸 때 최소로 제외해야 하는 쌍의 수를 기록한다. 절댓값 $10^{-5}$ 이하의 점수를 미정으로 둔 경우를 별도 표시한다. 미정인 답은 가능한 부호 중 하나만 맞아도 허용한다.
- 이 비교는 문항마다 $u,w,v$를 자유롭게 허용해 원래 모델보다 유리하게 둔다. 어느 순서로도 설명되지 않으면 이 특정한 최종 보정 방식으로 여섯 경로를 함께 흉내 낼 수 없다는 뜻이다. 설명이 가능해도 실제 모델의 벡터나 점수가 같다는 보장은 없다. 반례가 있어도 RTM의 정확도나 비용 우위가 따라오지 않는다. 관측 수, 정답 수, 자원 집계와 채택 판정에는 이 진단을 합산하지 않는다.

### 최종 보정 하나로 즉시 쓰기와 늦은 쓰기를 함께 설명하는 경우

[등록](https://github.com/JDeun/relational-tool-memory/commit/bb1f0aa9e6779b0d4fce39c5c4c84df8285473c0) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/8ad00e3bb48b124c91305a72bafffb58be583ca7) · [부호 판정](../research/evaluations/rtm_repair_memodaydory_axis.py) · [독립 정수 검산](../research/evaluations/rtm_repair_memodaydory_axischeck.py) · [재현 코드](../research/evaluations/rtm_repair_memodaydory_axisaudit.py) · [순서와 가정](../research/results/rtm-dory2-axis-bb1f0aa9e/axis.json) · [가능 여부](../research/results/rtm-dory2-axis-bb1f0aa9e/axis.npz) · [검산](../research/results/rtm-dory2-axis-bb1f0aa9e/grid.json)

**두 쓰기 위치를 별도로 보면 둘 다 설명할 수 있지만 같은 방향의 최종 보정 하나로는 설명할 수 없는 답이 있다.** 지목별 부호를 모두 조합하면 4,096가지다. 즉시 쓰기와 늦은 쓰기를 한 종류씩 따로 검사했을 때 둘 다 설명되는 조합이 328가지였다. 함께 검사하면 이 중 100가지를 제외한 228가지만 설명됐다.

| 함께 본 경로 | 가능한 답의 전체 조합 | 한 방향으로 설명되는 조합 |
|---|---:|---:|
| 초기 RTM만, 최종 합산 | 16 | 14 |
| 위 둘과 즉시 쓰기의 양방향 | 256 | 64 |
| 위 둘과 늦은 쓰기의 양방향 | 256 | 64 |
| 여섯 경로 모두 | 4,096 | 228 |

예를 들어 15·12·8·11·24·26 순서로 지목 A와 B가 각각 `00 00 00 01 00 10`이라고 하자. 0은 부정, 1은 긍정이다. 쓰기 전 둘 다 부정이었는데, 즉시 쓰기에서 방향을 반대로 하면 B만 긍정이 된다. 늦은 쓰기의 방향을 반대로 하면 A만 긍정이 된다. 두 경우 모두 음의 배율을 적용했다. 수식에서 B가 증가하려면 $v>0$, A가 증가하려면 $v<0$이 필요하다. 같은 $v$로는 두 요구를 만족시킬 수 없다.

배율의 순서와 동률을 포함한 20가지에 대해 단조성으로 예측한 81,920개 판정이 정수 내적을 직접 계산한 결과 및 각 열의 문턱 개수와 일치했다. 정수 검산에서 0이 아닌 $v$의 크기로 나누면 기울기는 +1 또는 −1이다. 순서를 보존한 배율이 −3부터 3까지 정수이므로 각 절편을 올림하고 −4와 4 사이로 제한해도 엄격한 양수 판정은 유지된다. 양쪽이 상수인 경우에도 같은 정수 범위에 해가 있다.

동점, 관측 누락, 방향 충돌과 검산 전 실행 거부를 포함한 로컬 검사 597건과 R9749∼R9751을 통과했다. 여기서 확인한 것은 가상 부호가 주어졌을 때의 표현 한계다. 실제 모델에서 반례가 나올 확률을 추정하지 않는다. 여섯 경로가 재현 불가하더라도 지연 쓰기가 실제로 더 정확한지는 주 실험에서 따로 확인한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
dy=research/evaluations/rtm_repair_memodaydory
ax=research/results/rtm-dory2-axis-bb1f0aa9e
temp=$(mktemp -d)
python -m unittest test_repair_memodaydory_axis{,check,audit}
python ${dy}_axisaudit.py capture "$temp"
cmp "$temp/axis.json" "$ax/axis.json"
cmp "$temp/axis.npz" "$ax/axis.npz"
python ${dy}_axisaudit.py grid "$temp" 264b015353774f16997bac2c6e021ed1e03b8b8f35714d38f994995f856c40ae > "$temp/grid.json"
cmp "$temp/grid.json" "$ax/grid.json"
python - <<'PY'
import numpy as np
from rtm_repair_memodaydory_axischeck import witness
_,t=witness()
idx=np.arange(4096)
f=t.any(1)
left=np.isin(idx>>4,(idx>>4)[f])
right=np.isin(idx&0xf0f,(idx&0xf0f)[f])
bad=left&right&~f
print(int((left&right).sum()), int(bad.sum()))
print([format(i,'012b') for i in idx[bad][:8]])
PY
```

#### 30개 경로의 검산이 끝난 뒤에만 실행할 최종 보정 진단

[원본 봉인과 검산](#쓰기를-마지막-층-직전까지-미루는-30개-경로의-재현-순서)에서 두 원본의 원격 반영과 `score`, `verify`, `detail`을 확인한 다음 실행한다. 이때까지 실제 판정과 시험 정답을 열지 않는다. 각 부호에 대한 판정을 합성 격자의 가능한 모든 완성 방법으로 다시 대조한다. `localMisses`는 어떤 배율을 주더라도 불가능한 지목 쌍 수다. `commonMisses`는 모든 쌍에 공통으로 쓸 수 있는 가장 유리한 순서에서도 제외해야 하는 쌍 수다. 개별 문항 선택이나 성능 재채점에 사용하지 않는다.

```sh
dy=research/evaluations/rtm_repair_memodaydory
cc=research/results/rtm-dory2-cpu-holdback-46f028221
holdback_sha256=$(shasum -a 256 "$cc/holdback.json" | cut -d " " -f 1)
python ${dy}_axisaudit.py physical "$cc" "$holdback_sha256" 264b015353774f16997bac2c6e021ed1e03b8b8f35714d38f994995f856c40ae > "$cc/axis.json"
```

## 보조 검증 등록 · 입력 묶음의 비중과 정답당 시간

[본문 분리 시험](#분리-후-시간과-메모리)에서 주 후보의 정답당 시간은 최고 직접 계산보다 1.03% 짧았지만, 한 배치를 뺄 때 차이가 양수가 되기도 했다. 이번에는 두 경로가 **같은 종류의 요청을 같은 비중으로 처리하더라도 요청 구성에 따라 정답 수와 정답당 비용의 판정이 바뀌는지** 시험한다. 처리 시간을 행 단위로 나누어 추정하지 않고 실제로 함께 실행한 8행을 한 단위로 둔다.

- 경로 A와 B를 고정한다. $n$개 배치에 주는 가중치를 $p_i=(1-d)/n+d q_i$로 둔다. $q$는 임의의 확률 분포이고 $d$는 원래의 균등한 비중 중 자유롭게 다시 배분하는 몫이다. 두 경로에서 $T,H$는 같은 가중치로 계산한 배치 시간과 정답 수의 평균, $M$은 양의 비중을 받은 배치의 전체 피크 RSS 중 최대다. 정답당 시간은 총시간을 총정답으로 나누며 배치별 비율의 평균은 사용하지 않는다.
- 모든 $q$에서 각각 $H_A,H_B>0$, $H_A>H_B$, 양쪽의 정답 수가 양수이고 $20T_AH_B\le21T_BH_A$, $20M_A\le21M_B$가 성립하는지 기록한다. 시간 동률과 105% 경계는 허용하고 정답 수 동률은 우위에서 제외한다. 균등할 때조차 통과하지 못하면 허용 범위를 비워 둔다. 보장하는 최대 $d$를 0.01%p 단위로 계산한다. 더 큰 $d$일수록 가능한 분포 집합이 작아지지 않으므로 이분 탐색으로 경계를 구할 수 있다.
- 정답 수와 차이는 선형이므로 꼭짓점만 확인해도 된다. $d<1$에서는 모든 배치가 포함되어 피크가 고정된다. $d=1$에서는 각 배치에 따로 적용한 메모리 한도가 전부 통과해야 하며, 이때 모든 부분집합에서도 통과한다. 시간 조건은 꼭짓점뿐 아니라 두 꼭짓점 사이의 선분 전체를 검사한다. 두 정답 수가 양수라면 반례에서 $H_A/H_B$를 고정하고 시간 차이를 최대화하는 선형 문제로 줄일 수 있어 두 점이면 충분하다.
- 합성 검산은 두 배치에서 두 경로의 시간을 각각 20·21·40·42, 정답 수를 각각 1·2·3·4에서 선택한 65,536가지다. 전체 피크는 첫 배치에서 A·B가 21·20, 둘째 배치에서 22·20으로 고정한다. $d$는 0, 1/4, 1이다. 각 경우 네 판정을 원격 봉인한 뒤 두 점 사이의 이차식 최솟값과 독립적인 정수 교차항 검사를 대조한다. 별도 테스트에 정답 수 0, 메모리 경계, 큰 정수, 여덟 배치도 포함한다.
- 실제 [30개 경로](#쓰기를-마지막-층-직전까지-미루는-30개-경로의-재현-순서)에서는 두 원본의 원격 봉인과 주 검산 세 단계, [최종 보정 진단](#30개-경로의-검산이-끝난-뒤에만-실행할-최종-보정-진단)을 모두 마치고 실행한다. 24 대 최고 직접·0·8·12·25, 12 대 27, 8 대 20, 14 대 0을 고정한다. 중복은 한 번만 계산한다. 최고 직접 번호는 원래 균등한 주 판정의 번호를 계속 사용한다. 배치별 시간과 메모리는 각자의 원래 실측값에 고정한다. 이 계산은 실제 서비스 트래픽, 지연 재측정, 새로운 정답이나 채택 근거로 쓰지 않는다.

### 두 배치가 각각 비용 한도를 통과해도 함께 쓰면 실패하는 경우

[등록](https://github.com/JDeun/relational-tool-memory/commit/7e197b60b0adb59fd7d26715d78ad11c738a856e) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/a16f756ca79780de71af83f069b29cf85b079d72) · [이차식 계산](../research/evaluations/rtm_repair_memodaydory_load.py) · [독립 검산](../research/evaluations/rtm_repair_memodaydory_loadcheck.py) · [재현 코드](../research/evaluations/rtm_repair_memodaydory_loadaudit.py) · [격자 정보](../research/results/rtm-dory2-load-7e197b60b/load.json) · [판정](../research/results/rtm-dory2-load-7e197b60b/load.npz) · [검산 결과](../research/results/rtm-dory2-load-7e197b60b/grid.json)

합성 65,536가지 중 23,104가지에서 두 배치를 각각 검사하면 정답당 시간 한도를 모두 통과했다. 그중 554가지는 두 배치를 섞는 비율에 따라 시간 한도를 넘었다. **18가지는 A가 두 배치에서 각각 정답을 더 많이 맞히면서도 같은 문제가 발생했다.** 다음은 그중 한 예다. 단위 시간은 임의로 정했다.

| 배치 | A 시간 | A 정답 | B 시간 | B 정답 | 정답당 시간 A/B |
|---|---:|---:|---:|---:|---:|
| 1 | 20 | 4 | 20 | 3 | 75% |
| 2 | 40 | 2 | 20 | 1 | 100% |

둘째 배치의 비중을 $x$라 놓으면 정답당 시간의 비는 $(1+x)(3-2x)/(4-2x)$다. 한 종류만 처리할 때나 반씩 처리할 때는 105% 이하다. 하지만 $3/4<x<4/5$에서는 한도를 넘는다. 예를 들어 $x=31/40$이면 약 105.051%다. 정답당 시간의 비율은 각 배치에서 맞히는 개수에도 달려 있기 때문이다. 균등한 비중의 50%까지는 어떻게 옮겨도 통과하고, 50.01%부터 실패하는 배치 비중이 존재한다. 메모리는 별도 조건이다.

| 다시 배분할 수 있는 몫 | 두 정답 수 양수 | A 정답 수 우위 | 정답당 시간 통과 | 전체 피크 통과 |
|---|---:|---:|---:|---:|
| 0% | 65,536 | 27,136 | 36,080 | 0 |
| 25% | 65,536 | 26,112 | 29,934 | 0 |
| 100% | 65,536 | 9,216 | 22,550 | 0 |

각 열은 허용 범위의 **모든** 배치 비중에서 그 조건을 만족하는 합성 사례 수다. 시간의 두 끝과 선분 내부를 따로 비교했다. 정해 둔 피크에서 둘째 배치의 비가 22/20이므로 전체 피크 조건은 모두 실패했다. 메모리 경계와 한 배치가 빠졌을 때의 차이는 별도 테스트로 검산했다. 이 합성 빈도는 운영 중 위반 확률을 나타내지 않는다.

정답 수가 양수인 상황에서 비용 위반을 일으킨 분포가 있다면 그때의 비 $r=H_A/H_B$를 고정한다. $H_A-rH_B=0$과 $\sum_i q_i=1$, $q_i\ge0$인 영역에서 $20T_A-21rT_B$는 선형이므로 적어도 한 꼭짓점에서 양수다. 등식이 두 개뿐이라 그 꼭짓점에서 양의 $q_i$는 최대 두 개다. 이로써 위반이 **존재하는지**는 선분만 검사해도 판정할 수 있다. 원래 이차식의 최솟값이 항상 그 선분 위에 있다는 가정은 필요 없다.

비용 여유 $21T_BH_A-20T_AH_B$를 선분의 양 끝과 내부 최솟점에서 계산했다. 별도 검산에서는 양쪽 가중치를 $s,t$로 두고 $a s^2+b st+c t^2$의 부호를 검사했다. $a,c\ge0$일 때 $b\ge0$이거나 $b^2\le4ac$이면 모든 음이 아닌 $s,t$에서 통과한다. 세 비중과 네 판정에서 두 계산이 일치했다. 로컬 검사 613건과 R9749∼R9751을 통과했다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
dy=research/evaluations/rtm_repair_memodaydory
ld=research/results/rtm-dory2-load-7e197b60b
temp=$(mktemp -d)
python -m unittest test_repair_memodaydory_load{,check,audit}
python ${dy}_loadaudit.py capture "$temp"
cmp "$temp/load.json" "$ld/load.json"
cmp "$temp/load.npz" "$ld/load.npz"
python ${dy}_loadaudit.py grid "$temp" f6041d8eb61e6bfc33913ee1133fb8cb79c38dd990d72857155f733576cae06d > "$temp/grid.json"
cmp "$temp/grid.json" "$ld/grid.json"
python - <<'PY'
from rtm_repair_memodaydory_loadaudit import examples
from rtm_repair_memodaydory_load import evaluate
for rows in examples():
    if all(20*t*k<=21*u*h and h>k for t,h,_,u,k,_ in rows):
        test,where=evaluate(rows,10000)
        if not test[2]:
            print(rows,where)
            break
PY
```

#### 30개 경로의 최종 보정 진단 뒤에만 실행할 배치 비중 검산

[주 검산과 최종 보정 진단](#30개-경로의-검산이-끝난-뒤에만-실행할-최종-보정-진단)을 모두 완료하고 아래 명령을 실행한다. `maxBasisPoints`는 각 조건이 보장되는 마지막 비중을 0.01%p 단위로 저장한다. `null`은 균등한 경우부터 실패, 10000은 임의 배분에서도 통과를 뜻한다. 시간 조건이 깨지는 첫 단계의 `q`가 $[i,j,n,d]$이면 다시 배분하는 몫 중 $n/d$를 배치 $j$, 나머지를 배치 $i$에 보낸다. 원래 남겨 둔 균등한 몫은 모든 배치에 유지한다.

```sh
dy=research/evaluations/rtm_repair_memodaydory
cc=research/results/rtm-dory2-cpu-holdback-46f028221
holdback_sha256=$(shasum -a 256 "$cc/holdback.json" | cut -d " " -f 1)
python ${dy}_loadaudit.py physical "$cc" "$holdback_sha256" f6041d8eb61e6bfc33913ee1133fb8cb79c38dd990d72857155f733576cae06d > "$cc/load.json"
```

## 즉시 쓰기와 지연 쓰기를 비교한 30개 경로의 결과

**Dory 단독은 52/64, 본문을 분리한 단독은 58/64, 지연 RTM과 최고 직접 계산은 모두 60/64였다.** 주 후보 24와 최고 직접 계산 27은 64개에서 같은 답을 냈다. 처리 시간의 차이는 0.10%였고 24의 피크 RSS는 52.0 MiB 작았다. 쓰는 시점을 바꾸면 정답이 두 개 이상 늘어난다는 가설은 이번 표본에서 실패했다. 비용 조건은 통과했지만 주 후보를 채택하지 않았다.

[사전 등록과 재현](#쓰기를-마지막-층-직전까지-미루는-30개-경로의-재현-순서) · [원격 봉인](https://github.com/JDeun/relational-tool-memory/commit/87d2117bc34ee658f22ae925a4d39e8c94b0d6da) · [실행 정보](../research/results/rtm-dory2-cpu-holdback-46f028221/holdback.json) · [원본](../research/results/rtm-dory2-cpu-holdback-46f028221/holdback.npz) · [채점](../research/results/rtm-dory2-cpu-holdback-46f028221/scores.json) · [독립 검산](../research/results/rtm-dory2-cpu-holdback-46f028221/check.json) · [자원과 복원](../research/results/rtm-dory2-cpu-holdback-46f028221/detail.json)

2026-12-25 04:56 KST에 GB10 CPU에서 워밍업 한 건, 본 측정 240건과 통합 원본, 프로세스 종료 및 연구 잠금 해제를 확인했다. 두 장치의 해시, 입력·계수와 실행 정보를 대조했다. `holdback.json`의 SHA-256은 `df14fb0755b063ea9e883d701ddd3c494cb1a7f68af7a71fa4d7277764e4cd31`이다. 원본 두 건의 원격 반영을 확인한 뒤 채점·독립 검산·상세 검산·최종 보정 진단·배치 비중 검산 순으로 진행했다.

새로운 가상 도구 상황 8개, 두 질문, 두 언어, 두 지목을 조합했다. FP32 Dory2.0 4B, 반복 한 번, 6스레드, GDP 묶음 크기 2, 인접 지목 쌍의 공통 구간 공유를 유지했다. 기존 서버가 GPU를 사용 중이었다.

| 번호 | 경로 | 정답 /64 | 상충 / 불변 | 영어 / 한국어 | 총 초 | 배치 중앙값 / p95 초 | 정답당 초 | 전체 / 추가 피크 RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Dory 단독 | 52 | 25 / 27 | 27 / 25 | 216.31 | 27.40 / 28.40 | 4.160 | 17118.0 / 448.2 |
| 1 | 릿지 직접 X | 52 | 26 / 26 | 28 / 24 | 213.69 | 26.95 / 28.11 | 4.109 | 17113.9 / 444.1 |
| 2 | 릿지 직접 Z | 53 | 27 / 26 | 26 / 27 | 208.06 | 26.67 / 28.41 | 3.926 | 17112.1 / 442.3 |
| 3 | 강화 직접 X | 50 | 24 / 26 | 25 / 25 | 215.80 | 27.42 / 29.02 | 4.316 | 17118.2 / 448.4 |
| 4 | 릿지 RTM | 51 | 24 / 27 | 26 / 25 | 211.43 | 26.40 / 27.52 | 4.146 | 17147.3 / 477.5 |
| 5 | 제약 직접 X | 52 | 25 / 27 | 27 / 25 | 213.82 | 27.09 / 27.93 | 4.112 | 17117.9 / 448.1 |
| 6 | 제약 RTM | 54 | 27 / 27 | 28 / 26 | 213.42 | 27.14 / 28.19 | 3.952 | 17150.6 / 480.8 |
| 7 | 기존 부호 조절 | 56 | 27 / 29 | 30 / 26 | 213.76 | 26.98 / 27.98 | 3.817 | 17147.8 / 478.0 |
| 8 | 분리 RTM 양의 증폭 | 60 | 30 / 30 | 32 / 28 | 182.76 | 22.92 / 24.13 | 3.046 | 16995.9 / 326.1 |
| 9 | 분리 증폭만 | 59 | 29 / 30 | 31 / 28 | 182.62 | 23.39 / 23.86 | 3.095 | 17047.6 / 377.8 |
| 10 | 기존 RTM 양의 증폭 | 56 | 29 / 27 | 30 / 26 | 214.92 | 26.91 / 28.73 | 3.838 | 17122.0 / 452.3 |
| 11 | 분리 방향 반전 | 54 | 24 / 30 | 29 / 25 | 183.78 | 22.78 / 24.40 | 3.403 | 16995.9 / 326.1 |
| 12 | 분리 최종 벡터 합산 | 60 | 30 / 30 | 32 / 28 | 180.55 | 22.49 / 24.54 | 3.009 | 16995.9 / 326.1 |
| 13 | 단독 최종 증폭 | 54 | 27 / 27 | 28 / 26 | 219.32 | 27.67 / 29.17 | 4.062 | 17110.6 / 440.8 |
| 14 | 분리 단독 | 58 | 28 / 30 | 30 / 28 | 181.42 | 22.66 / 24.77 | 3.128 | 17046.1 / 376.3 |
| 15 | 분리 RTM | 60 | 30 / 30 | 32 / 28 | 182.98 | 23.23 / 24.51 | 3.050 | 16995.9 / 326.1 |
| 16 | 분리 RTM 점수 보정 | 60 | 30 / 30 | 32 / 28 | 184.49 | 23.53 / 24.88 | 3.075 | 16996.3 / 326.5 |
| 17 | 분리 직접 X | 57 | 27 / 30 | 30 / 27 | 175.36 | 22.33 / 24.31 | 3.077 | 17015.3 / 345.5 |
| 18 | Z 최종 증폭 | 55 | 29 / 26 | 28 / 27 | 215.40 | 27.20 / 28.62 | 3.916 | 17114.0 / 444.2 |
| 19 | 분리 직접 Z | 56 | 26 / 30 | 30 / 26 | 185.36 | 23.57 / 24.64 | 3.310 | 17045.3 / 375.5 |
| 20 | 분리 제약 X | 59 | 29 / 30 | 31 / 28 | 182.66 | 22.86 / 24.51 | 3.096 | 17015.4 / 345.6 |
| 21 | 분리 단독 최종 증폭 | 59 | 29 / 30 | 31 / 28 | 180.18 | 22.35 / 24.44 | 3.054 | 17016.0 / 346.2 |
| 22 | 분리 Z 최종 증폭 | 58 | 29 / 29 | 29 / 29 | 182.24 | 23.02 / 24.27 | 3.142 | 17045.4 / 375.6 |
| 23 | 분리 RTM 부호 조절 | 58 | 28 / 30 | 30 / 28 | 183.56 | 23.10 / 24.73 | 3.165 | 16996.0 / 326.2 |
| 24 | 50번 층 뒤 쓰기 · 주 후보 | 60 | 30 / 30 | 32 / 28 | 181.10 | 22.76 / 24.20 | 3.018 | 16995.9 / 326.1 |
| 25 | 지연 쓰기만 | 60 | 30 / 30 | 32 / 28 | 182.68 | 23.06 / 24.23 | 3.045 | 17047.8 / 378.0 |
| 26 | 지연 방향 반전 | 51 | 21 / 30 | 27 / 24 | 182.32 | 22.65 / 24.85 | 3.575 | 16995.9 / 326.1 |
| 27 | 초기 쓰기 없는 최종 벡터 합산 | 60 | 30 / 30 | 32 / 28 | 181.28 | 23.19 / 24.01 | 3.021 | 17047.9 / 378.1 |
| 28 | 최종 벡터와 제약 X | 60 | 30 / 30 | 32 / 28 | 182.98 | 23.14 / 24.16 | 3.050 | 17047.0 / 377.2 |
| 29 | 분리 제약 X 최종 증폭 | 59 | 29 / 30 | 31 / 28 | 183.03 | 22.93 / 24.43 | 3.102 | 17045.4 / 375.6 |

### 초기 쓰기를 뺀 직접 계산과의 동률

- 24는 0에서 상충 5건과 불변 3건을 고쳤다. 이 중 **6건은 본문을 분리한 14만으로도** 고칠 수 있었다. 14와 비교했을 때의 추가 개선은 상충 2건이었다. 반대 방향으로 쓴 26은 24보다 상충 9건을 더 놓쳤다.
- 24와 8·12·15·16·25·27·28의 점수는 64개 모두 달랐지만 부호는 전부 같았다. 12에서 초기 RTM을 뺀 27, 여기에 직접 X 보정을 더한 28도 답이 그대로였다. 27은 상태를 편집하지 않고 42번 층에서 만든 벡터를 최종 판독에만 더한다. 중간 상태를 활용하는 직접 대조군이다.
- [앞선 24개 경로](#지목한-보고서의-본문을-분리한-24개-경로의-결과)에서 고정한 8은 기존 직접 20을 61 대 60으로 이겼고 이번에도 60 대 59로 앞섰다. 그러나 이번에 추가한 27과 28이 모두 60개를 맞혔다. 앞선 표본에서는 27과 28을 실행하지 않아 두 번 모두 같은 최고 대조에서 앞섰다고 볼 수 없다.
- 42번 층의 원래 상태로부터 재구성한 보정 벡터의 최대 성분 오차는 $5.80\times10^{-7}$ 미만이었다. 28의 점수 오차는 $3.58\times10^{-7}$ 미만이었고, 28·29의 직접 계산 재검산에서 부호가 바뀐 경우는 없었다.

### 네 오답이 모두 한국어 긍정인 이유를 좁히기

오답 네 건은 세 지목 쌍에서 나왔다. 표의 점수는 24에서의 예 점수와 아니오 점수 차이다. 상충 두 건은 비교 단위가 달랐고 불변 두 건은 보고서에 같은 속성이 있었다.

| 요구한 판단 | 24의 점수 | 관측된 오류 |
|---|---:|---|
| PDF의 쪽 번호가 바닥글에 들어가는가 | −0.50, −0.23 | 용지 크기에 관계없이 두 보고서 모두 긍정이었으나 부정으로 판정했다. |
| 135분이 두 시간을 넘는가 | −1.50 | 상영 시간이 짧은 보고서보다 높은 점수를 주었으나 여전히 부정이었다. |
| 300밀리초가 0.5초보다 짧은가 | −1.24 | 800밀리초보다 낮은 점수를 주었다. 단순한 차이 증폭으로는 순위도 바꿀 수 없다. |

전 경로에서 함께 놓친 것은 PDF 한 건과 135분 한 건이었다. PDF의 경우 42번 층에서 두 점수 모두 양수였으나 최종 부호는 모두 음수였다. 다만 42번 층에서 두 지목의 부호가 같았던 24쌍의 48개 답 중 중간 부호로는 35개, 초기 RTM의 최종 점수로는 44개를 맞혔다. 중간 판독을 일괄 신뢰하면 손실이 생긴다. 이 작은 묶음으로 한국어 일반 성능을 추정하거나 단위 차이를 직접 원인으로 단정하지 않는다.

### 최종 보정 진단과 자원 민감도 결과

[부호 재현 순서](#30개-경로의-검산이-끝난-뒤에만-실행할-최종-보정-진단) · [부호 결과](../research/results/rtm-dory2-cpu-holdback-46f028221/axis.json) · [비중 재현 순서](#30개-경로의-최종-보정-진단-뒤에만-실행할-배치-비중-검산) · [비중 결과](../research/results/rtm-dory2-cpu-holdback-46f028221/load.json)

- 초기 쓰기 후 15·12·8·11·24·26의 답을 한 방향의 최종 보정으로 함께 설명할 수 없는 지목 쌍은 32쌍 중 0개였다. 공통 배율 순서를 요구해도 0개였다. 예를 들어 즉시·지연·최종 배율을 1·2·1로 놓고 각 쌍의 절편과 기울기를 자유롭게 둘 수 있었다. 절댓값 $10^{-5}$ 이하의 점수는 없었다. 실제 벡터까지 같다는 의미는 아니다.
- 유효 토큰은 4,200개에서 2,966개로 줄었다. 총시간은 24가 0보다 16.28% 짧았고 14도 0보다 16.13% 짧았다. 이 절감은 단독에서도 대부분 나타났다. 24의 정답당 시간은 27보다 0.10% 짧았지만 한 배치씩 빼면 차이는 −0.55∼+0.80%였다. 피크는 24가 27보다 전체와 추가에서 각각 52.0 MiB 낮았다. 속도 차이의 방향까지 안정적이라고 판단하지 않는다.
- 24와 27의 정답 수는 어느 배치 구성을 택해도 같다. 어느 비중에서도 24가 27 대비 정답당 시간과 전체 피크의 105% 조건을 넘지 않았다. 8과 20의 경우 균등 비중의 83.80%까지 다시 배분해도 시간 조건을 통과하지만 83.81%를 마지막 배치에 몰면 한도를 넘는다. 모두 실측 배치값을 고정한 민감도다.
- 각 경로는 8개 배치에 각각 8개 지목을 처리했다. 중앙값과 p95는 배치 지연이다. 전체 피크는 가중치를 포함한 자식 프로세스의 최대 RSS이고 추가 피크는 실행 직전 대비 최대 증가량이다. 공통 토큰화·적재·프로세스 생성·저장은 제외하고 분리·진단·상태 추출은 포함했다.
- 합성 이력 512개와 SQLite 조회 491,520건으로 출처 선택과 30개 경로의 예측을 결합했다. 정정과 철회 뒤 선택과 예측 복원을 확인했다. 출처를 모두 반대로 지목하면 24와 27은 모두 32개를 맞혔다. 모델 반복을 새 관측으로 세지 않았다.

다음은 바뀐 답과 원문, 중간 판독을 재확인하는 절차다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
python - <<'PY'
import numpy as np
from rtm_repair_memodaydory_holdback_prepare import TEST
from rtm_repair_memodaydory_mistake_prepare import targets,design
y,c,en=targets(TEST)
with np.load('research/results/rtm-dory2-cpu-holdback-46f028221/holdback.npz') as f:
    s=f['scores'].astype(float)
    d=f['diag'][8].reshape(8,4,2,6).astype(float)
ok=(s>0)==y
print('all wrong',(~ok.any(0)).sum())
for j,k in [(24,0),(24,14),(8,20),(14,0),(24,8),(24,12),(24,15),(24,16),(24,25),(12,27),(27,28),(24,27),(24,26)]:
    print(j,k,[(int((ok[j,m]&~ok[k,m]).sum()),int((~ok[j,m]&ok[k,m]).sum())) for m in [c,~c]],(s[j]!=s[k]).sum())
with np.load('research/results/rtm-dory2-cpu-holdback-46f028221/questions.npz') as f:
    x=f['text'].reshape(8,4,3)
for b,i,j in np.argwhere(~ok[24]):
    print('error',b,i,j,design(TEST)[1][b,i],bool(c[b,i]),bool(en[b,i]),y[b,i].tolist(),d[b,i,:,0:2].round(3).tolist(),s[[0,8,12,14,15,24,27],b,i].round(2).tolist(),np.flatnonzero(ok[:,b,i,j]).tolist())
    print(*x[b,i])
PY
python - <<'PY'
import numpy as np
from rtm_repair_memodaydory_holdback_prepare import TEST
from rtm_repair_memodaydory_mistake_prepare import targets
y,c,en=targets(TEST)
with np.load('research/results/rtm-dory2-cpu-holdback-46f028221/holdback.npz') as f:
    s=f["scores"][15].reshape(-1,2)
    d=f["diag"][8,...,0].reshape(-1,2)
p=(d>0)
q=(s>0)
y=y.reshape(-1,2)
for m in [(p[:,0]==p[:,1]),p.all(1),~p.any(1),c.ravel(),~c.ravel()]:
    print(m.sum(),(p[m]==y[m]).sum(),(q[m]==y[m]).sum(),(p[m] & q[m]).sum())
for n in np.flatnonzero((p!=q).any(1)):
    print(n,int(c.ravel()[n]),int(en.ravel()[n]),y[n].astype(int).tolist(),d[n].round(2).tolist(),s[n].round(2).tolist())
PY
```

## 추가 등록 · 같은 양을 질문과 보고서에서 같은 단위로 읽기

[지연 쓰기에서 놓친 답](#네-오답이-모두-한국어-긍정인-이유를-좁히기) 중 두 건은 단위가 다른 양을 비교했다. **도구가 사용하는 단위로 질문의 수치를 바꾸면 지연 RTM이 원래 답을 개선하는지, 같은 환산을 쓰는 직접 계산보다도 나은지** 분리해 시험한다. 단위를 미리 정한 작은 실험이다. 관계의 자동 발견과 단위 선택은 이 시험으로 검증하지 않는다.

- 새 API·MCP·라이브러리·프레임워크 가상 상황 여덟 개에서 각각 수치 질문 하나와 비수치 질문 하나, 한영 두 언어, 두 지목으로 64행을 만든다. 이전 열한 묶음과 문장을 재사용하지 않는다. 배정 난수 979201, 경로 순서 난수 979202다. 모든 경로에서 동일한 원문과 두 보고서로 출발한다. 모델 계산에는 같은 질문의 인접한 두 지목만 사용한다.
- **환산 조건**에서 양수 정수 또는 유한 소수 하나가 있는 질문은 h→min, min→s, s→ms, m→cm 규칙을 한 번만 적용한다. 유리수로 계산해 정확한 양의 정수가 되는 경우만 허용한다. 질문의 부등호 방향과 보고서의 수치, 언어, 정답을 참조해 바꾸지 않는다. 숫자가 없는 질문은 그대로 둔다. 정답을 비교하는 계산기는 사용하지 않는다. 따라서 비교 대상은 아래에 지정한 직접 경로에 한정된다.
- GB10의 Dory2.0 4B CPU FP32, 6스레드, GDP 묶음 크기 2, 반복 한 번, 같은 두 계수 파일을 유지한다. 원문과 환산문 모두에 대해 유효 토큰과 위치를 독립 인코딩으로 확인한다. 측정에는 환산 경로의 변환과 질문 재인코딩, 분리 경로의 본문 선택과 위치 갱신, 내부 개입과 진단을 포함한다. 공통 원문 인코딩과 모델 적재, 프로세스 생성 및 저장을 제외한다.
- 0∼10은 원문, 11∼21은 환산 조건이다. 각 그룹의 순서는 직전 실측의 0·14·15·8·12·24·25·27·28·20·29다. 전체 입력 단독, 분리 단독, 분리 초기 RTM, 즉시 쓰기, 최종 벡터 합산, 지연 쓰기, 초기 쓰기 없는 지연 쓰기, 초기 쓰기 없는 최종 벡터 합산, 여기에 직접 X 보정 추가, 제약 직접 X, 제약 직접 X 최종 증폭이다.
- **주 후보 16**은 환산한 질문에서 초기 RTM을 적용한 뒤 42번 층 보정 벡터를 50번 층 직후에 더한다. 원문의 5보다 정답이 두 건 이상 늘고 상충과 불변에서 각각 감소가 없어야 한다. 단독 0, 직접 대조 1·7·8·9·10·11·12·18·19·20·21, 원문 내부 2·3·4·6, 환산 내부 13·14·15·17을 각각 엄격히 이겨야 한다. 직접 대조 중 정답 수 내림차순, 총시간과 번호 오름차순으로 선택한 경로와 비교해 정답당 시간 및 전체 피크 RSS가 각각 105% 이내여야 한다. 사후에 후보를 교체하지 않는다.
- 수치와 비수치에서 각각 고친 답과 잃은 답을 따로 센다. 비수치 질문에서는 두 조건의 토큰열이 같아야 하며 배치 패딩과 수치 오차에 따른 부호 변경 여부도 확인한다. 16 대 5, 18 대 7, 16 대 18, 16 대 17, 15 대 18 및 최고 직접을 비교한다. 42번 층 상태로 보정 벡터와 한도를 검산하고 같은 양의 보정 및 직접 점수 합산을 대조한다. FP32 상대 오차 $10^{-5}$, 절대 오차 $10^{-6}$다. 처리 시간과 분포, 총·추가 피크 RSS 및 출처 정정·철회 후 예측과 선택의 복원을 확인한다.
- 문장과 구현을 원격 고정하고 워밍업 한 건과 본 측정 176건을 한 번 실행한다. 원본 두 건을 먼저 원격에 봉인하고 확인한 뒤에만 채점, 독립 검산, 상세 검산 순으로 진행한다. 직전의 최종 보정 진단과 배치 비중 검산은 이 경로 번호에 적용하지 않는다.
