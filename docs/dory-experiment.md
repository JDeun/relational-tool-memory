# Dory2.0 실험 일지

[처음 설계](dory-base.md) · [GPU 비교 사전 등록](https://github.com/JDeun/relational-tool-memory/commit/7f69a019e8644942bd51de4fc8cca008d5eb4787) · [NVIDIA 체크포인트](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be)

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
