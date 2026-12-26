# 신뢰도에 맞춰 판독기를 다시 훈련하면 내부 결합이 나아질까

**새 내부 판독기는 두 모델 모두에서 채택 기준을 통과하지 못했다.** 식물원과 도예 공방의 새 문항에서 기존 내부 방식보다 512건당 Qwen3.5-0.8B-Base는 0.50건 더 맞혔고 Gemma 4 E2B는 8.76건 덜 맞혔다. 두 모델 모두 어텐션 직후의 두 상태를 직접 가중 평균해 읽을 때 평균 정답 수가 가장 높았다.

## 무엇을 학습했나

[기존 판독기에 신뢰도만 다르게 준 실험](trust-limit.md)에서는 정답을 미리 알고 출처와 신뢰도를 골라도 내부 결합이 직접 혼합보다 8건 앞설 수 없었다. 이번에는 추론 때 실제로 생기는 중간 상태를 훈련 자료로 써서 판독 계수를 다시 구했다.

각 보고가 질문에 주는 정답을 긍정이면 +1, 부정이면 −1로 놓았다. 첫 보고의 가중치 p를 0부터 1까지 1/8씩 늘려 아홉 가지 상태를 만들었다. 훈련 표적도 두 정답을 p와 1−p로 섞은 값이다. 예를 들어 첫 보고는 긍정, 둘째 보고는 부정이고 p가 3/4이면 표적은 +0.5다. 실제 판정은 점수가 0보다 클 때만 긍정이다.

[17층 내부 결합](confidence-pair.md)은 두 보고의 게이트와 상향 투영을 각각 가중 평균한 뒤 원소별로 곱한다. 세 대조에는 어텐션 직후 잔차 x의 가중 평균, 각 보고를 원래 블록에 통과시킨 결과 z의 가중 평균, 각 보고 안에서 게이트와 상향 투영을 먼저 곱한 값의 가중 평균을 사용했다. 마지막 방법은 평균한 곱에 하향 투영을 적용한다.

모델 두 개와 언어 두 개, 상태 네 가지의 조합마다 [표준화한 선형 릿지 판독기](../research/evaluations/rtm_repair_memodaymixfit_fit.py)를 따로 학습했다. 각 보고 쌍에 아홉 표적을 모두 합해 가중치 1을 주었다. **학습한 것은 17층 상태를 이진 점수로 읽는 계수다.** 베이스 모델과 내부 결합 연산은 고정했다. 이 시험으로 어댑터 전체를 학습한 효과나 자유형 답변 품질을 판정할 수 없다.

## 어떤 순서로 고정했나

1. [가설과 기준](https://github.com/JDeun/relational-tool-memory/commit/63f1ea15c96f5336712f065904d5a9df1014c46b)을 등록하고 [새 문장과 실행 코드](https://github.com/JDeun/relational-tool-memory/commit/4a235e85e60b5e26735118098f70fad3f3a40562)를 고정했다. 식물원과 도예 공방 각 여덟 상황의 질문·보고 192개는 이전 훈련·시험 문장과 겹치지 않았다.
2. R9268·R9310의 훈련용 상태를 GB10에서 재생하고 [두 모델의 훈련 원본](https://github.com/JDeun/relational-tool-memory/commit/b5bdf60df3da43d5a8822cb875a55df6b3a847fe)을 저장했다. 새 문장을 모델에 입력하기 전에 [모든 판독 계수](https://github.com/JDeun/relational-tool-memory/commit/7751c394c8913006d96cf7c208b046d66772aa8f)를 고정했다.
3. [두 모델의 새 시험 원본](https://github.com/JDeun/relational-tool-memory/commit/bb10342a13a73257f7ec47902ef231a3bd0f8ab8)을 모두 저장한 다음 열세 방식으로 점수를 읽고 [채점과 검산 결과](https://github.com/JDeun/relational-tool-memory/commit/72928e215eacb700464b3355e229bb43db743d48)를 기록했다.

## 열세 방식의 정답 수

각 상황에서 두 질문, 두 언어, 네 보고 쌍, 두 기관을 조합해 512건을 판정했다. 모든 방식에 [R9363의 출처 선택과 신뢰도](evidence-confidence.md)를 똑같이 제공했다. 표는 이력 128개, 변화 환경 여섯 가지, 정상·일회성 오류·지속 오류 세 단계의 평균이다. 외부 정정과 그 철회는 복원 검사에만 사용했다. 같은 이력을 재사용했으므로 새 이력에 대한 독립 반복 시험으로 세지 않는다.

| 번호 | 훈련 계수와 추론 상태 | Qwen | Gemma |
|---:|---|---:|---:|
| 0 | 새 내부 계수로 내부 결합 읽기 | 377.93 | 419.30 |
| 1 | 새 평균 x 계수로 평균 x 읽기 | **386.47** | **445.77** |
| 2 | 새 평균 z 계수로 평균 z 읽기 | 377.78 | 420.69 |
| 3 | 새 곱 평균 계수로 곱 평균 읽기 | 377.78 | 420.81 |
| 4 | 새 내부 계수로 평균 z 읽기 | 377.93 | 419.42 |
| 5 | 새 평균 z 계수로 내부 결합 읽기 | 377.78 | 420.68 |
| 6 | 기존 내부 계수로 내부 결합 읽기 | 377.43 | 428.07 |
| 7 | 기존 결합 판독기로 두 보고의 z 점수를 평균한 softHz | 377.43 | 427.95 |
| 8 | 기존 단일 보고 x | 382.65 | 445.30 |
| 9 | 기존 단일 보고 z | 377.08 | 420.91 |
| 10 | 기존 결합 판독기로 한 보고의 z를 읽는 hz | 377.06 | 428.45 |
| 11 | 기존 내부 계수로 쓰기를 끈 상태 읽기 | 332.57 | 356.25 |
| 12 | 새 내부 계수로 쓰기를 끈 상태 읽기 | 330.57 | 354.58 |

쓰기 제거 대조는 두 잔차를 절반씩 평균한 뒤 원래 블록을 적용했다. 이 대조에 비해 내부 방식이 더 많이 맞혔지만 출처와 신뢰도를 쓰는 직접 계산에서도 그 이득을 얻을 수 있었다.

## 훈련 효과와 추론 효과를 분리하면

표의 값은 앞 번호의 정답 수에서 뒤 번호의 정답 수를 뺀 차이와 95% 구간이다. [채점 코드](../research/evaluations/rtm_repair_memodaymixfit_score.py)에서 이력 128개와 상황 16개를 각 축에서 독립적으로 복원 추출했다. 방법 사이에는 같은 표본을 적용해 4,096회 짝 재표집했다. 시드는 939301이다. 차이는 반올림 전 정답 수로 계산했다.

| 비교 | Qwen | Gemma |
|---|---:|---:|
| 기존 내부 대비 재훈련 효과 (0−6) | +0.500 (−0.976∼2.213) | −8.763 (−16.158∼−1.431) |
| 새 계수에서 쓰기 제거 대비 이득 (0−12) | +47.367 (32.923∼61.528) | +64.723 (51.416∼76.306) |
| 같은 계수로 추론 중 내부 결합만 바꾼 효과 (0−4) | −0.001 (−0.007∼0.003) | −0.120 (−0.371∼0.000) |
| 같은 평균 z를 읽으며 훈련 상태만 바꾼 효과 (4−2) | +0.148 (0.000∼0.486) | −1.267 (−4.611∼0.519) |
| 새 내부와 직접 평균 x의 차이 (0−1) | −8.536 (−18.442∼0.936) | −26.463 (−43.802∼−9.491) |

기존 내부보다 +8건, 새 계수의 쓰기 제거보다 +24건을 모두 달성하고 두 구간의 하한도 양수여야 내부 개선으로 인정한다. 두 모델 모두 쓰기 제거 대비 기준만 넘었다. 추론 중 결합과 내부 훈련 효과는 각각 +8건과 양의 하한을 요구했으며 둘 다 미달했다. 직접 계산 대비 우위는 내부 개선과 함께 1·2·3·4·7·8·9·10번 각각에 대해 +8건과 양의 하한을 요구했다. Qwen의 평균 x와 내부 차이는 구간에 0이 포함되어 평균 순위만으로 두 방식의 우열을 확정하기 어렵다.

정답을 알고 문항별로 두 방식에 같은 출처와 신뢰도를 골라 줘도 0번이 4번을 앞설 수 있는 상한은 Qwen +0.993건, Gemma +7.103건이었다. 이 결과는 고정한 계수와 새 문항, 시험한 가중치에 한정된다.

[독립 검산](../research/evaluations/rtm_repair_memodaymixfit_verify.py)에서 릿지 정상방정식 최대 절대 잔차는 1.59×10⁻¹² 이내였다. 정정을 철회하면 같은 점수가 복원됐다. 지정 외 위치와 미지정 일반 입력 24개의 다음 토큰 로짓은 변하지 않았다. 이번 시험에서 경로별 실행 시간과 에너지는 측정하지 않았다.

## 재현

저장소 루트에서 CPU로 고정 원본을 검증하고 학습·판독·채점을 다시 계산한다. GPU 개입 네 단계는 저장된 원본을 검사한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9386 --last 9394
```

새 원본은 단독 GB10에서 CUDA PyTorch로 아래 순서대로 수집한다. 같은 환경 변수와 고정된 입력 파일을 사용한다. QWEN_DIR와 GEMMA_DIR에는 각각 [Qwen 체크포인트](../research/runtime/qwen35_checkpoint.py)와 [Gemma 체크포인트](../research/evaluations/rtm_repair_memodayfocusgem_train.py)의 로컬 경로를 지정한다. 새 출력은 별도 폴더에 남으며 위 CPU 명령은 저장소에 고정한 원본을 계속 사용한다.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaymixfit_trainq.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodaymixfit_traing.py "$GEMMA_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodaymixfit_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodaymixfit_gemma.py "$GEMMA_DIR" "$NEW_OUTPUT"
```

[R9386](../research-history/experience-trust-followup.md#r9386-서로-다른-질문을-받는-식물원과-도예-공방) · [R9387](../research-history/experience-trust-followup.md#r9387-qwen-훈련-쌍의-아홉-신뢰도-재생) · [R9388](../research-history/experience-trust-followup.md#r9388-gemma-훈련-쌍의-아홉-신뢰도-재생) · [R9389](../research-history/experience-trust-followup.md#r9389-신뢰도와-일치하는-연속-표적-학습) · [R9390](../research-history/experience-trust-followup.md#r9390-qwen의-새-문장과-아홉-가중치) · [R9391](../research-history/experience-trust-followup.md#r9391-gemma의-새-문장과-아홉-가중치) · [R9392](../research-history/experience-trust-followup.md#r9392-학습과-추론-상태를-교차한-열세-방식) · [R9393](../research-history/experience-trust-followup.md#r9393-신뢰도에-맞춘-훈련의-효과) · [R9394](../research-history/experience-trust-followup.md#r9394-학습-해와-교차-대조-및-분할-검산)
