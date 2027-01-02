# 출처가 바뀌면 어느 계산을 다시 해야 할까

**질문과 두 보고가 그대로 있고 어느 출처를 믿을지만 달라진다면 출처별 점수를 보관할 수 있다.** 맥 M4에서 512건을 다시 정정하는 데 내부 단독은 0.079ms, 가장 빠른 직접 판독은 0.077ms가 들었다. 첫 계산 비용을 포함하면 두 직접 방식이 여전히 앞섰다.

[사전 기준](https://github.com/JDeun/relational-tool-memory/commit/050e0ebf23fbb4bbf8b874f0f19696cea6b655a1) · [채점 전 원본](https://github.com/JDeun/relational-tool-memory/commit/1b6147cc9de1d7763b7c39e2d1c837663e6a027c) · [입력부터 읽는 비용](first-cost.md) · [정확도 검증](gate-only.md)

## 무엇을 저장했나

두 기관이 서로 다른 출처를 선택한다. 각 질문·보고 쌍에 대해 두 출처의 점수를 한 번 계산한다. 경험이 바뀌면 개별 기록 두 단계의 연결을 다시 확인하고 관계 버퍼를 갱신한 뒤 해당 출처의 점수를 고른다. 정정 전의 최종 답을 그대로 돌려주면 이 검사를 통과할 수 없다.

- 공통 입력은 질문과 두 보고의 17층 벡터 3MiB다. 두 단계 경험과 관계 버퍼는 6,656바이트다.
- 추가로 보관하는 것은 256쌍 × 출처 2개 × 8바이트로 총 4KiB다. 모든 판독기에 똑같이 허용했다. 점수를 보관하지 않는 대조는 매번 두 출처를 계산한다.
- 원문, 보고 내용, 모델 가중치, 판독기 중 하나라도 달라지면 이 결과를 다시 사용할 수 없다. 후속 층에 필요한 내부 벡터도 점수만으로는 복원할 수 없다.

## 정정과 전체 비용

각 행을 CPU 4스레드에서 예열하고 24회씩 실행 순서를 섞었다. 매번 정상 기록 반영, 변경 없는 재사용, 16개 규정의 잘못된 연결, 정상 기록 복원을 순서대로 처리했다. 단계마다 512건, 한 번에 2,048개 이진 판정이다. 아래 시간은 반복별 평균이다.

| 경로 | 정정 재계산 | 정정 점수 재사용 | 네 단계 재계산 | 네 단계 점수 재사용 | 재사용 시 초당 정답 |
|---|---:|---:|---:|---:|---:|
| 내부 단독 | 15.407ms | 0.079ms | 62.200ms | 16.552ms | 86,394 |
| 내부 끔 | 10.238ms | 0.083ms | 40.977ms | 10.481ms | 98,468 |
| 질문·보고 직접 | 1.540ms | 0.077ms | 6.054ms | 2.190ms | 624,765 |
| 원래 MLP·보고 직접 | 11.892ms | 0.078ms | 47.006ms | 11.646ms | 118,669 |

| 점수 재사용 시 | 최초 | 그대로 재사용 | 잘못된 기록 | 정정 p95 | 정정 CPU |
|---|---:|---:|---:|---:|---:|
| 내부 단독 | 16.319ms | 0.021ms | 0.134ms | 0.085ms | 0.078ms |
| 내부 끔 | 10.251ms | 0.021ms | 0.125ms | 0.116ms | 0.081ms |
| 질문·보고 직접 | 1.978ms | 0.019ms | 0.116ms | 0.082ms | 0.076ms |
| 원래 MLP·보고 직접 | 11.413ms | 0.022ms | 0.133ms | 0.085ms | 0.075ms |

내부 단독은 네 단계 합계에서 73.39%를 절약했다. 같은 회차끼리 재표집한 95% 구간은 71.28∼75.06%였다. 재사용 조건의 초당 정답은 질문·보고 직접보다 86.17%, 원래 MLP·보고 직접보다 27.20% 낮았다. 각 경로의 정정 시간과 전체 시간 절감은 모두 사전 기준을 충족했다. 내부의 효율 우위는 확인하지 못했다.

내부 정답은 359→359→353→359건이었다. 모든 경로에서 저장한 기준 점수 및 판정과 차이가 없었다. 시간 구간은 같은 자료의 반복 실행 변동에 한정된다. 모델 로드, 앞단 입력 처리, SQL 확인 비용은 제외했다. 이전 [첫 판정 실험](first-cost.md)은 규정마다 16건씩 처리했고 여기서는 512건을 묶었다. 두 실험 사이의 시간 차이 전체를 점수 재사용 효과로 해석할 수 없다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9248 --last 9250
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaypaircache_measure.py "$QWEN_DIR" "$NEW_OUTPUT"
```

[R9248](../research-history/experience-trust-followup.md#r9248-한-번-계산한-두-출처-점수를-같은-저장-한도로-재사용했다) · [R9249](../research-history/experience-trust-followup.md#r9249-정정-시간은-비슷해졌고-최초-판독-비용은-남았다) · [R9250](../research-history/experience-trust-followup.md#r9250-관계-재조인과-상태별-판정-및-최초-점수-복원을-검산했다)
