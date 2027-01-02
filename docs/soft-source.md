# 두 보고를 신뢰도에 따라 섞는 방법과 계산 비용

서로 다른 두 기관의 보고가 있을 때 출처가 바뀌었을 확률 p를 추정했다. p가 절반보다 크면 출처를 바꾸는 방식과 원래 점수에 1−p, 다른 점수에 p를 곱해 합치는 방식을 비교했다. **아홉 곳을 확인하고 점수를 섞어 늘어난 정답은 512건당 0.51건이었다.** 사전에 정한 1건에 못 미쳤다.

[정확도 기준](https://github.com/JDeun/relational-tool-memory/commit/c735824f20b5591409161ac94e89d638c4e5a2d7) · [처리 시간 기준](https://github.com/JDeun/relational-tool-memory/commit/8b92a69b9355dd9154b3bd4d2a1fcbd93927b7d1) · [내부 계산식](separate-gate.md) · [새 문항 재시험](gate-only.md)

## 같은 회신을 쓴 경우

SQLite에서 수집한 R9214의 회신을 재생했다. 64개 이력마다 세 가지 변화와 각각 64개 변경 지도를 적용한 12,288개 상황에서 수요를 반영한 평균이다. 별도의 두 곳 예외 4,096개는 제외했다. 32개 규정은 모든 이력에서 고정했다.

| 512건당 정답 | 과거 유지 | 8곳 단일 | 8곳 가중 | 9곳 단일 | 9곳 가중 |
|---|---:|---:|---:|---:|---:|
| 내부 게이트와 보고 | 324.50 | 352.55 | 353.59 | 354.59 | 355.10 |
| 내부 쓰기만 끔 | 278.19 | 289.17 | 289.18 | 289.90 | 289.88 |
| 질문·보고 직접 | 328.63 | 357.75 | 356.68 | 359.83 | 358.02 |
| 원래 MLP·보고 직접 | 330.56 | 358.00 | 360.46 | 359.90 | 361.35 |

주 경로의 아홉 곳 가중은 단일에 비해 0.512건 늘었고 이력 재표집 95% 구간은 0.034∼1.012건이었다. 제곱 오차 감소 0.000789도 기준 0.001에 못 미쳤다. 릿지 점수를 0∼1 범위로 바꾼 값은 보정된 확률로 검증하지 않았다. 두 곳 예외에서는 정답이 355.51에서 355.43건으로 줄었다. 여덟 곳의 +1.04건은 후속 검증 대상으로 남겼다.

## 어느 단계에서 섞어야 같은 결과인가

질문이 게이트를 고정하면 그 이후 값 변환과 출력, 판독은 정규화한 보고에 대해 선형 또는 아핀이다. 따라서 내부에는 (1−p)N(a)+pN(b)를, 판독기에 별도로 주는 보고에는 (1−p)a+pb를 쓴다. N((1−p)a+pb)를 쓰면 일반적으로 같은 결과가 나오지 않는다.

맥 CPU 4스레드에서 24개 이력별로 같은 512건을 두 기관에 나눠 판독했다. 아래 시간은 512건당 평균이다. 두 번 계산할 때도 내부 질문 게이트를 공유했다.

| 방식 | 경과 | CPU | 경과 p95 | 기준 점수와 판정 불일치 |
|---|---:|---:|---:|---:|
| 내부 두 번 | 329.15ms | 330.21ms | 395.89ms | 0 |
| 내부 한 번 | 203.24ms | 204.35ms | 235.49ms | 0 |
| 정규화 전에 혼합 | 202.91ms | 203.36ms | 238.00ms | 18 |
| 질문·보고 직접 두 번 | 16.60ms | 19.91ms | 19.53ms | 0 |
| 질문·보고 직접 한 번 | 10.76ms | 12.49ms | 14.51ms | 0 |

내부 시간 절감은 38.25%이고 짝 재표집 95% 구간은 36.26∼40.53%였다. 직접도 35.21% 줄었고 구간은 31.47∼38.27%였다. 준비된 17층 질문·보고 상태와 변경 확률에서 시작했다. 토큰화, 앞선 층, SQL과 기록 조인 비용을 포함한 응답 시간에는 이 절감률을 적용할 수 없다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9230 --last 9236
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaymixgate_measure.py "$QWEN_DIR" "$NEW_OUTPUT"
```

[R9230](../research-history/experience-trust-followup.md#r9230-같은-sqlite-회신에서-출처-변경-확률을-복원했다) · [R9231](../research-history/experience-trust-followup.md#r9231-출처-하나를-고르거나-두-점수를-섞는-다섯-전략을-고정했다) · [R9232](../research-history/experience-trust-followup.md#r9232-아홉-곳-가중의-작은-개선이-기준에-미달했다) · [R9233](../research-history/experience-trust-followup.md#r9233-고정한-규정에서-이력을-다시-뽑아-검산했다)

[R9234](../research-history/experience-trust-followup.md#r9234-두-보고를-한-번에-읽을-때의-시간을-측정했다) · [R9235](../research-history/experience-trust-followup.md#r9235-정규화-뒤의-결합이-판정을-보존하고-시간을-줄였다) · [R9236](../research-history/experience-trust-followup.md#r9236-시간-절감과-점수-일치를-별도로-검산했다)
