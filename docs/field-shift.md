# 어떤 규정을 다시 확인해야 할까

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/5edc6078b177e3684209279001b5f42013960557)

**동반 변경 빈도가 반반이던 규정부터 확인하면 안정된 환경에서 무작위보다 16개당 1.12개 더 정확했다.** 과거 관계가 사라진 경우에는 거의 차이가 없었다.

각 기관의 두 규정이 쓰는 출처를 분리했다. 첫 규정의 출처와 둘째 규정의 출처가 유지되거나 바뀌는 네 조합을 실제 SQLite에서 읽었다. 이력 64개마다 과거 16단계를 관측하고, 각 시험 조건에서 64단계를 평가했다. 첫 규정 16곳을 조회하고 추가로 둘째 규정 네 곳만 확인한다. 네 방법은 모두 SQL 두 번으로 총 20개 위치를 읽었다.

| 둘째 규정의 확인 순서 | 유지 / 16 | 네 곳 반전 / 16 | 독립 / 16 | 유지 평균 µs | 유지 p95 µs |
|---|---:|---:|---:|---:|---:|
| 무작위 | 13.386 | 11.683 | 10.026 | 60.66 | 66.88 |
| 첫 규정이 변한 곳 | 13.366 | 11.658 | 9.998 | 65.00 | 73.00 |
| 가장 불확실한 곳 | 14.503 | 12.232 | 10.006 | 64.88 | 73.55 |
| 불확실 둘과 확실 둘 | 13.766 | 11.874 | 10.022 | 73.27 | 82.00 |

불확실 우선의 무작위 대비 유지 효과는 +1.116개로 이력별 95% 구간은 +1.083∼+1.149개다. 증가한 경과 시간은 약 7%로 사전 한도 25% 이내다. 일부 반전과 독립 조건도 손실 한도 0.25개를 지켰다. 비용에는 조회·선택·정정이 들어가고 과거 학습, 시험 준비, 모델 추론은 빠진다.

확신하는 규정에서 변화를 발견하려면 [일부 검증 기회를 따로 배정](trust-drift.md)해야 하는지 후속 시험에서 비교했다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9274 --last 9276
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayfieldshift_measure.py "$NEW_OUTPUT"
```

[R9274](../research-history/experience-trust-followup.md#r9274-첫-규정만-바뀐-경우와-두-규정이-함께-바뀐-경우를-구분한다) · [R9275](../research-history/experience-trust-followup.md#r9275-불확실한-규정부터-확인하면-안정된-관계에서-이득이다) · [R9276](../research-history/experience-trust-followup.md#r9276-조회-예산과-분포별-허용-손실을-재검산했다)
