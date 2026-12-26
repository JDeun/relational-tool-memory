# 확신하는 장소도 똑같이 자주 다시 확인한다

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/f88d744b7f6a3cb268cc878bd593d56509fc495e) · [새 관측 고정](https://github.com/JDeun/relational-tool-memory/commit/19d67c859b3b6843cd6716bedd5dee7e5a04ef0d)

**조회 횟수를 고르게 나누면 영구 변화에서 16곳 중 0.99곳 더 맞히고 관계 유지에서는 0.41곳을 잃었다.** 영구 변화에서 조회와 판단에 드는 시간은 평균 20.71µs 늘었다. 확인한 곳의 회신은 모두 즉시 반영했다.

[첫 반복의 시드 중복](field-repeat.md)을 확인하고 새 이력 256개를 만들었다. 과거·시험·동률 해소에 쓰는 768개 시드를 전부 분리하고 이전 자료와 겹치지 않는지 검사했다. 64개씩 네 묶음에서 동일한 다섯 정책이 각 64단계를 거쳤다. 한 단계의 SQL 두 번에서 읽는 위치는 16+4곳이다.

| 정책 | 유지 / 16 | 영구 / 16 | 일시 / 16 | 독립 / 16 | 영구 평균 µs | 영구 p95 µs |
|---|---:|---:|---:|---:|---:|---:|
| 불확실 네 곳, 고정 | 14.515 | 12.292 | 13.402 | 10.020 | 67.59 | 72.50 |
| 불확실 셋과 확실 한 곳, 순반례 한 번 | 13.854 | 13.346 | 12.969 | 9.975 | 80.60 | 86.25 |
| 같은 자리, 순반례 두 번 | 14.104 | 13.107 | 13.095 | 9.981 | 80.62 | 86.38 |
| 두 번, 확실한 곳 중 가장 적게 확인한 곳 우선 | 14.105 | 13.281 | 13.106 | 9.996 | 88.30 | 94.13 |
| 두 번, 누적 범위 제한 | 14.104 | 13.057 | 13.132 | 9.987 | 85.74 | 91.71 |

균등 확인의 고정 대비 영구 이득은 +0.989개로 95% 구간이 +0.927∼+1.049개다. 유지 효과의 하한 −0.422개는 한도 −0.5개를 지켰고 한 번 대비 영구 효과의 하한 −0.115개도 한도 −0.25개를 지켰다. 네 묶음에서 각각 두 한도를 지켰다. 기본 두 번은 평균 기준에서 3/4묶음이 통과했지만 전체 한 번 대비 영구 효과 하한이 −0.283개였다.

전환은 변화가 지속되면 유리하다. 변화가 없을 때는 고정 불확실의 정확도가 가장 높고 시간도 짧았다. 누적 제한의 복귀 이득은 +0.057개로 목표 +0.25개에 미달했다. 이 시험의 단위는 둘째 규정의 출처다. [별도 답변 재생](field-answers.md)에 사용한 자료와 구분한다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9295 --last 9297
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayfieldseeds_measure.py "$NEW_OUTPUT"
```

[R9295](../research-history/experience-trust-followup.md#r9295-이력마다-서로-다른-난수-시드를-사용해-다시-관측했다) · [R9296](../research-history/experience-trust-followup.md#r9296-확인-기회를-고르게-나누면-네-묶음-모두-통과했다) · [R9297](../research-history/experience-trust-followup.md#r9297-고유-시드와-손실-한도를-검산했다)
