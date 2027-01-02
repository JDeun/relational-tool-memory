# 반례가 두 번 더 쌓일 때까지 기다린 결과

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/b0e2e72a0c9e4121d694e68607e5295d0fee67c0)

과거 다수와 다른 관측은 +1, 같은 관측은 −1로 더한다. 차이가 2 이상일 때 다음 판단부터 관계를 뒤집는다. 이번에 직접 확인한 답은 항상 즉시 반영하고, 반반인 곳은 전환 증거를 누적하지 않는다. 이력 64개, 네 조건, 이력당 64단계로 이전과 다른 자료를 만들었다.

| 비교 | 16개당 평균 차이 | 이력 재표집 95% 구간 |
|---|---:|---:|
| 두 번 대 고정, 영구 반전 | +0.839 | +0.709∼+0.963 |
| 두 번 대 고정, 유지 | −0.426 | −0.460∼−0.394 |
| 두 번 대 한 번, 유지 | +0.222 | +0.168∼+0.280 |
| 두 번 대 한 번, 영구 반전 | −0.24927 | −0.326∼−0.172 |
| 누적 제한 대 두 번, 복귀 | +0.074 | −0.019∼+0.168 |

영구 반전에서 평균 처리 시간은 고정 불확실 71.12µs, 한 번 88.03µs, 두 번 84.92µs, 확인 횟수 균등 94.05µs였다. 확인 예산은 동일하다.

주 비교는 한 번 대비 허용 손실 0.25개를 불과 0.00073개 차이로 통과했다. 구간은 경계를 넘었다. [새 이력의 반복](field-seeds.md)과 [실제 문항 정답](field-answers.md)을 별도 판정한다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9280 --last 9282
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayconfirmfield_measure.py "$NEW_OUTPUT"
```

[R9280](../research-history/experience-trust-followup.md#r9280-더-많은-반례가-모인-뒤-관계를-전환한다) · [R9281](../research-history/experience-trust-followup.md#r9281-영구-반전-손실이-사전-한도에-근접했다) · [R9282](../research-history/experience-trust-followup.md#r9282-경계에-걸친-채택과-복귀-실패를-확인했다)
