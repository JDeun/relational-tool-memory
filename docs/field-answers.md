# 출처를 잘 고르면 실제 답도 좋아지는가

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/87a71b19f1bbb541c0f6e59ab4f9858d30a525ee)

**영구 변화에서는 512건당 3.04건이 늘었지만, 변화가 없을 때 1.99건을 잃었다.** 허용 손실은 1건이어서 채택하지 않았다.

[두 질문 시험](question-pair.md)의 출처별 판독 결과와 [순반례 시험](confirm-field.md)의 실제 관측을 연결했다. 이력 64개 × 네 조건 × 64단계 × 다섯 정책의 81,920개 상태마다 실제로 두 기관의 내부 기록을 다시 연결한 뒤 최초 근거로 복원했다. 각 출처에 대해 이미 구한 이진 판독 점수를 재사용했다. 이를 81,920번의 새 모델 추론이나 독립 문항으로 세지 않는다.

| 조건 | 고정 불확실 | 한 번 | 두 번 | 두 번과 조회 횟수 균등 |
|---|---:|---:|---:|---:|
| 유지 | 391.22 | 388.12 | 389.22 | 389.30 |
| 영구 반전 | 381.93 | 386.13 | 384.96 | 385.90 |
| 일시 반전 | 386.56 | 384.55 | 385.02 | 385.08 |
| 독립 | 370.57 | 370.42 | 370.51 | 370.44 |

각 값은 내부 방식이 맞힌 수의 512건당 평균이다. 주 비교인 두 번 대 고정은 이력과 질문 상황을 함께 재표집한 95% 구간에서 영구 +1.32∼+5.16건, 유지 −2.80∼−1.23건이었다. 영구 변화에서 같은 두 번 규칙을 쓰면 내부 끔은 332건, 직접 네 방식은 391.00·390.07·392.70·388.05건이었다. 내부 대 직접의 모든 구간에 0이 들어갔다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9283 --last 9285
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayfieldanswers_measure.py "$NEW_OUTPUT"
```

[R9283](../research-history/experience-trust-followup.md#r9283-출처-판단을-두-기관의-실제-내부-조인에-적용했다) · [R9284](../research-history/experience-trust-followup.md#r9284-변화-때의-정답-증가에-비해-유지-손실이-컸다) · [R9285](../research-history/experience-trust-followup.md#r9285-실제-변경과-추정-변경의-네-조합을-대조했다)
