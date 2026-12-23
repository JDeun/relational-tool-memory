# 보고의 차이를 키우면 서로 다른 답을 더 잘 구별할까

[기존 내부 단독 판독기](gate-only.md)는 서로 다른 기관에 같은 답을 주는 경우가 많았다. 새로 만든 도예 공방과 식물원 규정 32개에서 두 보고의 차이만 세 배로 키웠다. **충돌 양쪽 정답은 31쌍에서 70쌍으로 늘었고, 같은 답을 내야 하는 경우 정답은 220건에서 200건으로 줄었다.** 이 방식은 채택하지 않았다.

[사전 기준](https://github.com/JDeun/relational-tool-memory/commit/b693e01fa230306b5d8d69c6185d83f4587731b9) · [채점 전 상태](https://github.com/JDeun/relational-tool-memory/commit/88838ec7276b754755068b6eb51cd2be67b54ddd) · [모든 증폭률의 한계](gain-limit.md) · [실제 회신으로 출처 확인](action-pick.md)

## 모델에서 바꾼 값

동결 Qwen3.5-0.8B-Base의 17번째 블록에서 마지막 질문 위치의 잔차와 게이트는 그대로 뒀다. 선택한 보고를 r, 다른 보고를 o, 값 변환 전 정규화를 N이라고 한다. 입력을 N(r)에서 2N(r)−N(o)로 바꿨다. 두 보고의 중점을 유지한 채 각 보고를 중점에서 원래 거리의 세 배만큼 떨어진 곳으로 옮기는 계산이다.

기존 판독기 계수와 동일한 두 단계 경험을 사용했다. 첫 묶음의 두 출처를 실제 모델에서 바꿨을 때 지정 위치의 재계산 오차와 다른 위치의 변화가 모두 0이었다. 별도 지정이 없는 일반 입력 24개는 원래 경로로 처리했고 다음 토큰 점수 차이가 없었다. 증폭을 일반 문장에 적용해도 안전하다는 뜻으로 확대할 수 없다.

## 전체 합계에 가려지는 차이

| 방법 | 정상 512건 | 일치 256건 | 충돌 256건 | 충돌 양쪽 정답 128쌍 | 오염 512건 | 복원 512건 |
|---|---:|---:|---:|---:|---:|---:|
| 내부 차이 세 배 | 385 | 200 | 185 | 70 | 323 | 385 |
| 기존 내부 단독 | 372 | 220 | 152 | 31 | 346 | 372 |
| 내부 끔 | 256 | 128 | 128 | 0 | 256 | 256 |
| 내부 반전 | 271 | 200 | 71 | 13 | 333 | 271 |
| 질문·보고 직접 | 378 | 216 | 162 | 43 | 348 | 378 |
| 원래 MLP·보고 직접 | 379 | 218 | 161 | 42 | 343 | 379 |
| 질문·보고 직접 세 배 | 378 | 183 | 195 | 89 | 314 | 378 |
| 원래 MLP·보고 직접 세 배 | 375 | 185 | 190 | 84 | 317 | 375 |
| 두 출처의 중점 | 354 | 226 | 128 | 0 | 354 | 354 |
| 기존 내부 점수 외부 결합 | 385 | 200 | 185 | 70 | 323 | 385 |

128쌍에서 서로 다르게 답한 경우는 38쌍에서 83쌍으로 늘었다. 양쪽 정답 증가 39쌍의 규정별 짝 재표집 95% 구간은 30∼47쌍이다. 전체 증가는 13건이고 구간은 −4∼29건이다. 일치 손실 허용량은 4건이었다. 두 기관이 충돌하는 것을 알아내지 못하고 무조건 차이만 키우면 잘못된 경험을 반영하는 폭도 커진다. 오염으로 판정이 바뀐 수는 기존 54건, 증폭 후 136건이었다.

## 내부에서 구현한 효과인가

게이트가 질문에만 달려 있고 이후 변환과 판독이 아핀이므로 두 점수에 같은 조합을 적용해도 된다. 기존 내부 단독의 두 출처 점수를 먼저 구하고 선택한 쪽의 두 배에서 반대쪽을 빼면 최대 점수 차이 0.00000884, 판정 차이 0건이었다. 이 외부 조합에도 기존 게이트 계산은 필요하다. 어댑터 자체의 유일한 이득이나 가장 싼 직접 방식과 비용이 같다는 결론은 내릴 수 없다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9251 --last 9255
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaycenterwrite_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
```

[R9251](../research-history/experience-trust-followup.md#r9251-도예-공방과-식물원의-한영-문항을-고정했다) · [R9252](../research-history/experience-trust-followup.md#r9252-정규화한-값의-차이를-세-배로-키워-17층에-주입했다) · [R9253](../research-history/experience-trust-followup.md#r9253-직접-판독과-외부-점수-조합을-포함한-열-경로를-비교했다) · [R9254](../research-history/experience-trust-followup.md#r9254-충돌-양쪽-정답은-늘고-일치-정답은-줄었다) · [R9255](../research-history/experience-trust-followup.md#r9255-내부-변경과-외부-점수-결합이-같은-판정을-냈다)
