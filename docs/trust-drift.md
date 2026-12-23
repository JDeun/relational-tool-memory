# 확신하던 경험이 틀리기 시작할 때

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/6f55ae31908289c0235767abbd53e0fbfb451052)

**불확실한 곳 세 군데와 확신이 강한 곳 한 군데를 확인하고 매번 관계를 갱신하면 영구 변화에서 이득이 있었다.** 관계가 그대로 유지될 때 허용 손실을 초과했다.

[첫 출처 시험](field-shift.md)과 다른 64개 이력에 각각 64단계를 만들었다. 한 시점의 확인량은 첫 규정 16곳과 둘째 규정 네 곳이다. 네 곳의 변경 확률이 뒤집히는 영구 반전, 16∼47단계만 뒤집히는 일시 반전, 변화 없음, 두 규정 독립을 구분했다. 정책은 시점과 분포 이름을 받지 않았다.

| 확인 및 갱신 | 관계 유지 / 16 | 영구 변화 / 16 | 일시 변화 / 16 | 영구 평균 µs |
|---|---:|---:|---:|---:|
| 불확실 네 곳, 과거 유지 | 14.510 | 12.205 | 13.352 | 71.11 |
| 무작위와 누적 | 13.263 | 13.146 | 12.488 | 75.58 |
| 세 곳과 한 곳, 갱신 없음 | 14.139 | 12.021 | 13.074 | 75.30 |
| 세 곳과 한 곳, 누적 갱신 | 13.873 | 13.399 | 12.925 | 86.19 |
| 같은 위치, 단계별 전환 가능성 2% | 13.512 | 13.113 | 12.900 | 87.74 |

누적 갱신은 처음에 관계가 반전됐을 확률을 1/4로 두고 관측마다 우도를 곱한다. 고정 불확실 대비 영구 변화 이득은 +1.194개로 95% 구간이 +1.042∼+1.344개다. 변화가 없을 때 −0.637개로 허용한 −0.5개보다 나빴다. 망각을 넣으면 복귀 마지막 16회의 정답이 누적보다 0.642개 줄었다. 둘 다 채택하지 않았다.

다음은 [반례가 더 쌓이기를 기다리는 규칙](confirm-field.md)이다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9277 --last 9279
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaydriftfield_measure.py "$NEW_OUTPUT"
```

[R9277](../research-history/experience-trust-followup.md#r9277-확신하는-규정에도-검증-한-자리를-배정한다) · [R9278](../research-history/experience-trust-followup.md#r9278-한-번의-순반례에-반응하면-안정된-관계에서-손실이-크다) · [R9279](../research-history/experience-trust-followup.md#r9279-과거-우도와-복귀-구간을-검산했다)
