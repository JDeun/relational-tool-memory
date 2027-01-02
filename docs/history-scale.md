# 경험 13만 건을 보관하면서 여덟 번 고치는 비용

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/8e249a44271d4da64849a15764aaa66d26ba5e2e) · [자료와 구현 고정](https://github.com/JDeun/relational-tool-memory/commit/b3077ee848fc1ea8ace16c4acc5fce12f816ddee) · [시간 원본 고정](https://github.com/JDeun/relational-tool-memory/commit/01c93f54b8408ff043ba5a007cc151b36468f74f)

**맥 CPU에서 경험 131,072건을 보존한 채 변경분만 반영하면 갱신 8회의 합이 3.4505ms에서 0.1987ms로 줄었다.** 반면 512건일 때는 전체 재계산이 더 빨랐다.

| 원본 경험 수 | 전체 재계산 합계 ms | 증분 합계 ms | 전체 갱신 8회 ms | 증분 갱신 8회 ms | 증분 보관 바이트 |
|---|---:|---:|---:|---:|---:|
| 512 | 0.2177 | 0.2304 | 0.1840 | 0.1963 | 5,888 |
| 8,192 | 0.5059 | 0.3097 | 0.3923 | 0.1967 | 82,688 |
| 131,072 | 4.7820 | 1.5340 | 3.4505 | 0.1987 | 1,311,488 |

합계는 처음 기록을 검증하고 복사한 시간과 여덟 번의 변경을 모두 포함한다. 가장 긴 이력에서 전체 재계산과 증분 갱신의 합계 p95는 4.8103ms와 1.5469ms였다. 최초 적재는 각각 평균 1.3315ms와 1.3353ms였다. 매번 여덟 기록을 바꾼 뒤 두 합계를 모두 반환했다.

## 보관할 값과 다시 계산할 값

두 기관의 상황 16개씩, 총 32개 주소를 사용했다. 한 경험에는 서로 다른 코드 두 개와 해당 코드에 대응하는 상반된 이진 응답이 들어 있다. 코드를 연결해 두 번째 응답에서 첫 번째 응답을 뺀 값은 +1 또는 −1이다. 원래 방향을 따를 확률을 80%로 정한 합성 자료다. 각 주소의 마지막 16, 256, 4,096건을 사용했다.

각 주소에서 전체 합과 최근 8건의 합을 보관하면 그 이전 경험의 합도 두 값의 차이로 알 수 있다. 편집할 때 새 값에서 이전 값을 뺀 만큼 전체 합을 고치고, 최근 구간에 속하면 최근 합도 고친다. 편집을 취소하면 같은 변화량의 부호가 뒤집힌다. [저장 구현](../research/evaluations/rtm_repair_memodayscalelog_store.py)은 같은 주소의 서로 다른 행이 동시에 바뀌어도 변화량을 누적한다.

두 방식 모두 원본을 유지한다. 경험당 int32 코드 두 개와 int8 응답 두 개로 10바이트, 주소의 코드 쌍은 합계 256바이트다. 증분은 int64 두 개를 주소마다 추가해 정확히 512바이트 더 쓴다. 파이썬 객체나 임시 배열, 텍스트와 모델 가중치는 제외했다. 이 실험은 고정 길이 이력에서 과거 기록을 정정한다. 실시간 추가와 삭제, 주소 수 증가의 비용은 측정하지 않았다.

## 판정

세 번 예열한 뒤 32회 섞어 실행했다. 각 크기에서 같은 원본과 같은 정정 요청을 사용했다. 4,096회 짝 재표집한 최장 이력의 합계 절감률은 67.92%(95% 구간 67.76∼68.03%), 갱신만은 94.24%(94.20∼94.27%)다. 512건에서는 합계가 5.83% 늘었다. 각 단계의 두 합계가 독립 검산과 모두 같았다.

긴 이력에서 채택한 최적화는 직접 계산과 내부 RTM이 함께 쓴다. 모델별 이득은 [출처 결정과 17층 판독](group-cost.md)에서 별도로 확인한다.

## 재현

저장본 검산과 새 CPU 측정을 구분한다. 재계산은 저장된 원본과 해시를 사용하고, 새로 측정한 시간은 별도 폴더에 보관한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9329 --last 9332
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayscalelog_measure.py "$NEW_OUTPUT"
```

[R9329](../research-history/experience-trust-followup.md#r9329-서로-다른-길이의-경험-이력-생성) · [R9330](../research-history/experience-trust-followup.md#r9330-검증된-초기-적재와-정정-시간-측정) · [R9331](../research-history/experience-trust-followup.md#r9331-이력-길이에-따른-갱신-비용) · [R9332](../research-history/experience-trust-followup.md#r9332-모든-경험의-코드-연결과-원복-검산)
