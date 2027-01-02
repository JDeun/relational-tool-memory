# 과거에 함께 바뀐 집단을 알아내면 언제 유용할까

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/a209386f372d58fc865fc8972936664df2a03b3e) · [자료와 비교 방법 고정](https://github.com/JDeun/relational-tool-memory/commit/945789ab5c41e50e1517a23302114df42f4f141e) · [조회와 집단 결정 고정](https://github.com/JDeun/relational-tool-memory/commit/ff2cefa20d0f0e71738bacb4f2fec1d2104077c3)

**기관을 가로지르는 두 집단의 소속을 99.80% 복원했지만, 현재 변화가 기관을 따라 일어났을 때는 이 관계를 계속 믿으면 32곳 중 4.15곳을 더 틀렸다.** 과거 관계의 발견과 현재에도 그 관계를 쓸지 결정하는 문제는 구분해야 한다.

## 소속을 숨긴 실험

새 이력 128개를 만들었다. 두 기관에 각각 16개 주소가 있다. 집단마다 각 기관에 여덟 곳씩 속하도록 무작위로 나눴다. 이전 사건 32건마다 각 집단의 변화 여부를 독립적으로 뽑고 15%의 기록 오류를 섞었다. 집단 수가 둘이라는 가정만 쓰고 주소별 소속은 주지 않았다.

각 사건에서 전체 평균을 뺀 기록 행렬의 첫 오른쪽 특이벡터 부호로 집단을 찾았다. 두 집단 이름을 바꾸더라도 같은 분할이면 정답으로 인정했다. 128개 중 121개는 32곳을 모두 복원했다. 가장 낮은 복원율은 93.75%였다. 이 계산은 외부 통계 절차다. 알려지지 않은 집단 개수를 언어 모델이 스스로 정하는 능력은 여기서 측정하지 않았다.

## 같은 여덟 곳을 확인한 결과

[앞선 조회 시험](confirm-history.md)의 가장 긴 조건을 사용했다. 같은 이상 이력에 서로 다른 현재 규정을 적용하고 매번 같은 여덟 곳을 SQLite로 확인했다. 비교 방법인 직접 내적은 과거 32개 사건의 부호 내적을 가중치로 사용해 확인 결과를 나머지에 반영한다.

| 현재 실제 변화 | 기관 과반 | 발견 집단 과반 | 직접 내적 | 발견 집단과 기관의 차이 및 95% 구간 |
|---|---:|---:|---:|---:|
| 기존 집단 한 곳 | 27.65 | 31.38 | 31.21 | +3.73 (+3.51∼+3.96) |
| 새로 나눈 집단 한 곳 | 27.43 | 27.84 | 27.80 | +0.41 (+0.13∼+0.69) |
| 주소마다 독립 | 27.80 | 27.88 | 27.84 | +0.08 (−0.18∼+0.34) |
| 이상 위치 모두 | 30.91 | 30.91 | 30.71 | 0 |
| 관측만 오류 | 32.00 | 32.00 | 31.80 | 0 |
| 한 기관만 | 31.48 | 27.33 | 27.46 | −4.15 (−4.37∼−3.92) |

기존 집단을 따르면 발견 집단 방식이 직접 내적보다 +0.17곳(+0.09∼+0.27) 앞섰다. 사전 기준인 +1곳에 못 미쳤다. 기관 단위 변화에서의 손실까지 포함하면 발견한 집단을 계속 쓰는 방식은 기각된다. 95% 구간은 이력 단위로 4,096회 짝 재표집한 결과다.

기존 집단 변화에서 내부 정답이 기관 과반보다 Qwen +11.78건과 Gemma +21.66건 늘었다. 한 기관 변화에서는 각각 −12.50건과 −24.16건 줄었다. 이 결과를 바탕으로 [두 설명 중 하나를 고르는 시험](choose-evidence.md)을 새로 등록했다.

## 재현

저장본 검산과 새 CPU 측정을 구분한다. 재계산은 저장된 원본과 해시를 사용하고, 새로 측정한 시간은 별도 폴더에 보관한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9338 --last 9342
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaylatentgroup_measure.py "$NEW_OUTPUT"
```

[R9338](../research-history/experience-trust-followup.md#r9338-이름을-숨긴-두-집단의-변화-기록) · [R9339](../research-history/experience-trust-followup.md#r9339-공동-변화의-여섯-환경에서-실제-조회) · [R9340](../research-history/experience-trust-followup.md#r9340-사건별-평균을-빼고-관계-집단-발견) · [R9341](../research-history/experience-trust-followup.md#r9341-집단-복원은-성공하고-고정-적용은-실패) · [R9342](../research-history/experience-trust-followup.md#r9342-집단-방향과-전파-손실의-독립-검산)
