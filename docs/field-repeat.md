# 이력 수를 늘릴 때 발견한 난수 중복

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/24d921eb81a5f2fed5f95729633453cff3454757) · [원본 고정](https://github.com/JDeun/relational-tool-memory/commit/ac87ee56185401a110f089e531775c6ed8e94685)

**이 실행의 신뢰구간은 독립 재현 근거에서 제외했다.** [새 시드로 다시 측정한 결과](field-seeds.md)를 우선한다. 아래 수치를 새 시험과 합산하지 않는다.

256개 이력의 훈련·시험·동률 해소용 난수 시작값을 각각 100씩 띄워 배정했다. 이력이 64개이던 때와 달리 이력 번호가 100 이상 차이 나면 다른 용도와 시드가 겹친다. 이력 안에서 다른 역할에 같은 시드를 준 경우는 없었다. 그러나 이력 사이에서 768개 배정에 고유 값이 456개뿐이었다. 검산기는 최초 설계대로 실행됐음을 확인했으나 설계에서 발생한 의존 가능성을 제거할 수 없다.

| 두 번 규칙의 검증 위치 | 고정 대비 영구 | 고정 대비 유지 | 한 번 대비 영구 | 기준 통과 묶음 | 영구 평균 µs |
|---|---:|---:|---:|---:|---:|
| 확신한 곳 중 무작위 | +0.918 | −0.411 | −0.252 | 2/4 | 83.78 |
| 조회 횟수가 가장 적은 곳 | +1.018 | −0.418 | −0.152 | 4/4 | 91.78 |

표는 16개 출처 중 맞힌 수의 평균 차이다. 고정의 영구 평균은 70.27µs였다. 주 비교인 무작위 감사는 영구 손실 한도 0.25개를 초과했다. 누적 제한은 복귀 기준을 통과하지 않았다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9286 --last 9288
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayfieldrepeat_measure.py "$NEW_OUTPUT"
```

[R9286](../research-history/experience-trust-followup.md#r9286-새-이력-이백오십육-개에-검증-규칙을-반복한다) · [R9287](../research-history/experience-trust-followup.md#r9287-검증-기회를-고르게-배분한-보조-규칙만-재현됐다) · [R9288](../research-history/experience-trust-followup.md#r9288-신뢰구간-하한으로도-손실-제한을-확인했다)
