# RTM 검증 현황 — 수학 검증과 연구 가설의 경계

2026-11-28. [개념 v0.3](concept-freeze-v0.3.md), [M3 종료 관문](m3-exit-gate.md). 전체 연구를 검증했다고 읽지 않도록 기존 실제 결과 artifact를 기준으로 작성한 간결한 현황이다.

| 범위 | 저장된 결과 | 의미 / 미검증 |
| --- | --- | --- |
| [Evidence/관계 delta](../research/results/evidence-contract-v0.2.json), [통합](../research/results/integrated-memory-v0.1.json) | 2,000 + 240 상태 변화, 통합 probability discrepancy 1.1102230246251565e-16 | 제한된 source scope/time/group state의 재계산 일관성. 실제 source authenticity/효용 아님 |
| [정확 수학 witness](../research/results/math-contract-v0.2.json) | 81 exact-rational states, 6,561 all-pairs, 1,215 smoothing cases | 대수적 갱신과 확률 경계의 유한 계산 확인. 학습 성능 아님 |
| [Full shape](../research/results/math-full-shape-v0.2.json), [역미분](../research/results/math-backward-v0.2.json) | 19,002 parameters, 57,006 coordinate comparisons across 3 fixtures; max discrepancy 5.551115123125783e-17; 24 selected finite differences | 미분 및 bounded optimization contract. 전체 좌표 finite difference/모든 입력/학습 수렴 보장 아님 |
| [Admission/표현력](../research/results/math-admission-v0.2.json) | 16/16, 15 pair cases, 12 full-shape set-map oracle cases; max discrepancy 3.3306690738754696e-16 | 미경험 feature 조합의 정보 경로 및 단변량 통계의 한계, unrestricted hierarchical pooling에 대한 포함. 우월한 표현력/일반화 주장 불가 |
| [불확실성](../research/results/math-uncertainty-v0.2.json) | 10/10, 125 label completions, 80 finite multinomial settings | missing label partial identification, conditional group-ratio risk upper bound. 실제 calibration/independent groups 미검증 |
| [수치 집계](../research/results/math-numerical-v0.2.json) | 9/9, 600 exact-dyadic replay transitions, 3 full-size aggregation cases | rounded contribution sum의 장기 update drift 제거; 실제 neural 전체의 정확 실수 계산/속도 아님 |

위 검사의 개수에는 서로 중복하는 regression 또는 복합 test 내부의 transition/case count가 있다. 단순 합산을 독립 표본 수나 성능 지표로 사용하지 않는다. [독립 Node 22 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116589445)의 10개 검증 step이 모두 통과했다. [CI 확인 기록](../research/results/math-uncertainty-numerical-v0.2-ci.json).

핵심 결론: 기억을 보존한 채 수정·철회와 query 시점 재현이 가능한 수학 구조, 미분 가능한 E/R 모델, 조건부 risk/집계 불변조건을 설계했다. 관계 memory는 단변량 통계와 다른 신호를 표현할 수 있지만 충분한 query-conditioned hierarchical set pooling으로 재표현할 수 있다. RTM의 귀납 편향·학습 효율·기능적 전이·정정 후 의미적 회복의 실제 실익은 미검증이다. 고정 슬롯 V0는 자율적 인과/관계 구조 발견을 구현하지 않는다. 원래 P01~P23을 보존하고 그 경계를 축소해 해결했다고 하지 않는다.

현재 M3 미종료. [G01~G09](m3-exit-gate.md)의 남은 계약, 근접 문헌 및 matched comparator/compute 검토를 해결하기 전 M4 데이터 생성·학습·효용 비교는 금지한다.

## 유한 대조군 후속 검증

[math-comparators result](../research/results/math-comparators-v0.2.json): 12/12 V8, 9 layout 151,884 full reverse gradient coordinate comparisons (max absolute discrepancy 1.1102230246251565e-16), 78 finite differences, 2 generic oracle cases, 21 planner checks. [수학 계약](mathematical-comparators-v0.2.md). 이는 공정 비교 가능한 유한 계산 그래프와 work accounting의 검증이다. 실제 모델 학습·일반화 및 hardware cost 우위를 증명하지 않았다. CI 별도 확인. M3 미종료.


대조군 독립 [Node 22 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46117542430)의 전체 11개 검증 step이 성공했다. [CI 기록](../research/results/math-comparators-v0.2-ci.json).

## 실제 E/R 재생 후속 검증

[neural replay 결과](../research/results/math-neural-replay-v0.2.json): 7/7 V8, 43 inference, 52,503 exact integer coordinate comparisons, 24 seeded corrections. 실제 rounded term의 cached/full-replay state 및 결과 확률 일치, ordinary reference와 확률 최대 차이 5.551115123125783e-17. [수학 계약](mathematical-neural-replay-v0.2.md). 별도 학습·정확도 실험·효용·전체 수치오차·production cache의 증거가 아니다. CI 후속 확인.


## 독립 Node CI 후속 확인

[GitHub Actions run 46120756466](https://github.com/JDeun/relational-tool-memory/actions/runs/46120756466), 검증 대상 commit `910cbca65b3dfcca0144d631ce9c877cad11efc0`, job `140904509733`: completed/success. 기존 11개 및 신규 Actual neural contribution and exact replay를 포함한 12개 검증 step 모두 성공. [CI 기록](../research/results/math-neural-replay-v0.2-ci.json). 최초 standalone 실패와 V8 재검증 기록은 별도 보존했다. 이 확인은 동일 구현의 독립 Node 22 실행 성공이며 M3 전체 완료, model fitting, semantic recovery 또는 cache acceleration의 증거가 아니다.
