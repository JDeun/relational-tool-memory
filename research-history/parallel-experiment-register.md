# RTM 병렬 실험 등록부

이 기록은 Track A/B 분기 이후의 새 실험을 실제 실행 단위로 누적한다. 기존 [수학 검증 현황](../docs/verification-status-v0.2.md)과 [결정 기록](decision-log.md)을 보존한다. 각 후속 실험은 목적, 고정된 입력/코드/설정, 결과 artifact, 실패 및 해석 범위를 남긴다. 번호는 연구 관리 ID이며 논문 성능을 의미하지 않는다.

| ID | 목적 | 결과 | 범위/해석 |
| --- | --- | --- | --- |
| A-001 | W_o=0 memory bypass | nonempty E/R, p diff=0, memory-exclusive data gradient=0 | 퇴화 반례; 실제 학습 중 발생 빈도 미측정 |
| A-002 | embedding collapse | 다른 known query의 p/mass diff=0 | 표현 비식별 반례 |
| A-003 | 정정 sensitivity | p max diff=7.411974749085837e-5, past unchanged | 고정 임의 파라미터, 정확도 아님 |
| B-001 | persistent bank 및 revision | 6 snapshots, 16 statistical oracle comparisons, max diff=3.33e-15 | fixed statistical materialization과 동등. 새로운 학습 능력 미증명 |
| B-002 | fixed hypothesis score | .5/.5 → 1/17:16/17 → 16/17:1/17 → .5/.5 | 가설 score, 원인 posterior 아님 |
| AB-001 | 동일 prefix/관측의 정정 | 5 common rows, 양쪽 변화 및 past unchanged | 예측 민감도 비교, 공정 성능 비교 아님 |

2026-11-28: [방법 및 해석](../docs/parallel-mathematical-pilot-v0.1.md), [코드](../research/reference/math-parallel-pilot-v0.1.mjs), [실행 결과](../research/results/math-parallel-pilot-v0.1.json). V8 7/7. 초기 adapter duplicate identifier 오류 후 재실행; 검증 수식을 완화하지 않았다. Node CI 후속 확인. 기존 Track A 결과 및 초기 실패 기록을 삭제하지 않는다. M3 미종료.

2026-11-28 독립 실행: [Node 22 CI 46121968750](https://github.com/JDeun/relational-tool-memory/actions/runs/46121968750) completed/success, 13 verification steps. [CI 기록](../research/results/math-parallel-pilot-v0.1-ci.json). 수학 fixture에 한정한다.
