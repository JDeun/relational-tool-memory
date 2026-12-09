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

## 탐색 002

| ID | 목적 | 결과 | 범위/해석 |
| --- | --- | --- | --- |
| A-004 | 동일 query, history-sensitive paired objective | bypass NLL 1.6094 + penalty .4; E/R 각각 feasible, 12 finite differences | constructed parameter; 실제 fitting 아님 |
| A-005 | relation-specificity 반증 | E-only도 margin penalty 0 | paired loss가 R 사용을 강제하지 않음 |
| A-006 | joint-zero 및 swap | W_o gradient 0, head 일부 nonzero; R witness swap 반전 | 전체 stationary/global optimum 주장 아님 |
| B-003 | finite grammar 구조 갱신 | AND ADD → RETIRE → REACTIVATE → RETIRE, 6 ordered replay states 일치 | 사전 정의된 결합 관계, 새 변수/인과 발견 아님 |
| B-004 | retract-only commit expiry | actual clock 7에서 validTo=6 제외, archive max<7 | 이전 max archive clock helper의 한계 수정 |
| B-005 | group dependence / ambiguity / boundary | homogeneous retry invariant; split group changes score; near ties not accepted | 독립성/정보량 추정 및 calibration 미구현 |

2026-11-28: [방법](../docs/parallel-mathematical-pilot-v0.2.md), [코드](../research/reference/math-parallel-pilot-v0.2.mjs), [초기 결과 9/10](../research/results/math-parallel-pilot-v0.2-initial.json), [최종 결과 11/11](../research/results/math-parallel-pilot-v0.2.json). 테스트 cutoff 오기 및 EXIT boundary 발견, 수정 내용 보존. Node CI 후속 확인. A/B 별도 수학 fixture이며 M4 성능 비교가 아니다.

2026-11-28 탐색 002 독립 실행: [Node 22 CI 46122733542](https://github.com/JDeun/relational-tool-memory/actions/runs/46122733542) completed/success, 전체 14 verification steps. [CI 기록](../research/results/math-parallel-pilot-v0.2-ci.json).
## 탐색 003

| ID | 목적 | 결과 | 범위/해석 |
| --- | --- | --- | --- |
| A-007 | actual E/R prediction + support gate | max p=.9723416인데 known mass=0이면 reject | 고정 head fixture; 실제 calibration 아님 |
| B-006 | hypothesis mixture 및 disagreement | agree .8 / J=0; disagree .425/.425 / J=.3990147; AND mixture .725 success | generalized score, causal posterior 아님; wrong agreement 반례 |
| B-007 | structure lineage admission | correction/expiry/group exclusion에서 reject, 과거 재생 동일, fresh epoch 별도 | strict fail-closed, coverage/partial replay 과제 |
| AB-002 | frozen model/registry/grid/label cutoff | 2 validation groups, alpha/model .025, radius 1.1264, 양쪽 reject-all | 조건부 통계 계약, 실제 모델 efficacy 아님 |

2026-11-28: [방법](../docs/parallel-mathematical-pilot-v0.3.md), [코드](../research/reference/math-parallel-pilot-v0.3.mjs), [실행 결과](../research/results/math-parallel-pilot-v0.3.json). 초기 9/9 뒤 registry/label cutoff/cluster 경계 강화, 최종 10/10 V8. 독립 CI 후속 확인. 설계 미동결.

2026-11-28 탐색 003 독립 실행: [Node 22 CI 46123421045](https://github.com/JDeun/relational-tool-memory/actions/runs/46123421045) completed/success, 전체 15 verification steps. [CI 기록](../research/results/math-parallel-pilot-v0.3-ci.json).

## 탐색 004

| ID | 목적 | 결과 | 범위/해석 |
| --- | --- | --- | --- |
| A-008 | 고정 E 요약 충돌에서 R 구분 | E diff=0, R diff=.0028699, R margin=.0710299, ablated=0 | 조건부 표현 신호, 실제 학습 아님 |
| A-009 | R 독점적 표현력 반증 | richer E-only margin=1.82641 | 같은 기록 구분 가능, 우월한 관계 학습 미입증 |
| B-008 | projected ordered history의 부분 재평가 | correction 1 prefix reuse/3 suffix transitions, full projected replay 일치 | 새 갱신 정책, 과거 결정 자체는 불변, 비용 개선 아님 |
| B-009 | 실제 구조 적격성 read | 정정/철회/expiry 복구, stale/group exclusion 거부 | 전체 uncertainty/acceptance gate 아님 |

2026-11-28: [방법](../docs/parallel-mathematical-pilot-v0.4.md), [코드](../research/reference/math-parallel-pilot-v0.4.mjs), [초기 5/8](../research/results/math-parallel-pilot-v0.4-initial.json), [최종 8/8](../research/results/math-parallel-pilot-v0.4.json). 필수 vocabulary ref 누락의 fixture 오류 수정, richer E witness 보완 및 structural admissibility 명칭 분리. V8 실제 실행, Node CI 후속 확인. 두 설계 미동결.

2026-11-28 탐색 004 독립 실행: [Node 22 CI 46123886297](https://github.com/JDeun/relational-tool-memory/actions/runs/46123886297) completed/success, 전체 16 verification steps. [CI 기록](../research/results/math-parallel-pilot-v0.4-ci.json).

## 탐색 005

| ID | 목적 | 결과 | 범위/해석 |
| --- | --- | --- | --- |
| AB-003 | backbone-independent bounded bridge / shape count | H=1024 A estimate 111674, disabled identity | B diagnostic read, actual LLM 미로드 |
| AB-004 | frozen suffix gradient/retention | 80 derivatives, 40 KL cases, active perturbation counterexample | toy suffix; full Transformer retention 미검증 |
| AB-005 | memory revision cache dependency | stale vs rebuilt difference .2306115680, same epoch content mismatch rejected | toy recurrence, KV implementation 아님 |
| AB-006 | P17 information vs surprisal | rare .01/.01: I=0; .9/.1: I=.3680642 | 선언한 predictive mixture, weighting/independence 미해결 |

2026-11-28: [방법](../docs/parallel-mathematical-pilot-v0.5.md), [코드](../research/reference/math-parallel-pilot-v0.5.mjs), [결과](../research/results/math-parallel-pilot-v0.5.json). 9/9 V8. Node CI 후속 확인. 실제 backbone/학습 및 최종 설계 동결 미실행.

2026-11-28 탐색 005 독립 실행: [Node 22 CI 46124472845](https://github.com/JDeun/relational-tool-memory/actions/runs/46124472845) completed/success, 전체 17 verification steps. [CI 기록](../research/results/math-parallel-pilot-v0.5-ci.json).

## 탐색 006

| ID | 목적 | 결과 | 범위/해석 |
| --- | --- | --- | --- |
| B-010 | 모델 내부 persistent neural write/read | 19,002 parameters, 36×33 state, query-independent write | B latent candidate, dynamic slot lifecycle 아님 |
| B-011 | actual pre-query publication / correction | 6 replay states, 7,128 coords 일치, max p diff=0 | fixed cohort, full scan, structural admission only |
| B-012 | differentiable write/read 및 비식별성 | 12 FD / 4 directions; slot permutation p diff≈2.78e-17 | 일부 fixture 미분 검증, slot 의미/학습 효용 미입증 |
| AB-007 | same-group replication vs different-group | same-group p diff=0, split mass ratio=2 | true dependence와 information weighting 미해결 |

2026-11-28: [방법](../docs/parallel-mathematical-pilot-v0.6.md), [코드](../research/reference/math-parallel-pilot-v0.6.mjs), [결과](../research/results/math-parallel-pilot-v0.6.json). V8 8/8. Qwen4 공식 출시 및 공개 checkpoint 후보 재검토; 실제 backbone 로드/학습 없음. Node CI 후속 확인. 두 설계 미동결.

2026-11-28 탐색 006 독립 실행: [Node 22 CI 46125194040](https://github.com/JDeun/relational-tool-memory/actions/runs/46125194040) completed/success, 전체 18 verification steps. [CI 기록](../research/results/math-parallel-pilot-v0.6-ci.json).

## 탐색 007

| ID | 목적 | 결과 | 범위/해석 |
| --- | --- | --- | --- |
| AB-008 | P17 conditional information vs duplicate/surprisal | duplicate I2=0, conditional independent I2=.1463105 | toy declared joint law, 실제 independence 미식별 |
| AB-009 | fixed declared dependence-cluster/importance/reliability weighting | A/B same-cluster homogeneous duplication p diff=0; 24 FD max 1.65e-11 | partial heterogeneous replication 변화, false partition/weighted missingness 반례; no fitting |
| B-013 | pre-query weighted cluster state, complete-cluster subset and correction | 6 publication/7,128 coordinates max diff=0; fresh direct read/state diff 3.47e-18 | partial cluster reject, full scan, no speed/acceptance guarantee |

2026-11-28: [방법](../docs/parallel-mathematical-pilot-v0.7.md), [코드](../research/reference/math-parallel-pilot-v0.7.mjs), [초기 10/10](../research/results/math-parallel-pilot-v0.7-initial.json), [최종 13/13](../research/results/math-parallel-pilot-v0.7.json). 최초 실행 후 ledger/vocab/conditional info/missingness/expiry 검증 강화. V8 실제 실행. Node CI 후속 확인. M3 설계 미동결.

2026-11-28 탐색 007 독립 실행: [Node 22 CI 46126097943](https://github.com/JDeun/relational-tool-memory/actions/runs/46126097943) completed/success, 전체 19 verification steps. [CI 기록](../research/results/math-parallel-pilot-v0.7-ci.json).

## 탐색 008

| ID | 목적 | 결과 | 범위/해석 |
| --- | --- | --- | --- |
| B-014 | bounded latent lifecycle | birth/split/merge/retire; reachable split, split distortion 1.281597→0 | constructed geometry; no hidden-variable discovery |
| B-015 | dynamic internal tensor and fixed-membership AD | 12 FD max 2.24e-11, 18,687 structurally used params | inactive allocated coordinates, different normalization; no end-to-end structure gradient |
| B-016 | projected pre-query neural publication | 4 publications, stored/direct p and state equal, past immutable | strict full-view admission; path dependence; no cache speed claim |
| AB-010 | geometry-only relation quality counterexample | same-center merge p max diff 2.9878e-5; mean embedding collision, same cap different partition | semantic validity/learning unproven; A/B-static retained |

2026-11-28: [방법](../docs/parallel-mathematical-pilot-v0.8.md), [코드](../research/reference/math-parallel-pilot-v0.8.mjs), [첫 7/7](../research/results/math-parallel-pilot-v0.8-initial.json), [통합 실패 5/11](../research/results/math-parallel-pilot-v0.8-integration-failure.json), [최종 13/13](../research/results/math-parallel-pilot-v0.8.json). active 변수 scope 오류 수정, state validation/merge counterexample 추가. Node CI 후속 확인. 수학 후보 미동결.

2026-11-28 탐색 008 독립 실행: [Node 22 CI 46127850739](https://github.com/JDeun/relational-tool-memory/actions/runs/46127850739) completed/success, 전체 20 verification steps. [CI 기록](../research/results/math-parallel-pilot-v0.8-ci.json).

Pilot 009: partial predictive lifecycle guard; 6/6 V8 fixtures, strict merge rejection and loose acceptance, finite-probe limits. See docs/parallel-mathematical-pilot-v0.9.md and research/results/math-parallel-pilot-v0.9.json. Probe admission and projected lifecycle integration pending; M3 unfrozen, no fitting.

Pilot 010: local formation/compression/revision and sharp missing-label gain bounds, 6/6 constructed distribution fixtures. Pilot 009 CI success. See docs/parallel-mathematical-pilot-v0.10.md. Actual neural integration and authoritative scope/probes pending; M3 unfrozen.

## 탐색 011

| ID | 목적 | 결과 | 범위/해석 |
| --- | --- | --- | --- |
| AB-011 | cluster closure, dense propagation 및 numerical order risk | rho=0 제거 시 sibling weight .5→1; 1-slot 수정이 distinct protected query에 전파; revision rename roundoff 추적 | write ownership은 prediction locality가 아님; risk와 실제 drift 구분 |
| AB-012 | actual A/B memory→output bound | A/static-B/dynamic-B observed TV 약 .000449/.000451/.000450, endpoint bound 약 .000689/.000690/.000690 | fixed query/params, 실수 부등식의 binary64 실행; population guarantee 아님 |
| B-017 | corrected same-cohort neural proposal와 label chronology | 2→1 strict revision 거절, loose compression 선택; cutoff 25→26→29, corrected baseline 및 historical view 보존 | 단일 객체·two-publication diagnostic; candidate adoption/reachability/통계적 선택 검증 남음 |

2026-11-28: [명세](../docs/parallel-mathematical-pilot-v0.11.md), [코드](../research/reference/math-parallel-pilot-v0.11.mjs), [초기 11/16](../research/results/math-parallel-pilot-v0.11-initial.json), [최종 20/20](../research/results/math-parallel-pilot-v0.11.json). Node v24.22.3. 초기 reserved-ID fixture 오류와 수정 이유를 보존했다. 독립 검토에서 발견한 합산 순서의 수치 의존성도 추가했다. 학습/효용 실험 및 두 설계 동결 없음. Source-commit Node 22 CI는 후속 확인한다.

## 탐색 013

2026-12-08. [사전 등록](autoresearch-program.md#실행-013--2026-12-08), [계약](../docs/parallel-mathematical-pilot-v0.13.md), [코드](../research/reference/math-parallel-pilot-v0.13.mjs), [로컬 결과](../research/results/math-parallel-pilot-v0.13.json). 초기 8개 고정 검증에 정책 변경과 관측·라벨 각각의 후속 정정을 추가했다. 검토 과정에서 파일 게시와 조회 활성화 사이에 새 질의가 끼어드는 문제를 식별했다. 저장 성공 후에만 활성화하도록 수정하고, 실패 후 동일 cutoff에서만 재시도할 수 있는 검증을 추가했다.

12/12 고정 검증을 단일 writer와 신뢰 원본 범위의 근거로 채택한다. 원본 로그의 물리적 복구, 반복 선택의 평가 경계 및 전체 M3 종료는 계속 검토한다.

[독립 Node 22 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/48069590258)에서 `fae280a`의 참조 검증 25개가 모두 통과했다.

## 탐색 014

2026-12-08. [사전 등록](autoresearch-program.md#실행-014--2026-12-08), [계약](../docs/parallel-mathematical-pilot-v0.14.md), [코드](../research/reference/math-parallel-pilot-v0.14.mjs), [로컬 결과](../research/results/math-parallel-pilot-v0.14.json). 그룹당 동일 질량, 결측 25개 완성, 후보 수에 따른 동시 하한, label 공개 후 암기 반례 및 sealed 입력의 변경 거부를 7/7 검증했다.

선언된 독립 그룹과 고정된 후보 평가 범위에서 근거로 채택한다. 실제 그룹의 독립성, 외부 접근 제어, 평가 이력의 물리적 재생은 후속 조건이다.

[독립 Node 22 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/48070337306)에서 `37bd16c`의 신규 평가 단계와 기존 계약이 통과했다.

## 탐색 015

2026-12-08. [사전 등록](autoresearch-program.md#실행-015--2026-12-08), [계약](../docs/parallel-mathematical-pilot-v0.15.md), [코드](../research/reference/math-parallel-pilot-v0.15.mjs), [로컬 결과](../research/results/math-parallel-pilot-v0.15.json). 원본 사건의 재생과 과거 조회, 동일 receipt 및 원래 게시 예측의 복구, 누락·변조·rollback 및 holdout의 재공개 차단을 6/6 검증했다.

단일 writer와 신뢰된 head 및 holdout ID를 사용하는 파일 참조의 근거로 채택한다. 외부 원본 인증과 독립성, 다중 writer, 전원 차단 및 최종 동결은 별도다.

## 실행 016~019 · GB10 전 최종 설계

2026-12-09. [실행 전 등록](autoresearch-program.md#실행-016--2026-12-09)과 동일한 고정 입력·비용·중단 기준을 사용했다. [통합 로컬 결과](../research/results/pre-gb10-design-v1.json).

| 실행 | 채택한 결과 |
| --- | --- |
| 016 | 서명 출처, 수집 순번과 분할·호출 예산 4/4 |
| 017 | 정수 simplex, 결측과 기권, 최종 score 판정 5/5 |
| 018 | 산술 원장과 B 고정-membership 미분 5/5, LLM 결합 3/3, 서명부터 게시 복구·평가까지 통합 4/4 |
| 019 | 호출·가족 분할·조합 전이·label mask를 고정한 CPU 환경 4/4 |

신규 실행 25/25, 기존 회귀를 포함한 33/33 단계가 Mac에서 통과했다. GitHub Actions Node 22의 독립 실행도 33/33 단계가 통과했다. v1에서는 주 설계를 Track B로 고정하고 Track A를 필수 대조군으로 사용한다. [독립 실행](https://github.com/JDeun/relational-tool-memory/actions/runs/48191982265) · [검증 장부](../docs/pre-gb10-verification-v1.0.md) · [실험 계약](../docs/pre-gb10-experiment-v1.0.md).

[독립 Node 22 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/48071257361)에서 `3f23246`의 참조 검증 27개가 모두 통과했다.

## 실행 020~021 · 첫 평가의 가능성 점검

2026-12-09. [사전 등록](autoresearch-program.md#실행-020--2026-12-09). 최종 문맥 2,048개를 정수 가중치로 열거했다. v1 결측 판정의 수용률 25%에서 가능한 최저 오류율은 20.38%이며, 오류율 10%를 만족하는 최대 수용률은 9.81%다. 완전 라벨의 수용률 25% 최저 오류율은 4.32%다. [원시 결과](../research/results/rtm-v1-feasibility.json)

v1 평가 조건의 반례를 보존하고 확인용 평가에서 완전 라벨을 평가자에게만 제공하는 v1.1을 채택했다. 참조의 완전 라벨과 일회성 공개 검증 5/5가 통과했다. [실행 021 등록](autoresearch-program.md#실행-021--2026-12-09) · [증명 및 평가 계약](../docs/m4-evaluation-v1.1.md)

## 실행 022 · 관계 기억의 정보 검증

2026-12-09. 첫 환경은 공개 입력을 안다면 과거 이력과 결과가 조건부 독립이다. 별도 두 비트 진단에서는 공개 입력과 결과 개수 기준선이 기대 Brier 0.5000, 조합–결과 통계는 0.1680, 다른 환경의 기억을 같은 환경으로 취급하면 0.8320이었다. 두 근거가 정정 이후 상충할 때 예측 확률이 211/226에서 1/2로 이동했다. 해당 수치는 정확 분수로 계산한 진단 기준선이다. [사전 등록](autoresearch-program.md#실행-022--2026-12-09) · [결과](../research/results/rtm-memory-signal-v1.json) · [연구 대조](../docs/memory-identification.md)

## 실행 023 · CPU 학습 예비 결과

2026-12-09. [사전 등록](autoresearch-program.md#실행-023--2026-12-09)에 따라 A, B, E-only, E+pooling을 세 seed에서 학습했다. 12개 실행에서 훈련 NLL이 감소했다. 모집단 Brier는 모든 실행에서 공통 prior 0.500750보다 나빴다. 확인용 데이터는 사용하지 않았다. [방법과 비교 결과](../docs/memory-identification.md#첫-cpu-학습-결과) · [실행 코드](../research/reference/memory-fit-pilot-v1.mjs) · [원시 결과](../research/results/rtm-memory-fit-pilot-v1.json)

## 실행 024 · 같은 데이터에서 계산 예산 확대

2026-12-09. [사전 등록](autoresearch-program.md#실행-024--2026-12-09). 같은 데이터로 학습한 쌍별 빈도표의 Brier는 0.175040이다. 8배로 늘린 공통 연산 상한에서 E-only와 E+pooling 중앙값은 각각 0.226492, 0.225224로 개선됐고 A와 B는 0.530517, 0.530052였다. 12개 원시 기록과 실제 차감 비용을 남긴다. [결과](../research/results/rtm-memory-fit-controls-v1.json) · [대조 해석](../docs/memory-identification.md#예산과-통계-기준선-대조)

## 실행 025 · Track B 업데이트 수 대조

2026-12-09. [사전 등록](autoresearch-program.md#실행-025--2026-12-09). 같은 24개 환경과 세 seed의 B가 128회 업데이트를 완료했다. Brier 중앙값은 0.223819이고, 일반 pooling의 0.225224에 근접하는 동안 산술 비용을 약 3.01배 썼다. 독립 기억 교체 후 Brier는 0.790–0.799였다. 동일 비용에서의 약점과 업데이트 수를 맞췄을 때의 학습 가능성을 함께 기록한다. [결과](../research/results/rtm-memory-fit-b-steps-v1.json) · [대조 해석](../docs/memory-identification.md#track-b의-업데이트-수-대조)

## 실행 026 · 구조적으로 빈 슬롯 제외

2026-12-09. [사전 등록](autoresearch-program.md#실행-026--2026-12-09). 6개 조건과 3개 seed에서 밀집·활성 슬롯 경로의 예측, 상태, 손실 및 342,036개 기울기 좌표가 정확히 일치했다. 같은 예산에서 Brier 중앙값은 0.530052에서 0.223653으로 바뀌었다. 같은 예산의 일반 pooling은 0.225224다. 이 결과를 통해 모델과 계산 경로의 영향을 구분한다. [일치 검사](../research/results/rtm-active-slots-parity-v1.json) · [학습 결과](../research/results/rtm-memory-fit-active-v1.json)

## 실행 027 · 정정된 관측의 실제 활용

2026-12-09. [사전 등록](autoresearch-program.md#실행-027--2026-12-09). 두 관측 중 하나의 라벨이 잘못 기록된 진단에서 정정 후 Brier는 활성 슬롯 B 0.223653, E+pooling 0.225224, 쌍별 빈도표 0.175040이었다. 두 신경 모델은 세 seed 모두 첫 관측을 정정하면 크게 개선됐고 둘째 관측을 정정하면 기대 점수가 소폭 악화됐다. 기존 두 후보의 정정 우위를 확인할 수 없는 진단 결과를 보존한다. [원시 결과](../research/results/rtm-memory-fit-correction-v1.json) · [방법과 해석](../docs/memory-identification.md#관측-한-건의-정정-대조)

## 실행 028 · 훈련에 없던 기능 조합

2026-12-09. [사전 등록](autoresearch-program.md#실행-028--2026-12-09). 48개 환경에 (0,0), (0,1), (1,0) 질의만 제공했다. (1,1) 정정 후 Brier는 활성 슬롯 B 0.793051, E+pooling 0.737683, 직접 빈도표 0.500750, 조합 규칙을 학습한 쌍 통계 0.174699였다. 두 신경 모델은 모두 세 seed에서 정정 직전보다 정정 후가 나빴다. 통계 모형의 XOR 마스크 선택은 훈련 환경 leave-one-out으로 이루어졌다. [원시 결과](../research/results/rtm-memory-fit-transfer-v1.json) · [방법과 해석](../docs/memory-identification.md#훈련에-없던-기능-조합으로의-정정-전이)

## 실행 029–031 · 관계식과 관측 선택

2026-12-09. 고정 평가에서 두 속성 결합을 허용하자 정정 후 평균 Brier가 0.645744에서 0.135309로 개선됐다. 단독 효과 환경의 점수는 같았다. 취득 가능한 정보가 같은 두 환경의 별도 분석에서는, 같은 5회 호출로 결과가 다른 조합을 질의하면 Brier가 0.500000에서 0.220984로 낮아졌다. 이미 본 질의로는 개선되지 않았다. [실행 기록](../research/results/rtm-autoresearch-v1.tsv) · [방법과 결과](../docs/autoresearch-cycle-v1.md)

## 실행 032 · 정정 가능한 관계 좌표

2026-12-09. [사전 등록](autoresearch-program.md#실행-032--관계-좌표의-증분-정정). 고정 관계식의 정정 전후 예측 5,120건에서 합계 갱신이 전체 재계산과 정확히 일치했다. 16개 근거의 정정마다 좌표 변환 2회가 필요했다. 030의 고정 평가 출력은 동일하다. [원시 결과](../research/results/rtm-autoresearch-032.json) · [범위와 해석](../docs/autoresearch-cycle-v1.md#정정할-때-관계-기억을-갱신하는-비용)

## 실행 033 · 누락률 변경

2026-12-09. [사전 등록](autoresearch-program.md#실행-033--결측-메커니즘-오지정). 고정 누락 우도가 맞는 경우 Brier가 0.001882 개선됐으나, 결과와 독립적인 누락에서 0.001983, 누락률을 뒤집은 경우 0.006454 악화됐다. 기본 규칙으로는 채택하지 않았다. [원시 결과](../research/results/rtm-autoresearch-033.json) · [해석](../docs/autoresearch-cycle-v1.md#누락-후-결과를-추정하는-규칙의-범위)

## 실행 034–035 · 부분 증거와 서명 원장

관측 개수와 양성 표결을 함께 유지할 때 세 누락 조건의 평균 Brier는 균등 보완 0.157051에서 0.141455로 개선됐다. 완전 관측은 기존 예측을 재현했다. 서명된 정정·철회와 재시작을 포함한 72개 예측이 전체 재계산과 일치했다. [034 결과](../research/results/rtm-autoresearch-034.json) · [035 결과](../research/results/rtm-autoresearch-035.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#부분-관측으로부터-읽기)

## 실행 036 · 실제 도구의 시험 호출

한 번의 호출을 목표에 가장 유용한 해제기에 배정하면 단일 스트림의 새 설정에서 Brier가 0이었다. 두 대조군은 각각 0.333333, 0.25였다. 두 gzip 멤버를 연결한 새 범위에서는 후보의 Brier가 2.0으로 악화됐다. [원시 결과](../research/results/rtm-autoresearch-036.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#실제-압축-도구에서-시험-관측-선택)

## 실행 037 · 실제 Qwen 체크포인트의 CPU 결합

고정 Qwen3-0.6B-Base 가중치를 Mac CPU로 로드했다. 순전파 8회와 역전파 1회에서 비활성 logits의 정확한 항등과 생략된 기억 읽기, 어댑터의 유한한 기울기, 동결 백본의 기울기 미생성을 확인했다. 정정된 캐시의 최대 logit 오차는 2.77e-5이고 기존 캐시는 0.00609였다. [원시 결과](../research/results/rtm-autoresearch-037.json) · [재현 절차](../docs/pre-gb10-experiment-v1.0.md#고정-qwen-체크포인트의-cpu-연결-검사)

## 실행 038 · 로컬 Gemma와 관계 집계표

모델 24회 호출에서 원시 행, 범위별 집계표, 조건부 빈도 직접 조회의 예측이 모두 일치했다. 정정 후 평균 Brier는 0.25였고, 집계표는 입력 토큰을 1,328개에서 944개로 줄였다. 연결 범위의 관측 모호성은 그대로 남았다. [원시 결과](../research/results/rtm-autoresearch-038.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#로컬-gemma에-제공한-관계-기억)

## 실행 039 · 두 번째 시험 배정

두 번째 시험을 입력 16건 중 8건에 배정했을 때 기대 Brier는 무작위 0.125, 후속 바이트 규칙 0, 학습 배정 0이었다. 별도 패딩과 잘린 세 멤버 조건에서 추가 시험의 Brier가 2.0으로 악화됐다. [원시 결과](../research/results/rtm-autoresearch-039.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#같은-예산에서-두-번째-시험-배정)

## 실행 040 · 관측 범위에 따른 보류

새 입력 32건에서 후속 상태를 구별하니 Brier는 0.5000에서 0.1875, 호출은 60회에서 52회, 확정 오류는 8건에서 0건으로 줄었다. 두 시험에서 구분할 수 없는 세 번째 멤버 쌍의 최소 Brier 0.5를 검산했다. [원시 결과](../research/results/rtm-autoresearch-040.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#관측이-끝난-지점에서-판단-보류)

## 실행 041 · 고정 Qwen 내부의 통계 전달

내부 어댑터의 Brier 0.457294는 비활성 Qwen의 0.532990과 동일 통계 텍스트의 0.531414보다 낮았다. 빈도 직접 조회는 0.166667이었다. 극단 지원 정정 전후로 어댑터의 Brier가 0.242583 개선됐고 사전 등록 조건을 통과했다. [원시 결과](../research/results/rtm-autoresearch-041.json) · [비교와 범위](../docs/autoresearch-cycle-v1.md#같은-관측-통계의-qwen-내부-전달)

## 실행 042 · 관측 여부를 담은 기억 신호

기존 중심화와 절반 진폭의 전체 Brier는 각각 0.584492와 0.614328이었다. 관측 여부 후보는 0.638487이었고 균형 관측에서도 개선되지 않았다. 극단 기록 정정 이득 0.023137은 사전 기준에 미달했다. 후보를 폐기했다. [원시 결과](../research/results/rtm-autoresearch-042.json) · [해석](../docs/autoresearch-cycle-v1.md#균형-관측을-0으로-전달하는-문제)

## 실행 043 · 서명 정정에서 Qwen 출력까지

서명된 정정 전후 cutoff에서 Node·PyTorch의 64차원 E+R 기억이 최대 2.22e-16 차이로 일치했다. 원장 재시작 후 두 시점의 Qwen 출력이 각각 정확히 재현됐다. 정정된 캐시와 전체 재계산의 오차는 3.74e-5, 기존 캐시의 오차는 2.23e-4였다. [원시 결과](../research/results/rtm-autoresearch-043.json) · [재현 절차](../docs/autoresearch-cycle-v1.md#서명-정정에서-qwen-출력까지의-재생)

## 실행 044 · 학습된 E+R의 미관측 조합 전이

정정 후 Brier는 전체 E+R 0.546116, R 절제 0.546113, 텍스트 0.488135, 정규화 빈도표 0.172001이었다. E+R의 평균 정정 이득은 0.000013이었다. 028의 seed 11 학습과 비용 원장은 정확히 재현됐다. [원시 결과](../research/results/rtm-autoresearch-044.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#학습된-er-기억의-새-조합-전이)

## 실행 045 · 두 초기화에서의 전이 재현

seed 23과 47을 추가해도 E+R Brier는 각각 0.546589, 0.546170이었다. 두 경우 모두 사전 등록한 전이 조건에 실패했고, 정정 평균 이득도 각각 −0.000462와 −0.000271이었다. 세 seed에서 동일한 자료·예산을 사용했다. [원시 결과](../research/results/rtm-autoresearch-045.json) · [초기화 대조](../docs/autoresearch-cycle-v1.md#두-추가-초기화에서의-재현)

## 실행 046 · 선형 판독기의 전이 대조

세 초기화에서 E+R의 보류 Brier 1.338–1.679는 E의 0.912–1.558보다 높았다. 정규화 투표의 Brier는 0.174318, 정정 이득은 0.380651이었다. 최종 기울기는 모두 사전 허용량에 도달했다. [원시 결과](../research/results/rtm-autoresearch-046.json) · [해석](../docs/autoresearch-cycle-v1.md#qwen을-거치지-않은-선형-판독)

## 실행 047 · 정규화 관계 투표의 Qwen 전달

같은 자료와 예산에서 정규화 투표를 넣은 어댑터는 Brier 0.445681과 정정 이득 0.102089를 얻었다. 원시 개수 어댑터는 0.546821이었다. 내부 전달 개선 조건을 통과했고, 직접 빈도 조회 0.172001을 판정 경로로 유지했다. [원시 결과](../research/results/rtm-autoresearch-047.json) · [해석](../docs/autoresearch-cycle-v1.md#정규화-투표를-qwen-내부로-전달)

## 실행 048 · 실제 바이트 순서 대조

별도 합성 워드의 실제 디코딩에서 정규화 Brier는 0.002959, 지원 개수와 순서 기준선은 각각 0.500000과 0.855030이었다. 같은 바이트가 반복된 질의를 숨겨 섞는 범위 이동에서 정규화 Brier는 0.926036이었다. 총 272회의 도구 호출을 기록했다. [원시 결과](../research/results/rtm-autoresearch-048.json) · [범위와 해석](../docs/autoresearch-cycle-v1.md#실제-워드-디코딩에서의-정규화-전이)

## 실행 049 · 32비트 범위 검사

같은 16비트 학습 표로 새 32비트 워드 48건을 예측했다. 두 쌍을 비교한 사전 시험은 Brier 0.001972와 확정 오류 0건을 얻었다. 같은 호출 수의 양끝 시험은 0.334320과 확정 오류 8건이었다. [원시 결과](../research/results/rtm-autoresearch-049.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#32비트-입력의-관계-적용-범위-검사)

## 실행 050 · 새 입력에 결합한 사전 시험

같은 질의 식별자의 이전 영수증을 재사용하면 확정 오류 8건과 Brier 0.963018이 발생했다. 현재 입력과 디코더 계약을 대조해 오래된 증명 32건을 모두 거부했다. 새 증명으로 Brier 0.001479와 확정 오류 0건을 얻었다. [원시 결과](../research/results/rtm-autoresearch-050.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#입력-정정-때-사전-시험을-다시-확인)

## 실행 051 · 고정 Qwen의 판정 보고

판정과 근거 두 필드의 정확 일치는 원시 revision 12/32, 확인 상태 16/32였다. 확인 상태에서 오래된 증명은 8건 모두 보류했지만 유효한 진행은 16건 모두 정답과 다르게 전달했다. [원시 결과](../research/results/rtm-autoresearch-051.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#qwen의-판정과-근거-보고)

## 실행 052 · 지시형 Gemma의 동일 과제

원시 revision과 확인 상태 각 32건 모두 판정과 근거 두 값을 정확히 출력했다. 두 형식 모두 오래된 증명에서 `PROCEED`가 0건이었다. 확인 상태의 입력 토큰은 17.5% 줄었다. 이 결과는 설치된 모델과 실행 구성의 제한 보고에 적용된다. [원시 결과](../research/results/rtm-autoresearch-052.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#지시형-모델-대조)

## 실행 053 · 결합 판정의 원장 재생

두 실제 인코더 순서의 다섯 단계에서 오래된 범위 증명, 상충 관측, 서명 정정, 철회를 구별했다. 정정 후 각 결정은 실제 도구 결과와 일치했다. 열 단계 모두 증분·전체 계산이 같았으며 관측 원장 재시작 후 동일하게 재현됐다. [원시 결과](../research/results/rtm-autoresearch-053.json) · [재현 절차](../docs/autoresearch-cycle-v1.md#범위-증명과-서명된-관계-관측의-결합)

## 실행 054 · CSV 파서의 새 옵션 조합

별도 환경의 보류 조합에서 범위별 관계 모형의 Brier는 0.012066, 지원 정정 이득은 0.247934였다. 원시 순서 표 0.376951과 범위 구분 없는 모형 0.500000을 앞섰다. escape 계약을 숨겨 바꾸면 후보 Brier는 0.820000이었다. [원시 결과](../research/results/rtm-autoresearch-054.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#실제-csv-파서의-새-옵션-조합)

## 실행 055 · 변경된 CSV reader 계약의 증명

같은 입력 바이트 32건 중 실제 결과가 16건에서 바뀌었다. 바이트만 비교한 이전 증명이 확정 오류 16건을 만들었다. 계약까지 대조하면 오래된 증명 32건이 거부됐고, 새 증명으로 Brier 0.012066 및 확정 오류 0건으로 복구됐다. [원시 결과](../research/results/rtm-autoresearch-055.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#동일한-csv-바이트와-새-파서-설정)

## 실행 056 · 공통 서명자의 도구 범위 격리

실제 CSV와 워드 디코더가 공유한 32개 입력에서 원래 도구의 증명 64개가 전부 수용됐다. 같은 ID와 바이트의 다른 도구 증명 64개와 계약을 변조한 증명 64개는 거부됐다. 워드 및 CSV의 기존 정정 결과도 정확히 재현됐다. [원시 결과](../research/results/rtm-autoresearch-056.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#공통-서명자-아래-서로-다른-도구-범위의-격리)

## 실행 057 · 불변 판정 기록의 프로세스 복구

두 인코더의 판정 열 건을 별도 프로세스에서 디스크로부터 재현했다. 편집된 기록, 앞선 실제 신뢰 head, 다른 공개키로 실행한 여섯 복구는 모두 거부됐다. [원시 결과](../research/results/rtm-autoresearch-057.json) · [재현 절차](../docs/autoresearch-cycle-v1.md#범위-증명과-판정-기록의-프로세스-재시작)

## 실행 058 · 실행 계보와 재전송

8개 전달 레코드를 독립 처리할 때 Brier는 0.250000이었고 정정 이득은 0.000026이었다. 실행 ID별 최신 revision은 0.140000과 0.076800을 얻었으며 재전송 수에 무관했다. 독립 기록 9건을 잘못 묶으면 Brier가 0.004400에서 0.140000으로 악화됐다. [원시 결과](../research/results/rtm-autoresearch-058.json) · [방법과 해석](../docs/autoresearch-cycle-v1.md#재전송과-독립-관측의-정정-효과)

## 실행 059 · 계보가 없는 기록의 혼합

재전송 50%일 때 고정 혼합의 Brier는 0.081262이고, 독립 가정과 값 일치 기준은 각각 0.127200과 0.083058이었다. 재전송 비율을 10% 또는 90%로 바꾸면 두 기준 중 하나가 더 정확했다. [원시 결과](../research/results/rtm-autoresearch-059.json) · [범위와 해석](../docs/autoresearch-cycle-v1.md#계보를-확인할-수-없는-조건)

## 실행 060 · 계보가 불명확한 경우의 판정 범위

두 가능성의 사후확률 끝점이 같은 결정을 지원할 때 판정했다. 다섯 혼합의 판정률은 84.3–97.8%였고, 개별 패턴의 조건부 오류 상한은 0.02였다. [원시 결과](../research/results/rtm-autoresearch-060.json) · [범위와 해석](../docs/autoresearch-cycle-v1.md#계보를-확인할-수-없는-조건)
