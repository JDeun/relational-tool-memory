# Relational Tool Memory (RTM)

경험을 보존하고 관계적 패턴으로 일반화하며, 새로운 증거가 들어오면 근거를 추적해 기억을 수정하는 모델 아키텍처 연구.

**GB10 전 최종 설계 v1.0.** 질의 독립 관계 상태를 저장하는 Track B를 주 설계로, 같은 정보와 예산을 쓰는 Track A를 대조군으로 선택했다. 아키텍처, 수학·물리 계약과 첫 GB10 실험의 반증 조건을 고정했다. [아키텍처 설계도](docs/pre-gb10-design-v1.0.md#아키텍처-설계도) · [최종 설계](docs/pre-gb10-design-v1.0.md) · [검증 장부](docs/pre-gb10-verification-v1.0.md) · [실험 계약](docs/pre-gb10-experiment-v1.0.md)

지정된 원본 대화(2026-11-28 08:52~10:38 KST) 38개 메시지에서 연구 질문과 개념 기준선을 복원했다. [개념 기준선 v0.3](docs/concept-freeze-v0.3.md).

## 동결 전 연구 기록

**최신 M3 탐색 011:** [관측 수정의 의존성과 실제 신경 예측 경계](docs/parallel-mathematical-pilot-v0.11.md). 실제 A/B neural graph의 유한 probe TV 상한, cluster 재정규화·합산 순서 영향, mandatory correction 이후 동일 corrected evidence 위의 단일 구조 제안을 연결했다. local Node 24에서 **20/20** 고정 fixture 통과. 선택된 candidate의 운영 publication 및 adaptive selection 통계는 후속 설계이며 M3 미동결이다. [결과](research/results/math-parallel-pilot-v0.11.json).

**병렬 연구 트랙:** 기존 query-conditioned 관계 메모리 A ([#14](https://github.com/JDeun/relational-tool-memory/issues/14))의 수학 검증을 계속하고, 원래 개념 기반 persistent relational knowledge B ([#15](https://github.com/JDeun/relational-tool-memory/issues/15))를 별도 정식화한다. [병렬 연구 계획 및 공통 검증 계약](docs/parallel-research-tracks-v0.1.md). 원래 개념과 기존 후보를 보존하며 M1~M3 종료 조건 전 M4 진입 금지.

**현재 수학설계 M3 검토 중이며 M4 진입은 차단한다.** [수학 명세 v0.2](docs/mathematical-design-v0.2.md) · [수학적 정리·반례·검증](docs/mathematical-verification-v0.2.md) · [M3 종료 관문](docs/m3-exit-gate.md). 기존 참조 CI와 수학적 완결을 구분한다. 수학 witness는 81 exact states, 6,561 exact transitions, 1,215 probability cases, reduced/full-shape gradient 검사를 통과했다(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46114719611)). [역미분·수치 최적화 보충 명세](docs/mathematical-optimization-v0.2.md)에서 57,006 gradient 좌표 대조, 포화 수치 결함 보완, projected optimizer fixture 14개 검증을 통과했다(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46115277882)). [정보 가용성 계약](docs/mathematical-admission-v0.2.md)과 [관계 표현력 및 대조군 예산](docs/mathematical-expressivity-v0.2.md)을 추가했다. 실제 replay-to-tensor 경로, train-label cutoff, pair interaction 반례 및 hierarchical set-pooling 포함 관계를 16개 witness로 검증했다(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116019172)). [검증 현황](docs/verification-status-v0.2.md)에서 실제 근거와 미검증 연구 가설을 요약했다. [결측·위험 계약](docs/mathematical-uncertainty-v0.2.md)과 [수치 집계 계약](docs/mathematical-numerical-v0.2.md)을 추가하여 10+9개 수학 witness를 통과했다(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46116589445)). [유한 대조군·역미분·계산 예산](docs/mathematical-comparators-v0.2.md)에서 9개 구성, 151,884 gradient coordinates, 78 finite differences, 21 planner 대조 및 capped optimization을 12/12 witness로 검증했다(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46117542430)). [실제 neural replay](docs/mathematical-neural-replay-v0.2.md)에서 E/R의 실제 rounded contribution을 exact group cache에 연결하여 43 full inference 및 52,503 좌표 대조를 통과했다(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46120756466)). 학습·효용 실험은 시작하지 않는다.

[연구 로드맵 및 종료 관문](docs/research-roadmap.md) · [연구 결정 기록](research-history/decision-log.md)

M1~M3를 함께 진행 중이다. M1~M8은 네이티브 마일스톤이 아닌 GitHub 상위 추적 이슈로 관리한다. [1차 선행연구 감사](docs/prior-art-audit-v0.1.md), [P01~P23 추적성 감사](docs/design-traceability-v0.1.md), [정식화 수정 후보](docs/formalization-notes-v0.1.md)를 추가했다. 후속 [지식 수정 선행연구 감사](docs/revision-prior-art-v0.1.md), [evidence 계약 v0.2](docs/evidence-contract-v0.2.md), [관계 집계·정정 v0.2](docs/relation-revision-v0.2.md)를 추가했다. 제한적 합성 참조 연산의 32개 테스트 및 2,000개 상태 변경 대조가 통과했다. [기능적 전이·결과 예측 계약](docs/functional-transfer-v0.1.md)과 [전이·불확실성 선행연구](docs/transfer-prior-art-v0.1.md)를 추가했다. 별도의 합성 snapshot witness에서 47개 계약 테스트가 통과했다. [통합 메모리 참조 v0.1](docs/integrated-memory-v0.1.md)에서 사건 log, registry, group outcome 및 delta 검증을 연결했다. 통합 28개·별도 API fixture 4개, 240회 상태 전이 검증 통과(V8). [독립 Node 22 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46113643278)에서도 4개 검증 step이 모두 성공했다. M4~M8은 관문 대기이며 학습/효용 실험은 시작하지 않았다.

## 읽는 순서

| 문서 | 내용 | 상태 |
| --- | --- | --- |
| [개념설계 v0.3](docs/concept-freeze-v0.3.md) | 원문 기반 연구 목표, 상보적 메모리, P01~P23, V0 경계 | 개념 기준선, 알고리즘 미동결 |
| [사고 리니지](docs/thought-lineage.md) | 실제 질문·응답 순서, 사용자 발상·어시스턴트 제안의 귀속 | 원문 대조 |
| [복원 대화록](research-history/transcripts/2026-11-28-rtm.md) | 지정 범위의 38개 메시지 | 공개 열람용 전사본 |
| [원문 출처와 해시](research-history/source-manifest.md) | 원본 및 파생본의 범위와 무결성 | 원본 HAR 미공개 |
| [문서 감사 기록](docs/transcript-audit-2026-11-28.md) | 기존 문서와 원문 대조, 정정·잔여 과제 | 2026-11-28 |
| [당시 선행연구 언급](research-history/prior-art-lineage.md) | 실제 대화 속 문헌 후보와 검증 필요 범위 | 서지·방법 재검증 필요 |
| [ToolMaster 분석](docs/toolmaster-audit.md) | 논문·공개 코드의 정적 분석 | 재현 전 |
| [강화학습 및 선행연구](docs/related-work-and-rl.md) | RL·meta-RL·ToolMem·ExpeL·Titans와의 관계 | 범위를 명시한 후속 검토 |
| [상세 논리설계](docs/logical-design-v0.1.md) | 데이터 계약과 메모리 연산 | 제안 초안 |
| [수학적 설계](docs/mathematical-design-v0.1.md) | 상태·파라미터, 관계 집계, 어댑터, 손실, 제외 재계산 | 후보식 |
| [실험 및 판정 기준](docs/evaluation-plan-v0.1.md) | 대조군, 예산 통제, 누수 방지, 반증 | 사전 프로토콜 초안 |
| [근거 목록](docs/evidence-register.md) | 대화 및 문헌·코드 검토 범위 | 갱신 |

[개념 v0.1](docs/concept-freeze-v0.1.md)과 [v0.2](docs/concept-freeze-v0.2.md)는 원문 복원 전의 역사적 스냅샷이다.

## 핵심 연구 질문

같은 경험·모델·상호작용 예산에서, 개별 경험과 관계적 패턴을 함께 사용하는 메모리 어댑터가 단순 검색·텍스트 통찰·통계 모델보다 미경험 도구의 예측과 선택적 기억 수정을 개선하는가?

ToolMaster와 겹치는 탐색·자기수정·미지 도구 적응, ToolMem과 겹치는 도구 능력 기억, ExpeL과 겹치는 경험+통찰의 결합 및 당시 문헌 조사에서 발견한 상보적 신경망 기억을 독립적 신규성으로 주장하지 않는다. 우선 검증할 후보는 고정 모델 아래 근거 제외 재구성이 가능한 관계 기억과 신경망 결합의 실익이다. RTM과 RL은 배타적이지 않다.

## 동결 전 검증 계획

1. [1차 추적성·선행연구 감사](docs/design-traceability-v0.1.md)의 남은 차단 결함과 문헌 검증을 해결한다. [v0.2 evidence](docs/evidence-contract-v0.2.md)·[관계 집계](docs/relation-revision-v0.2.md)의 전체 계약과 후속 검증 범위를 해결한다.
2. 데이터 정보 가용성·제외 재계산을 통합 검증하고 [기능 전이 및 기권 계약](docs/functional-transfer-v0.1.md)의 multi-goal/split/학습·평가 조건을 사전 등록한다.
3. 텍스트·통계·일반 신경망 기억부터 최소 실험을 만든다.
4. 고정 로그 예측 → 근거 정정 → 미경험 도구 전이 순으로 검증한다.
5. 효과가 확인된 뒤 ToolMaster 계열 정책과의 결합 및 닫힌 고리 실행을 비교한다.

그래프 DB, 자율 인과 발견, 능동적 실험 정책, 온라인 가중치 갱신은 V0 필수 조건이 아니다. 개념 동결은 연구 방향의 기록이며 구현·성능·신규성의 승인이 아니다.


병렬 탐색 실험 001: [A의 퇴화 반례 및 B의 지속 상태·경쟁 가설](docs/parallel-mathematical-pilot-v0.1.md) — 7/7 fixed mathematical witnesses(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46121968750)). [실험 등록부](research-history/parallel-experiment-register.md). 기존 통계와 B1의 동등성 확인; 성능 실험 및 M4는 아직 시작하지 않는다.


병렬 탐색 002: [기억 의존 목적 및 유한 관계 후보 생성·퇴역](docs/parallel-mathematical-pilot-v0.2.md) — 11/11 수학 witness(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46122733542)). A에서 paired loss의 한계, B에서 ADD/RETIRE/REACTIVATE 및 historical replay를 검증했다. 단순 grammar, 별도 학습·효용 미검증.


병렬 탐색 003: [실제 예측·기권 및 구조 계보와 평가 동결](docs/parallel-mathematical-pilot-v0.3.md) — 10/10 수학 witness(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46123421045)). A의 근거 부족 기권, B의 가설 혼합 및 구조 계보 누수 반례, 양쪽 fixed-family threshold accounting. 수학설계 미동결, 학습/효용 실험 미착수.


병렬 탐색 004: [관계 신호의 반례 및 구조 계보 부분 재평가](docs/parallel-mathematical-pilot-v0.4.md) — 8/8 수학 witness(V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46123886297)). A의 제한적 E 충돌/R 구분과 richer E 반례, B의 current-revision projected ordered replay/부분 suffix repair를 검증했다. 실제 학습/효용 및 설계 동결 아님.


병렬 탐색 005: [동결 백본 결합 및 정보량](docs/parallel-mathematical-pilot-v0.5.md) — 9/9 V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46124472845). 초기 후보 Qwen3-0.6B-Base/1.7B-Base 및 SmolLM2-360M, N-gram 필수 아님. 실제 backbone 미로드·미학습; 두 설계 미동결.


병렬 탐색 006: [모델 내부 지속 관계 텐서 및 백본 경계](docs/parallel-mathematical-pilot-v0.6.md) — 8/8 V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46125194040). Qwen4 출시 및 공개 소형 checkpoint 여부 재검토; 실제 M6 시점 재선정. B neural prototype write/read, 36×33 query-independent relation state, 6 replay states, 12 block derivatives/4 directions. 외장 DB/규칙엔진이 핵심 모델 아키텍처 아님. 실제 학습·LLM 결합·설계 동결 미실행.


병렬 탐색 007: [정보량·신뢰도·의존성 및 내부 tensor 갱신](docs/parallel-mathematical-pilot-v0.7.md) — 13/13 V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46126097943). A/B 공통 declared-cluster weight, conditional information/중복 반례, 24 FD, B cluster-safe publication/read. 실제 independent groups, learned weighting, 학습/효용 및 설계 동결 미검증.


병렬 탐색 008: [동적 잠재 관계 구조 및 계보 재생](docs/parallel-mathematical-pilot-v0.8.md) — 13/13 V8 및 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46127850739). B-dynamic bounded slot lifecycle, actual internal writer/read and projected publication, geometric merge/embedding collision 및 same-cap order dependence 반례. A/B-static 보존. 실제 fitting/효용 및 설계 동결 미실행.

Pilot 009: partial predictive lifecycle guard; 6/6 V8 fixtures, strict merge rejection and loose acceptance, finite-probe limits. See docs/parallel-mathematical-pilot-v0.9.md and research/results/math-parallel-pilot-v0.9.json. Probe admission and projected lifecycle integration pending; M3 unfrozen, no fitting.

Pilot 010: local formation/compression/revision and sharp missing-label gain bounds, 6/6 constructed distribution fixtures. Pilot 009 CI success. See docs/parallel-mathematical-pilot-v0.10.md. Actual neural integration and authoritative scope/probes pending; M3 unfrozen.
