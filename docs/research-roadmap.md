# RTM 연구 로드맵 및 종료 관문

기준일: 2026-11-28. [개념 기준선 v0.3](concept-freeze-v0.3.md)과 [원문](../research-history/transcripts/2026-11-28-rtm.md)은 변경하지 않는다. 단계별 완료는 문서 작성량이 아니라 종료 관문으로 판정한다.

GitHub 연결에서는 네이티브 Milestone 생성/조회가 지원되지 않아 우선 아래 **상위 추적 이슈**를 마일스톤의 논리적 대체물로 사용한다. 이것은 GitHub Milestones 객체가 생성되었다는 뜻이 아니다.

| 단계 | 상태 | 추적 및 종료 관문 |
| --- | --- | --- |
| M0 Research Foundation | 완료(지정 대화 범위) | 원문 38개, 출처·귀속, 개념 기준선 v0.3 |
| M1 Prior Art & Novelty | 진행 | [#1](https://github.com/JDeun/relational-tool-memory/issues/1): 원문·코드·수식 및 수정 연산 비교; 연구 질문의 차별 범위 또는 축소 결정 |
| M2 Logical Formalization | 진행 | [#2](https://github.com/JDeun/relational-tool-memory/issues/2): P01~P23 추적, 정보 가용성과 사건/범위 계약 및 반례 |
| M3 Mathematical Formalization | 진행 | [#3](https://github.com/JDeun/relational-tool-memory/issues/3): 가정이 명시된 수식, 연산 불변 조건, 검증 가능한 구현 계약 |
| M4 Memory Proof of Concept | 대기 | [#4](https://github.com/JDeun/relational-tool-memory/issues/4): LLM 없는 합성 환경, 대조군, 고정 로그, 정정·전이, 비용; 단순 모델로 설명되면 축소 |
| M5 Neural Memory Architecture | 대기 | [#5](https://github.com/JDeun/relational-tool-memory/issues/5): 학습 가능한 인코더와 관계 표현의 증분 효과 |
| M6 LLM Integration | 대기 | [#6](https://github.com/JDeun/relational-tool-memory/issues/6): 동결 백본과 조건부 결합, 기존 능력·비용 검증 |
| M7 Experimental Validation | 대기 | [#7](https://github.com/JDeun/relational-tool-memory/issues/7): 독립 holdout, 사전 정의한 지표·통계·동일 예산, 부정적 결과 포함 |
| M8 Publication | 대기 | [#8](https://github.com/JDeun/relational-tool-memory/issues/8): 논문화, 재현 패키지, 주장 및 출처 감사 |

M1/M2/M3는 상호 반복한다. 현재 [M3 수학 명세 v0.2](mathematical-design-v0.2.md)와 [증명/반례 검증](mathematical-verification-v0.2.md)의 [종료 관문](m3-exit-gate.md)을 우선한다. [역미분·수치 최적화 보충](mathematical-optimization-v0.2.md)에서 full-coordinate AD 대조, 포화 도함수 및 projected optimizer 계약을 보강했다. [G01 admission](mathematical-admission-v0.2.md) 및 [G05 표현력](mathematical-expressivity-v0.2.md)에서 authoritative capture→tensor 경로와 generic set inclusion/parameter 비교를 정식화했다. [G03 수치 집계](mathematical-numerical-v0.2.md), [G06 불확실성](mathematical-uncertainty-v0.2.md) 및 [검증 현황](verification-status-v0.2.md)을 추가했다. [G04/G05 유한 대조군](mathematical-comparators-v0.2.md)의 역미분/parameter/compute proxy/optimizer accounting을 검증했다. [실제 neural replay](mathematical-neural-replay-v0.2.md)에서 G03 실제 E/R term과 exact grouped state를 연결했다. 수학 설계를 완결·검토·동결하기 전 M4로 이동하지 않는다. V8 수학 witness 통과는 학습/효용 검증 완료가 아니다. M4의 본격 실험은 세 관문의 충족 이후에 진행한다. M4의 LLM 없는 검증이 성공해도 M5/M6의 신경망·LLM 실익을 보장하지 않는다. M4가 반증되면 복잡한 모델을 덧붙여 실패를 숨기지 않는다.

## 병렬 연구 트랙

[병렬 연구 계획](parallel-research-tracks-v0.1.md): Track A [#14](https://github.com/JDeun/relational-tool-memory/issues/14)는 기존 v0.2 및 검증 기록을 계승하고, Track B [#15](https://github.com/JDeun/relational-tool-memory/issues/15)는 개념 v0.3에 따른 지속적 관계 지식·가설/구조 수정의 독립 정식화를 진행한다. 두 트랙은 #1~#3의 공동 관문 및 #9~#12의 공유 계약을 사용한다. M4 이전 양쪽의 수학적 범위와 공정 비교 가능성을 검토하고 명시적 동결 또는 범위 조정 결정을 기록한다. Git 장기 브랜치 분리나 학습 실행을 의미하지 않는다.

## 현 작업 큐

| 이슈 | 목적 | 상태 |
| --- | --- | --- |
| [#9](https://github.com/JDeun/relational-tool-memory/issues/9) | 근접 선행연구 및 belief revision / decremental aggregation 등 | [AI 기억 비교](prior-art-audit-v0.1.md), [지식 수정/출처/증분 연구](revision-prior-art-v0.1.md); [기능 전이·불확실성](transfer-prior-art-v0.1.md) 추가; 전체 방법/코드 비교 남음 |
| [#10](https://github.com/JDeun/relational-tool-memory/issues/10) | 시간·출처·범위/관측 계약 | [v0.2 계약](evidence-contract-v0.2.md), 제한적 참조 검증 통과; [통합 참조](integrated-memory-v0.1.md)에서 registry·capture·namespace·in-memory 검증; 실제 source/assessment/persistence 남음 |
| [#11](https://github.com/JDeun/relational-tool-memory/issues/11) | 관계 집계·반복 관측·replay 조건 | [v0.2 group delta](relation-revision-v0.2.md), 32 tests/2,000 transitions 통과; [통합 group delta](integrated-memory-v0.1.md) 240 전이 통과; [Node CI 성공](https://github.com/JDeun/relational-tool-memory/actions/runs/46113643278); 규모·정밀도 경계 및 실제 모델 남음 |
| [#12](https://github.com/JDeun/relational-tool-memory/issues/12) | 불확실성·기능 전이·목표와 정책 분리 | [기능 전이 계약 v0.1](functional-transfer-v0.1.md), 47개 합성 fixture 통과; [통합 참조](integrated-memory-v0.1.md)에서 다행동/다목표 순위 반전 검증; 실제 generator, split, preregistration 남음 |
| [#13](https://github.com/JDeun/relational-tool-memory/issues/13) | 양쪽 트랙의 LLM 없는 최소 반증 실험 사전 등록 | M1~M3 종료 관문 대기 |
| [#14](https://github.com/JDeun/relational-tool-memory/issues/14) | Track A: query-conditioned 관계 메모리 | 기존 v0.2 검증 지속 |
| [#15](https://github.com/JDeun/relational-tool-memory/issues/15) | Track B: 지속적 관계 지식, 가설·구조 수정 | [병렬 탐색](parallel-mathematical-pilot-v0.5.md) 중; explicit predictive structure 및 projected replay 후보, 최종 설계 미동결 |

이슈는 종료 증거가 있는 경우에만 닫는다. 각 결과 문서/커밋/PR을 추적 이슈에 링크한다. 실패한 가설, 범위 축소, 비교군 교체는 [결정 기록](../research-history/decision-log.md)에 보존한다.

## 연구 근거의 계층

원문 전사본(불변 보존) → 사고 리니지 → 개념 기준선 → 논리 계약 → 수식 후보 → 사전 실험 계획 → 측정 증거 → 연구 주장. 새 결정을 과거 발언에 소급하지 않는다. 구현을 시작할 때는 입력/출력과 불변조건, test와 출처를 먼저 기록한다.


병렬 탐색 001의 [결과](parallel-mathematical-pilot-v0.1.md) 및 [실험 등록부](../research-history/parallel-experiment-register.md)를 추가했다. #14의 memory bypass/embedding collapse 반례, #15의 fixed explicit state 및 fixed hypothesis witness의 한계를 보존한다. 다음은 A G06/freeze 및 B의 표현/구조 갱신 정식화다. M4 차단 유지.


[병렬 탐색 002](parallel-mathematical-pilot-v0.2.md)에서 A의 paired NLL/margin 후보 및 E-only/zero-gradient 반례, B의 finite grammar 상태 전이와 실제 commit-clock validity 수정 계약을 검사했다. 다음은 G06 gate/frozen artifact, B score-to-prediction 및 dependence/representation 설계. 기존 종료 관문 유지.


[병렬 탐색 003](parallel-mathematical-pilot-v0.3.md)에서 G06 actual A/B read/gate와 제한적 G01 freeze, B의 historical proposal lineage 위험을 확인했다. 다음은 B의 lineage-aware 구조 수정/정보량 및 표현 대안, A의 R-specific 학습 조건과 양쪽 통합 수학 감사. 기존 종료 관문 유지.


[병렬 탐색 004](parallel-mathematical-pilot-v0.4.md)에서 A의 R-specific conditional signal과 일반 E-only 반례, B의 projection policy와 partial suffix replay를 수학적으로 검증했다. B의 정보량/dependence·proposal provenance 및 uncertainty 통합, A의 학습 조건 및 양쪽 최종 수학 감사가 남았다. M4 차단 유지.


[병렬 탐색 005](parallel-mathematical-pilot-v0.5.md)에서 원래 frozen backbone 방향, M6 provisional 후보, 공통 bridge shape/retention/gradient/cache 경계와 P17 정보량 반례를 확인했다. M4 memory-only → M5 neural → M6 actual LLM 순서와 종료 관문을 유지한다. 실제 fitting/LLM 미착수.


[병렬 탐색 006](parallel-mathematical-pilot-v0.6.md)에서 사용자의 model-internal adapter 목표를 명확화하고 B의 latent neural state 후보를 추가했다. A/B는 동일 parameter layout으로 비교 가능한 후보이나 fixed-cohort 제한 및 slot lifecycle/정보량/독립성/학습 효용 검토가 남았다. 최신 backbone은 M6에서 재검토한다. M3 종료 관문 유지.


[병렬 탐색 007](parallel-mathematical-pilot-v0.7.md)에서 P17의 정보량/신뢰도/의존성 구분 및 A/B weighted tensor 후보, B complete-cluster subset read를 검증했다. 실제 dependence discovery·conditional weighting·dynamic structure·full gate/통합 감사가 남았다. M3 종료 관문 유지.


[병렬 탐색 008](parallel-mathematical-pilot-v0.8.md)에서 B-dynamic의 latent slot birth/split/merge/retire, 구조 계보의 projected replay 및 pre-query tensor read를 검증했다. 동일 중심 merge의 prediction change와 mean geometry collision을 확인했다. A/B-static 유지, semantic lifecycle/normalization-matched controls와 actual G06/scope/최종 audit 미완료. M3 유지.

Pilot 009: partial predictive lifecycle guard; 6/6 V8 fixtures, strict merge rejection and loose acceptance, finite-probe limits. See docs/parallel-mathematical-pilot-v0.9.md and research/results/math-parallel-pilot-v0.9.json. Probe admission and projected lifecycle integration pending; M3 unfrozen, no fitting.

Pilot 010: local formation/compression/revision and sharp missing-label gain bounds, 6/6 constructed distribution fixtures. Pilot 009 CI success. See docs/parallel-mathematical-pilot-v0.10.md. Actual neural integration and authoritative scope/probes pending; M3 unfrozen.

## 탐색 011 이후의 다음 M3 설계

[탐색 011](parallel-mathematical-pilot-v0.11.md)은 dependency risk와 보존 의무를 분리하고, 실제 A/B 예측 변화의 유한 상한 및 corrected-cohort 단일 구조 제안을 연결했다. local 20/20. 선택 판정과 실제 persistent state 적용은 아직 별개다.

다음 설계는 **수락된 partition의 publication과 이후 correction/replay 계약**이다. parent publication, 허용 split/merge 연산, 단조 slot identity, evidence/probe/label dependency 및 선택 이력을 함께 명시해야 한다. local membership validity를 lifecycle reachability와 혼동하지 않는다. 이어서 동일 probe의 반복·적응적 선택과 simultaneous uncertainty 조건을 통합하고, 정보·state·compute/훈련 예산 대조 및 P01–P23/선행연구 감사를 마친다. 모든 작업은 M3 내부이며 M4 dataset generation과 fitting은 기존 관문을 따른다.

## 탐색 012 이후의 다음 M3 설계

[단일 병합 게시 계약](m3-exit-gate.md#탐색-012의-관문-기여--단일-병합-게시)에서 두 부모 슬롯과 새 ID의 계보를 연결하고, 같은 근거와 평가 label이 유지될 때에만 이후 질의에서 후보를 사용했다. 원시 관측 또는 판정에 쓴 label이 정정되면 이후 질의에서 해당 게시의 사용을 중단한다. [고정 검증 4/4](../research/results/math-parallel-pilot-v0.12.json)와 [독립 Node CI](https://github.com/JDeun/relational-tool-memory/actions/runs/47831455397)를 확인했다.

다음 검토에서는 선택 판정과 당시 버전을 포함하는 게시 레코드의 저장·복구, 그리고 반복 선택의 평가 경계를 연결한다. 반복 선택에서는 후보가 보지 않은 그룹으로 최종 판정을 내리거나, 탐색에서 다시 사용할 고정 검증 집합에 대해 후보 집합과 동시 오류 허용량을 미리 정의해야 한다. 현재 참조에는 두 방식의 실험 프로토콜이 동결되지 않았다.

## 탐색 013 이후의 다음 M3 설계

[저장·복구 계약](parallel-mathematical-pilot-v0.13.md)과 [로컬 결과 12/12](../research/results/math-parallel-pilot-v0.13.json)는 버전과 원본 로그의 전체 prefix를 묶은 단일 병합이 별도 프로세스에서도 동일한 예측을 재생함을 확인했다. [autoresearch 등록 방식](../research-history/autoresearch-program.md)을 따라 기준선과 검증 조건을 먼저 고정했다.

다음 검토는 독립 그룹의 근거와 탐색용·최종 평가용 label 접근 경계를 명시하고, 반복 후보에 적용할 통계 계약을 검증한다. 원본 로그의 물리적 복구와 M1–M3의 전체 범위 동결도 남아 있다.

## 탐색 014 이후의 다음 M3 설계

[holdout 계약](parallel-mathematical-pilot-v0.14.md)의 고정 후보 집합과 그룹 단위 동시 하한을 검증했다. [결과 7/7](../research/results/math-parallel-pilot-v0.14.json). 탐색 label과 최종 평가 label을 독립 그룹으로 분리하고, 고정 가족의 결과는 한 번에 평가한다.

최종 동결을 위해 원본 로그 저장·복구와 평가 접근 이력을 물리적으로 연결하고, 허용 연산과 실제 독립 그룹 도출을 감사한다. 이어 M1 근접 선행연구, M2 추적성, M3의 수치·대조군·예산 조건을 통합 판정한다.

## 탐색 015 이후의 다음 M3 설계

[사건·평가 기록 계약](parallel-mathematical-pilot-v0.15.md)에서 신뢰된 원본 log와 단일 writer의 저장·재생, 게시 예측 동등성, holdout 공개 이력을 연결했다. [결과 6/6](../research/results/math-parallel-pilot-v0.15.json). 외부 출처 인증, 배포 환경의 원자성, 평가 모집단과 그룹 독립성은 실제 경계를 별도로 동결해야 한다.

[통합 설계 및 검증 판정](design-integration-review-v0.1.md)에 두 트랙과 공통 물리 계약, 근접 선행연구 대조 및 종료까지 남은 항목을 연결했다.
