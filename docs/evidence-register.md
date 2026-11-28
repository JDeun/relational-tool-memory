# 근거·검토 범위 등록부

기준일: 2026-11-28 (Asia/Seoul). 문서의 과거 기록, 현재 해석, 새로운 설계 제안을 구분하기 위한 목록이다.

## 1. RTM 대화 근거

**갱신:** 지정된 시작부터 마지막 응답까지 복원한 38개 원문 메시지(S6)가 최우선 근거이다. 아래 S1~S5는 복원 전 역사적 확인 범위다.

| ID | 자료 | 확인 범위 | 한계 |
| --- | --- | --- | --- |
| S6 | [복원 대화 T01~T38](../research-history/transcripts/2026-11-28-rtm.md) 및 [출처 등록부](../research-history/source-manifest.md) | 17 사용자 질문, 17 최종 응답, 4 진행 메시지, 시각·ID, 정확한 지정 구간 | 앞선 대화/다른 분기 전체는 미확인. 공개 사본은 표시용 표지 변환. 문헌 사실 검증과 별개 |


| ID | 자료 | 확인 범위 | 한계 |
| --- | --- | --- | --- |
| S1 | 사용자 제공 `붙여넣은 텍스트(1).txt` | 전체 177행, 19,547 bytes. 개념 아키텍처, V0, 근거 제외 재계산, 대조군 요구 | 마지막 어시스턴트 응답. 전체 대화록이나 사용자 원문 아님. 그림에 복사된 CSS 혼입 |
| S2 | 현재 사용자 요청 및 현재 문맥의 RTM 대화 발췌 | 개념 동결·사고 리니지·RL·ToolMaster 분석 요청, 관측 기반 가설 수정 질문 | 초기 대화의 전체 발언·시각·순서를 확정 못 함 |
| S3 | 저장소 초기 문서 [concept-freeze-v0.1.md](concept-freeze-v0.1.md), 최초 커밋 `63b961ed56857f2fe25ba7106e36c17e81da3379` | 기존에 공개된 초기 발상 재구성 | 외부 저장소 중심으로 최종 어댑터 제안을 누락. 원문보다 낮은 근거 수준 |
| S4 | 이전 대화 검색 결과 | 일부 초기 구상과 당시 어시스턴트 평가의 요약 | 관련 없는 프로젝트 혼입과 원문 부족. 정확한 시간·직접 인용·발상 귀속에 사용하지 않음 |
| S5 | 사용자가 지정한 [이관 시작 메시지](thought-lineage.md#이관-범위) | 모델 아키텍처 및 MoE에 대한 질문의 문구 | 원본 대화에서의 위치, 후속 메시지와 순서 확인 대기 |

기존에는 S1로 마지막 개념설계 응답(T34)의 연구 내용을 요약했다. S6에서 S5부터 실제 세션의 마지막 응답(T38)까지 원문을 확보하고 대조했다. 도식 연결·후보 수식·실험 임계값은 문서 작성 과정에서 추가한 설계 제안이다.

## 2. 선행연구

[당시 대화의 문헌 언급](../research-history/prior-art-lineage.md)을 별도로 보존했다. H-EPM, KATE, BASM, Pan CLS, Nested Learning, Engram Adapter, causal affordance 등에는 이번 문서 감사에서 새로 확인한 원문/코드 검증이 없다. 아래 목록은 기존 후속 검토의 실제 접근 범위이며 모든 관련 연구를 포괄하지 않는다.

| ID | 출처 | 이번에 확인한 수준 | 결론에 사용하는 범위 |
| --- | --- | --- | --- |
| P1 | [ToolMaster v1](https://arxiv.org/html/2601.12762v1), Gao 외, 2026 | 방법 §3, 실험 §4–5, Table 1–4, 부록 효율 분석 및 사례 관련 부분 | trial/SFT/GRPO, 실험값과 비용 한계. 독립 재현 아님 |
| P2 | [ToolMem v1](https://arxiv.org/html/2510.06664v1), Xiao 외, 2025 | §2 전체, 성능 예측/선택 평가 구성 | 지속 도구 능력 기억, 검색 기반 추가/수정/삭제/병합 |
| P3 | [ExpeL v3](https://arxiv.org/html/2308.10144v3), Zhao 외 | §4.2와 관련 설명 | 경험 검색+성공/실패 통찰, 통찰 수정 연산 |
| P4 | [Reflexion v4](https://arxiv.org/html/2303.11366v4), Shinn 외 | §3의 반성·기억·반복 과정 | 가중치 갱신 없는 언어적 피드백 적응 |
| P5 | [RL² PDF](https://arxiv.org/pdf/1611.02779), Duan 외, 2016 | 초록 및 초반 방법 설명 | activation state에 의한 빠른 적응 |
| P6 | [PEARL PDF](https://proceedings.mlr.press/v97/rakelly19a/rakelly19a.pdf), Rakelly 외, 2019 | 초반 방법·context/정책 분리 설명 | 확률적 경험 context와 meta-RL |
| P7 | [Titans v1](https://arxiv.org/html/2501.00663v1), Behrouz 외 | §3의 갱신식·기억 목적과 §4 결합 개요 | 내부 기억 결합 및 test-time 기억 학습 |
| P8 | [Dreamer](https://arxiv.org/abs/1912.01603), Hafner 외 | 초록 | world model+정책 학습의 비교 계열. 세부 감사 유보 |
| P9 | [Dyna 서지·초록](https://mlanthology.org/icml/1990/sutton1990icml-integrated/), Sutton, 1990 | 초록. 원본 PDF 접근 실패 | 큰 구조의 선행성. 세부 결과 비교 유보 |
| P10 | [OWL-S](https://www.w3.org/submissions/OWL-S/), 2004 | 원문 초반과 구조 설명 | 정적 서비스 의미 표현. W3C Member Submission |
| P11 | [ToolAtlas](https://arxiv.org/abs/2607.11126), Fang 외, 2026 | arXiv 검색에서 제공한 초록만. 본문 접근 실패 | 지속 관계 기억과 전이의 중복 후보. 세부 신규성 판정 금지 |
| P12 | [Rethinking Tool Graph Memory](https://arxiv.org/abs/2610.21571), Hwang 외, 2026 및 [저자 연구실 설명](https://galsang.github.io/hyu-nlp-publications/papers/tool-graph-memory.html) | 초록과 저자 설명. 논문 본문 접근 실패 | 비용 통제·텍스트 통찰 대조군의 필요성 |

P11의 [연결 저장소](https://github.com/PuppyKnightUniversity/ToolAtlas)는 이번 조회에서 404였다. 코드 부재나 주장의 허위라고 해석하지 않는다. P11·P12의 방법 전체를 읽었다고 주장하지 않는다.

초기 v0.1의 WoT·SAP tool KG·HyperAgent·상용 도구 검색 및 AGM·Bayesian/causal 계열은 이번 작업에서 구체 방법을 검증하지 않았다. 기존 문서에 이름이 있다는 사실만으로 검증된 관련 연구 분석에 포함하지 않는다.

## 3. ToolMaster 코드 고정점

저장소: [NEUIR/ToolMaster](https://github.com/NEUIR/ToolMaster/tree/3bd49c8290a1a139b1a12371826f2911afa422e0), 확인 SHA: `3bd49c8290a1a139b1a12371826f2911afa422e0`.

읽은 범위:

- README.md
- src/sft/conduct_sft_data_new.py
- src/sft/filter_sft_data.py
- src/eval/infer_stb.py
- src/verifiers/examples/toolbench_train.py
- src/verifiers/envs/toolbench_env.py
- src/verifiers/rubrics/toolbench_rubric.py
- 재귀 파일 목록

코드 실행, 의존성 설치, 42MB SFT 데이터 전수 조사, 공개 체크포인트 검증, 학습/평가 재현은 수행하지 않았다. 일부 파일의 정적 관찰을 저장소의 모든 가능한 동작에 대한 부재 증명으로 쓰지 않는다.

## 4. 새로 작성한 내용의 지위

v0.2의 과거 개념 요약은 S1을 우선했다. 현재 [v0.3](concept-freeze-v0.3.md)은 S6을 우선한다. T30/T32/T38의 설계 원칙과 T34의 V0는 당시 어시스턴트 제안이며, 사용자 발상은 T04/T14/T16/T21/T23/T27/T31 등에 직접 연결한다. 논리·수학 초안의 사건 계약, 고정 관계 슬롯, 가산 집계, 텐서 차원 관계, 결합식, 손실식, 정정 평가와 실용 임계값은 이번에 만든 설계 후보다. 출처가 있는 과거 발언처럼 서술하지 않는다.

문헌의 성능 수치는 저자 보고이며 RTM의 측정 결과가 아니다. 모든 ‘개선할 수 있다’는 문장은 별도 실험 전에는 가설이다.

## 5. 후속 M1 1차 감사 (2026-11-28)

[선행연구 감사 v0.1](prior-art-audit-v0.1.md)가 다음 접근 수준을 추가한다. 이전 P11/P12 및 다른 문헌의 접근 실패 기록은 당시 상태로 유지하되 ToolAtlas는 이후 HTML 접근에 성공했다.

| ID | 출처 | 확인 범위 및 한계 |
| --- | --- | --- |
| P11+ | [ToolAtlas v1](https://arxiv.org/html/2607.11126v1) | §3.1~3.3 trace/capability/strategy, probe 및 traversal 확인. 연결 GitHub 재조회 404. 실행/재현 없음 |
| P13 | [Engram v1](https://arxiv.org/html/2601.07372v1) | §2.1~2.4 및 식 1~5, [데모 코드 고정 SHA](https://github.com/deepseek-ai/Engram/tree/fb7f84a21f91223715394a33a1dc24bbfb7f788e) 정적 확인 |
| P14 | [KATE v1](https://arxiv.org/html/2606.10875v1), [ACL](https://aclanthology.org/2026.findings-acl.710/) | §3.1.2/3.2.1, 식 3~5, 공식 초록 및 [코드 고정 SHA](https://github.com/hypasd-art/KATE/tree/7e9e184313980bf5346e63887c0f861f7ac9c4bc). 실행 없음 |
| P15 | [Engram Adapter](https://aclanthology.org/2026.findings-emnlp.200/) | 공식 검색 초록; 본문 직접 접근 실패 |
| P16 | [H-EPM](https://proceedings.mlr.press/v306/li26bn.html) | 공식 검색 초록; 본문 직접 접근 실패 |
| P17 | [Nested Learning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4309616aaed8e848009bc4a7ef73b493-Abstract-Conference.html) | NeurIPS/arXiv 초록; HTML 방법 직접 접근 실패 |
| P18 | [Pan CLS reviewed preprint v1](https://elifesciences.org/reviewed-preprints/112891v1) | 검색 결과에 노출된 Methods의 masked LoRA, consolidation, 평가 일부; 원문 직접 접근 실패. 전체 방법 감사 전 |

이 기록에서 문헌의 P-ID는 v0.3의 설계 원칙 P01~P23과 다른 식별 체계다. 독립 재현이나 신규성 검증 완료를 주장하지 않는다.

## 6. 지식 수정 및 evidence contract 후속 감사 (2026-11-28)

[지식 수정·출처·증분 계산 선행연구](revision-prior-art-v0.1.md)에 TMS, ATMS, AGM, IVM, provenance semirings/aggregate provenance, differential dataflow, DBSP, bitemporal, SISA, SCM과 Deep Sets의 공식 초록/기관 자료 및 확인 범위를 기록했다. 전체 원문·코드 감사 또는 재현이 아니다. [evidence contract](evidence-contract-v0.2.md)·[relation revision](relation-revision-v0.2.md)은 새 후속 후보이며 원 대화의 확정 방법으로 소급하지 않는다. [참조 검증 결과](../research/results/evidence-contract-v0.2.json)는 합성 벡터의 V8 테스트에 한정한 직접 실행 증거다. 학습/실험 성능이나 기존 연구 대비 이득은 보고하지 않는다.

## 7. 기능 전이 및 불확실성 계약 (2026-11-28)

[추가 선행연구](transfer-prior-art-v0.1.md)는 Montesano et al. affordances, Ben-David et al. domain adaptation, Barreto et al. successor features, Guo et al. calibration, Geifman/El-Yaniv selective classification의 공식 초록/기관 서지/검색 원고 일부 확인 범위만 사용한다. 전체 방법·구현·재현은 확인하지 않았다. [기능 전이 v0.1](functional-transfer-v0.1.md)의 descriptor whitelist, prior smoothing, gate, split guard 및 utility 분리는 후속 설계 후보. [47개 테스트 기록](../research/results/outcome-transfer-v0.1.json)은 합성 입력의 V8 단위 검증에 한정하며 Node CI·기존 event replay 통합·실제 전이/보정/예측 성능은 검증 전이다.

## 8. 통합 reference 계약 (2026-11-28)

[통합 메모리 v0.1](integrated-memory-v0.1.md), [실행 결과](../research/results/integrated-memory-v0.1.json). 기존 evidence/outcome의 실제 함수 본체를 가져와 V8에서 재실행, 통합 28 fixture 및 별도 API 4 fixture 통과; 240 전이에서 delta-vs-full 확률 최대 절대 오차 1.1102230246251565e-16. Node ESM/CI의 독립 실행은 기록 작성 시 미확인. 합성 계약 검증이며 신경망·학습·실제 전이/보정·인과 추론 또는 비용 개선의 증거가 아니다.

독립 실행 후속 확인: [Actions run 46113643278](https://github.com/JDeun/relational-tool-memory/actions/runs/46113643278), commit `16f595ff7f2c4cf736f6af836af2365d5fc35965`의 job 140882484166에서 Node 22 setup 및 네 검증 step이 모두 success. 위 미확인 상태는 최초 V8 기록의 시점을 의미한다. 원본 결과 JSON은 유지한다.

## 9. 수학 명세 및 직접 검증 후속 (2026-11-28)

[수학 v0.2](mathematical-design-v0.2.md), [수학 검증](mathematical-verification-v0.2.md), [M3 종료 관문](m3-exit-gate.md)은 기존 후보에 대한 후속 수학 정식화다. [유리수·축소 미분 결과](../research/results/math-contract-v0.2.json): 13/13, 81 states, 6,561 exact pairs, 1,215 probability cases, 136 gradient checks. [전체 차원 방향 미분 결과](../research/results/math-full-shape-v0.2.json): 7/7, 19,002 parameters, 13 directional checks. V8 직접 실행, Node CI 후속 확인. 이 수학 검증은 모델 학습/신규성/실제 성능 또는 모든 P01~P23 달성의 증거가 아니다.


## 독립 Node CI 확인

[GitHub Actions run 46114719611](https://github.com/JDeun/relational-tool-memory/actions/runs/46114719611), commit `b7963378973f1f789e26074d1ad5cbfcba46ca03`, job `140885838584`: completed/success. Node 22 setup 및 기존 4개 참조/통합 검증 step, Exact arithmetic and mathematical witnesses, Full-dimensional mathematical and gradient checks가 모두 completed/success임을 실제 job metadata로 확인했다. 최초 V8 JSON은 역사적 실행 기록으로 보존한다. 동일 코드의 독립 실행 확인이며 full-coordinate gradient, optimizer/수치 안정성 감사, 외부 수학 리뷰 또는 학습 성능 증거가 아니다. M3는 여전히 미종료다.

## 10. M3 역미분·수치 최적화 검증 후속 (2026-11-28)

[수학 최적화 보충 명세](mathematical-optimization-v0.2.md), [결과 JSON](../research/results/math-backward-v0.2.json): 19,002 parameter × 3 fixture = 57,006 gradient 좌표를 independent vector VJP와 pinned scalar reverse tape로 대조, 최대 절대 차이 5.551115123125783e-17. 선택 좌표 finite-difference 24, 방향 13, saturation derivative 및 projected optimizer 14/14 test groups V8 직접 통과. 역사적 forward-dual의 포화 도함수 손실을 반례로 기록하고 안정적 수식을 적용했다. 독립 Node CI 및 전체 수치·데이터·선행연구 감사 남음. 학습, held-out 효용, M3 종료 또는 신규성 검증 아님.

독립 실행 후속 확인: [Actions run 46115277882](https://github.com/JDeun/relational-tool-memory/actions/runs/46115277882), commit `f17a8e38c0edf068016453fea4be5896905ce5be`, job `140887591470`에서 Node 22 setup 및 7개 검증 step이 모두 completed/success. [CI 확인 기록](../research/results/math-backward-v0.2-ci.json). 최초 V8 JSON과 그 시점의 미확인 표기는 보존한다. M3 미종료.

## 11. G01/G05 정보집합 및 관계 표현력 수학 감사 (2026-11-28)

[admission](mathematical-admission-v0.2.md)과 [expressivity](mathematical-expressivity-v0.2.md), [결과 JSON](../research/results/math-admission-v0.2.json). 실제 기존 evidence replay와 vector-forward를 V8에서 연결: 16/16 tests, 15 binary pair cases, 12 full-shape hierarchical pooling oracle cases, 최대 차이 3.3306690738754696e-16. 최초 실패 fixture 및 보완 이력 보존. broad admission/immutable capture/label cutoff를 검증했으며 unrestricted query-conditioned group set pooling으로의 포함을 구성적으로 보였다. 구체 generic comparator의 parameter formula는 검사했으나 compute·실제 학습·전이 우위·신규성은 미검증. Node CI 및 남은 M3 gate 검토 필요.


## 독립 Node CI 후속 확인

[GitHub Actions run 46116019172](https://github.com/JDeun/relational-tool-memory/actions/runs/46116019172), 검증 대상 commit `16417d79875dbb4406706e4913263b26b0afa266`, job `140889935121`: completed/success. 기존 7개 검증 step과 신규 Mathematical admission and relational expressivity가 모두 success임을 job metadata로 확인했다. [CI 기록](../research/results/math-admission-v0.2-ci.json). 최초 V8 실행 JSON은 유지한다. 이는 같은 수학 witness의 독립 실행 성공이며 실제 source authenticity, 학습·효용·신규성 또는 M3 전체 완료 증거가 아니다.

## 12. G03/G06 수학 후속 (2026-11-28)

[결측·위험](mathematical-uncertainty-v0.2.md), [수치 집계](mathematical-numerical-v0.2.md), [검증 현황](verification-status-v0.2.md). Manski(2005), Hoeffding(1963), Higham(1993), Neal(2015)의 공식 초록/검색 요약에서 관련 표준 방법의 선행성을 확인했다. 전체 알고리즘 재현 아님. [uncertainty result](../research/results/math-uncertainty-v0.2.json) 10/10, 125 label completions/80 finite multinomial settings; [numerical result](../research/results/math-numerical-v0.2.json) 9/9, 600 exact-dyadic transitions/3 full-shape states, 실제 V8 실행. 통계 bound는 fixed independent group sampling 및 frozen grid의 조건부 수학 계약. 집계 정확성은 rounded terms에 한정. 실제 calibration, source authenticity, neural cache, 학습·효용·신규성 또는 M3 전체 완료를 입증하지 않는다. Node CI 후속 확인.


## 독립 Node CI 후속 확인

[GitHub Actions run 46116589445](https://github.com/JDeun/relational-tool-memory/actions/runs/46116589445), 검증 대상 commit `76a2671719df9833f8ea902bf168528b72932b9d`, job `140891693244`: completed/success. 기존 8개 및 신규 Group estimands and uncertainty bounds, Exact dyadic aggregation and numerical replay를 포함한 전체 10개 검증 step이 success임을 job metadata로 확인했다. [CI 기록](../research/results/math-uncertainty-numerical-v0.2-ci.json). 최초 V8 결과 JSON은 보존한다. 학습·실제 calibration/효용·전체 수치 정합성·M3 완료의 증거는 아니다.

## 13. G04/G05 유한 대조군·계산 예산 후속 (2026-11-28)

[유한 대조군](mathematical-comparators-v0.2.md), [실행 결과](../research/results/math-comparators-v0.2.json). 9개 model layout 전체 151,884 gradient 좌표, 78 finite differences, generic pooling 직접 합산 2 cases, shape planner 대조 21 cases, 12/12 fixture groups V8 통과. 동일 active parameter count가 동일 compute가 아님을 구조적으로 명시하고 rejected line-search trial을 포함하는 capped evaluation을 검증했다. 기존 ER 함수는 export만 확장했다. 최초 fixture failure 기록 보존. 실제 CPU/GPU 비용, 학습·효용·calibration 및 신규성 증거가 아니며 frozen artifact와 G03/G06 통합 등 남은 M3 gate가 있다. Node CI 후속 확인.


대조군 독립 CI: [run 46117542430](https://github.com/JDeun/relational-tool-memory/actions/runs/46117542430), 11/11 verification steps success. [CI record](../research/results/math-comparators-v0.2-ci.json).

## 14. G03 실제 neural replay 연결 (2026-11-28)

[수학 계약](mathematical-neural-replay-v0.2.md), [실행 결과](../research/results/math-neural-replay-v0.2.json). 실제 historical E/R forward의 rounded terms를 authoritative Ledger view와 exact grouped integer accumulation에 연결했다. 7/7 V8; 43 full inference and 52,503 exact coordinate comparisons, 24 seeded correction transitions. Cached/full replay의 숫자 상태 및 probability 일치, ordinary inference와 probability 최대 차이 5.55e-17, 기존 일반 inference 회귀 오차 0. 실제 inference-only audit이며 기존 train/AD 유지. Full view/term scan 및 oracle 검사를 매번 수행하므로 production cache speed, 전체 numerical accuracy, semantic recovery, 학습 효용/신규성을 주장하지 않는다. Node CI 후속 확인; M3 미종료.


## 독립 Node CI 후속 확인

[GitHub Actions run 46120756466](https://github.com/JDeun/relational-tool-memory/actions/runs/46120756466), 검증 대상 commit `910cbca65b3dfcca0144d631ce9c877cad11efc0`, job `140904509733`: completed/success. 기존 11개 및 신규 Actual neural contribution and exact replay를 포함한 12개 검증 step 모두 성공. [CI 기록](../research/results/math-neural-replay-v0.2-ci.json). 최초 standalone 실패와 V8 재검증 기록은 별도 보존했다. 이 확인은 동일 구현의 독립 Node 22 실행 성공이며 M3 전체 완료, model fitting, semantic recovery 또는 cache acceleration의 증거가 아니다.

## 15. 병렬 연구 결정 (2026-11-28)

[Track A/B 공통 계획](parallel-research-tracks-v0.1.md)은 후속 사용자 방향을 연구 관리에 반영한 기록이다. A의 기준은 commit `5b44c7040fc6e22e3e48a4c763f8c789beaf4567` 및 기존 검증 결과이며 B의 목표 출처는 concept v0.3 및 thought-lineage. B의 상태 갱신 인터페이스는 이번 제안이며 원문에 확정된 알고리즘이 아니다. 새 수치 증거·학습·효용 결과는 없으며 M1~M3의 종료 요구를 유지한다.

## 16. 병렬 수학 탐색 001 (2026-11-28)

[방법](parallel-mathematical-pilot-v0.1.md), [등록부](../research-history/parallel-experiment-register.md), [V8 결과](../research/results/math-parallel-pilot-v0.1.json). 7/7 fixed fixture tests. 실제 A forward의 W_o=0과 embedding collapse 반례; B1 pre-query persistent bank / 16 actual statistical comparator comparisons / 6 snapshot transitions, B2 fixed score 재평가 및 동일 5 observations의 paired correction. B1 statistical equivalence를 독립 신규성으로 주장하지 않는다. fixed hypothesis score는 인과 posterior가 아니며 B의 구조 발견 미완료. 실제 fit/held-out 평가 없음. Node CI 후속 확인. 최초 adapter 오류 보존.


## 독립 Node CI 확인

[GitHub Actions run 46121968750](https://github.com/JDeun/relational-tool-memory/actions/runs/46121968750), commit `c59fb965ebcfc85ab466b9de3864adec748ab9b6`, job `140908230193`: completed/success. 기존 12개 및 신규 Parallel A and B mathematical pilot를 포함한 13개 검증 step 모두 success. [CI record](../research/results/math-parallel-pilot-v0.1-ci.json). 최초 V8 실행 결과를 보존한다. 이는 fixed mathematical fixture의 독립 실행이며 실제 모델 학습·효용·인과 식별·M3 완료의 증거가 아니다.

## 17. 병렬 수학 탐색 002 (2026-11-28)

[방법](parallel-mathematical-pilot-v0.2.md), [최종 결과](../research/results/math-parallel-pilot-v0.2.json), [초기 실패](../research/results/math-parallel-pilot-v0.2-initial.json). 11/11 V8, 12 finite difference coordinates (max 3.51e-11), 6 ordered structure states. A의 T21 paired loss 및 E-only/joint-zero counterexamples, B의 T22 finite grammar state revision과 commit-clock expiry. Initial unpublished cutoff test failure와 EXIT threshold 변경을 명시. 일반적인 학습/인과/구조 발견/효용 보장 아님. Node CI 후속 확인.


## 독립 Node CI 확인

[GitHub Actions run 46122733542](https://github.com/JDeun/relational-tool-memory/actions/runs/46122733542), commit `554f93c19032d395bac5891d472ce2b94305d28d`, job `140910549159`: completed/success. 기존 13개 및 신규 Parallel memory-dependence and structure revision pilot를 포함한 14개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.2-ci.json). 최초 실패 및 수정 전후 V8 결과를 보존한다. 실제 학습, 인과 발견, 효용 또는 M3 완료의 증거가 아니다.

## 18. 병렬 수학 탐색 003 (2026-11-28)

[방법](parallel-mathematical-pilot-v0.3.md), [결과](../research/results/math-parallel-pilot-v0.3.json). V8 10/10. Actual A prediction max confidence .97234인데 missing-only evidence는 reject. B finite grammar mixture: agreement JS=0, disagreement JS=.3990/TV=.75, compound mixture success=.725. Inadmissible historical structure lineage, expiry/group exclusion, wrong unanimous grammar counterexample. Frozen validation with two groups and one missing target rejects both models; alpha split .025 per model. Conditional bound, not calibration, hidden variable discovery or learning. Node CI 후속 확인; M3 미종료.


## 독립 Node CI 확인

[GitHub Actions run 46123421045](https://github.com/JDeun/relational-tool-memory/actions/runs/46123421045), commit `49f76b202f2f5a3b149bd55a22c9e60f3b143a82`, job `140912636488`: completed/success. 기존 14개 및 신규 Parallel predictive mixture and frozen abstention contracts를 포함한 15개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.3-ci.json). 고정 수학 fixture의 독립 실행 확인이며 실제 fitting, calibration, efficacy, 인과 발견 또는 M3 완료의 증거가 아니다.

## 19. 병렬 수학 탐색 004 (2026-11-28)

[방법](parallel-mathematical-pilot-v0.4.md), [초기 실패](../research/results/math-parallel-pilot-v0.4-initial.json), [최종 결과](../research/results/math-parallel-pilot-v0.4.json). V8 8/8. Actual A: E collision max diff=0, R diff=.0028698983, ablated margin=0; richer E-only can distinguish, margin=1.8264. B: current-revision projected path and cached unchanged prefix/full suffix oracle agree, correction reuses 1/4 states, recomputes 3, structural admission restored, old publication unchanged. Initial constructor fixture failures preserved; no assertion of efficacy, actual compute gains, complete dependency removal or fitting. Node CI 후속 확인.


## 독립 Node CI 확인

[GitHub Actions run 46123886297](https://github.com/JDeun/relational-tool-memory/actions/runs/46123886297), commit `03ddb8e37df65084f69ef01cba7367be67d02278`, job `140914058809`: completed/success. 기존 15개 및 신규 Parallel relation specificity and projected structure repair를 포함한 16개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.4-ci.json). 최초 실패 결과를 보존한다. 고정 수학 fixture의 독립 실행 확인이며 실제 학습, 성능 우위, 전체 계보 제거, cache 가속 또는 M3 완료의 증거는 아니다.

## 20. 병렬 수학 탐색 005 (2026-11-28)

[방법 및 공식 모델/문헌 출처](parallel-mathematical-pilot-v0.5.md), [결과](../research/results/math-parallel-pilot-v0.5.json). 9/9 V8, 80 selected derivative checks (max 1.814e-11), 40 KL bound cases. Actual A/B fixture memory read + toy frozen suffix/causal recurrence. A width-parameter formula, disabled bypass, active memory retention counterexample, stale cache and same-epoch content mismatch, conditional information vs surprisal. No pretrained LLM loaded, no training/efficacy/M6. Qwen/SmolLM model card/config checked; checkpoint freeze later. Node CI follow-up.


## 독립 Node CI 확인

[GitHub Actions run 46124472845](https://github.com/JDeun/relational-tool-memory/actions/runs/46124472845), commit `dfabfae90d9be4f31d7ae4e50686fb42cbcda520`, job `140915903216`: completed/success. 기존 16개 및 신규 Parallel frozen-backbone bridge and information witnesses를 포함한 17개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.5-ci.json). 수학 fixture의 독립 실행 확인이며 실제 checkpoint 로딩, LLM 학습, 성능 우위, 전체 P17 해결 또는 M3 완료의 증거는 아니다.

## 21. 병렬 수학 탐색 006 (2026-11-28)

[방법·공식 모델 출처](parallel-mathematical-pilot-v0.6.md), [실행 결과](../research/results/math-parallel-pilot-v0.6.json). V8 8/8. New B actual differentiable latent writer/read with same A parameter layout 19,002; persistent 36×33 state; 6 full-replay states/7,128 coordinates, read discrepancy 0; 12 selected derivative coordinates max 2.5144e-11, 4 directions max 2.2744e-11. Fixed cohort rejects arbitrary differing common view; slot permutation and compressed deletion counterexamples, group split changes mass. Qwen4 official release checked, no small accessible Qwen4-Base verified. No model fitting, real LLM, dynamic structure discovery or efficiency claim. Node CI follow-up; M3 not frozen.


## 독립 Node CI 확인

[GitHub Actions run 46125194040](https://github.com/JDeun/relational-tool-memory/actions/runs/46125194040), commit `fed156da5effe54b3e288a5d9db247c8832f4784`, job `140918136458`: completed/success. 기존 17개 및 신규 Parallel model-internal persistent neural memory를 포함한 18개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.6-ci.json). 수학 fixture의 독립 실행 확인이며 실제 LLM 로딩, fitting, 동적 구조 발견, 효용, runtime 비용 우위 또는 M3 완료의 증거는 아니다.

## 22. 병렬 수학 탐색 007 (2026-11-28)

[방법](parallel-mathematical-pilot-v0.7.md), [초기 10/10](../research/results/math-parallel-pilot-v0.7-initial.json), [최종 결과](../research/results/math-parallel-pilot-v0.7.json). 13/13 V8. Duplicate conditional I=0, conditionally independent toy sensor conditional I=.1463105; fixed source predictive JS vs surprise. A/B declared cluster weights and separate reliability/importance, baseline regression 1.73e-18, 24 FD max 1.65e-11. B 6 publication/7,128 coordinates equal, safe full cluster subset / partial reject, fresh direct read/state max diff 3.47e-18. Heterogeneous partial duplication and weighted missingness hide raw missing counterexamples. Source independence/true reliability/actual efficacy not established. Node CI follow-up. M3 not frozen.


## 독립 Node CI 확인

[GitHub Actions run 46126097943](https://github.com/JDeun/relational-tool-memory/actions/runs/46126097943), commit `0eaed77f8daa789e68f9c8f958b950aa5dcefee6`, job `140920931101`: completed/success. 기존 18개 및 신규 Parallel information weighting and dependence-cluster neural memory를 포함한 19개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.7-ci.json). 고정 수학 fixture의 독립 실행 확인이며 실제 독립성 식별, 학습된 정보 가중치, fitting, LLM 실행, 성능 우위 또는 M3 완료의 증거는 아니다.

## 23. 병렬 수학 탐색 008 (2026-11-28)

[방법](parallel-mathematical-pilot-v0.8.md), [첫 7/7](../research/results/math-parallel-pilot-v0.8-initial.json), [통합 실패 5/11](../research/results/math-parallel-pilot-v0.8-integration-failure.json), [최종 13/13](../research/results/math-parallel-pilot-v0.8.json). B-dynamic bounded partition and slot lifecycle, split D 1.281597→0, merge centroid identity, fixed partition 12 FD max 2.24e-11. Actual stored/direct read and four projected publications match; unprojected ordered replay 4 cases, same-cap different arrival partition. Geometry-equal merge changes probability max 2.9878e-5; mean embedding collision. ReferenceError fixed and failure preserved. Strict current full-view admission, 18,687 structurally used parameters; mass-normalization/efficiency and semantic learning not established. Node CI follow-up. M3 not frozen.


## 독립 Node CI 확인

[GitHub Actions run 46127850739](https://github.com/JDeun/relational-tool-memory/actions/runs/46127850739), commit `64dcdd3474c777ee766fb6f788f7ed257703efb0`, job `140926310641`: completed/success. 기존 19개 및 신규 Parallel bounded dynamic neural slot lifecycle and projected replay를 포함한 20개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.8-ci.json). 실제 학습/성능, 의미적 관계 발견, 계산 절감 또는 M3 완료의 증거는 아니다. 통합 실패와 geometric counterexample은 보존한다.

Pilot 009: partial predictive lifecycle guard; 6/6 V8 fixtures, strict merge rejection and loose acceptance, finite-probe limits. See docs/parallel-mathematical-pilot-v0.9.md and research/results/math-parallel-pilot-v0.9.json. Probe admission and projected lifecycle integration pending; M3 unfrozen, no fitting.

Pilot 010: local formation/compression/revision and sharp missing-label gain bounds, 6/6 constructed distribution fixtures. Pilot 009 CI success. See docs/parallel-mathematical-pilot-v0.10.md. Actual neural integration and authoritative scope/probes pending; M3 unfrozen.

## 24. 병렬 수학 탐색 009/010 독립 CI 확인

탐색 009: [run 46128685637](https://github.com/JDeun/relational-tool-memory/actions/runs/46128685637), source commit 54f6ad53e63a2262af76a76e47626ec5a27a864b, job 140928867721, 21 verification steps completed/success. [기록](../research/results/math-parallel-pilot-v0.9-ci.json).

탐색 010: [run 46129193527](https://github.com/JDeun/relational-tool-memory/actions/runs/46129193527), source commit 1fc9bedf7cf669544ca7d5e6c06b4dea7d39a13f, job 140930422221, 22 verification steps completed/success. [기록](../research/results/math-parallel-pilot-v0.10-ci.json). 고정 fixture의 독립 실행이며 efficacy나 M3 종료 근거가 아니다.

## 25. 병렬 수학 탐색 011 (2026-11-28)

[명세 T40–T42](parallel-mathematical-pilot-v0.11.md), [초기 11/16](../research/results/math-parallel-pilot-v0.11-initial.json), [최종 20/20](../research/results/math-parallel-pilot-v0.11.json). Node v24.22.3에서 actual A/B dense influence, cluster normalization, numerical accumulation ordering, memory/head TV bounds 및 ledger-backed 단일 revision trial을 검증했다. 초기 fixture의 reserved-ID 오류를 수정했고 기존 계약을 완화하지 않았다. 독립 검토에서 찾은 revision rename→roundoff 경로도 보수적인 risk에 포함했다.

실제 corrected baseline→2-to-1 merge의 protected TV=0.0001584869912, endpoint bound=0.0002191812765; strict revision 거절. 미관측 label gain interval=[-0.0001322685916,0.0001855019510]. 사전 지정한 loose compression에서는 gain=0.0102423385341로 diagnostic acceptance. 필수 correction과 과거 view는 거절 여부와 무관하게 유지된다. 임계값 보정, 인과·의미 국소성, 미등록 query 보존, candidate의 운영 적용 및 실제 성능을 입증하지 않는다. 독립 source-commit CI는 후속 기록한다.
