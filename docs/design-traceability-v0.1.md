# P01~P23 설계 추적성 — 1차 정적 감사

2026-11-28. 기준: [개념 v0.3](concept-freeze-v0.3.md), [논리 v0.1](logical-design-v0.1.md) (L), [수학 v0.1](mathematical-design-v0.1.md) (M), [평가 v0.1](evaluation-plan-v0.1.md) (E). 기존 개념/원문/수식은 덮어쓰지 않는다. 이 표는 요구사항의 추적과 결함 감사이며 실행 테스트 통과표가 아니다.

표의 상태: 후보=연산/평가 경로가 문서에 있으나 검증 전, 부분=핵심 의미/연산/시험 미충족, 후속=V0에서 의도적으로 제한. 모든 실증은 미착수.

| P | 요구 | 현 설계 근거 | 판정 및 필요한 검증 |
| --- | --- | --- | --- |
| P01 | 기존 LLM 능력 보존 | L§4 Fuse, M§5–6, E§7–8 | 후보. no-memory 경로 항등 검증, 무관한 비어 있지 않은 기억에서 retention/KL 및 성능. LLM 없는 M4로 주장 불가 |
| P02 | 경험/일반화 지식 공존 | L§3–4 Consolidate, M§3–5, E H2 | 후보. E-only/R-only/E+R을 같은 정보·용량·연산으로 비교; 결합 간섭도 측정 |
| P03 | 성공·실패·예외 | L§2/5, M§3–4, E H1 | 후보. 동일 수집 로그의 success-only, 실패 라벨/평가 구분, 반복 그룹에 의한 과대 반영 시험 |
| P04 | 관측·추론·가설 분리 | L§2/6/8, M§5, E§4 | 부분. 불변 raw observation vs 별도 assessment, 이용 가능 시각, 관측 가능한 라벨 계약을 명확히. 가설 write 금지 |
| P05 | 상관과 인과 구별 | L§8, M§4/7, E§4 | 후보(제약). 숨은 원인 두 세계에서 같은 observable 분포이면 식별 불가. attribution/attention을 causal이라고 명명하지 않음 |
| P06 | 새 증거로 수정 | L§4/6–7, M§7, E H4 | 부분. ADD로 가설 변경하는 경우와 CORRECT/RETRACT를 별도 평가. 정확 replay만으로 가설 수정 성공 아님 |
| P07 | 근거 리니지 | L§7, M§2/7, E§6 | 부분. 관계 contributor scope, 경로·인덱스·문맥 의존성, 버전/hash, 재현 테스트 필요. 훈련 unlearning 제외 |
| P08 | 정체성과 기능 분리 | L§4, M§1/3, E§4 | 부분. 이름 제거가 의미/템플릿 누수를 막는 충분조건 아님. 설명 교란/템플릿 family 분리 |
| P09 | 새 도구/상황 전이 | L§4, M§3–4, E H3 | 부분. zero-shot, 기능 재조합, 새 family, 지원 경험 적응을 명시적으로 구분; scope 허용 관계 정의 |
| P10 | 능동 실험 | L§5 공통 정책, E P4–P5 | 후속. V0 고정 로그에는 능동 실험 정책 없음. 추가 정보 요청/실험 선택 및 budget 후속 |
| P11 | 유효 조건 및 시간 | L§2/4/6, M§2–4, E§4 | 부분, 차단 결함. query 시점별 관계 집계의 기여분까지 admissibility 필요, recorded/effective time 구분 |
| P12 | 구조·갱신 검증 | M§8–9, E§3/8 | 후보. 일반 pooling, 통계 interaction, random, 비용·실패 기준. pilot 후 test 전에 수치 잠금 |
| P13 | LLM 사전 지식 활용 | L§1/8, M§5 | 부분. hidden fusion만으로 가설 생성이 구현된 것은 아님. 공개 명세/사전 지식의 분리 및 prior ablation; M6에서 검증 |
| P14 | 오류 가능한 prior | L§2/8, E§4 | 부분. 잘못된 명세/LLM prior에 실제 관측이 우선하는 사례 및 과신 평가 |
| P15 | 경쟁 인과 가설 | L§8 가설 레지스트리 | 후속/부분. 명시 후보 기록 가능, 경쟁 posterior/식별·갱신 규칙 미정. V0 결과 예측을 causal discovery로 과장 금지 |
| P16 | 신뢰도와 구조 수정 | M§4 고정 슬롯, L§8 | 후속. 새 원인/관계 구조의 자율 생성은 불가능. P16의 구조 변경 부분 미충족을 명시 |
| P17 | 정보량·독립성 | L§5 attempt_group_id, M§4 w_i, E§7 | 부분, 차단 결함. 분석 시 그룹화는 학습/집계의 중복 기여를 막지 않음. group-aware weighting/독립 단위 |
| P18 | 새 가설로 과거 근거 재평가 | L§6–7, M§7 | 부분. 새 ADD와 hypothesis version/query eligibility 변경의 파생 재구성이 필요. 삭제와 동일하지 않음 |
| P19 | 구별 불가 시 기권 | L§8, M§5 결과 분포, E§4/7 | 부분. calibration/risk-coverage, unknown·abstain의 결정 규칙과 cost 정의; oracle hidden cause 금지 |
| P20 | 관측과 보상 분리 | L§2/5, M§6, E§5 | 후보. outcome 불변·reward는 goal-dependent 별도 계약; 같은 로그를 다른 목표로 평가 |
| P21 | 기능 지식과 행동 정책 분리 | L§5, M§6 λ_act=0, E§5 | 후보. 동일 고정 행동에 대한 예측 비교 후 정책 결합; head-only 및 공통 정책 |
| P22 | 목표 간 재사용 | L§5, E P4/P5 | 부분/후속. 같은 outcome memory를 다른 utility/reward에 사용; goal holdout 및 정책 비교 필요 |
| P23 | 구조와 학습 효과 분리 | M§6, E§2/3 P5 | 부분. 1차 fixed logs + supervised, 이후 2×2 정책/메모리; 동일 수집량·샘플/토큰/학습 예산 명시 |

## 차단 결함 및 반례

1. **범위 누수 (#10/#11).** M§3의 E 읽기는 eligible로 제한하지만 M§4는 E 전체의 합, §5는 적합 슬롯만 선택한다. 한 슬롯에 v1과 v2가 모두 기여하면 슬롯 선택만으로 오래된 v1 결과를 제거할 수 없다. contributor-level scope 또는 정확한 scope별 집계가 필요하다.
2. **시간 누수 (#10).** 관측 시각과 사건 유효 시각만으로 늦게 들어온 CORRECT를 과거 prediction에 반영할 위험이 있다. available/recorded time, 안정적 event order, query cutoff를 정의한다.
3. **독립성 (#11).** 동일 timeout의 retry 10개가 하나의 independent attempt보다 mass를 10배 늘릴 수 있다. 그룹 통계 평가와 학습/메모리 가중치는 서로 다른 문제다.
4. **관계 표현 (#11).** 사전 정의한 조합 슬롯과 평균은 자율 구조 발견이 아니다. 특정 표현이 단순 통계 interaction/일반 pooling보다 효율적인지 비교해야 한다.
5. **정정 의미 (#10/#12).** 인터넷 차단 가능성의 새 관측은 이전 실패 관측 삭제와 다르다. clean/bad/revised/replay 비교와 새로운 원인 변수의 가설 수정 평가를 분리한다.
6. **정의되지 않은 실험 모드 (#13).** 현재 논리·수학 v0.1에는 LLM hidden state가 포함된다. M4의 기억 단독 검증은 이를 모델 독립 입력 표현/결과 head로 대체하는 별도 검증 harness로 명시해야 한다. M4 결과가 P01/P13/P14나 LLM 통합 효과를 직접 검증하지 않는다.

[수정 후보 및 테스트 관문](formalization-notes-v0.1.md). M2/M3는 여전히 진행 중이다. P01~P23 모두 추적 항목을 부여했지만 각 요구사항을 달성하거나 실험 검증했다고 주장하지 않는다.
