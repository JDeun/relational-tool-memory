# RTM 정식화 수정 후보 — 범위·시간·의존성·replay

2026-11-28. [추적성 감사](design-traceability-v0.1.md)에서 발견한 차단 문제의 **수정 방향 제안**이다. [수학 v0.1](mathematical-design-v0.1.md)의 기존 수식을 덮어쓰지 않는다. 최종 스펙이나 실행 검증 결과가 아니다.

## 1. 사건/관측의 두 시간축

관측 발생 시각 `observed_at`, 시스템이 해당 정보를 최초로 알 수 있었던 `available_at`, 사건 append 순서 `seq`를 구분한다. 정정은 기존 source ID의 관측 자체 또는 평가 버전에 대한 사건이며 과거 예측을 수정하지 않는다. 같은 ID·다른 내용의 ADD는 충돌, 동일 ID·동일 내용은 멱등으로 처리하는 후보 계약을 정한다.

query cutoff τ에서 사용 가능한 사건만 적용한다.

$$
E_\tau=\operatorname{Active}(\{e: \mathrm{available\_at}(e)\le\tau\},\mathrm{seq}).
$$

관측 시점/유효 구간과 기록 순서는 별도 scope 조건으로 사용한다. 예측 후 알게 된 사후 정보 및 정정으로 예측 전 입력을 소급 변경하지 않는다.

## 2. query별 관계 contributor 범위

q=(x*,a*,tau), σ_i는 source/version/environment scope, b는 슬롯의 가용 특징 규칙이라 두고, 관측 전 정보만 사용하는 admissibility mask m(q,i)를 정의한다.

$$
S_r(q)=\sum_{i\in E_\tau} m(q,i)b_{ri}w_i\pi_{ri}u_i,\qquad
n_r(q)=\sum_{i\in E_\tau}m(q,i)b_{ri}w_i\pi_{ri}.
$$

E와 R 읽기는 동일한 **증거 적격성 원칙**을 공유한다. 정확한 동일 도구 사례 조회와 허용된 기능적 전이는 별도 predicate로 구분하되 라벨이나 숨은 실제 원인을 사용하지 않는다. scope별 bucket으로 사전 집계할 경우 위 직접 필터 합과 동등하다는 조건을 증명/시험한다. 근사 인덱스라면 별도 오차·비용으로 보고한다.

**반례:** 동일 slot에서 v1 결과 값 0, v2 값 1이 각 mass 1로 기여하면 전역 평균은 0.5. v2만 허용한 query의 평균은 1이어야 한다. 적합 슬롯을 고르는 것만으로는 0.5를 1로 만들 수 없다. E-only에서 v1을 제외했더라도 R read에서 v1이 노출되면 scope 계약 위반이다.

## 3. 반복 관측과 정확한 제외의 가정

고정된 기여분 β_ri(q)=m(q,i)b_ri w_i pi_ri를 두면 (q, phi, event prefix, assignment, 다른 가중치 모두 고정) 제외는 해당 항을 뺀 합과 동일하다. 이는 대수적 정체성이며 경험적 신규성은 아니다.

$$
S_r^{-j}(q)=S_r(q)-\beta_{rj}(q)u_j,\qquad n_r^{-j}(q)=n_r(q)-\beta_{rj}(q).
$$

부동소수점에서는 canonical replay 순서와 허용오차, near-zero mass 재계산을 별도로 정의한다. 파라미터/조건/후속 가설/활성 그룹이 달라지면 다른 기여분도 달라질 수 있다.

반복 호출의 정보를 보존하되 독립 사건처럼 과대 반영하지 않는 후보: 그룹 단위 신뢰도 총량 ρ_g와 활성 적격 관측 수를 사용해 w_i(q)=ρ_g/|g(q)|. 이는 선택적 단순화이며 실제 retry가 새 정보를 제공할 경우 무조건 같은 취급은 하지 않는다. 그룹 제거/추가/정정 시 그룹 전체 기여를 다시 계산해야 한다.

**반례:** 한 그룹의 두 관측 값 0,1이 각각 1/2 mass이면 S=0.5, n=1. 값 0의 관측을 제외하면 남은 값 1의 weight가 1로 바뀌므로 실제 replay는 S=1,n=1. 기존 0 항만 빼면 S=0.5,n=0.5로 상태와 mass feature가 달라진다. 독립 고정 기여분의 단순 subtraction 보장을 동적 그룹 가중치에 적용할 수 없다.

가중치 정책 후보(원본별 고정 / 대표 그룹 / group-normalized / learned confidence)를 pilot 전에 정의하며, 가장 단순한 baseline으로 충분하면 학습 정책을 도입하지 않는다. 그룹 weight는 Bayesian precision이나 독립 표본 수를 뜻하지 않는다.

## 4. 의미적 정정 및 정보 경계

- `ADD`: 새 관측은 원본 경험을 유지한 채 가설/예측을 바꿀 수 있다.
- `CORRECT/RETRACT`: 원본을 지우지 않고 관측/평가 버전의 활성 상태를 변경한다.
- hypothesis version 또는 scope policy 변경은 별도 사건/파생 상태 버전으로 추적하고 필요한 모든 인덱스와 관계 집계를 다시 구성한다.
- 고정 phi 아래 replay 동일성, 예측의 clean recovery 및 unrelated damage, 실제 세계 인과, 훈련 가중치 unlearning을 각각 구별한다.

동일한 관측 정보로 두 근본 원인이 구분되지 않으면 조건부 결과 예측을 내되 원인은 모른다고 표현한다. 오류 코드나 provenance 링크를 인과 증명으로 쓰지 않는다. 다중 경쟁 가설 및 새로운 구조 발견은 V0 예측과 별도 장기 연구다.

## 5. 검증 계약 초안

| ID | 불변 조건/반례 | 검증 예정 |
| --- | --- | --- |
| T-SCOPE | 버전/환경/기간이 맞지 않는 기여분은 읽히지 않음 | 직접 필터 합 대 bucket 합, v1/v2 counterexample |
| T-TIME | 늦게 기록된 정정은 과거 예측에 영향 없음 | 동일 query cutoff 전후 event replay, 동일 timestamp의 seq 순서 |
| T-ID | ADD 멱등, 충돌 ID 거부, 정정 lineage 보존 | 중복, 순서, tombstone, 유효/미관측 범위 |
| T-GROUP | retry 복제의 과대 영향 통제 | 한 그룹 다수 복제 vs 독립 그룹; 동적 가중치의 그룹 재계산 |
| T-REPLAY | 동일 active prefix/모델/규칙에서 재구성 일치 | add/correct/retract/randomized sequence, zero mass 및 유한 정밀도 |
| T-SEM | 잘못된 근거 정정 후 실제 결과 예측 개선 및 부수 손상 | clean/bad/revised/replay, 독립 관련/무관 query |
| T-TRANSFER | 기능 전이, ID/템플릿 누수 방지 | tool-family, zero-shot, support-adapted, 조건 holdout |
| T-UNKNOWN | 관측상 구분 불가한 원인에 대한 과신 방지 | indistinguishable-world pair, calibration 및 risk-coverage |
| T-GOAL | 같은 물리적 결과를 다른 utility로 평가 가능 | outcome label과 reward의 독립성, 공통 로그 및 goal holdout |
| T-BASE | 기억 없음 / 무관 기억에서 기본 경로 보존 | M6에서 forward equality 및 retention; M4에서는 적용 대상 아님 |

## 6. M4 memory-only pilot과 관계 구조의 최소 판별

M4는 LLM 없이 같은 관측 전 feature/query와 outcome head를 사용한다. 계층/어댑터 효과 검증 전, 예측할 기능과 조건의 교차 관계가 유의미한지 확인한다. M4에서 신규 관계를 자율 발견했다고 주장하지 않는다.

- no-memory, kNN/episodic retrieval, 조건별 빈도 및 additive/interaction 통계, generic pooled embeddings, E-only/R-only/E+R을 비교한다.
- 예를 들어 두 공개 binary 조건의 XOR 결과는 additive logit만으로 완벽 분리할 수 없지만 단순 교차 조건 통계로는 분리할 수 있다. 관계 구조 후보는 additive 모델뿐 아니라 이 더 강한 baseline도 이겨야 할 필요가 있는지 검증한다.
- 동일 로그·query·feature·holdout, model trainable parameters/호출/토큰/계산·정정 비용을 분리한다. 학습 시 query outcome을 자기 support에 쓰지 않는다.
- 정확도 및 NLL/calibration, memory correction/replay, clean recovery/unrelated damage, family/condition transfer를 측정한다. pilot/validation에서 결정할 임계값을 test 전에 고정한다.
- M4의 성공은 LLM 내부 결합(P01, P13 등), 인과 구조 발견(P16), 능동적 실험(P10)의 성공이 아니다.

다음 단계는 [#10](https://github.com/JDeun/relational-tool-memory/issues/10)–[#12](https://github.com/JDeun/relational-tool-memory/issues/12)의 스키마·구현 계약 구체화 및 [#13](https://github.com/JDeun/relational-tool-memory/issues/13)의 preregistration이다. 이 문서에서는 반례와 수식 후보를 서술했으며 코드/모델 실험을 실행하지 않았다.
