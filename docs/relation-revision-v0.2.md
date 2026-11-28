# RTM relation revision v0.2 — scoped group delta

2026-11-28. [#11](https://github.com/JDeun/relational-tool-memory/issues/11), [수학 v0.1](mathematical-design-v0.1.md)의 관계 집계 및 정정 부분 수정 후보. [evidence 계약](evidence-contract-v0.2.md)에 의존한다. 전체 모델·학습 설계를 대체하지 않는다.

## 1. 정의

q는 query scope, 결정 시각 t, snapshot c 및 policy를 포함한다. 적격 관측 집합 A=A(q,c). u_i∈R^d는 관측 결과가 알려진 이후의 value embedding이며 query 자체의 outcome은 입력하지 않는다. φ 및 assignment는 배포 평가 중 고정한다. a_ri=b_ri π_ri≥0, Σ_r a_ri≤1. 이는 pre-context/action 특징 및 선언된 slot에 의존하며 현재 전체 상태나 평가 label을 사용하지 않는다. assignment의 실제 학습은 이번에 실행하지 않았다.

각 관측의 attempt group g(i)가 알려졌다고 가정한다. G_g=A∩{i:g(i)=g}, k_g=|G_g|. 첫 연구 후보의 group mass budget ρ_g=1 (고정). 모든 원본 경험을 보존하지만 같은 그룹에 많은 retries가 있을 때 독립 근거처럼 mass를 증가시키지 않기 위해 다음 group contribution을 사용한다.

$$
F_{rg}(A)=
\begin{cases}
\dfrac{\rho_g}{k_g}\sum_{i\in G_g}a_{ri}(u_i,1),&k_g>0,\\
0,&k_g=0.
\end{cases}
$$

$$
T_r(A)=(S_r,n_r)=\sum_g F_{rg}(A).
$$

$$
z_r(A)=
\begin{cases}
[S_r/n_r;\log(1+n_r)],&n_r>0,\\
0,&n_r=0.
\end{cases}
$$

ρ와 분모는 신뢰도/확률/독립 표본 수에 관한 추정치가 아니다. group-normalized mean은 명시적으로 선택한 편향이며 서로 다른 값을 갖는 retry를 더 추가하면 그룹 평균도 바뀐다. 모든 복제에 대해 불변이라고 주장하지 않는다. 동일한 값/할당을 가진 동질적 재시도의 개수만 늘리면 그룹 contribution은 그대로다. 독립 그룹을 더하면 mass가 증가할 수 있다. 전체 적격 관측이 한 그룹에 몰릴 경우 과소 반영 위험도 있다. 그룹 내 가중 정책의 타당성은 #12/#13에서 비교한다.

## 2. 정확한 증분 갱신 정리(제한적)

고정 φ, feature rule, slot definition, scope policy 및 group mass rule 아래 A→A'가 되었다고 하자. D는 전후 membership 또는 contribution이 달라진 모든 그룹이다. query scope/시각 변경도 A를 변경할 수 있으므로 단일 신규 관측의 group만 D에 있다고 가정하지 않는다. 같은 group에서 u/assignment가 달라져도 D에 포함한다.

$$
T_r(A')=T_r(A)+\sum_{g\in D}\left[F_{rg}(A')-F_{rg}(A)\right].
$$

**증명:** 전후 합에서 D에 속하지 않은 그룹은 기여가 동일해 상쇄된다. 남은 차분을 T_r(A)에 더하면 모든 A' 그룹의 기여 합이 남는다. 따라서 실수 연산에서 처음부터 재계산한 T_r(A')와 동일하다. 별도의 학습 능력 또는 새 수학 정리가 아니라 가산 decomposition에서 따라오는 항등식이다.

조건/한계:

- 단순 observation 항의 뺄셈은 다른 모든 기여가 고정일 때만 성립한다. group-normalization에서는 해당 group의 분모가 달라질 수 있으므로 그룹 전체 전후 값을 교체한다.
- scope 또는 feature/model/rules가 바뀌면 영향을 받는 모든 그룹을 식별해 재계산한다. 전체 영향을 열거할 수 없으면 full replay를 사용한다. 새로운 구조/slot을 자율 발견하는 연산은 정의하지 않는다.
- 현재 참조는 old/new eligible set을 직접 비교하므로 전체 membership scan이 필요하다. 올바른 reverse index/cache를 사용해 갱신 비용을 줄였다는 주장을 하지 않는다. 직접 oracle 비용은 O(N P d), 바뀐 그룹의 기여 계산은 O((Σ_{g∈D} (k_g+k'_g)) P d)이며 membership detection·색인·재구성 비용은 별도로 포함한다. 모델 인코딩·retrieval·LLM 비용 제외.
- IEEE-754 연산에서는 정확한 실수 동일성 대신 허용오차를 사용한다. 참조에서 |a-b|≤1e-10(1+|b|), mass<1e-12인 슬롯은 full recomputation으로 확인한다. 이는 현재 범위의 테스트 설정이지 무한 로그/극단 크기/FP16/양자화의 오차 보장이 아니다. 실제 모델 규모의 dtype 및 안정적 합산, 오류 경계는 별도 결정한다.

## 3. 직접 반례

| 사례 | 이전 결함 | 수정 후 기대값 |
| --- | --- | --- |
| v1 결과 0, v2 결과 1, 각 group 1개 | R 전역 평균 0.5가 v2 query에 유입 | v2 적격 근거만으로 S=1,n=1 |
| 같은 그룹의 값 0,1 | 처음 S=0.5,n=1. 0 항만 빼면 S=0.5,n=0.5 | 그룹 재계산으로 S=1,n=1 |
| 동질적인 retry 값 1을 10번 반복 | mass 10으로 증가 | 동일 group, assignment=1이면 S=1,n=1 |
| 마지막 적격 근거 철회 | stale mass 또는 빈 softmax | S=0,n=0; masked read, empty memory 경로 |
| 새 조건의 반례 ADD | 기존 실패 원본을 무조건 삭제 | 기존 관측과 새 관측이 공존; 가설 version 변경은 별도 |

## 4. 관계성 검증을 위한 대조군 계약

같은 q, A, 그룹 rule, 동일 관측/훈련 데이터·비용 조건을 유지한다.

| 대조군 | 연산 | 판별 |
| --- | --- | --- |
| G0 no memory / head-only | 동일 공개 feature만 사용 | 데이터/예측 head 자체 효과 |
| G1 grouped retrieval | 동일 A에서 TopK 개별 경험 조회; 그룹 요약/보존 비용 보고 | episode lookup만으로 충분한지 |
| G2 grouped additive statistics | 관측 가능한 각 단일 feature별 결과 빈도 또는 additive logit | 관계 상호작용 없는 강한 통계 대조 |
| G3 grouped interaction statistics | 사전 결정 feature tuple별 frequency/smoothing, 교차 조건 | 단순 관계 통계로 충분한지 |
| G4 generic set pooling | 동일 encoder budget, group-normalized sum/mean, matched trainable capacity의 readout. 명시 relation slot 없음 | 구조적 inductive bias의 증분 효과 |
| G5 fixed relation slots | 복수 feature 조합에 대한 fixed/soft assignment; 위 수식 | 제한적 관계 표현의 효용 |
| G6 E+R | G1+G5, E-only/R-only와 parameter/compute 예산 맞춤 | 상보적 기억의 필요성 |

XOR(x1,x2)는 단순 additive logit의 표현력 한계를 보여주지만 교차 조건 통계로 풀 수 있다. 따라서 additive 대비 우위만으로 신경망 관계 메모리의 필요성을 입증하지 못한다. 고정 슬롯/평균은 순서 의존·고차·다봉 분포 또는 새로운 변수/인과 구조를 보장하지 않는다. 필요한 데이터 split, smooth prior, calibration과 실제 학습은 #12/#13 이후 검증한다.

## 5. 참조 검증 결과

- [코드](../research/reference/evidence-contract-v0.2.mjs), [결과 JSON](../research/results/evidence-contract-v0.2.json). 동일 순수 JS 함수들을 V8 isolate에서 실제 실행. Node entrypoint/CI 독립 실행 없음.
- 32개 테스트 통과, 실패 0. 각 40 seed-stream trial × 50 state transition(단일 고정 PRNG stream; 2,000 transition)에서 ADD/CORRECT/RETRACT, group/scope 이동을 검증.
- 직접 row-wise oracle과 group별 full recompute 및 deltaUpdate를 대조했다. 최대 절대 오차 3.552713678800501e-15. oracle은 집계 연산을 독립된 합으로 구현했으나 동일한 evidence-admissibility 경로를 공유하므로 전체 state/ingestion에 대한 독립 oracle이라고 해석하지 않는다.
- 테스트는 합성 value/assignment, small vector, uniform ρ_g=1에 한정한다. 신경망/학습/실제 API 평가, 비용 개선, 의미적 예측 회복, 보정 및 미경험 도구 전이는 측정하지 않았다.

정확 replay는 계산 상태의 불변조건이며 semantic recovery, 실제 세계 causal identification, training unlearning과 다르다. #11은 수학 후보와 참조 증거를 확보했으나 #10의 전체 계약 검증, 독립 property test·수치 경계, 실제 group assignment/encoder 및 학습 가능한 baseline의 스펙 연동을 남겨둔다. P16의 자율 구조 발견은 후속 연구다.
