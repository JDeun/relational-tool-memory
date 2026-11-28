# RTM 병렬 수학 탐색 004 — 관계 고유 신호의 반증과 구조 계보의 부분 재평가

2026-11-28. 기준 commit f4840fa48b40b184b88d3044e53c2ba6d15e227c. [병렬 연구](parallel-research-tracks-v0.1.md), [탐색 002](parallel-mathematical-pilot-v0.2.md), [탐색 003](parallel-mathematical-pilot-v0.3.md)의 후속. **M3의 수학 설계 후보 및 고정 반례 fixture**이며 실제 fitting, held-out 성능 비교, causal discovery 또는 최종 설계 동결이 아니다. A 기존 목적/모델 및 B 기존 ordered replay 정책을 변경하지 않는다.

## 1. A-008 / T26: 동일 E 요약에서 R이 구분할 수 있는 경우

탐색 002의 paired NLL/margin은 E-only로도 만족할 수 있었다. 이번에는 실제 19,002-parameter ER graph에서 E와 R의 정보 역할을 구분할 수 있는 더 강한 반례를 구성한다. 모든 support row는 known feature, 각각 서로 다른 group으로 구성한다. 9 categorical fields 중 0,1의 두 field 값만 2/3으로 바꾸고 나머지 값과 query는 고정한다. 두 history의 네 feature tuple과 outcome marginal은 동일하나 feature-outcome association은 반대이다.

| binary feature pair | H+ outcome | H− outcome |
| --- | --- | --- |
| 00 | success | other_error |
| 01 | other_error | success |
| 10 | other_error | success |
| 11 | success | other_error |

각 single feature와 outcome의 joint marginal도 같다. q=00이고 prior는 uniform, target은 H+에서 0, H−에서 4라고 구성했다. 실제 tool/환경의 관측값이 아니며, categorical feature 조합이 실제 admissible tool semantics를 충족한다는 가정을 하지 않는다. 이는 직접 tensor의 expressivity witness이며 actual training pair가 아니다.

E의 Wk/Wq, Wu를 0으로 두어 affinity가 균일하고 value가 outcome/missing one-hot만 포함하도록 고정한다. 각 row weight는 1이다. 두 history에서 outcome counts와 denominator가 동일하므로 E readout은 성분별로 동일하다. pair slot은 두 field에 각각 ±tanh(1) embedding을 사용한다. 두 값의 일치/불일치 관계에 따른 kernel 차이는 기존 [T12](mathematical-expressivity-v0.2.md)의 수식으로 설명된다. 모든 slot의 n은 outcome과 독립이고 feature rows가 같아 동일하다. 한 slot의 관계 outcome 기여가 달라지고 이를 실제 WR, R projection 및 head가 읽는지 확인한다.

**T26의 조건부 명제:** 고정 q, prior, E encoder/attention에서 두 history의 m_E가 동일하면 R을 제거한 deterministic readout은 두 history를 구분하지 못한다. 두 target이 서로 다르면 평균 NLL≥log 2(기존 T21). 반면 특정 R statistic이 달라지고 head가 그 차이를 읽는 parameter configuration이 존재하면 해당 고정 E representation의 제약을 완화할 수 있다. 이는 모든 E encoder에 대한 표현력 분리 정리가 아니다.

고정 parameter의 관계 readout 및 projection에는 실제 graph의 outcome channel을 연결한다. 같은 parameter에서 R의 Wo input columns만 0으로 만든 ablation으로 readout의 실제 영향을 확인한다. encoder/head/R 값은 그대로이며 별도 모델을 fitting하지 않았다.

| 지표 | 실제 결과 |
| --- | ---: |
| 두 history의 E readout 최대 차이 | 0 |
| 두 history의 R readout 최대 차이 | 0.002869898327190446 |
| R 사용 시 paired log-odds margin | 0.07102990056298125 |
| 동일 모델의 R projection 제거 시 margin | 0 |
| R 사용 paired NLL | 1.5917425469814048 |
| R projection 제거 paired NLL | 1.6094379124341003 |

작은 양의 차이와 NLL 감소는 constructed fixture에서 실제 R에 의존하는 신호가 존재한다는 확인이다. paired NLL 자체는 log 2보다 높고 classification 성능/학습 성공을 의미하지 않는다. 비교에 쓰인 margin 값으로 R-specific loss의 hyperparameter를 선정하지 않는다.

## 2. A-009: 더 풍부한 E encoder로도 구분 가능 — 부정 결과

기존 E value는 outcome channel 외에도 26 learned latent coordinates를 포함한다. 실제 Wu의 첫 latent coordinate를 다음과 같이 구성하고 R projection을 사용하지 않는다.

$$
u_6(x,y)=\tanh(2e_0+2e_1+2\mathbf1[y=0]+0.4).
$$

여기서 e_0,e_1은 각 field embedding의 첫 coordinate이다. 두 history의 E affinity는 여전히 균일하지만 nonlinear joint value map이 feature/outcome association을 표현하므로 m_E가 달라진다. head bias는 수작업으로 계산한 두 latent mean의 중점에 맞춰 결정했다. 두 fixture의 label을 알면서 parameter를 구성한 표현력 존재 witness이지 training/held-out 예측이 아니다. 모든 parameter가 기존 box 안에 있는지 기존 validator가 검사한다.

- E readout max discrepancy = 0.18463340566005498
- paired margin = 1.8264095164948078
- H+ success=.3030845167918006, other_error=.1216085089100973; H−는 반대.

따라서 R은 **고정된 제한적 E 요약**의 충돌을 해결할 수 있지만 일반 E-only 모델도 비선형 value map으로 해당 관계 정보를 표현할 수 있다. 실질 연구 가설은 같은 정보/파라미터/연산 예산에서 명시적 R의 귀납 편향이 sample efficiency, transfer, revision locality를 개선하는가이다. Ablation 차이만으로 구조적 상보성을 일반적으로 증명하지 않는다. R을 제거했을 때 loss를 인위적으로 나쁘게 만들 수 있으므로 공동 trainable ablation loss의 margin만으로 R의 품질을 정의하는 것도 피한다. 기존 paired objective를 변경하거나 새 학습 loss를 확정하지 않았다.

## 3. B-008 / T27: 현재 revision에 맞게 구조 결정 경로를 재평가하는 후보

탐색 003에서 현재 score에서 제외한 observation이 과거 structure selection의 영향으로 남을 수 있음을 발견했다. 그 witness는 과거 path 전체의 적격성 검사에서 하나라도 위반하면 기권했다. 이를 완화하기 위한 **current-revision projected ordered history**라는 별도 query-independent 갱신 후보를 정의한다. 기존 historical continuation과 동일한 알고리즘이라고 주장하지 않는다.

### 3.1 입력과 projection

B2/B3 fixed cohort 및 finite grammar는 그대로 사용한다. c를 구조 publication 시점의 committed prefix, T=(c1,...,ck=c)를 순서대로 기록된 구조 결정 cutoff schedule이라 한다. V_j는 B.rowsAt에서 얻은 각 cutoff의 active/valid fixed-cohort group view다. R_c는 V_k의 모든 observation revision ID 집합이며 missing/unknown denominator-only row도 포함한다.

$$
\bar V_j^{(c)}=\{r\in V_j:\operatorname{revision}(r)\in R_c\}.
$$

group metadata와 역사적 cutoff/clock은 유지하되 빈 group을 제거한다. 각 surviving group의 denominator는 projected rows로 다시 계산한다. 새 corrected revision은 실제로 commit된 이후의 historical view에서만 나타난다. 이전 revision을 제외하더라도 새 값을 이전 시점에 backdate하지 않는다. 이 projection은 과거의 당시 결정 결과를 변경하지 않는다. 과거 시점에서 사용한 원래 publication을 따로 보존하며, c 시점에 사용할 새로운 derived state를 계산하기 위한 규칙이다.

$$
\bar K_j^{(c)}=U(\bar K_{j-1}^{(c)},\bar V_j^{(c)}),\qquad
\bar K_0^{(c)}=K_0.
$$

U는 탐색 002의 frozen finite grammar transition(점수, complexity, admission/retire threshold, tie rule, initial seeds)이다. schedule과 grammar는 projection 과정에서 삭제된 label을 외부적으로 읽지 않는다는 가정이 필요하다. schedule을 언제 만들었는지 자체가 부적격 증거의 정보를 담을 수 있고, proposal prior/grammar 선택의 역사적 영향도 남을 수 있다. **이 규칙은 row-content dependency를 제거할 뿐 모든 정보 경로의 causal unlearning을 보장하지 않는다.**

### 3.2 영향 범위 및 부분 재평가

직전 publication의 projected views와 새로운 publication의 projected views를 동일 index에서 canonical compare한다. longest unchanged prefix 길이를 l로 둔다. 이전 cached states 1..l을 그대로 유지하고 l+1부터 새 U를 적용한다.

**T27:** frozen deterministic U, identical initial state와 immutable cached state, 동일 projected views 1..l이라는 조건에서 해당 prefix의 state는 귀납적으로 full projected replay의 state와 동일하다. l+1 이후 같은 이전 state와 같은 view를 U에 제공하므로 전체 suffix도 동일하다. 즉 cached repair는 새 projection policy에 대한 full replay와 같으며, 원래 unprojected ordered history를 계속하는 정책과 동일할 필요는 없다. 이번 fixture에서도 원래와 projected path가 달랐다(최종 active set은 같은 사례). 각 publication을 독립 snapshot으로 저장하여 뒤의 repair가 이전 query의 read를 바꾸지 않는다.

동일 schedule prefix와 state를 검증하는 in-memory correctness witness이다. 매번 전체 historical views를 재생성하고 비교하며 full projected replay oracle까지 별도로 실행한다. transition recomputation count의 감소는 확인했지만 총 wall-clock, 저장량, 실제 cache 효율은 측정하지 않았다. state/candidate별 더 세밀한 dependency DAG가 아닌 **최초 영향받은 ordered transition 이후 suffix 재생**이다. bounded schedule=256은 검증용 제한이다.

## 4. B-009: 실제 read 연결 및 구조적 적격성

RepairBank는 동일 Ledger에 bound되어, 실제로 만들어 보존한 pre-query publication만 읽는다. c_query−1의 publication이 없으면 거부한다. query capture의 vocabulary를 확인하고 실제 query cutoff에서 fixed cohort validity가 변했는지 확인한다. publication dependency IDs 전체가 현재 common eligible view의 부분집합이어야 하고 scoring predicate가 OOV이면 거부한다. query missing 및 동일 group exclusion도 기존 원칙을 유지한다.

이때 성공 상태명은 structurallyAdmissible이다. **G06의 known mass/missing fraction/JS/threshold/conditional risk gate 전체를 통과했다는 뜻이 아니다.** 기존 탐색 003의 decision policy에 이 별도 read를 최종 연결하기 전에는 수락된 행동으로 사용하지 않는다. 이 계약을 명시하기 위해 초기 코드의 ready 명칭을 바꿨다.

동일 source cohort의 이전 관측을 정정한 실제 fixed fixture:

| cutoff | 활성 후보 | 재사용한 prefix | 새 계산한 transitions | 제외된 revision occurrences |
| ---: | --- | ---: | ---: | ---: |
| 17 | auth, network | 0 | 1 | 0 |
| 18 | auth, network | 1 | 1 | 0 |
| 19 | AND, auth, network | 2 | 1 | 0 |
| 21 | auth, network | 1 | 3 | 2 |

이후 withdrawal도 검사했다. 정정 전 success=.725였던 동일 과거 query는 그대로 유지된다. 정정 후 현재 query에서 기존 strict lineage policy는 거부한다. projected repair는 구조적 적격성 통과, success=.0529182879377432, other_error=.7970817120622569. 이는 같은 fixed grammar의 현재 유효한 score-to-prediction을 계산한 것으로 정답/causal posterior/효용 개선 결과가 아니다.

별도 fixture로 group move 후 group denominator, 새 revision의 비소급, query 직전 publication 후 time-only expiry, 새로운 publication에 의한 expiry repair, 동일 query group exclusion, 미존재 publication 거부와 반환 객체 변조 방지를 확인했다. 만료된 관측/철회된 revision은 새 projected view에서 빠지지만 원본 archive와 이전 publication은 삭제되지 않는다.

## 5. 검증, 실패, 기록 및 미해결

[실행 코드](../research/reference/math-parallel-pilot-v0.4.mjs), [최초 실행](../research/results/math-parallel-pilot-v0.4-initial.json), [최종 결과](../research/results/math-parallel-pilot-v0.4.json). 최초 5/8: 세 test에서 RepairBank constructor의 필수 vocabulary ref를 생략해 strict canonical invalid JSON 오류. 실제 fixture argument를 복구했으며 검증 규칙을 완화하지 않았다. 추가로 richer E witness를 두 target의 분리까지 명시하는 centered head로 보완하고 B read 상태명도 변경했다. 원래 실패 결과는 유지한다. 최종 V8 8/8, 8 projected replay comparisons 및 6 read boundary cases 기록. CI 후속 확인. 기존 탐색 module에는 필요한 functions와 fixture의 export만 추가했으며 함수 본체는 유지한다.

A는 R의 조건부 신호와 일반 E-only의 반례를 확보했다. R 학습 목적, relation-specific generalization 및 실제 matched budget은 미확정. B는 제한된 explicit finite grammar에서 query-independent partial suffix repair를 구성했다. source/structure decision schedule/grammar provenance, valid-time/actual policy domain, model family 정보량과 dependence, latent/hybrid state, actual uncertainty gate, 고성능 cache, causal discovery 및 full joint architecture는 미해결. 이후 B의 evidence importance 및 dependence, A의 실제 R-specific evaluation/learning conditions, 공통 logical-math freeze와 선행연구 검토가 필요하다. **두 트랙은 아직 설계 미동결이며 M4는 차단된다.**


## 독립 Node CI 확인

[GitHub Actions run 46123886297](https://github.com/JDeun/relational-tool-memory/actions/runs/46123886297), commit `03ddb8e37df65084f69ef01cba7367be67d02278`, job `140914058809`: completed/success. 기존 15개 및 신규 Parallel relation specificity and projected structure repair를 포함한 16개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.4-ci.json). 최초 실패 결과를 보존한다. 고정 수학 fixture의 독립 실행 확인이며 실제 학습, 성능 우위, 전체 계보 제거, cache 가속 또는 M3 완료의 증거는 아니다.
