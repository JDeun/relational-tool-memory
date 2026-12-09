# GB10 전 설계 검증 장부 v1.0

2026-12-09. [최종 설계](pre-gb10-design-v1.0.md)와 [실험 인계](pre-gb10-experiment-v1.0.md)는 원문과 병렬 트랙을 유지하면서 첫 GB10 실험 범위를 동결한다. 로컬에서 연구 계약 33개 및 신규 동결 fixture 25개가 통과했다. 고정 예제와 독립 재생은 설계 계약을 검증하며 실제 장치 측정 및 효과는 실험 단계에서 판정한다. [로컬 실행 결과](../research/results/pre-gb10-design-v1.json)

GitHub Actions의 Ubuntu·Node 22에서 참조 커밋 `456522a307e3cda457afb951e01984c00463e844`의 같은 계약 33/33개가 통과했다. `pre-gb10-design-v1.0` 태그는 검증된 참조와 이 증거를 함께 고정한다. [독립 검증 실행](https://github.com/JDeun/relational-tool-memory/actions/runs/48191982265)

## 수학·구현 판정

| 기존 관문 | 이 릴리스의 확인 근거 |
| --- | --- |
| G01 정보 가용성 | 입력의 공개 feature, 서명·권한 검증, 권위 있는 순번, namespace와 release 격리, reset·family 분할을 고정했다. 과거 조회 보존, 잘못된 키·변조·미래 정보·상충 receipt·초과 호출 거부를 확인했다. 환경 참조에서 descriptor family 분할, 공개와 평가 입력, 고정 조합 전이, 결과 임계값을 확인했다. [입장 선행 검증](mathematical-admission-v0.2.md) · [출처 참조](../research/reference/freeze-input-v1.mjs) · [환경 참조](../research/reference/freeze-environment-v1.mjs) |
| G02 연산·shape | B의 질의 독립 typed state, bounded writer 및 채택 게시를 v1의 주 모형으로 고정했다. A는 같은 입력의 통제다. 파라미터 수·알고리즘·퇴행과 수치 경계는 수학·물리 명세 및 참조와 연결했다. [실제 B graph](parallel-mathematical-pilot-v0.8.md) · [최종 어댑터](../research/reference/freeze-adapter-v1.mjs) |
| G03 집계·정정 | A의 저장 순서·dyadic replay 조건, B의 고정 실행에서 재구성과 과거 예측 보존을 확인했다. full prefix·가중치·정책·shape 일치, 동일 cutoff의 다른 이력, 잘못된 복구와 새 질의의 관측/label 정정 무효화를 확인했다. [A 집계](mathematical-neural-replay-v0.2.md) · [013](parallel-mathematical-pilot-v0.13.md) · [015](parallel-mathematical-pilot-v0.15.md) |
| G04 목표·미분 | 동일 그룹 가중 NLL·정규화·고정 train partition의 미분 경계 및 예산을 확정했다. B의 독립 차분·미사용 가중치 gradient=0, 실측 tape와 shape planner의 일치, 실패시 무과금 우회 차단을 확인했다. [기존 풀사이즈 역미분](mathematical-optimization-v0.2.md) · [freeze-budget](../research/reference/freeze-budget-v1.mjs) |
| G05 대조군·표현 | 동일 정보·예산의 A/B, 통계, 일반 pooling, 절제 및 텍스트 대조를 동결했다. pair marginal/신경망 우회·영역 혼동·동일 중심 병합의 반례를 보존했다. [표현력](mathematical-expressivity-v0.2.md) · [비용·대조군](mathematical-comparators-v0.2.md) · [고정 실행 순서](pre-gb10-experiment-v1.0.md) |
| G06 불확실성 | 원인과 결측을 구별한다. independent reset 가정, 동시 오류 예산, 정수 Brier gain 및 기권·coverage·위험 경계를 고정했다. 014의 score-overfitting 반례와 015의 일회성 holdout receipt를 검증했다. [정확 판정](../research/reference/freeze-decision-v1.mjs) · [기존 결측 증명](mathematical-uncertainty-v0.2.md) |
| G07 추적성 | 아래 표에서 개념 P01–P23을 작동 계약, 검증 반례 또는 지정된 후속 실증에 연결한다. |
| G08 선행성 | 확인 가능한 원문과 코드 깊이를 표시하고 텍스트·외부 기억·LoRA·통계 대조를 보존한다. 도구 관계·상보 기억·근거 저장·수정 일반론에 신규성을 주장하지 않는다. [통합 비교](design-integration-review-v0.1.md#근접-연구와-대조-설계)와 아래 추가 기록. |
| G09 독립 실행·최종 범위 | 단일 writer와 유한 정보 계약의 V1을 동결했다. GitHub Actions Node 22에서 전체 검증을 재현했다. 장치 재현·학습·외부 논문 리뷰는 그 목적에 따른 증거로 기록한다. |

### 정수 채택 경계의 증명

각 binary64 확률을 dyadic 정수로 정확히 해석한다. 정규화한 각 성분의 Q배에서 바닥을 취하고 남은 정수 질량을 큰 remainder 순서대로 1씩 더하면 합은 Q다. 각 좌표는 정규화 전사값과 1/Q 이내다. Brier 차의 분자는 정수이며, 그룹 크기 1–32의 분모는 32!에 나누어 떨어진다. 결측의 최솟값은 각 실현의 실제 gain 이하, 최악 오류는 실제 수용 오류 이상이다. 결측 메커니즘이 MNAR여도 이 점별 부등식이 유지된다.

평가 전 고정된 함수와 독립 reset 아래 3K개의 단측 Hoeffding 사건을 합친다. 폭 4인 Brier 차의 반경은 4e, coverage와 오류의 폭은 1이므로 반경은 e다. 여기서 e의 제곱은 `ceil(log₂(60K))/(2G)`다. 이는 실제 로그 항을 위에서 감싼다. gain−.01이 4e보다 크고 coverage−.25가 e보다 클 때, `coverage−10×possibleErrors > 11e`면 모집단 coverage 하한과 함께 risk≤.10을 보장한다. 양의 차이를 먼저 검사한 후 제곱을 비교하면 이 세 조건을 반올림 없이 결정한다. 실제 후보가 독립군이 입력되기 전에 고정됐다는 가정과 다중 비교 수가 보장의 일부다.

고정 family 순환에서 reset의 분포는 family마다 달라도 된다. 이 경우 경계가 적용되는 모수는 사전 고정한 family·호출 혼합의 평균이며, 다른 혼합에서의 분포 전이는 별도 실험 대상이다.

## P01–P23 추적

| P | v1에서 고정한 계약과 판정 경계 |
| --- | --- |
| P01 | 실제 우회에서 hidden 항등, 활성 잔차 상한. 기존 LLM 능력 보존은 GB10 활성·무관 memory 실험에서 측정. |
| P02 | E와 K를 따로 쓰고 32+32로 읽는다. E-only, A, B, generic에서 증분을 비교. |
| P03 | 5개 결과와 null. 실패·성공의 동일 획득 기록과 success-only 절제. |
| P04 | 원시 관측, 평가 의견, 추론 가설, 유틸리티의 타입 분리. 서명된 이벤트만 원시 경로에 반영. |
| P05 | 조작과 관측의 증거를 구별. 서로 다른 원인의 동일한 공개 분포 반례에서 기권하고 원인을 추정했다고 보고하지 않음. |
| P06 | ADD, CORRECT, RETRACT와 canonical 재생. 정정 replay 일치와 예측 회복을 따로 측정. |
| P07 | 원본·근거·검증 label과 모델/정책/어휘의 digest를 함께 기록. 훈련 가중치에서 특정 입력을 제거하는 작업은 별도. |
| P08 | 기능 category와 tool/version/환경 자격 검사 분리. ID 교란과 template family 검사로 누수를 점검. |
| P09 | 이용 가능한 조건·기능의 전이와 support 수 곡선. 미관측 조건 및 의미 전이는 M4의 반증 대상. |
| P10 | 최초 고정 로그에서는 활성 도구 탐색 정책을 사용하지 않는다. 탐색과 능동 개입은 별도 연구. |
| P11 | 시각·순번·유효 범위·현재 활성 revision 및 전이 적격성. 과거 view와 게시 재현. |
| P12 | 고정 B 상태 및 B/A 대조, matched comparator, 표현·미분·수치 반례와 최종 비용 분리. |
| P13 | 양의 prior 및 Qwen 동결 백본의 조건부 결합. 백본의 실제 사전 지식 효과는 M6. |
| P14 | prior/경험 결합 및 과신에 대한 기권과 결측 최악값. prior-only 대조. |
| P15 | 후보 구조를 유한하게 생성·평가한다. 경쟁 인과 가설 posterior와 숨은 원인의 식별은 별도 연구. |
| P16 | bounded birth/split/merge/retire, 슬롯·근거 버전, 한 guarded merge 게시. 새로운 잠재 원인의 자율 발견은 별도. |
| P17 | 선언된 의존 reset 및 그룹별 같은 질량. 정보량 가중은 절제 후보이며 독립 추정과 구별. |
| P18 | 원본 근거를 보존하고 새 정책·슬롯 버전에서 범위를 다시 재생. 무제한 경쟁 가설의 학습·소급 해석은 별도. |
| P19 | exact 정수 확률·scope·지원 gate, 사전 고정 coverage 및 risk 조건. |
| P20 | raw status와 goal utility 분리. 목표를 변경해도 원시 사건과 outcome 분포는 유지. |
| P21 | first comparison은 고정 로그·고정 행동의 예측. policy는 별도 downstream 단계. |
| P22 | 동일 분포의 목표별 한 단계 utility와 순위 반전 참조. 장기 policy 및 goal holdout은 후속 실험. |
| P23 | 동일 훈련·지원 정보, seed, 코드 버전, GPU 환경 및 전체 비용 기록. 구조 절제, 학습·정책 효과의 구분. |

## 추가 선행연구 확인

- BASM §4에는 적용 경계의 텍스트 표현과 국소 실패에서 repair hint 재조회가 있다. RTM은 조건·실패 이용 자체에 차별성을 부여하지 않으며 같은 경험과 호출 예산을 사용하는 boundary-aware 텍스트를 비교한다. [BASM v1](https://arxiv.org/html/2608.22339v1)
- DualPM §2.1에서 성공·실패 방침을 독립 기억으로 축적하고 각 경험을 두 번의 LLM 호출로 반성·초안화하며 블록별로 관리한다. 같은 두 polarity 및 반성 비용은 강한 외부 대조군의 일부다. signed 원본 레코드의 특정 시점 재생이라는 RTM 비교 질문은 동일하다. [DualPM v1](https://arxiv.org/html/2611.33612v1)
- Hippocam §2는 intent 수준 통합과 오래된 이력의 계층형 압축, 원본 탐색의 회복 가능성을 정의한다. 세부 근거를 재조회할 수 있다는 주장 자체에는 신규성을 부여하지 않는다. [Hippocam v1](https://arxiv.org/html/2610.12124v1)
- [통합 선행연구](design-integration-review-v0.1.md)는 ToolAtlas의 방법과 코드 접근 상태, H-EPM과 CLS 고정 코드, Engram 계열과 Nested Learning, 그래프/텍스트 비교를 기록한다. [수정 선행성](revision-prior-art-v0.1.md)에서 TMS·provenance·증분 view maintenance 및 unlearning과의 중복을 반영했다. 추가 방법의 실행 재현과 논문의 신규성 판정은 이 설계 릴리스와 구별한다.
