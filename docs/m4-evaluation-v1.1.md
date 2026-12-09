# M4 평가 v1.1 · 수용률과 오류 위험

2026-12-09. [아키텍처 v1.0](pre-gb10-design-v1.0.md)의 첫 합성 실험에 적용하는 평가 수정이다. [구현·분할·비용 계약](pre-gb10-experiment-v1.0.md)을 따르고, 확인용 최종 평가의 정답 열람 방식을 이 문서에서 정한다. 사전 등록부터 실행까지 [기록 020–021](../research-history/autoresearch-program.md#실행-020--2026-12-09)에 남겼다.

## 1. 기존 기준의 동시 충족 가능성

동결 환경에서 가능한 결과의 조건부 분포를 아는 이상적 예측기를 놓고 계산했다. 최종 분할의 네 family, reset당 16개 호출 위치, 다섯 문맥 비트의 32가지 값을 조합한 2,048개 동등 질량 상태를 열거했다. 상태에는 세 번째 호출의 고정 조합을 적용했다. 각 상태에서 네 결과 분기의 가중치를 16비트 정수 구간으로 정확히 합산했다. 별도 난수 draw가 계약대로 독립이고 예측기가 현재 호출의 결과·결측 실현값을 미리 볼 수 없다고 가정한다. [계산 코드](../research/reference/freeze-feasibility-v1.mjs) · [정확 분수 결과](../research/results/rtm-v1-feasibility.json)

문맥 (x)와 예측 범주 (y)에서 성공적으로 관측된 정답 확률은 `P(Y=y | x) × (1 − P(missing | Y=y))`다. v1 판정은 나머지 경우를 오답으로 센다. 문맥별로 가장 높은 값을 고른 뒤 큰 순으로 수용하면, 주어진 수용률에서 관측된 정답 수가 최대다. 낮은 문맥을 수용할 때 더 높은 문맥을 기권하는 정책은 두 문맥의 수용 여부를 교환하면 같은 수용률에서 오류를 줄일 수 있다. 동률과 마지막 상태의 분할 수용을 허용했다. 지원 그룹 및 모델 신뢰도 제한까지 완화했으므로, 수치는 실제 모델에 유리한 경계다.

| 평가에 사용하는 라벨 | 수용률 25%의 최저 오류율 | 수용률 50%의 최저 오류율 | 오류율 10%의 최대 수용률 |
| --- | ---: | ---: | ---: |
| v1 관측 라벨과 결측 최악값 | **20.38%** | 25.04% | **9.81%** |
| v1.1 평가자 전용 완전 라벨 | **4.32%** | 5.29% | 100% |

따라서 v1의 모집단 목표인 수용률 ≥25%와 오류율 ≤10%는 동시에 성립할 수 없다. 유한 표본이 우연히 경계를 넘는 경우는 통계 보장의 오류 가능성에 해당한다. v1.1에서는 전체 결과 분포를 아는 정책이 50%를 수용한다고 가정했을 때, 16,384개 reset과 동시 비교 8개의 보수적 반경을 적용해도 모집단 평균에서 위험 판정의 여유가 0.0534다. 이 계산은 해당 위험·수용률 기준의 가능성을 보인다. 실제 지원 제한, Brier 증분 및 학습 성능은 고정 실험으로 검증한다.

## 2. 확인용 평가와 정보 접근

1. **훈련과 탐색.** 기존 관측 결측률과 독립 reset 분할을 적용한다. 비교군은 같은 관측 라벨과 공개 입력을 받는다. 완전 라벨과 비공개 seed는 평가 계정의 별도 저장소에 둔다.
2. **사전 고정.** 평가자는 최종 그룹과 질의 ID의 완전 라벨 목록을 만든다. 별도 256비트 비밀 salt와 함께 SHA-256 commitment를 계산한다. 라벨 목록과 salt의 접근 권한은 평가 계정으로 제한한다. 후보·대조군의 확률, 지원 요약과 동일 물리 holdout ID를 고정한 뒤 commitment를 같은 receipt에 묶는다.
3. **일회성 판정.** receipt를 기록한 뒤 평가 계정 안에서만 라벨을 읽는다. commitment와 일치하는 완전 라벨로 기존 정수 Brier gain·수용률·위험을 계산한다. gain .01, coverage .25, risk .10 및 다중 비교 경계는 계승한다. GitHub에는 집계, 매니페스트의 digest와 실행 버전을 기록한다. [평가 참조](../research/reference/freeze-gold-evaluation-v1.1.mjs)
4. **해석.** 결측에 민감한 v1 최악값은 별도 민감도 지표로 보고할 수 있다. 실제 결과를 본 뒤 임계값을 조정하려면 새로운 사전 등록과 독립 holdout을 사용한다.

참조는 고정 예제에서 정상 완전 라벨, 결측·변조 거부, 실패 후 재공개 금지 및 평가 버전 간 holdout 재사용 거부를 확인한다. 운영에서의 평가 계정과 학습 계정 분리는 실행 환경의 접근 제어로 검증한다. 수용률과 위험의 정의에는 selective classification의 일반 형식을 사용했다. [Geifman·El-Yaniv, 2017](https://arxiv.org/abs/1705.08500)

```sh
node research/reference/freeze-feasibility-v1.mjs
node research/reference/freeze-gold-evaluation-v1.1.mjs
```

## 3. 전체 크기의 입력과 예측 인계

평가 계정에서 `prepare`를 실행한다. `PRIVATE_DIR`은 평가 계정의 비공개 저장소에 만들 새 디렉터리다. 준비 명령은 그룹별 난수 시드와 라벨을 이 디렉터리에 기록한다. 예측 작업자에게는 `PUBLIC_MANIFEST`만 전달한다. 16,384개 최종 reset마다 질문 ID와 16개 공개 범주 벡터가 들어 있다. 전체 파일의 SHA-256과 salted 라벨 commitment를 기록한다.

```sh
node research/runtime/m4-gold-handoff.mjs prepare PRIVATE_DIR PUBLIC_MANIFEST
node research/runtime/m4-gold-handoff.mjs score PRIVATE_DIR PUBLIC_MANIFEST SUBMISSION
```

`SUBMISSION` JSON에는 `publicDigest`, `plan`, `support`를 넣는다. `plan`의 `searchGroups`에는 실제 탐색 reset ID를 넣고, `holdoutGroups`에는 공개 입력과 같은 순서로 그룹 `id`와 `queries`를 넣는다. 질의 항목은 `id`와 5개 클래스의 `baseline` 확률이다. `candidates`의 각 항목은 후보 `id`와 같은 질의 ID로 연결한 `forecasts` 배열을 담으며, 예측 항목은 `id`와 확률 `p`를 제공한다. `alpha`는 0.05, `minGain`은 0.01이다. `support`의 항목에는 동일한 질의 `id`, `knownGroups`, `totalGroups`, `completeScope`를 넣는다. 이 값은 사전 고정한 실행에서 확보한다. 평가자는 제출 파일 전체의 SHA-256을 기존의 예측·정답 commitment와 함께 열린 영수증에 묶는다.

공개 시드 리허설은 `node research/runtime/m4-gold-rehearsal.mjs`로 실행한다. 이 실행은 임시 디렉터리에서 생성·제출·채점·재개봉 거부를 검증한다.

행동 정책을 비교하는 새 사전 등록에서는 `plan.actionConfidencePercent`를 후보 ID에서 정수 60 또는 90으로 가는 객체로 제출할 수 있다. 생략한 후보에는 60을 적용한다. 이 값은 정수화한 최상위 확률을 수용하는 경계이며 예측 분포, 지원 증명, Brier 점수에는 영향을 주지 않는다. 평가자는 경계를 라벨 공개 전에 결정 영수증에 묶는다. [공개 정책 비교 123](autoresearch-cycle-v1.md#예측-분포를-보존한-선택적-수용)

학습한 A/B와 단위 교호항의 공개 리허설에서는 아래 명령으로 128개 입력 상태의 예측을 저장하고, 공개 입력 파일에서 제출을 만든다. 두 번째 명령은 첫 번째 명령의 확률과 지원 요약만 사용하며 평가 계정에 전달할 제출 파일을 생성한다. [학습 비교 124](autoresearch-cycle-v1.md#학습한-track-ab의-최종-family-전이)

```sh
node research/reference/m4-pilot-cohort.mjs | node research/runtime/m4-full-observed.mjs cpu --verify research/results/rtm-autoresearch-091.json --export-forecasts FORECASTS
node research/runtime/m4-gold-learned.mjs submit PUBLIC_MANIFEST FORECASTS SUBMISSION
```

조건부 사전분포를 사용하는 공개 비교 125는 `m4-full-observed.mjs cpu --unit-prior --export-forecasts FORECASTS`로 같은 형식의 예측을 만든다. `submit`은 사전 등록한 여덟 비교를 읽고 동일한 0.90 행동 신뢰도 기준을 적용한다. [공개 잔차 비교 125](autoresearch-cycle-v1.md#단위-교호항을-조건부-사전분포로-둔-잔차-학습)
