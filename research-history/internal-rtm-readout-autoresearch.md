# 내부 RTM 판독과 정확 합산 비교

관계 발견, 승인된 개입, 리비전별 기억 쓰기와 정정은 기존 설계를 사용합니다. 이 실험은 다음 도구 결과를 예측하는 마지막 판독을 바꿉니다. 기존 R674·R677에서 이식 어댑터는 학습된 관계 분포의 정확 합산보다 평균 오차가 컸습니다. [원래 개념](../docs/concept-freeze-v0.3.md) · [이전 비교](cross-backbone-autoresearch.md)

이진 사건의 실제 조건부 확률을 `q`, 제출 확률을 `p`라 하면 조건부 Brier는 `q(1−q)+(p−q)²`입니다. 따라서 정확 합산이 이미 실제 조건부 확률을 표현한다면 같은 정보에서 이길 수 없습니다. 여기서 정확 합산은 학습된 관계 분포에 대한 연산입니다. 이 분포가 누락한 상호작용이나 신뢰도 차이를 서명된 관측으로부터 재현성 있게 학습할 수 있는지 시험합니다.

## R678 개발 비교 등록

이미 공개한 R669·R674·R677 요청을 각각 하나의 집단으로 취급합니다. 한 집단을 평가할 때 나머지 둘로 학습합니다. 판독에는 현재 리비전의 관계 확률과 관측에서 도출한 구조·경험 빈도·정정 이전을 쓰지 않는 대조 확률, 요청의 경로·목표 위치를 공급합니다. 도구명, 스코프 ID, 집단, 보류 결과는 입력 특성에서 제외합니다. 출력은 정확 합산의 로그 오즈를 시작점으로 하고, 보정은 로그 오즈 절대값 1 이하로 제한합니다.

아래 판독을 고정된 입력, Brier 채점, 가중치와 계산 예산으로 비교합니다. 학습은 200회 갱신과 시드 67801을 사용합니다. 모델 비교에는 검증한 R672 Qwen 2B와 R675 OLMo 2 1B 브리지를 사용합니다.

- 정확 합산과 기존 제품 판독.
- 같은 특성을 받는 선형 보정과 폭 16의 소형 신경 보정.
- 동결 모델이 RTM 관계 벡터를 주입받은 뒤 마지막 은닉 상태에서 읽는 내부 보정. 관계 주입을 끈 같은 모델과 같은 보정기를 함께 채점합니다.

세 집단을 합친 Brier로 신경 후보를 고릅니다. 정확 합산과 가장 좋은 비모델 보정 둘 다에 평균 개선이 있으며, 세 집단 중 둘 이상에서 두 대조보다 낮은 오차가 나오면 우선 후보로 기록합니다. 한 가지 기준에 미달해도 표본의 진단과 독립 시험에 활용할 수 있게 전체 결과를 보존합니다.

### R678 결과

GB10에서 Qwen 2B와 OLMo 2 1B의 실제 내부 상태를 기록했습니다. 과거 요청 3,072건에서 한 집단씩 제외하고 채점했습니다. 정확 합산의 Brier는 `0.15692`, 선형 직접 보정은 `0.16030`, 소형 신경 직접 보정은 `0.17855`였습니다. 내부 후보 중 OLMo 2 1B가 `0.17657`, Qwen 2B가 `0.17748`이었습니다. OLMo 후보에서 관계 주입을 끄면 `0.17980`이었습니다. 이 후보가 관계 주입으로 얻은 개선은 정확 합산 대비 늘어난 오차를 상쇄하지 못했습니다. 세 집단 모두에서 정확 합산과 선형 보정을 함께 이긴 내부 후보는 없었습니다. [집단별 점수](../research/results/rtm-autoresearch-678-internal-readout.json)

## R679 독립 전향 시험 등록

새 네임스페이스의 OpenAPI·MCP 스코프 16개에서 새 도구 구현 네 종을 각각 실제 호출합니다. 각 스코프의 64개 목표 결과를 제공하기 전에 승인·개입 증거만 수집합니다. 개발 결과를 본 뒤 최대 한 신경 후보와 가장 강한 비모델 후보를 고정해 비교하고, 정확 합산과 기존 제품 판독을 함께 공개 전에 봉인합니다. 모델 입력은 동일한 정정 증거에서 파생합니다. 판독이 일반 프롬프트의 답변 위치 로짓을 보존하는지 확인합니다.

채택 기준은 정확 합산과 같은 정보를 받은 가장 좋은 비모델 보정에 모두 Brier 개선 `0.002` 이상, 도구와 스코프 묶음의 쌍체 95% 구간 하한 양수, 미학습 구조에서 두 비교 대비 평균 열화 없음, 1,024건 예측입니다. 사전 기준에 따라 성능이 오르거나 오르지 않은 이유를 남깁니다. 개발 후보를 고정한 뒤 새로운 결과를 열어 재학습하지 않습니다. [Autoresearch의 고정 평가와 반복 방식](https://github.com/karpathy/autoresearch)

개발 순위의 내부 후보 OLMo 2 1B와 직접 선형 보정을 이 독립 시험의 진단 후보로 고정합니다. 개발 채택 기준에 미달한 상태와 독립 시험 결과를 모두 기록합니다.

### R679 결과

16개 OpenAPI·MCP 스코프에 대해 1,024개의 예측을 봉인한 뒤 목표 호출을 실행했습니다. 내부 OLMo 판독의 Brier는 `0.16201`, 동일 정보를 받은 선형 판독은 `0.14260`, 관계 분포의 정확 합산은 `0.14218`이었습니다. 정확 합산 대비 내부 후보의 개선에 대한 쌍체 95% 구간은 `[−0.02497, −0.01471]`이었습니다. 관계 주입을 끈 내부 판독은 `0.16208`이었고, 주입으로 얻은 개선 구간은 `[−0.00614, 0.00620]`이었습니다. 전체 1,024건에 확률을 제출했고 공개 일반 문항 612건의 로짓은 보존했습니다. 도구 효용의 두 사전 기준에는 미달했습니다. Mac과 GB10에서 다시 채점한 출력은 바이트 단위로 일치했습니다. [예측 봉인 커밋](https://github.com/JDeun/relational-tool-memory/commit/db0d9cc676b90356bd24eaf7ab8c7f67f0ef759d) · [채점 결과](../research/results/rtm-autoresearch-679-internal-readout.json) · [서명된 실행 원본](../research/results/rtm-autoresearch-679-internal-readout-evidence.json.gz)

## R680 보정 자유도 축소 등록

R678에서는 동일 정보의 선형 보정이 너비 16의 판독보다 오차가 낮았습니다. R680에서는 과도한 보정이 다른 공급자 집단에 전이되지 않는다는 가설을 시험합니다. 정확 합산 주위에서 Brier 손실을 선형화하고, 가중 회귀의 정규화 강도를 `0.1`, `1`, `10`으로 고정합니다. 로그 오즈 교정은 `0.25`로 제한합니다. 모델 쪽 특성은 같은 입력의 관계 주입 전후 은닉 상태 차이입니다. 비모델 대조에는 같은 정규화와 동일한 명시 특성을 사용합니다. 기존 세 집단에서 한 집단을 차례로 제외하고, R679 보류 결과 접근 전에 R680 개발 비교를 수행합니다. 독립 채택 기준은 R679와 동일합니다.

### R680 결과

보정 자유도를 줄이면 내부 후보도 정확 합산에 가까워졌습니다. 가장 강한 정규화에서 내부 OLMo는 평균 Brier `0.1569291`, 직접 회귀는 `0.1569271`, 정확 합산은 `0.1569237`이었습니다. 세 가지 강도와 두 백본에서 내부 후보가 집단을 합친 정확 합산 점수를 이기지 못했습니다. [강도별 재생 결과](../research/results/rtm-autoresearch-680-readout-ridge.json)

## R681 실제 생성 규칙에서 기대 개선 폭 계산

통제 공급자의 정책 생성 규칙을 알고 있을 때 가능한 최적 조건부 확률도 계산했습니다. 승인 조건과 서명된 비목표 관측을 고정하고, 가능한 파서 마스크를 해당 정책의 생성 확률로 합산했습니다. 각 마스크를 관측과 대조할 때는 파서의 실제 결과를 사용했습니다. 이 계산에는 목표 결과나 정책 시드가 필요하지 않습니다. 정확 합산 `p`와 최적 확률 `q`의 각 요청별 `(p−q)²` 평균이 이 생성 규칙에서 줄일 수 있는 기대 Brier 오차입니다.

R669·R677·R679의 기대 개선 상한은 각각 `0.000413`, `0.000391`, `0.000449`로 채택 기준 `0.002`에 못 미쳤습니다. R674는 `0.018181`이었습니다. 이 집단의 Decimal 도구에는 `.1234`처럼 선행 숫자가 0일 때 유효 자릿수가 네 자리라서 양쪽 모드 모두 성공하는 입력이 섞여 있었습니다. 실제 도구 결과가 같은 경우에는 그 결과로 실행 모드를 추론할 수 없습니다. 이론 계산은 알려진 통제 공급자의 생성 규칙에 적용됩니다. [집단별 기대 오차](../research/results/rtm-autoresearch-681-parser-bayes-bound.json) · [계산 코드](../research/evaluations/rtm_internal_readout_oracle.py)

## R682·R683 도구 관측의 판별력 검증 등록

두 모드를 독립적으로 설정할 수 있는 검사 환경에서 같은 페이로드를 양쪽으로 실행합니다. 양쪽 결과가 같으면 해당 관측에 모드 정보가 없다고 표시하고, 다르면 관측에서 모드를 확인합니다. 현재 증거와 버전 전후 기록에 같은 규칙을 적용합니다. 목표 요청의 실제 정책 모드는 공개 전까지 공급자에 묻지 않습니다. 두 모드 검사는 후보와 직접 계산이 공유하는 추가 근거입니다.

기존 R674 원본에서는 관측을 정정한 뒤 확률이 얼마나 달라지는지 재생합니다. 새 R683은 다른 스코프 키·정책 인스턴스와 네 로컬 도구의 독립 OpenAPI·MCP 공급자를 사용합니다. 두 도구에는 검사 페이로드 조건에 따라 두 모드가 같은 결과를 내는 경우를 섞습니다. 16개 스코프의 1,024건에서 기존 합산, 목표 페이로드의 매핑만 적용한 합산, 정정된 기억의 정확 합산, 그 정정된 기억을 모델 내부에서 읽는 동결 OLMo 2 1B를 함께 봉인합니다. 보정 계수와 어댑터는 R675를 사용합니다.

정정된 관계 기억의 개선은 기존 합산 대비 Brier 감소 `0.002` 이상과 95% 쌍체 구간 하한 양수로 판단합니다. 내부 판독의 추가 개선은 같은 정정 근거를 합산한 대조군 대비 개선 `0.002` 이상, 95% 쌍체 구간 하한 양수, 새 구조군에서 평균 열화 없음으로 판단합니다. 공개 일반 612문항의 로짓과 1,024건 확률 제출을 확인합니다.

R683 관측 수집에서 기존 학습 분포가 일부 요청을 보류했습니다. 목표 결과 접근 전에 정정 분포에도 기존 확신도 `0.85`를 동일하게 적용하도록 기록합니다. 두 통제 모드의 목표 결과가 같으면 이 독립 검사로 확인한 상수 확률을 사용합니다. 전체 오차는 동일한 요청에서 읽은 연구용 원시 확률로 계산하고, 기존과 정정 분포의 보류 여부는 별도로 봉인합니다. 정정 분포의 유효 예측 범위가 1,024건에 못 미치면 내부 채택 기준에 미달합니다.

### R682 재생 결과

R674 보류 1,024건 중 30건에서 통제 검사 두 모드의 목표 페이로드 결과가 같았습니다. 기존 합산의 Brier `0.16981`이 목표의 결과 매핑만 반영하면 `0.15436`, 비판별 관측을 리비전 추론에서도 분리하면 `0.15150`으로 낮아졌습니다. 기존 합산 대비 개선의 쌍체 95% 구간은 `[0.01448, 0.02202]`, 목표 매핑만 한 경우 대비 개선 구간은 `[0.00117, 0.00460]`이었습니다. 모든 검사가 모드를 구분한 R677에서는 정정 전후 점수가 같았고, 마스킹한 업데이트는 원래의 전체 관측 사후분포를 수치 허용 오차 `1e-12` 안에서 재현했습니다. [R674 재생](../research/results/rtm-autoresearch-682-instrument-replay-674.json) · [R677 대조 재생](../research/results/rtm-autoresearch-682-instrument-replay-677.json)

### R683 독립 시험 결과

공동 봉인을 GitHub에서 확인한 뒤 OpenAPI·MCP 16개 스코프에서 목표 정책으로 1,024건을 실제 실행했습니다. 211건의 목표 페이로드는 두 통제 모드에서 같은 결과를 냈습니다. 보정 근거는 현재 스코프의 실제 정책에서 독립된 두 고정 모드로 검사해 얻었습니다. 그 검사 근거를 받은 세 방식과 기존 방식의 점수는 아래와 같습니다. [결과 공개 전 봉인 커밋](https://github.com/JDeun/relational-tool-memory/commit/d211a01608581c44b41bc35bac189d51222eb584) · [공동 봉인](../research/results/rtm-autoresearch-683-forecast-commitment.json)

| 판독 | 도구 Brier |
| --- | ---: |
| 기존 관계 분포의 정확 합산 | 0.21296 |
| 추가 검사를 목표 페이로드의 결과 매핑에만 활용 | 0.15130 |
| 관측과 기억 정정 후 OLMo 2 1B 내부 판독 | 0.12738 |
| 같은 관측과 기억 정정 후 정확 합산 | 0.12496 |

정정된 기억의 정확 합산은 기존 합산 대비 `0.08800` 개선됐고 쌍체 95% 구간은 `[0.08148, 0.09460]`이었습니다. 같은 근거를 목표 페이로드의 결과 매핑에만 적용한 경우보다 기억까지 정정했을 때 `0.02634` 더 개선됐으며 구간은 `[0.02147, 0.03120]`이었습니다. 예측 범위는 `960/1,024`에서 `1,024/1,024`로 늘었습니다. 기존 합산과의 점수 차이에는 새 통제 검사 근거의 효과가 포함됩니다.

같은 정정된 기억을 읽은 내부 판독은 정확 합산보다 Brier가 `0.00242` 높았습니다. 정확 합산 대비 내부 판독 개선 구간은 `[−0.00351, −0.00132]`로 사전 기준에 미달했습니다. OLMo의 공개 일반 문항 612건에서 응답 로짓이 같았고, Mac과 GB10의 서명 검증과 채점 출력은 바이트 단위로 일치했습니다. 통제 생성 규칙의 기대 오차를 계산하면 정정한 관계 분포를 합산한 뒤 남는 개선 상한은 `0.000311`이었습니다. [채점 결과](../research/results/rtm-autoresearch-683-instrument-aware-readout.json) · [서명된 예측·실행 원본](../research/results/rtm-autoresearch-683-instrument-aware-evidence.json.gz) · [기대 오차 계산](../research/results/rtm-autoresearch-683-parser-bayes-bound.json)

## 재현

로컬 PyTorch 환경에서 다음 명령으로 서명, 예측 봉인과 채점을 다시 확인합니다. `dataset`은 기존 제품과 두 전향 시험의 공개 기록만 읽습니다. R678의 판독은 GB10에서 계산한 [동결 모델 내부 상태](../research/results/rtm-autoresearch-678-input-states/)로 재현합니다.

```sh
export PYTHONPATH=".:tests:research/runtime:research/evaluations"
RTM_WEIGHTS=research/models/rtm-paired-revision.safetensors
RTM_STATES=research/results/rtm-autoresearch-678-input-states
python research/evaluations/rtm_internal_readout.py --revision-weights "$RTM_WEIGHTS" dataset \
  --archives research/results/rtm-autoresearch-669-product-evidence-gb10.json.gz \
  research/results/rtm-autoresearch-674-fresh-tool-evidence-gb10.json.gz \
  research/results/rtm-autoresearch-677-fresh-tool-evidence-gb10.json.gz \
  --output "$RTM_DEV_SET"
python research/evaluations/rtm_internal_readout.py --revision-weights "$RTM_WEIGHTS" screen \
  --data "$RTM_DEV_SET" --features "$RTM_STATES/qwen-2b.json.gz" "$RTM_STATES/olmo-1b.json.gz"
python research/evaluations/rtm_internal_readout.py --revision-weights "$RTM_WEIGHTS" audit \
  --data research/results/rtm-autoresearch-679-internal-readout-evidence.json.gz
python research/evaluations/rtm_instrument_aware_readout.py --revision-weights "$RTM_WEIGHTS" replay \
  --data research/results/rtm-autoresearch-674-fresh-tool-evidence-gb10.json.gz
python research/evaluations/rtm_instrument_aware_readout.py --revision-weights "$RTM_WEIGHTS" audit \
  --data research/results/rtm-autoresearch-683-instrument-aware-evidence.json.gz
```

`RTM_DEV_SET`은 새 출력 파일 경로입니다. [R679의 동결 판독 가중치](../research/models/rtm-r679-readouts.safetensors)는 [공개 전 봉인](../research/results/rtm-autoresearch-679-forecast-commitment.json)의 SHA-256에 연결돼 있습니다.
