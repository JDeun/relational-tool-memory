# 새로운 파서에서 학습형 관계 기억의 추가 가치

## R648 새 실행 도구와 공통 근거를 사용한 전향 비교

R617의 학습 규칙과 R618의 동결 Qwen 판독을 유지한다. 학습에는 기존 R604의 첫 정책 버전에서 실제 실행하고 서명을 검증한 192건을 사용한다. 보류 정책은 새 네임스페이스와 새 시드의 512건으로 고정한다. 기존 승인 상태와 파서 프로필의 표현은 두 비교 방식에 공통으로 준다. 승인 상태와 결과 마스크의 기존·미학습 구조, 정책 유지·반전·재배치·균등 갱신을 각각 유지한다.

보류 결과는 학습에 사용하지 않은 네 실행 구현에서 받는다. 이메일 헤더, IP 네트워크, 소수 자릿수, 고정 이진 프레임을 표준 라이브러리가 실제로 읽는다. 각각의 엄격·완화 설정이 같은 도구의 결과를 바꾸는지 확인한다. OpenAPI와 MCP는 중첩이 다른 스키마로 같은 승인 요청을 받는다. 실험기는 정규화한 요청과 서명된 승인·경로·파서 결과를 대조한다. 스코프와 경로당 동일한 네 승인 상태의 쌍 검사 영수증을 모든 방식에 주고, 각 보류 요청의 목적지 결과를 읽기 전에 수치 판독과 동결 Qwen 확률을 함께 봉인한다.

주 대조는 같은 허용 구조에 균등 질량을 둔 직접 계산이다. 같은 과거 서명으로 만든 경험 빈도와 동일 후보 구조를 결합한 대조도 추가한다. 목적지 근거만으로 시작한 직접 계산과 균등 예측까지 네 대조의 Brier 개선 95% 쌍체 구간 하한이 양수여야 한다. 같은 구조의 직접 계산 대비 평균 개선은 최소 0.005여야 하고, 미학습 정책 구조에서 네 대조보다 평균 오차가 높아지면 채택하지 않는다. 도구별로 같은 구조의 직접 계산보다 Brier가 0.01을 초과해 나빠지면 채택하지 않는다.

모델과 수치 학습형의 확률 차이는 최대 0.02 이하여야 한다. 결정 전에 쓴 검사 근거를 철회한 64건 중 최소 12건에서 확률이 0.005 이상 달라져야 한다. 독립 서명으로 같은 검사를 재실행하면 64건의 내부 관계 배열과 판독이 복원되어야 한다. 일반 질의 네 건의 전체 어휘 로짓과 공통 접두사 상태는 정확히 보존돼야 한다. Mac CPU와 GB10 CUDA에서 같은 후보 조건을 실행한다. 이 판정은 승인 범위의 섀도 예측 효용을 평가하며, 제품의 확정 예측 정책은 이 실험에서 변경하지 않는다.

### R648 결과

장치마다 새 도구의 512개 결과를 별도로 채점하고 실제 호출 3,904건을 기록했습니다. 두 판독 모두 목적지 결과가 나오기 전에 봉인했습니다. GB10의 Qwen 관계 판독 Brier는 0.19340이었습니다. 같은 허용 구조의 직접 계산은 0.19560, 같은 과거 관측을 이용한 경험 빈도는 0.19367, 목적지 근거만 읽은 직접 계산은 0.24780, 균등 예측은 0.25000이었습니다.

같은 구조의 직접 계산 대비 전체 Brier 개선은 0.00220이고 95% 구간은 [-0.00586, 0.01055]였습니다. 경험 빈도 대비 개선은 0.00027이고 구간은 [-0.00766, 0.00850]였습니다. 미학습 구조 256건에서 같은 구조의 직접 계산 대비 Brier 개선은 0.00827이었습니다. 이메일 헤더, IP 네트워크, 소수 자릿수의 평균 오차는 줄었고, 고정 이진 프레임은 0.01306 커져 허용 한도 0.01을 넘었습니다. 같은 근거의 주요 대조와 도구별 기준에 미달해 채택하지 않았습니다.

Mac과 GB10에서 보류 결과를 포함한 모든 실제 서명 기록과 채택 판정이 일치했습니다. 장치 간 Qwen 확률 차이는 최대 0.0000457이었습니다. 두 장치에서 검사 근거를 철회한 64건 중 58건에서 확률이 0.005 이상 변했고, 같은 검사를 새로운 서명으로 재실행하자 64건 모두의 내부 관계 배열과 확률이 복원됐습니다. 검사 전후 일반 질의 네 건의 전체 로짓과 공통 접두사 상태는 정확히 일치했습니다. [GB10 봉인 기록](../research/results/rtm-autoresearch-648-gb10.json.gz) · [Mac 봉인 기록](../research/results/rtm-autoresearch-648-mac.json.gz)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime:$PWD/research/evaluations"
python research/evaluations/rtm_parser_memory_holdout.py \
  --history research/results/rtm-autoresearch-604-calibration.json.gz \
  --source research/models/r604/calibrator.json --checkpoint "$CHECKPOINT" \
  --weights research/models/rtm-persistent-sparse.safetensors --device cuda \
  --release "$(git rev-parse --short HEAD)" > /tmp/rtm-648.json.gz
python research/evaluations/rtm_parser_memory_holdout.py --audit /tmp/rtm-648.json.gz \
  --history research/results/rtm-autoresearch-604-calibration.json.gz \
  --source research/models/r604/calibrator.json
```

## R649 실제 검사로 학습형과 경험 빈도의 비중을 다시 추정

R648에서는 학습형의 Brier 개선이 정책 구조에 따라 달랐다. 새 규칙은 같은 과거 서명을 사용한 학습형과 경험 빈도 직접 판독에 각각 사전 질량 1/2을 준다. 모형 종류와 정책 변화 가설을 함께 열거하고, 각 스코프에서 실제로 읽은 두 경로의 쌍 검사 우도로 동시에 갱신한다. 질의의 승인·검사 결과도 조건화에 사용한다. 과거 학습 데이터와 보류 환경의 실행 결과는 구분한다.

R617과 R648의 기존 서명 기록에서 수치 판독을 진단한다. 채점에는 앞서 등록한 고정 검사 순서의 같은 조사 기록을 쓴다. 학습형 단독, 같은 과거 관측을 쓰는 경험 빈도 단독, 두 확률을 절반씩 평균하는 대조를 비교한다. 두 자료 모두에서 혼합의 전체 Brier가 두 단독 판독의 최솟값과 단순 평균 이하여야 새 네임스페이스의 실제 평가로 이동한다. 별도의 참고 비교로 같은 허용 구조의 균등 가중치를 셋째 모형으로 포함한다. 이전 자료로 후보를 비교하는 진단은 상용 채택 근거에 포함하지 않는다.

### R649 결과

| 서명 기록 | 학습형 | 같은 과거 관측의 직접 계산 | 두 확률의 단순 평균 | 실제 검사로 비중을 갱신한 혼합 |
| --- | ---: | ---: | ---: | ---: |
| R617 | 0.20222 | 0.20744 | 0.20276 | 0.20338 |
| R648 | 0.19340 | 0.19367 | 0.19031 | 0.18865 |

R648의 혼합은 단독 판독 두 방식과 단순 평균을 개선했습니다. 경험 빈도 대비 개선은 0.00502였고 95% 구간은 [-0.00058, 0.01084]였습니다. R617에서는 학습형과 단순 평균보다 오차가 높아 새 실제 시험으로 넘어가는 조건에 미달했습니다. 세 번째 모형을 넣은 참고 혼합도 R617에서는 Brier가 0.20416이었습니다. [모형별·정책 구조별 결과](../research/results/rtm-autoresearch-649-parser-evidence-mixture.json)

```sh
python research/evaluations/rtm_parser_evidence_mixture.py \
  --history research/results/rtm-autoresearch-604-calibration.json.gz \
  --source research/models/r604/calibrator.json \
  --tape research/results/rtm-autoresearch-617-mac.json.gz \
  --tape research/results/rtm-autoresearch-648-gb10.json.gz
```

## R654 서명된 조건부 예측을 직접 학습하는 판독기 선택

R648에서는 결과 배열의 결합 우도를 적합한 가중치와 과거의 질의 조건부 손실까지 사용한 가중치의 성능이 달랐다. 새로운 후보의 학습에는 기존 R604 첫 정책 버전의 서명 영수증 192개만 사용한다. 각 기록에서 실제로 확인한 좌표 하나를 가리고, 나머지 좌표를 조건으로 그 좌표의 값을 예측한다. 기록당 가린 좌표들의 조건부 Brier를 평균해 기존 결합 음의 로그우도와 같은 비중으로 더한다. 기존 관계 특징·정규화·허용 구조는 그대로 쓴다. 같은 사전 구조에 넣은 R604의 동결 질의 가중치와 두 모형의 사전 배열을 절반씩 합한 경우도 후보에 둔다.

R616, R617, R648의 기존 서명 기록을 개발 평가로 사용한다. 모든 후보와 대조는 같은 고정 조사 순서의 쌍 검사 및 같은 과거 기록을 받는다. 세 기록에서 평균 Brier가 두 직접 판독보다 낮고, 각 기록에서 기존 학습형과 두 직접 판독 중 가장 좋은 값보다 0.008을 초과해 나빠지지 않아야 한다. 지원 조건을 충족한 후보 중 세 기록의 평균 Brier가 최소인 하나를 후속 실제 시험 전에 고정한다. 이전 기록의 결과로 새 도구에서의 채택을 판정하지 않는다.

### R654 결과

| 개발 기록 | 같은 구조의 직접 계산 | 같은 과거 기록의 경험 빈도 | 기존 학습형 | 가린 좌표를 직접 학습 | 동결 질의 가중치 | 두 질의 배열의 반반 혼합 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R616 | 0.19158 | 0.18723 | 0.18951 | 0.19004 | 0.18129 | 0.18306 |
| R617 | 0.21035 | 0.20744 | 0.20222 | 0.20246 | 0.20892 | 0.20577 |
| R648 | 0.19560 | 0.19367 | 0.19340 | 0.19412 | 0.18794 | 0.18737 |

가린 좌표를 더 읽게 한 단독 가중치는 기존 학습형을 이기지 못했습니다. 두 질의 관계 배열을 반반 합한 후보의 세 기록 평균 Brier는 0.19207로 후보 중 가장 낮았고, 등록된 세 기록의 최대 허용 손실 기준도 통과했습니다. 동일 스코프의 현장 증거를 읽기 전에 관계 배열을 합하는 규칙을 다음 시험에 고정했습니다. [학습 계수, 원본 해시와 선택 판정](../research/results/rtm-autoresearch-654-parser-query-supervision.json)

## R655 선택한 질의 관계 배열의 새 도구 전향 검증

R654의 선택 아티팩트와 원본 학습 기록의 SHA-256을 확인하고 선택한 후보 하나를 고정한다. 새 네임스페이스 두 개의 정책 512개씩에서 gzip 스트림, 파이썬 타입 주석, 문자열 토큰화, Base64 검증을 실제 구현으로 실행한다. 파이썬 구문과 문자열 토큰은 분석만 한다. 두 스코프 계열의 일반 상태, 반전, 재배치, 갱신 상태에 관한 결과는 학습 및 후보 선택에 쓰지 않는다. 각각의 OpenAPI·MCP 경로에서 실제 서명 쌍 검사와 동일한 미리보기 정보를 모든 방식에 준다. 각 네임스페이스에서 미사용 질의 512건의 모델 확률을 먼저 봉인한 뒤 실제 결과를 읽는다.

두 네임스페이스의 1,024건을 합쳐 기존 채택 기준으로 판정한다. 같은 구조의 직접 계산 대비 Brier 개선은 최소 0.005이고, 같은 정보의 직접 계산 두 방식과 목적지 기록만 쓴 대조, 균등 예측의 95% 쌍체 구간 하한은 모두 양수여야 한다. 부트스트랩은 기존 스코프와 도구의 8개 연속 정책 묶음을 네임스페이스별로 독립 재표집한다. 미학습 정책 구조에서 네 대조 대비 Brier 열화가 없어야 하며, 각 도구와 각 네임스페이스에서 두 강한 직접 대조보다 0.01을 초과해 나빠지면 채택하지 않는다.

동결 Qwen과 수치 관계 배열의 확률 차이 상한은 0.02다. 네임스페이스마다 64개 재실행의 관계 배열과 확률을 모두 복원하고, 근거를 철회한 경우 12건 이상에서 확률이 0.005 이상 변해야 한다. 기존 일반 질의 로짓과 접두사 상태를 확인한다. Mac CPU와 GB10 CUDA에서 별도로 실제 실행하며, 장치 간 영수증·결과가 같고 확률 차이는 최대 0.002 이내여야 한다.

### R655 결과

새 도구 네 가지의 실제 결과 1,024건에서 GB10의 동결 Qwen 관계 판독 Brier가 0.19281이었습니다. 같은 구조의 직접 계산 0.19865 대비 개선은 0.00584였고 95% 구간은 [0.00209, 0.00959]였습니다. 같은 과거 기록을 쓴 경험 빈도 0.19700 대비 개선은 0.00419였고 95% 구간은 [0.00095, 0.00736]였습니다. 목적지 기록만 쓴 직접 계산의 Brier는 0.24830이었습니다. 두 직접 대조에 대해 도구 네 가지의 평균 오차가 각각 개선됐습니다.

미학습 정책 구조 512건에서 학습형 오차는 같은 구조의 직접 계산보다 0.00131, 같은 과거 기록의 경험 빈도보다 0.00084 높았습니다. 전체 비교·도구별 신뢰도·모델 복원 기준을 충족했으며, 미학습 구조 기준에 미달해 제품 채택을 보류했습니다.

Mac CPU에서도 Brier 0.19281과 같은 채택 판정을 재현했습니다. 장치별 7,808건의 서명 호출에서 보정·보류 실행 기록이 일치했고 예측 확률의 최대 차이는 0.000046이었습니다. 두 장치에서 각각 128건의 모델 관계 배열과 확률을 복원했으며, 일반 질의 로짓과 재사용 접두사 상태가 일치했습니다. [장치별 채점과 대조](../research/results/rtm-autoresearch-655-query-memory-retest.json) · [GB10 A](../research/results/rtm-autoresearch-655-gb10-a.json.gz) · [GB10 B](../research/results/rtm-autoresearch-655-gb10-b.json.gz) · [Mac A](../research/results/rtm-autoresearch-655-mac-a.json.gz) · [Mac B](../research/results/rtm-autoresearch-655-mac-b.json.gz)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime:$PWD/research/evaluations"
for split in a b; do
  python research/evaluations/rtm_query_memory_retest.py --split "$split" \
    --selection research/results/rtm-autoresearch-654-parser-query-supervision.json \
    --history research/results/rtm-autoresearch-604-calibration.json.gz \
    --source research/models/r604/calibrator.json --checkpoint "$CHECKPOINT" \
    --weights research/models/rtm-persistent-sparse.safetensors --device "${RTM_DEVICE:-cuda}" \
    --release "$(git rev-parse --short HEAD)" > "/tmp/rtm-655-$split.json.gz"
done
python research/evaluations/rtm_query_memory_retest.py \
  --selection research/results/rtm-autoresearch-654-parser-query-supervision.json \
  --history research/results/rtm-autoresearch-604-calibration.json.gz \
  --source research/models/r604/calibrator.json \
  --audit /tmp/rtm-655-a.json.gz --audit /tmp/rtm-655-b.json.gz
```

## R656 미학습 구조의 오차 분해와 다른 경로 근거

R655의 사전 봉인 확률과 실제 결과를 사용한다. 통제 정책 생성기의 정확 분포를 아는 진단 참조에서 실제 정책 유형을 주고, 현재 요청의 승인 상태와 검사 결과로 조건화해 기대 Brier의 하한을 계산한다. 각 예측의 기대 Brier는 이 하한과 정확 조건부 확률과의 제곱 차이로 분해한다. 학습형과 직접 판독의 실제 점수 차이에서 기대 점수 차이를 빼 표본 변동을 기록한다. 생성기의 정책 유형·확률은 진단에만 사용한다.

현재 요청에서 이미 실행을 확인한 다른 경로의 결과를 정책 유형의 우도에 포함하는 경우도 재생한다. 학습형·같은 구조의 직접 계산·같은 과거 기록의 경험 빈도 모두에 정규화 방식과 새 근거를 동일하게 적용한다. 다른 경로의 결과를 빼면 기존 수치 확률을 재현해야 한다. 추가 호출과 새 학습 없이 다른 경로 근거가 쓸모 있는지 확인한다. 미학습 구조의 실제 및 기대 Brier에서 학습형과 두 직접 대조의 차이를 비교하며, 이 진단은 제품 채택 판정으로 사용하지 않는다.

### R656 결과

실제 정책 유형을 아는 진단 참조의 전체 기대 Brier 하한은 0.15133이었습니다. 미학습 구조에서 학습형의 기대 오차는 같은 구조 직접 계산보다 0.00535, 같은 과거 기록의 경험 빈도보다 0.00420 높았습니다. 이 실험의 표본 변동은 두 비교에서 관측된 오차 차이를 각각 약 0.00404, 0.00336 줄였습니다.

이미 수집한 다른 경로의 근거도 두 방식에 같이 조건화하자 미학습 구조의 기대 오차 차이는 각각 0.00359, 0.00265로 줄었습니다. 생성기 분포와 네 정책 변화 후보를 아는 진단 참조에서도 두 경로를 읽으면 미학습 구조의 기대 Brier가 0.15274에서 0.14772로 낮아졌습니다. 현재의 학습형 판독과 직접 대조에서 다른 경로 근거의 효과가 일부 확인됐습니다. [기대 오차·관측 오차·비교군별 분해](../research/results/rtm-autoresearch-656-query-memory-regret.json)

## R657 관계 구조 가설마다 학습형과 경험 빈도를 선택

R656에서 다른 경로의 근거를 사용하면 미학습 구조의 기대 격차가 줄었으나 남았다. 다음 후보는 학습 중 관측한 구조 집합에 해당하는 가설만 R654의 학습 관계 배열로 읽는다. 그 집합의 여집합을 설명하는 가설은 같은 과거 관측의 경험 빈도로 읽는다. 현재 정책이 어느 집합에 속하는지는 알려주지 않는다. 두 집합의 사전 질량과 버전 변화 후보는 기존과 같으며, 서명된 실행 결과로 가설마다 우도를 갱신한다.

R617과 R655의 보관된 고정 검사 기록을 재생한다. 비교 방식도 같은 두 경로의 현재 요청 근거를 읽는다. 두 기록 모두에서 같은 구조와 같은 과거 서명의 직접 판독 각각보다 미학습 구조의 기대 Brier가 높아지지 않고, 전체 기대 이득의 두 기록 평균이 두 직접 판독 각각에 대해 0.003 이상일 때 독립된 다음 실행으로 이동한다. 채점에는 알려진 생성기 분포를 사용하되 두 예측 방식에 그 정보를 제공하지 않는다.

### R657 결과

학습형을 기존 구조 가설에만 둔 후보는 R617과 R655에서 미학습 구조의 기대 Brier를 두 직접 대조 대비 줄였습니다. 전체 기대 Brier 개선 평균은 같은 구조의 직접 계산 대비 0.00524, 같은 과거 기록의 경험 빈도 대비 0.00205였습니다. 경험 빈도 대비 0.003을 요구하는 사전 진입 기준에 미달했습니다. 결과는 이미 관측된 실행의 재생입니다. [정책 구조별 대조](../research/results/rtm-autoresearch-657-parser-topology-expert.json)

## R658 구조 후보의 불확실성을 현재 근거까지 유지

R657은 과거 서명으로 추정한 여러 구조 집합의 확률을 파서 배열 하나에 평균합니다. 스코프의 실제 검사에서 구조 가설마다 가능도가 달라도 평균 이전의 구조를 다시 구분할 수 없습니다. R658은 확률이 양수인 구조 집합을 모두 보존하고, 집합·관계 변화 조합의 직접 계산과 학습형을 각각 비교합니다. 집합·변화 조합을 스코프의 서명된 쌍 검사, 이어 현재 요청의 양쪽 경로 관측으로 두 번 갱신합니다. 학습형은 관측 이력이 있는 구조를 설명하는 가설에 R654 배열을, 여집합을 설명하는 가설에 같은 과거 기록의 경험 빈도를 사용합니다. 두 직접 대조도 같은 구조 집합과 변화를 같은 근거로 갱신합니다. 배열을 먼저 평균한 경우 R657의 결과를 같은 수치로 재현해야 합니다.

R617과 R655에 쓰인 기존 서명 기록을 재생합니다. 목적지의 실제 결과와 정책 유형은 실험기에서 채점에만 사용합니다. 각 기록의 미학습 구조에서 학습형의 기대 Brier가 두 공정 대조 이하이고, 두 기록의 전체 기대 Brier 개선 평균이 각각 0.003 이상이어야 새 네임스페이스 평가로 이동합니다. 같은 호출로 얻을 수 있는 효과를 비교하기 위해 추가 도구 호출은 사용하지 않습니다. 집합을 직접 갱신한 이득과 학습형 가중치의 추가 이득을 함께 기록합니다.

### R658 결과

과거 기록과 합치하는 구조 집합 8,800개와 집합당 변화 가설 99개를 평가했습니다. 집합을 먼저 평균한 경우 R657 예측을 허용 오차 0.0000000001 안에서 재현했습니다. 집합을 보존한 학습형은 두 기록의 미학습 구조에서 같은 근거를 읽은 두 직접 방식보다 기대 Brier가 낮았습니다. 경험 빈도 대비 전체 기대 개선은 R617에서 0.00132, R655에서 0.00304, 두 기록 평균 0.00218이었습니다. 집합을 보존한 효과는 기록마다 달랐습니다. 평균 기준 0.003에 미달해 새 실험을 보류했습니다. [집합 갱신 효과와 동일 근거 대조](../research/results/rtm-autoresearch-658-parser-joint-support.json)

## R659 프로필을 돌려도 같은 관계 특징을 학습

R654는 승인·파서의 근접 관계를 프로필 좌표마다 적합합니다. 훈련 기록이 적을 때 새 구조에서도 이어져야 할 관계가 좌표에 따라 달라질 수 있습니다. 승인과 파서의 네 좌표를 동일한 회전·반사로 바꿨을 때 같은 특징값을 갖도록, R654 특징을 여덟 변환의 평균으로 묶습니다. 중복 열을 제거하고 각 열을 기존 특징과 같은 크기로 정규화합니다. 손실, 과거 서명 192건, 마스크 지지 구조, 사전 정책 변화는 R654와 같습니다. 목적지 좌표의 순서 변화는 기존대로 별도 가설로 유지합니다.

후보는 모든 구조 가설에 새로 적합한 모형을 둔 경우와, 관측 이력이 있는 구조 가설에만 적용하고 나머지에는 R657과 같은 경험 빈도를 둔 경우 두 가지입니다. 두 직접 대조는 R657과 같으며 현재 요청의 양쪽 경로 관측을 같은 식으로 적용합니다. R617과 R655의 각 미학습 구조에서 두 대조보다 기대 Brier가 높아지지 않고, 전체 기대 개선의 두 기록 평균이 두 대조 모두에 대해 0.003 이상인 후보만 다음 실제 시험에 진입합니다. 여러 후보가 기준을 충족하면 전체 기대 Brier 평균이 가장 낮은 후보를 고정합니다. 과거 채점에만 정확 정책 유형과 생성 분포를 사용합니다.

### R659 결과

32개 원래 특징을 여덟 좌표 변환에서 값이 같은 여덟 특징으로 줄였습니다. 전체 대칭형의 미학습 구조 기대 Brier는 경험 빈도 대비 R617에서 0.00793 낮았고, R655에서 0.00749 높았습니다. 익숙한 구조에만 대칭형을 사용하면 R655의 열화는 0.00012로 줄었으며, 경험 빈도 대비 전체 개선 평균은 0.00231이었습니다. 두 후보 모두 사전 진입 기준에 미달했습니다. [훈련 계수와 구조별 결과](../research/results/rtm-autoresearch-659-parser-profile-symmetry.json)

## R660 이전 도구의 실제 결과로 학습형 판독 비중 조정

R659에서 좌표 대칭을 공유한 학습형의 이득은 평가 기록에 따라 달랐다. 현재 서명 근거로 계산한 세 예측의 차이에서 학습형을 얼마나 반영할지 학습한다. 세 방식은 R659의 전체 대칭형, 익숙한 구조 가설에만 대칭형을 적용한 판독, 같은 과거 기록의 경험 빈도다. 세 확률의 쌍별 절대 차이와 각 확률의 균등 예측과의 절대 차이를 선형 소프트맥스의 입력으로 쓴다. 계수는 R616과 R648의 서명된 실제 결과에 대한 Brier와 제곱 계수 패널티 0.02를 최소화한다. 환경 ID·도구 이름·실제 구조는 입력에 포함하지 않는다. 세 예측을 상수 비중으로 결합한 학습을 별도 대조한다.

비중 학습에 쓰지 않은 R617과 R655에서 평가한다. 각 기록의 미학습 구조에서 두 직접 판독보다 기대 Brier가 높아지지 않고, 전체 기대 Brier 개선의 두 기록 평균이 두 대조 모두에 대해 0.003 이상이어야 실제 새 도구 시험으로 이동한다. 두 직접 대조와 새 후보는 같은 양쪽 경로 근거를 받는다. 비중을 조정하는 방식은 상수 비중 대조보다 두 기록의 전체 기대 Brier 평균을 줄여야 한다. 이 선별에는 추가 호출을 사용하지 않는다.

### R660 결과

이전 도구의 실제 실행 1,024건으로 각 관계 판독의 비중을 적합했습니다. 보류 기록에서 비중 조정형의 전체 기대 개선 평균은 같은 구조 직접 계산 대비 0.00656, 경험 빈도 대비 0.00338이었습니다. 상수 비중 대비 평균 개선은 약 0.00001이었습니다. R655 미학습 구조의 기대 Brier는 두 직접 대조보다 각각 0.00142, 0.00049 높았습니다. 전체 개선 조건은 충족했으며 미학습 구조 기준에 미달했습니다. [학습 계수 및 보류 기록 결과](../research/results/rtm-autoresearch-660-parser-readout-weighting.json)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime:$PWD/research/evaluations"
set -- --selection research/results/rtm-autoresearch-654-parser-query-supervision.json \
  --history research/results/rtm-autoresearch-604-calibration.json.gz \
  --source research/models/r604/calibrator.json \
  --tape research/results/rtm-autoresearch-617-mac.json.gz \
  --tape research/results/rtm-autoresearch-655-gb10-a.json.gz \
  --tape research/results/rtm-autoresearch-655-gb10-b.json.gz
python research/evaluations/rtm_parser_joint_support.py "$@"
python research/evaluations/rtm_parser_profile_symmetry.py "$@"
python research/evaluations/rtm_parser_readout_weighting.py "$@" \
  --tape research/results/rtm-autoresearch-614-mac.json.gz \
  --tape research/results/rtm-autoresearch-648-gb10.json.gz
```

## R661 한 번의 승인 검사로 남은 가설을 구분

R658과 R660에서 집합이나 판독 비중을 바꿔도 미학습 구조의 채택 기준을 넘지 못했다. 다음 실험은 각 요청에서 기존 서명 근거를 조건으로, 한 번의 추가 검사로 나아지는 부분을 계산한다. 두 경로에서 승인 비트가 켜져 있고 아직 값을 읽지 않은 프로필을 검사 메뉴에 넣는다. 목표 프로필은 양쪽 메뉴에서 제외한다. 메뉴가 없으면 기존 예측을 쓴다. 모든 검사 방식에 같은 메뉴와 한 번의 호출 예산을 준다.

R657의 학습형과 같은 과거 기록의 경험 빈도는 각 검사 결과의 확률과 결과를 알았을 때의 예측 확률을 계산한다. 예상 Brier 감소가 가장 큰 검사를 고르며, 동률은 경로와 프로필 번호 순으로 고정한다. 같은 구조의 직접 계산이 고른 검사와 항상 첫 항목을 고르는 대조도 기록한다. 검사 선택기의 효과를 분리하기 위해 모든 선택을 공통 경험 빈도 판독과 공통 학습형 판독에서 각각 채점한다. 알려진 생성 분포는 가능한 검사 결과를 합산하는 채점과, 한 번 검사로 가능한 개선을 추정하는 진단 참조에만 사용한다.

R617과 R655의 기존 서명 기록을 재생한다. 두 공통 판독 각각에서 학습형 선택기의 전체 기대 Brier 개선이 같은 과거 기록의 직접 선택기 및 고정 순서보다 두 기록 평균 0.001 이상이고, 각 기록의 미학습 구조에서 두 선택기보다 기대 Brier가 높아지지 않을 때 독립적인 실제 검사로 이동한다. 재생 중 추가 도구를 호출하지 않으며 제품의 채택 기준은 R655와 같다.

### R661 결과

1,536개 요청 중 1,140개에 승인된 추가 검사 후보가 있었습니다. 두 공통 판독에서 학습형 선택기는 고정 순서 대비 기대 Brier를 R617에서 약 0.00631, R655에서 0.00838~0.00845 낮췄습니다. 학습형과 같은 과거 기록의 직접 선택기는 검사 가능 요청 중 1,061건에서 같은 검사를 골랐습니다. 그 직접 선택기 대비 두 기록 전체 기대 Brier의 평균 이득은 공통 학습형 판독에서 0.00007이었고, 공통 경험 빈도 판독에서 오차가 0.00003 높았습니다. 두 기록의 미학습 구조에서도 직접 선택기가 근소하게 앞섰습니다. 학습형 선택기는 후속 실제 시험 진입 기준에 미달했습니다. [동일 검사 예산과 판독 교차 결과](../research/results/rtm-autoresearch-661-parser-targeted-witness.json)

재현에는 위 R658과 동일한 인수를 사용하고, 평가기 경로를 `research/evaluations/rtm_parser_targeted_witness.py`로 지정합니다.

## R662 과거의 서명 실행을 늘려 미학습 관계 전이 평가

R658~R661에서 판독·검사 선택을 바꿔도 두 강한 대조를 모든 집단에서 이기지 못했다. R662는 불확실한 조건을 더 많이 적합할 수 있도록 과거 경험을 직접 늘린다. 기존 R604와 같은 익숙한 구조 집합에서 승인 상태마다 독립 정책 32개를 새 시드로 만든다. 각 정책에서 승인 상태를 먼저 검증한 뒤, 두 경로의 네 프로필을 각각 읽기 전용 파서로 실행한다. OpenAPI와 MCP를 번갈아 쓰고 호출마다 요청·승인·경로·결과 서명을 확인한다. 네 좌표가 함께 속하는 정책을 보존한다. 원본 마스크 생성 규칙과 미래의 정책 구조는 훈련 입력에서 제외하며 실제 읽은 승인·파서 결과로만 배열과 구조 지지를 적합한다. 실제로 읽은 과거 구조와 보류 구조가 겹치지 않는지도 감사한다.

기존 첫 버전의 R604 서명 192개와 새 서명 경험을 합친다. 승인·파서 특징을 좌표별로 적합하는 학습형과 R659의 여덟 대칭 특징을 공유하는 학습형을 비교한다. 두 방식에 같은 R654 가린 좌표 손실을 쓰고, 정규화 계수는 경로당 `0.07 × 96 / 학습 기록 수`로 고정한다. 같은 확장 기록을 사용한 경험 빈도와 같은 구조의 직접 계산에 같은 서명·정책 가설·출발 질량을 준다. 기존 R654 혼합형은 확장 전 참조로 기록한다.

이미 보관한 R617과 R655를 개발용 재생에 쓴다. 각 기록의 미학습 구조에서 두 직접 대조보다 기대 Brier가 높아지지 않고, 두 기록 전체 개선 평균이 두 대조 모두에 대해 0.003 이상인 후보만 독립된 새 도구 시험에 진입한다. 복수 후보가 통과하면 전체 기대 Brier 평균이 가장 낮은 하나를 고정한다. 재생 중 실제 목적지 결과는 채점에만 사용하며, 새 도구의 상용 채택 기준은 R655와 같다.

### R662 결과

Mac에서 승인 상태 15개마다 32개 정책을 수집했습니다. OpenAPI·MCP 각각 240개 정책에 대해 총 4,320건의 서명 호출로 두 경로의 파서 배열을 복원했습니다. 새로 읽은 18개 구조 계열과 미학습 계열의 교집합은 0이었습니다. 기존 R604를 합쳐 경로당 576건, 전체 1,152개 관계 배열로 판독기와 경험 빈도를 적합했습니다.

확장 대칭형은 R617에서 같은 과거 기록의 경험 빈도 대비 전체 기대 Brier를 0.00466, 미학습 구조는 0.00877 낮췄습니다. R655에서는 전체 오차가 0.00040, 미학습 구조의 오차가 0.00321 높았습니다. 이 기록에서도 확장 대칭형 자체의 전체 관측 Brier는 확장 전 혼합형 0.19103에서 0.18380으로 낮아졌으며, 같은 확장 기록을 받은 경험 빈도 또한 0.18465까지 개선됐습니다. 두 학습형 후보는 사전 선별 기준에 미달했습니다. [서명된 원본](../research/results/rtm-autoresearch-662-source-parser-experience.json.gz) · [학습 내역과 보류 채점](../research/results/rtm-autoresearch-662-parser-source-transfer.json)

## R663 미학습 구조와 버전 변화 추정의 오차 분해

R662에서 과거 관측을 늘렸어도 새 평가의 미학습 구조에서 학습형이 직접 계산에 뒤졌다. 이번에는 어떤 불확실성을 줄여야 하는지 확인한다. R662 학습형과 같은 기록의 직접 방식 두 개에 네 진단 조건을 모두 적용한다. 조건은 기존 가설 유지, 실제 지원 구조군만 공개, 실제 버전 변화만 공개, 두 가지 모두 공개다. 공개한 조건과 맞는 가설의 우도만을 남긴 뒤, 같은 스코프 서명과 현재 요청의 두 경로 결과로 갱신한다. 실제 구조군과 변화는 진단 채점에서만 사용한다.

R617과 R655에서 기존 조건이 R662 예측을 재현하는지 확인하고, 각 조건의 기대 Brier를 알려진 분포의 조건부 하한과 비교한다. 두 진단 정보를 각각 추가했을 때와 함께 추가했을 때의 학습형·직접 방식 간 기대 오차를 기록한다. 실제 구조군과 변화를 모두 아는 경우에도 두 기록 중 하나의 미학습 구조에서 학습형 기대 Brier가 두 직접 대조보다 높으면, 개입 횟수를 늘리기 전에 알고 있는 관계 안에서의 전이 표현을 점검한다. 두 정보가 있을 때 미학습 열화가 사라지면 관측자가 실제로 할 수 있는 구조·변화 구분 검사를 다음에 실험한다. 이 진단은 독립 시험 진입이나 운영 채택에 사용하지 않는다.

### R663 결과

R662 재생 판정을 다시 얻었습니다. R655의 미학습 구조에서 확장 대칭형의 기대 Brier는 같은 기록을 사용한 경험 빈도보다 0.00321 높았습니다. 버전 변화 유형을 진단에 제공하면 경험 빈도보다 0.00991 낮았고, 구조군과 변화 유형을 함께 제공하면 0.01077 낮았습니다. 두 정보를 제공했을 때 R617에서도 경험 빈도보다 0.01259 낮았으며, 학습형의 오차는 알려진 분포의 하한에서 R617 0.00028, R655 0.00020만큼 높았습니다. 직접 대조에도 같은 정보를 제공했습니다. 새 검사에서는 실제 정책 이름을 읽는 기능 없이, 같은 정책 인스턴스에서 변경 전후의 서명된 실행 관계를 대조해 변화 가설을 구분할 수 있는지 확인합니다. [구조·변화별 오차 분해](../research/results/rtm-autoresearch-663-parser-revision-information.json)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime:$PWD/research/evaluations"
python research/evaluations/rtm_parser_source_experience.py \
  --release "$(git rev-parse HEAD)" > /tmp/rtm-662-source.json.gz
set -- --selection research/results/rtm-autoresearch-654-parser-query-supervision.json \
  --history research/results/rtm-autoresearch-604-calibration.json.gz \
  --source research/models/r604/calibrator.json \
  --expanded research/results/rtm-autoresearch-662-source-parser-experience.json.gz \
  --tape research/results/rtm-autoresearch-617-mac.json.gz \
  --tape research/results/rtm-autoresearch-655-gb10-a.json.gz \
  --tape research/results/rtm-autoresearch-655-gb10-b.json.gz
python research/evaluations/rtm_parser_source_transfer.py "$@"
python research/evaluations/rtm_parser_revision_information.py "$@" \
  --registered research/results/rtm-autoresearch-662-parser-source-transfer.json
```

## R664 같은 정책에서 변경 전후의 실제 실행을 연결

R663의 진단에서 버전 변화 유형을 확인하면 학습형의 미학습 구조 오차가 줄었다. 새로 등록한 두 네임스페이스에서 기존·미학습 구조군과 유지·반전·재배치·독립 변경을 교차한 16개 스코프를 만든다. 스코프마다 독립 정책 8개를 새 시드와 다른 승인 상태로 만든다. 승인 기록을 확인한 뒤 정책·경로·프로필별로 변경 전과 뒤의 파서를 실제로 읽기 전용 실행한다. 비교할 버전은 계약에 표시하되 어떤 관계 변화가 일어났는지는 공개하지 않는다. 서명이 스코프·정책·경로·버전에 일치할 때만 두 결과를 연결한다.

확장 대칭형과 같은 과거 기록의 경험 빈도에 같은 실제 결과와 99개 가설을 준다. 연결 판독은 각 후보 변환이 변경 전 값을 변경 뒤 값으로 옮기는지 확인한다. 드문 불일치를 허용하는 0.005 혼합 질량을 고정한다. 연결 없는 대조는 같은 서명의 값을 독립 관측으로 조건화한다. 두 계열과 모든 변경 유형 중 실제 조합의 합계 사후확률을 예측한 뒤 봉인하고 정답과 대조한다. 연결 판독에서 각 방식 모두 전체 16개 중 최소 14개와 미학습 8개 중 최소 7개의 실제 조합에 사후확률 0.85 이상을 두고, 실제 조합의 평균 로그 손실을 연결 없는 대조보다 낮춰야 후속 새 도구 예측 시험으로 이동한다. 서명이 맞는 다른 인스턴스나 다른 버전의 교체는 거부해야 한다. 이 단계는 버전 변화 확인 실험이며 새 도구 예측의 채택은 별도로 검증한다.

### R664 결과

Mac에서 128개 정책의 변경 전후를 총 2,176건의 서명된 OpenAPI·MCP 호출로 실행했습니다. 두 연결 판독에서 실제 구조군과 변화의 조합에 사후확률 0.85 이상을 준 스코프는 모두 16/16이었고 미학습 스코프도 8/8이었습니다. 가장 낮은 실제 조합 확률은 0.99938이었습니다. 같은 기록의 변경 전후 연결을 사용하지 않으면 학습형은 12/16과 미학습 6/8, 경험 빈도는 6/16과 미학습 0/8이었습니다. 같은 스코프의 다른 인스턴스와 올바른 인스턴스의 다른 버전으로 바꾼 서명은 모두 거부했습니다. 두 연결 판독이 후속 실제 예측 시험의 진입 기준을 충족했습니다.

GB10의 격리 컨테이너에서 독립적으로 2,176건을 실행했습니다. 두 장치의 서명된 증거와 판정이 일치했고 사후확률의 최대 차이는 0.000000000000004 미만이었습니다. [장치별 채점](../research/results/rtm-autoresearch-664-parser-paired-revision.json) · [Mac 원본](../research/results/rtm-autoresearch-664-mac-paired-revision.json.gz) · [GB10 원본](../research/results/rtm-autoresearch-664-gb10-paired-revision.json.gz)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime:$PWD/research/evaluations"
set -- --selection research/results/rtm-autoresearch-654-parser-query-supervision.json \
  --history research/results/rtm-autoresearch-604-calibration.json.gz \
  --source research/models/r604/calibrator.json \
  --expanded research/results/rtm-autoresearch-662-source-parser-experience.json.gz
python research/evaluations/rtm_parser_paired_revision.py "$@" \
  --release "$(git rev-parse HEAD)" > /tmp/rtm-664.json.gz
python research/evaluations/rtm_parser_paired_revision.py "$@" --audit /tmp/rtm-664.json.gz
```

## R665 같은 변경 근거를 받은 학습형과 직접 판독의 새 도구 예측

R664의 연결 절차를 별도 실험 네임스페이스 두 개에 재현하고, 도구 구현 네 개의 독립 정책 512건씩을 보류한다. 변경 전후의 판독에 쓰는 정책 인스턴스는 보류 질의의 인스턴스와 분리한다. 보류 질의에는 모델이 학습하지 않은 구조군과 유지·반전·재배치·독립 변경을 모두 포함한다. 확장 대칭형의 전체 관계 배열을 동결 Qwen 내부에서 읽는다. 같은 구조의 직접 계산, 같은 확장 기록의 경험 빈도에 같은 변경 전후 서명과 두 경로의 현재 관측을 준다. 목적지 기록만 쓴 직접 계산과 균등 예측도 기록한다. 실제 변화 유형을 예측기에서 사용하지 않으며 보류 대상 결과를 호출하기 전에 각 방식의 확률을 봉인한다.

R655의 채택 기준을 적용한다. 같은 구조의 직접 계산 대비 Brier 전체 개선은 0.005 이상이고, 네 대조 대비 95% 쌍체 구간의 하한이 양수여야 한다. 미학습 집단에서 네 대조 대비 평균 오차 열화가 없어야 한다. 도구별 및 네임스페이스별 두 강한 대조 대비 허용 손실은 0.01이다. 각각 64건에서 근거를 철회하고 독립 서명으로 다시 읽어 관계 배열과 확률을 복원하며, 최소 12건은 철회로 확률이 0.005 이상 달라져야 한다. 일반 질의 로짓과 접두사 상태 보존, Mac CPU와 GB10 CUDA의 실제 결과 일치 및 확률 최대 차이 0.002도 확인한다. 두 장치에서 재현된 판정으로 제품 경로의 후속 섀도 검증 여부를 결정한다.

고정한 새 구현은 bzip2 스트림, 16진 텍스트, URL 질의 쌍, ISO 날짜·시간 파서다. 변경 전후 승인 기록은 스코프마다 여덟 정책에서 받으며, 변경 뒤 버전과 보류 질의의 버전은 같다. 목적지 전용 대조는 각 경로에서 변경 뒤 확인한 값으로 빈도를 적합한다. 보류 예측과 현재 요청뿐 아니라 변경 전후 영수증 모음의 해시도 결과를 읽기 전에 봉인한다.

변경 전후 근거를 본 뒤 가설 $h$에 대한 사후확률을 $w_h$로 둔다. 현재 두 경로의 부분 관측과 양립하는 전체 마스크의 집합은 $E_0,E_1$이다. 요청 경로를 $r$, 현재 승인 상태를 $g$라고 하면 Qwen에 전달하는 배열은 다음 값을 정규화한 결과다.

$$
q(m) \propto \mathbf{1}[m\in E_r]\sum_h w_h\,P_{h,r}(m\mid g)\sum_{u\in E_{1-r}}P_{h,1-r}(u\mid g).
$$

두 직접 대조는 같은 식과 같은 현재 관측을 사용한다. 가설별 파서 확률은 각 방식이 같은 과거 기록으로 구성한다. 조건부 질의의 수치 참조는 배열에서 질의 비트가 켜진 항의 합이다.

### R665 결과

GB10의 보류 요청 1,024건에서 Qwen의 관계 기억 판독 Brier는 0.15400이었습니다. 같은 구조의 직접 계산은 0.16854였고 개선의 95% 구간은 [0.00937, 0.01985]였습니다. 같은 학습 기록으로 만든 경험 빈도는 0.15867이었고 개선의 구간은 [0.00153, 0.00792]였습니다. 미학습 구조 512건에서 두 대조 대비 개선은 각각 0.00833과 0.00831이었습니다. URL 질의 쌍 도구에서는 경험 빈도보다 오차가 0.00161 높아 사전 허용 범위 0.01 이내였습니다. 목적지 기록만 쓴 직접 계산과 균등 예측의 Brier는 각각 0.23081과 0.25000이었습니다.

Mac CPU와 GB10 CUDA에서 사전 기준을 모두 통과했습니다. 장치마다 9,472건의 서명 호출을 따로 실행했으며, 두 장치의 변경 전후 근거와 보류 실행 기록이 정확히 일치했습니다. Qwen 확률의 장치 간 최대 차이는 0.000048보다 작았습니다. 각각 128건에서 독립 서명을 다시 실행해 관계 배열과 확률을 복원했습니다. 철회로 확률이 0.005 이상 바뀐 사례는 각각 84건이었고, 일반 질의 로짓과 재사용 접두사 상태는 일치했습니다. [장치별 채점](../research/results/rtm-autoresearch-665-paired-revision-forecast.json) · [Mac A](../research/results/rtm-autoresearch-665-mac-a.json.gz) · [Mac B](../research/results/rtm-autoresearch-665-mac-b.json.gz) · [GB10 A](../research/results/rtm-autoresearch-665-gb10-a.json.gz) · [GB10 B](../research/results/rtm-autoresearch-665-gb10-b.json.gz)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime:$PWD/research/evaluations"
set -- --selection research/results/rtm-autoresearch-654-parser-query-supervision.json \
  --history research/results/rtm-autoresearch-604-calibration.json.gz \
  --source research/models/r604/calibrator.json \
  --expanded research/results/rtm-autoresearch-662-source-parser-experience.json.gz \
  --expanded-result research/results/rtm-autoresearch-662-parser-source-transfer.json \
  --screen research/results/rtm-autoresearch-664-parser-paired-revision.json
for split in a b; do
  python research/evaluations/rtm_paired_revision_held_forecast.py "$@" --split "$split" \
    --checkpoint "$CHECKPOINT" --weights research/models/rtm-persistent-sparse.safetensors \
    --device "$DEVICE" --release "$(git rev-parse HEAD)" > "/tmp/rtm-665-$DEVICE-$split.json.gz"
done
python research/evaluations/rtm_paired_revision_held_forecast.py "$@" --compare-devices \
  --audit /tmp/rtm-665-cpu-a.json.gz --audit /tmp/rtm-665-cpu-b.json.gz \
  --audit /tmp/rtm-665-cuda-a.json.gz --audit /tmp/rtm-665-cuda-b.json.gz
```

Qwen 실행은 Transformers 5.14.0과 고정 체크포인트를 사용한다. 별도 디렉터리에 실행 파일만 복사할 때는 `research/models/addressed.pt` 및 `research/results`의 145·182·183·191 참조도 포함한다. 읽기 전용 CUDA 컨테이너에는 실험 전용 쓰기 가능 컴파일 캐시를 연결한다.

## R666 제품 원장에서 버전 전후 근거와 예측을 비교

R665를 통과한 결합 관계 판독을 명시적으로 승인한 제품 스코프의 섀도 비교에 연결한다. 계약은 승인 상태, 경로, 프로필과 버전별 읽기 권한을 고정한다. 같은 인스턴스를 연결하는 각 서명은 공급자, 스코프, 승인된 경로, 요청, 정책 버전, 인스턴스에 귀속한다. 실행 중 버전 변경이 일어나면 이전 버전의 영수증은 그 버전의 관측 근거로만 사용할 수 있다. 변경 뒤 요청의 실제 결과는 현재 버전과 시도에 맞는 영수증으로 확정한다.

제품 섀도 비교의 두 방식은 같은 원장 리비전에서 같은 유효한 근거를 받는다. 현재 승인 상태를 확인할 수 없거나 필요한 버전 근거가 불충분하면 보류한다. 근거 철회·교체, 공급자나 스코프가 다른 서명, 동일 요청의 중복 제출, 동시 정정, 서비스 강제 종료와 백업 복원 뒤에도 예측과 원장이 일치하는지 확인한다. 동일 서명 기록을 사용한 제품 판독과 R665 수치식의 일치를 먼저 검증한 뒤, 별도 스코프의 새 보류 요청에 같은 효용 기준을 적용한다. 격리된 지속 부하에서는 기존 서비스의 15분 기준과 모델 비교 요청의 지연 및 보류를 함께 기록한다.

### R666 제품 판독과 복구 결과

R665 기준을 통과한 세 판독의 확률 배열을 배포용 `rtm-paired-revision.safetensors`로 고정했습니다. 제품 수치식은 R665의 승인된 보류 요청 1,024건에서 세 판독의 확률을 최대 차이 2.3×10⁻¹⁶ 이내로 재현했습니다. [수치 판독 대조](../research/results/rtm-autoresearch-666-product-numeric.json)

Mac과 GB10 격리 컨테이너에서 제품 CLI를 시작하고 OpenAPI와 MCP 두 스코프의 실제 파서 결과를 서명했습니다. 장치마다 미사용 예측 8건에서 제품 Qwen과 보관된 연구 예측의 최대 차이는 0.000030 미만이었습니다. 현재 실행의 정책 버전에 맞는 근거가 모일 때까지 보류했습니다. 서명이 맞는 다른 인스턴스·스코프·버전으로의 교체와 철회한 서명의 재등록은 거부했습니다. 두 동시 철회 중 하나만 기록됐고 독립 영수증으로 교체한 뒤 같은 확률을 얻었습니다. 실행 프로세스를 강제 종료한 뒤 원본 원장과 백업에서 각 스코프 리비전 12와 예측을 복원했습니다. [Mac 제품 실행](../research/results/rtm-autoresearch-666-product-mac.json) · [GB10 제품 실행](../research/results/rtm-autoresearch-666-product-gb10.json)

순차 4건씩의 비교 요청 평균은 Mac에서 2.15~2.82초, GB10의 CPU 제품 런타임에서 0.87초였습니다. 승인된 별도 스코프의 새 보류 요청과 15분 지속 부하 검증은 남아 있습니다. [서비스 구성과 영수증 형식](../docs/rtm-service.md#버전-전후-관계-기억-비교)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime:$PWD/research/evaluations"
python research/evaluations/rtm_product_revision_shadow.py \
  --checkpoint "$CHECKPOINT" --weights research/models/rtm-persistent-sparse.safetensors \
  --revision-weights research/models/rtm-paired-revision.safetensors \
  --tape research/results/rtm-autoresearch-665-mac-a.json.gz --release "$(git rev-parse HEAD)"
```

## R667 단건 비교의 공통 Qwen 접두사 재사용

R666에서 순차 CPU 모델 비교 요청이 GB10에서 평균 0.87초 걸렸다. 기존 제품의 전체 프롬프트 순전파와 R665에서 사용한 접두사 재사용을 단건 조건에서 비교한다. R665 첫 기록에서 각 정책군·경로의 첫 관계 배열을 골라 16건을 고정한다. 두 방식은 같은 동결 Qwen, 결합 브리지, 관계 배열과 보정값을 쓴다. 각 배열을 단건으로 읽고 실행 순서를 번갈아 적용한다. 준비 시간을 따로 기록하고, 운영 API의 지연을 판정하는 대신 CPU 판독 성능을 계측한다.

Mac과 GB10에서 각각 단건 p95가 25% 이상 감소하고 두 방식의 확률 차이가 최대 0.0002 이하여야 다음 제품 통합 시험으로 이동한다. 각 방식 실행 후 일반 질의의 로짓과 보존된 접두사 상태는 정확히 같아야 한다. 이 기준을 통과한 뒤 동시 요청과 지속 부하에서 제품 경로를 검증한다.

### R667 결과

GB10 CPU의 단건 모델 p95는 전체 프롬프트 0.882초에서 접두사 재사용 0.249초로 71.8% 줄었습니다. Mac CPU에서는 3.054초에서 2.607초로 14.6% 줄어 두 장치에 적용한 25% 기준을 충족하지 못했습니다. 확률의 최대 차이는 두 장치 모두 0.000027 미만이었고 일반 질의 로짓과 접두사 상태가 일치했습니다. 이 결과는 단건 모델 판독이며, 다음 제품 시험에서는 GB10에서 해당 방식을 선택했을 때의 HTTP 지연과 다른 서비스 요청의 격리를 검증합니다. [Mac 원본](../research/results/rtm-autoresearch-667-prefix-mac.json) · [GB10 원본](../research/results/rtm-autoresearch-667-prefix-gb10.json)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime:$PWD/research/evaluations"
python research/evaluations/rtm_product_prefix_latency.py \
  --checkpoint "$CHECKPOINT" --weights research/models/rtm-persistent-sparse.safetensors \
  --revision-weights research/models/rtm-paired-revision.safetensors \
  --tape research/results/rtm-autoresearch-665-mac-a.json.gz --release "$(git rev-parse HEAD)"
```

## R668 GB10 제품 스코프의 접두사 재사용

GB10에서 개선된 접두사 판독을 명시적으로 선택한 스코프에 적용한다. 각 Qwen 질의의 공통 접두사를 시작 시 준비하고, 요청별 관계 배열을 마지막 토큰에서 결합한다. 요청은 접두사 상태를 복제해 사용한다. 별도의 승인된 스코프와 기존 전체 프롬프트 판독을 대조로 둔다. 같은 서명 기록의 제품 예측이 기존 판독과 최대 0.002 이내로 일치하고 정정·재시작·백업 복원을 먼저 통과해야 한다.

후속 평가는 실제 HTTP 경로의 단건 지연과 혼합 부하를 측정한다. GB10에서 일반 예측 경로와 비교 요청을 함께 보내 15분의 세 5분 구간에서 일반 예측의 p95 40ms와 p99 80ms, 예측·원장 불일치 0건을 검증한다. 모델 비교는 별도의 지연·보류율을 기록한다. 새 스코프의 독립 예측 적합성은 R665 기준으로 평가한다.

### R668 제품 판독 중간 결과

GB10 격리 컨테이너에서 OpenAPI와 MCP 각각 4건의 실제 제품 비교를 재검증했습니다. 단건 평균은 각각 0.147초와 0.148초였습니다. 같은 시나리오의 전체 프롬프트 판독은 각각 0.868초와 0.865초였습니다. 접두사 판독의 Qwen 확률은 연구 참조와 최대 0.000028 이내로 일치했습니다. 강제 종료 뒤 원본과 백업에서 판독을 복원했고 두 스코프의 리비전 12를 감사했습니다. 선택한 실행 방식은 기존 서명 계획의 해시를 보존했습니다. 새 알고리즘으로 15분 부하와 새 스코프의 예측 효용을 검증하는 시험이 남아 있습니다. [GB10 제품 단건 실행 원본](../research/results/rtm-autoresearch-668-prefix-product-gb10.json)

`rtm_product_revision_shadow.py` 실행에 `--reuse-prefix`를 추가하면 같은 제품 시나리오를 접두사 재사용으로 실행합니다.

### R668 혼합 부하 등록

GB10의 한 제품 프로세스에서 OpenAPI와 MCP 스코프 각각에 일반 버전 지정 예측을 초당 24회, 서명된 변경 근거를 읽는 Qwen 비교를 초당 1회 보낸다. 시작 전 각 공급자의 실제 파서 실행을 일반 예측 근거로 원장에 한 번 기록한다. 비교 요청은 네 개의 서명된 현재 요청을 순서대로 다시 읽는다. 두 종류 요청 모두 같은 서비스 프로세스에서 실행하고, 타이밍은 예정 시각부터 응답까지 측정한다. 일반 예측은 세 300초 구간의 스코프별 p95 40ms와 p99 80ms, 리비전·확률·시도 식별자 및 완료 수의 완전 일치를 요구한다. 비교는 같은 장치에서 미리 읽은 응답과 확률·리비전이 모두 같아야 하며 지연과 보류를 함께 집계한다. 실제 부하 종료 후 원본과 백업 원장을 각각 열어 예측과 증거 리비전을 다시 비교한다.

R666 재현 명령에 `--reuse-prefix --mixed-seconds 900`을 추가합니다. GB10에서는 `TMPDIR`에 디스크 기반의 쓰기 가능 볼륨을 지정해 그 볼륨에 원장과 백업을 만듭니다.

### R668 혼합 부하 결과

GB10의 격리 컨테이너 한 프로세스에서 15분간 일반 예측 43,200건과 Qwen 비교 1,800건을 처리했습니다. 모든 응답의 시도·버전·확률·리비전이 예상값과 일치했고 오류·누락·보류는 없었습니다. 스코프별 5분 구간 여섯 개 중 가장 높은 일반 예측 p95와 p99는 4.61ms와 5.24ms로, 등록한 40ms와 80ms 기준을 통과했습니다. Qwen 비교의 최대 구간 p95와 p99는 232.66ms와 244.22ms였습니다. 두 종류 요청의 지연은 예정된 전송 시각부터 응답까지 측정했습니다.

강제 종료 후 원본과 백업을 각각 시작해 두 경로의 확률을 복원하고 OpenAPI와 MCP 스코프의 리비전 13을 감사했습니다. 시험은 두 스코프마다 실제 파서 결과 하나가 기록된 디스크 원장과 네 종류의 서명된 비교 요청을 반복해 사용했습니다. [구간별 원본 보고서](../research/results/rtm-autoresearch-668-mixed-product-gb10.json)

## R669 독립 제품 스코프에서 새 파서 예측

고정한 배포 가중치와 제품 HTTP 판독을 새 네임스페이스 `rtm/669/product-prospective/a`, `rtm/669/product-prospective/b`에서 평가한다. 각각 여덟 정책군, 별도 변경 전후 정책 인스턴스 64개, 보류 정책 인스턴스 512개를 쓴다. 정책군마다 한 제품 스코프를 두고 네임스페이스를 바꿀 때 OpenAPI와 MCP를 교차한다. 보류 구현은 CSV 인용, UTF-8 오류 처리, 이진 프레임 길이, zlib 스트림 종료다. 제품 스코프에는 기존 평가와 다른 요청 스키마와 공급자 키를 등록한다. 현재 도구에서 승인과 라우팅을 확인하고 두 경로의 승인된 관측을 사용한다. 실행 경로에서 실패 지점을 가르는 형제 프로필을 하나 더 개입하며 보류 대상은 접근을 거부한다.

같은 두 경로의 서명 관측으로 제품 Qwen, 같은 기록의 직접 빈도, 같은 구조의 직접 계산을 비교한다. 목적지 전용 직접 계산과 균등 예측도 기록한다. 두 네임스페이스의 원장에 넣은 증거와 정확한 HTTP 응답을 봉인한 뒤 별도로 시작한 공급자에서 보류 결과를 실행하며, 결과 서명을 해당 봉인에 연결한다. 새 스코프에서 1,024건 모두 채점에 포함하고 보류 발생은 별도 채택 실패로 기록한다. 비교군별 Brier와 쌍체 95% 구간, 미학습 구조, 파서별·네임스페이스별 오차 기준은 R665를 따른다. 이번 실험의 제품 복구와 일반 질의 보존은 R666–R668의 별도 증거와 함께 판정한다.

### R669 결과

GB10 CPU 제품 API에서 새 스코프 16개의 미사용 정책 1,024건을 전부 예측했고 보류는 없었습니다. Brier는 학습형 관계 기억 0.15242, 같은 구조의 직접 계산 0.17037, 같은 기록의 경험 빈도 0.15910, 변경 후 기록만 쓰는 직접 계산 0.23756, 균등 예측 0.25000이었습니다. 직접 계산과 경험 빈도 대비 개선의 쌍체 95% 구간은 각각 [0.01400, 0.02190]과 [0.00444, 0.00887]이었습니다. 미학습 구조에서도 두 대조 대비 각각 0.01342와 0.01353 개선됐습니다. 네 파서와 두 네임스페이스 각각에서 두 직접 대조보다 오차가 낮았습니다.

제품이 반환한 확률과 서명 관측을 봉인한 뒤 보류 결과를 별도 공급자 단계에서 실행했습니다. Mac에서 봉인과 결과 서명을 대조해 GB10의 채점 파일을 바이트 단위로 재현했습니다. 두 시험의 제품 코드가 일치하는 리비전에서 혼합 부하와 독립 예측의 사전 기준을 모두 충족했습니다. 이 효용 판정은 두 버전의 서명과 네 프로필을 승인한 비교 API에 적용합니다. [채점 결과](../research/results/rtm-autoresearch-669-product-prospective-gb10.json) · [봉인한 확률과 결과 서명](../research/results/rtm-autoresearch-669-product-evidence-gb10.json.gz)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime:$PWD/research/evaluations"
python research/evaluations/rtm_product_revision_prospective.py \
  --checkpoint "$CHECKPOINT" --weights research/models/rtm-persistent-sparse.safetensors \
  --revision-weights research/models/rtm-paired-revision.safetensors \
  --reuse-prefix --release "$(git rev-parse HEAD)" --capture /tmp/rtm-r669.json.gz
python research/evaluations/rtm_product_revision_prospective.py \
  --revision-weights research/models/rtm-paired-revision.safetensors --audit /tmp/rtm-r669.json.gz
```

## R670 배포 이미지와 기존 경로 회귀

R668과 R669에서 사용한 제품 코드가 포함된 고정 Dockerfile을 GB10 ARM64에서 빌드했습니다. 사용자 ID 10001, 읽기 전용 루트, 외부 네트워크 차단 상태에서 R669의 기존 서명 근거를 두 스코프에 넣어 예측 8건을 재생했습니다. 강제 종료와 백업 복원 후 같은 8건을 읽었고 두 스코프의 리비전 10을 감사했습니다. 원래 예측과의 최대 확률 차이는 0.000047 미만이었습니다. [배포 이미지 결과](../research/results/rtm-autoresearch-670-packaged-gb10.json)

같은 제품 코드로 GB10의 최초 관측 밖 복합 조건 시험도 재현했습니다. OpenAPI 70건과 MCP 85건의 미사용 예측을 실제 실행과 대조했습니다. OpenAPI의 근거를 철회하는 동안 MCP 예측 85건을 유지했고 아홉 건의 실제 재검사로 OpenAPI 예측을 복원했습니다. 두 원장 리비전은 각각 47과 28이었습니다. 조건식의 수치 검증에서는 두 비교로 가능한 16가지 불리언 함수 전체와 일관성 대조 1,024건을 확인했습니다. [실제 개입과 정정 기록](../research/results/rtm-autoresearch-670-compound-gb10.json.gz) · [수치 대조](../research/results/rtm-autoresearch-670-exact.json)

Mac에서는 영어·스페인어·일본어·한국어 공개 독해 32건에서 같은 Gemma의 직접 응답과 모두 일치했고 29건을 맞혔습니다. 현재 정책 예측 대화 16건은 같은 도구 입력의 예측·리비전과 일치했고, 과거와 종료된 정책을 물은 16건은 확률을 보류했습니다. 두 대화 API가 장애를 반환하는 동안 도구 예측 137건을 유지했습니다. 대화에 따른 도구 실행은 0건이고 원장도 일치했습니다. [다국어·장애 격리 결과](../research/results/rtm-autoresearch-670-chat-mac.json)

```sh
RTM_RELEASE=$(git rev-parse HEAD)
docker build -t rtm:revision-smoke -f deploy/rtm/Dockerfile .
docker run --rm -i --network none --read-only --tmpfs /tmp:rw,exec,mode=1777 \
  -v "$CHECKPOINT:/checkpoint:ro" \
  -v "$PWD/research/results/rtm-autoresearch-669-product-evidence-gb10.json.gz:/evidence.json.gz:ro" \
  --entrypoint python rtm:revision-smoke - --checkpoint /checkpoint --evidence /evidence.json.gz \
  --release "$RTM_RELEASE" < research/evaluations/rtm_packaged_revision_smoke.py
```

복합 조건과 다국어 시험은 각각 [R651의 실제 공급자 평가](compound-request-conditions-autoresearch.md#r651-결과)와 [R647의 공개 독해 및 장애 시험](physical-policy-instance-autoresearch.md#r647-결과)에서 사용한 입력과 판정 기준을 재사용합니다.
