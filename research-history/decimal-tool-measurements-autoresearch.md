# 단위가 고정된 소수 값의 관계 발견

## 실행 308 · 실제 OpenAPI·MCP 숫자 필드

현 스키마 측정에서 정수가 아닌 JSON 숫자는 비교에 참여하지 않는다. 소수 자릿수가 승인된 두 숫자 필드를 동일한 단위의 정수 계측으로 바꾸는 후보를 시험한다. 전송에서 수신한 값의 십진 표현을 이용하며 반올림하지 않는다. 운영자가 정한 두 자리 정밀도로 정확히 표현할 수 없거나, 결과가 JSON 안전 정수 범위를 벗어날 때는 해당 입력을 거부한다. 두 필드는 운영자가 같은 자릿수와 단위라고 선언한 시험 범위에서 비교한다.

서로 다른 임계값 경계 정책을 가진 실제 OpenAPI loopback HTTP와 MCP stdio에서 각각 60개의 승인 입력과 별도 조합 12개를 사용한다. 초기 관측의 숫자값에 의미를 붙이거나 비교 규칙을 모델에 알려주지 않는다. 각 도구마다 실제 개입이 한 번 이상 있어야 하고, 별도 조합 12건을 모두 맞히며 Brier 0.02 이하여야 한다. 원래 스키마 측정이 두 소수 필드를 기록하지 않는 것도 확인한다. 과도한 정밀도, 불리언, 비유한 숫자, 범위 초과를 변환기가 거부하는지 별도로 검사한다. 이 연구에는 고객 트래픽이 없다.

[실행 308 결과](../research/results/rtm-autoresearch-308.json)는 GB10의 실제 두 도구에서 각각 두 번 개입하고 새 입력 12개를 전부 맞혔다. Brier는 두 도구 모두 0.00525였다. 기본 스키마 측정에서 소수값 둘 다 빠졌으며 변환기는 미지원 입력 다섯 건을 거부했다. 이 실행에서는 읽기 전용 관계 발견 경로를 시험했으며 제품의 HTTP 입력 계약은 별도로 검증한다.

## 실행 309 · JSON에서 소수 자릿수를 잃지 않는 입력

현재 제품의 실제 HTTP 요청으로 정상 정수, 두 자리 소수, 같은 이진 부동소수점으로 읽히는 더 긴 소수를 전송한다. 제품의 상태 코드를 보존해 현재 API의 지원 범위를 확인한다. 실행 308의 변환 앞에서 일반 JSON 파서가 자릿수를 잃는 사례와 큰 숫자의 정수 단위가 달라지는 사례를 확인한다. 비교 후보는 원래 JSON 숫자 문자열에서 두 자리 정수 계측을 직접 만든다. 지수 표기와 끝의 0은 같은 숫자로 취급하며 허용 정밀도 밖의 숫자, 안전 정수 밖 값, 극단적 지수를 정수로 확장하기 전에 거부한다. 시험은 승인된 제품 CLI에서 수행한다. 원시 요청의 정확한 전달, JSON Schema 숫자 검사와 섀도 요청 재전송은 제품 통합 시 함께 검증한다.

[실행 309 결과](../research/results/rtm-autoresearch-309.json)에서 GB10의 제품 HTTP는 정수 요청을 수용하고, 제출한 소수 요청 세 건에는 `400 invalid_json`을 반환했다. 일반 부동소수점 JSON 변환은 `0.010000000000000000001`을 `0.01`로 줄여 미지원 정밀도의 값을 통과시켰다. `90071992547409.91`은 정수 단위 `9007199254740991`에서 1만큼 낮아졌다. 원래 JSON 숫자 문자열에서 계산한 비교 후보는 지원한 값 다섯 건을 정확히 변환하고 지원 밖 값 다섯 건을 거부했다. 제품에 연결하려면 선언과 입력에서 모두 원래 숫자 표현을 보존하고, 선언된 자릿수 및 JSON Schema 제약과 대조하며, 섀도 재전송의 식별에도 같은 값을 사용해야 한다.

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime"
weights=research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_decimal_measurement_trial.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_decimal_wire_trial.py --checkpoint "$rtm_checkpoint" --weights "$weights"
```

## 실행 310 · 원문 소수 정밀도를 사용하는 영속 스키마 서비스

매니페스트가 업무 단위, 소수 자릿수, 계측할 요청 경로를 선언한 스코프에서 JSON 소수를 십진수 그대로 읽는다. 모델은 정확한 정수 단위만 받아 같은 업무 단위·정밀도의 채널을 비교하고, 관측값과 개입 기록은 기존 원장 형식으로 저장한다. 선언한 자릿수보다 정밀한 값, 안전 정수 범위를 넘긴 값, 선언 경로 밖의 소수는 거부한다. 스키마의 수치 경계와 `multipleOf`도 십진 값으로 검사한다. 섀도 수집에서 표기만 다른 동일 숫자를 재전송하면 같은 응답을 반환하고, 같은 ID의 다른 값은 충돌로 처리한다.

308의 실제 OpenAPI·MCP 도구와 같은 승인 입력, 홀드아웃을 영속 API에 연결한다. 두 도구에서 각각 한 번 이상 실제 개입하고 새 조합 12건을 전부 맞혀야 한다. 기존 정수 스코프, 정확한 큰 값과 과도한 정밀도 대조, 선언이 다른 원장 재기동의 거부, 증거 철회 뒤 상태 복원, 섀도의 재전송과 이벤트 충돌을 확인한다. 두 도구에서 유효 예측 오류 0건, 두 범위의 복원 응답과 원장 감사 일치, 기존 서비스 회귀 및 제품 컨테이너 검사를 적용 기준으로 둔다. 고객 자료는 수집하지 않는다.

[최초 제품 결과 310](../research/results/rtm-autoresearch-310.json)는 두 도구에서 각각 두 번 개입하고 각 홀드아웃 12건을 맞혔다. 정정, 백업 복원, 섀도 재전송도 통과했다. 이어진 내부 참조 대조에서 발견한 오류는 실행 312로 수정했다.

## 실행 312 · 내부 참조에서도 같은 십진 검증 사용

310 후보의 실제 두 도구 검증은 통과했다. 추가 대조에서 Draft 2020-12를 `$ref`가 가리키는 하위 스키마에 명시하면 참조 검증기가 기본 구현으로 전환됐다. 이 경우 정상적인 큰 값과 작은 배수 제약의 검사가 `DivisionImpossible`로 실패했다. 검증용 문서에서 동일한 표준 버전 선언을 정규화하고, 원본 선언과 해시는 보존한다. 소수 모드에서 다른 표준 버전을 묵시적으로 적용하지 않는다. 참조 안의 문제 입력과 52,704개 수치 배수 판정을 Python의 정확한 유리수 대조로 확인하고, 310의 실제 도구·영속·섀도 검증을 수정한 커밋으로 다시 수행한다.

[수정 검증 312](../research/results/rtm-autoresearch-312.json)에서 수치 배수 52,704건과 JSON 숫자 왕복 366건이 일치했고, 내부 참조로 검증한 가장 큰 시험 계측값은 `9007199254740991`이었다. 실제 제품의 새 조합은 두 도구에서 다시 24건 전부 맞췄다. 증거 철회와 백업 복원 뒤 24개 응답, 정밀도 대조, 새 선언을 사용한 기존 원장의 기동 거부, 섀도의 숫자 표기 동등성과 충돌 감지를 재검증했다. 승인된 고객 사례는 0건이다.

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime"
weights=research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_decimal_schema_guard.py
python research/evaluations/rtm_exact_decimal_release.py --checkpoint "$rtm_checkpoint" --weights "$weights"
```

## 실행 314 · 소수 스코프의 동시 읽기·정정·섀도 수집

312의 제품 커밋에 소수값을 쓰는 두 도구를 연결한다. 12개 작업자가 120초 동안 이미 검증한 입력 24개를 교대로 읽는다. OpenAPI의 근거에 모순을 추가했다 철회하는 작업과, MCP의 읽기 결과를 같은 숫자의 다른 표기로 재전송해 실제 도구 결과를 붙이는 섀도 작업을 동시에 실행한다. 요청 수는 반복된 부하의 크기이며 독립 테스트 사례 수가 아니다.

예측 요청 최소 1,500건, 모순 추가 및 철회 각 12회 이상, 리비전·판정 불일치 0건, p95 100ms 및 p99 250ms 이하를 요구한다. 실제 MCP를 호출한 섀도 비교 60건에서 재전송은 중복을 만들지 않아야 한다. 강제 종료 뒤 24개 응답과 두 원장을 재현하고, 가명화한 섀도 자료에는 원문 요청을 저장하지 않는다. 실제 고객 표본은 0건이다.

[실행 314 결과](../research/results/rtm-autoresearch-314.json)에서 120초 동안 137,194개 읽기를 받았고, p95는 18.92ms, p99는 32.55ms였다. 모순 추가와 철회를 각각 214회 섞은 동안 예상한 예측이나 리비전과 어긋난 건은 0건이었다. 예상한 보류는 35,041건이었다. 실제 MCP 결과로 라벨링한 60건마다 표기 변형을 재전송해도 한 건씩만 수집됐다. 강제 종료와 재가동 뒤 24개 응답, 섀도 재전송, 두 범위의 리비전이 일치했다.

```sh
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime" python research/evaluations/rtm_decimal_mixed_load.py \
  --checkpoint "$rtm_checkpoint" --weights research/models/rtm-persistent-sparse.safetensors
```

## 실행 317 · 외부 도구의 소수 정책 변경과 새 조합 복원

정확한 소수 스코프가 활성화된 영속 서비스를 두 실제 도구에 연결한다. 실행 장치는 호출자가 볼 수 없는 소수 한계를 내부에서 넘기며 두 도구에서 각각 두 번 바꾼다. 모델은 짝수 정수 단위에 해당하는 소수 입력과 실제 개입 결과만 받는다. 변경 조사 중에는 홀수 단위의 새 입력을 보류하고, 새 시점에서 승인 범위 안의 질의 10건 중 최소 7건을 맞혀야 한다. 관측으로 구분할 수 없는 홀수 경계는 보류해야 한다. 근거가 모자라 한계를 확정할 수 없을 때 오류가 나면 실패로 기록한다.

두 전송 단절에서 실행하지 못한 개입을 기록하지 않고 계획을 유지하는지, 이전 시점의 계획을 거부하는지 확인한다. 강제 종료 뒤 마지막 새 입력 20건과 두 범위 리비전을 다시 대조한다. 단계별 새 입력의 오분류 0건, 두 번씩의 시점 전환, 원장 감사 통과를 사전에 요구한다. 고객 데이터는 포함하지 않는다.

[실행 317 결과](../research/results/rtm-autoresearch-317.json)에서 각 도구는 두 번씩 새 시점으로 전환했고, 시점별 새 소수 입력 10건 중 9건을 정확히 예측했다. 네 구간 모두 조사 중 요청과 불확실한 소수 경계 한 건을 보류했다. 전송 단절 뒤 기존 계획을 유지했고, 이전 시점의 계획은 거부했다. 강제 종료 뒤 전송별 마지막 10개 응답과 두 범위의 리비전 51이 일치했다. 숨은 한계는 시험 실행기가 도구 내부에서만 전달했다.

```sh
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime" python research/evaluations/rtm_decimal_policy_shift.py \
  --checkpoint "$rtm_checkpoint" --weights research/models/rtm-persistent-sparse.safetensors
```

## 실행 320 · 이전에 보이지 않던 소수 용량을 읽어서 복원

요청의 소수 양은 처음부터 보이지만 도구의 프로필별 한계는 실행 결과가 서로 어긋날 때까지 모델에 주지 않는다. 운영자가 승인한 실제 읽기 계측은 아직 보이지 않는 용량과 무관한 계측 두 종류를 제공한다. 타입을 지정한 스코프에서 계측값과 요청값을 동일한 단위의 정수로 제공하고, 기존 스코프의 단위 미지정 정수 계측을 비교군으로 둔다. 계측 선택은 현재 순위 모델, 단위에 따른 후보 구분은 제품 가설 생성기가 수행한다. 원장은 기존의 승인된 실제 관측과 개입 기록을 사용한다.

실제 OpenAPI와 MCP의 적어도 두 개 스코프에서 각 계측을 승인한 출처에서 읽고, 모델이 계획한 개입을 실제 도구에 적용한다. 단위 미지정 비교군은 같은 정보를 받은 뒤에도 모순된 근거에서 예측을 보류해야 한다. 단위 지정 후보는 각 도구의 미사용 입력 4건 중 최소 3건을 예측하고 오분류는 0건이어야 한다. 계측이 없는 요청, 잘못된 단위 선언, 오래된 개입 계획, 계측 철회를 검사한다. 백업 복원 뒤 응답과 두 원장을 감사한다. 고객 자료는 포함하지 않는다.

[실행 320 결과](../research/results/rtm-autoresearch-320.json)는 두 도구에서 모두 기준을 통과했다. 단위를 넣은 범위는 SQLite 계측으로 불필요한 표시 설정을 먼저 읽은 뒤 용량을 찾았다. 각 범위에서 도구를 한 번 호출해 같은 경계에서 OpenAPI는 허용하고 MCP는 거절한다는 점을 구분했다. 이후 새 요청 8/8건을 맞혔고 비교군은 8/8건을 보류했다. 계측값이 없거나 철회된 요청을 보류했고, 이전 계획과 단위가 틀린 선언을 거부했다. 백업을 복원해 16개 응답을 일치시키고 네 원장을 감사했다. 비교 한계는 시험 실행기에서만 도구로 전달했고, 양쪽 범위의 읽기 계측은 같은 SQLite 정책을 읽었다. 고객 표본은 0건이다.

GB10에서 검증한 소스는 `fe3f3c60117ae43b910021aaa94e280cfe1d86aa`이며 결과 SHA-256은 `933fc03dd1fe640888cca8f09daccf2d4d6f321a3482fe9f445dcc60ece05720`이다.

```sh
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime" python research/evaluations/rtm_typed_instrument_release.py \
  --checkpoint "$rtm_checkpoint" --weights research/models/rtm-persistent-sparse.safetensors
```

## 실행 321 · 소수 계측으로 정책이 바뀐 뒤 예측 복원

321은 320의 단위 선언과 271의 시점 전환을 실제 SQLite 제약 도구 하나에 연결한다. 서비스는 크기가 0.007 단위씩 늘어나는 요청을 받고 도구는 요청과 별도의 함수에서 프로필별 한계를 조회한다. 각 사례에서 두 한계를 다르게 바꿔 기존 예측을 무효화한다. 같은 SQLite 읽기값을 단위 지정 조건과 단위 미지정 비교군에 제공한다. 두 조건의 초기 관측, 시간순 변경 알림, 승인 개입 격자, 보류 입력을 맞춘다.

단위 지정 스코프 두 건은 실제 개입을 실행한 뒤 새 시점에서 정확한 예측을 부활시켜야 한다. 미사용 입력은 합계 16건 이상, 각 스코프의 정확한 예측률은 75% 이상, 오예측은 0건으로 고정한다. 두 비교군은 같은 계측을 받은 뒤에도 예측을 보류해야 한다. 계측 없는 개입과 틀린 값이 담긴 개입을 거절하고, 이전 프로세스의 계측 계획을 거부하며, 강제 종료 뒤 응답과 네 원장의 리비전을 감사한다. 고객 자료는 포함하지 않는다.

[실행 321 결과](../research/results/rtm-autoresearch-321.json)의 기록상 판정은 `discard`다. 단위 지정 스코프 둘 다 새 시점으로 전환해 전체 19건 중 17건을 맞혔고 나머지 두 건을 보류했다. 한 스코프는 변경 확인 개입과 계측으로 이미 구분할 수 있어 계측 후 추가 개입을 만들지 않았다. 다른 스코프는 계측 후 개입을 한 번 수행했고 실제 측정값이 누락되거나 달라진 두 제출을 거부했다. 단위 미지정 비교군 두 스코프는 예측을 모두 보류했고 계측을 소진해 상태가 `unresolved`였다. 321 채점기는 각 후보가 계측 후 개입하고 비교군은 `measuring`에 머문다는 조건으로 작성돼 있었다. 이 두 조건을 포함해 최초 판정을 보존한다. 실행 커밋은 `0242850821937dc07527b7eff4359c1c619a1ea5`이며 결과 SHA-256은 `3f930648df3c99fd8eaedfc1eeeadfbe822c1e6cb5779a5b80dcbf20a8697d9e`다.

## 실행 322 · 세 가지 새 한계에서 추가 개입과 안전한 보류 확인

321에서 사용하지 않은 한계 세 쌍과 개입 일정으로 같은 비교를 반복한다. 도구가 관측과 계측만으로 설명되면 추가 개입 없이 활성화될 수 있다. 전체 시험에서 계측 후 개입을 한 번 이상 실행하고, 그 개입마다 계측 누락과 다른 값 제출의 거부를 확인한다. 승인 채널을 모두 읽은 비교군은 `unresolved`로 남아야 한다. 단위 지정 각 스코프가 새 시점에 도달하고 75% 이상을 정확히 예측하며 오분류 0건일 것, 보류 입력 합계가 16건 이상일 것, 모든 응답의 강제 재기동 후 복원과 원장 감사를 요구한다.

[실행 322 결과](../research/results/rtm-autoresearch-322.json)에서 단위 지정 세 스코프는 모두 새 시점에서 활성화됐다. 새 입력 24건 중 22건을 맞혔고 2건을 보류했다. 비교군은 같은 두 계측을 읽고도 24건을 모두 보류했다. 새로운 원인을 근거로 두 범위에서 각각 한 번 실제 개입했다. 두 개입에서 각각 계측 누락과 값 불일치를 거절했다. 발급한 프로세스가 사라진 계측 계획을 거부했으며 두 번째 강제 종료 뒤 응답 48건과 여섯 원장을 확인했다. 실행 커밋은 `0cda43c118584769ef66ed9eaa446cd2135b3f03`이며 결과 SHA-256은 `8b74299c0609b1f305ca7e4a48afdfdc6d3f4b3c7bd81063d321d6b3fd5aa4f7`이다.

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime"
weights=research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_temporal_decimal_instrument.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_temporal_decimal_followup.py --checkpoint "$rtm_checkpoint" --weights "$weights"
```

## 실행 324 · GB10 ARM64 배포 이미지에서 백업 인수

320에서 확인한 런타임 커밋의 공식 Dockerfile로 GB10 ARM64 이미지에 배포한다. 이미지에 확인한 커밋을 표시하고 UID 10001, 읽기 전용 파일시스템, 권한 제거와 읽기 전용 모델 마운트를 검사한다. 실제 OpenAPI와 MCP에서 320의 비교를 다시 실행해 단위 지정 8/8, 비교군 보류 8/8, 오분류 0건을 요구한다. 원본 인스턴스를 강제 종료한 뒤 새 영속 볼륨으로 복사한 SQLite 백업을 시작한다. 양쪽 시작 각각 90초 이내, 16개 응답 일치, 계측 철회 뒤 보류, 네 원장 감사를 기준으로 둔다. 고객 환경에서의 성능 표본은 포함하지 않는다.

[실행 324 결과](../research/results/rtm-autoresearch-324.json)에서 ARM64 비루트 컨테이너는 단위 지정 8/8과 비교군 보류 8/8을 재현했다. 첫 컨테이너는 3.79초, 강제 종료 뒤 별도 볼륨의 백업을 마운트한 새 컨테이너는 3.38초에 준비됐다. 이 복구 시간은 백업 복사 뒤 컨테이너 시작부터 잰 값이다. 응답 16건, 계측 철회에 따른 보류, 네 원장 감사를 확인했다. 실제 실행 커밋은 `4fb3b90793f0f13bab601c0375ee92ff325b64d1`, 결과 SHA-256은 `7b64cdf7249186fcff1513265ce0564f1747cb085dba6eff1ab2df0666532aaa`다.

```sh
release=fe3f3c60117ae43b910021aaa94e280cfe1d86aa
# Build the image from the release commit in a checkout on ARM64.
docker build --label "org.opencontainers.image.revision=$release" --tag rtm:typed-instruments -f deploy/rtm/Dockerfile .
# Execute the harness from the evaluation commit with the same image.
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime" python research/evaluations/rtm_typed_instrument_container.py \
  --checkpoint "$rtm_checkpoint" --image rtm:typed-instruments --release-commit "$release"
```

## 실행 326 · 승인 계측의 철회와 재획득 중 동시 예측

324의 동일 ARM64 이미지와 OpenAPI·MCP 스코프를 사용한다. 각 도구에 실제 개입을 기록한 뒤 12개 작업자가 120초 동안 초당 48번 보류 조합을 읽는다. OpenAPI에서 단위 지정 한계 계측을 열 번 철회하고 실제 읽기값으로 다시 연결한다. 예측의 리비전에 따라 정상 예측이나 보류를 기대하고, 변경하지 않는 MCP의 결과도 같은 방법으로 확인한다. 5,000회 이상 요청과 독립 범위의 정상 예측 2,000회 이상, 철회한 10개 리비전 모두의 보류 확인, 결과·리비전 오류 0건, p95 100ms·p99 250ms 이내, 강제 종료 뒤 90초 안에 복구와 두 원장 감사를 기준으로 둔다. 부하의 반복 요청을 별개의 도구 사례나 고객 표본으로 계산하지 않는다.

[선행 실행](../research/results/rtm-autoresearch-326-pilot.json)은 최초에 SQLite에서 읽은 배열을 열 번의 재획득에 재사용했다. 매번 실제 계측을 다시 읽는 조건을 적용해 재실행했다. 선행 실행 커밋은 `5e5123205b4f63e348b7cde7bf05fc51ffcfb1b1`이고 결과 SHA-256은 `9e17c00c32914e3e51b5eda876d10885ab2bcec85ca9f03445e83b994bf7ceb7`이다.

[실행 326 결과](../research/results/rtm-autoresearch-326.json)에서 5,760개 읽기 요청의 결과와 리비전 불일치는 0건이었다. OpenAPI의 계측 철회 리비전 10개에서 486건을 보류했다. 독립 MCP는 2,880건의 정상 예측을 계속 반환했다. p95는 3.45ms, p99는 3.71ms였다. 강제 종료 3.61초 뒤 서비스가 시작됐고 응답 8건과 두 원장의 감사 결과가 일치했다. 검증 러너의 커밋은 `76d99f380796f4636b1a72a8bf8e3c91d97863b2`이며 결과 SHA-256은 `8bd65365ba321cc4062a565cd608255f8fd489fe6893f8625e6c5935f0f5a961`이다.

```sh
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime" python research/evaluations/rtm_typed_measurement_load.py \
  --checkpoint "$rtm_checkpoint" --image rtm:typed-instruments --release-commit fe3f3c60117ae43b910021aaa94e280cfe1d86aa
```
