# 후속 공개 CI 시간 예측의 새 시점 평가

## 실행 291 · 장비에서 실제로 수행된 공개 작업의 후속 재생

공개 저장소의 `research-contract.yml`에서 238의 종료 시각인 2026-12-14 05:28 UTC 이후 2026-12-14 11:00 UTC까지 완료된 첫 실행을 수집한다. 이전 평가에 사용한 실행은 제외한다. 지금까지 사용한 측정 단계와 동일한 `pytorch-parity` 단계가 성공한 시각에 공개된 작업 계획, 이미 경과한 시간과 그 단계의 걸린 시간만 예측에 사용한다. 이후 단계의 실제 시간은 채점에만 쓰고 고정 Qwen, 관계 가중치 및 대조군을 다시 적합하지 않는다. 모집단이 고객 트래픽을 포함하지 않는 공개 CI 시간 예측 증거로 기록한다.

단일 후속 구간에서 평가 성공 작업 최소 12건, 고유 커밋 최소 6개, 측정 단계가 관측된 작업 중 예측 반환율 최소 90%를 요구한다. 작업·커밋 가중치 각각에서 최근 기록 평균보다 평균절대오차가 5% 이상 낮고 고정 관계 직접 계산보다 오차가 5초 이상 높지 않으면 기존 경로의 적격 유지로 기록한다. 관계 직접 계산에 대한 추가 이득은 별도로 평가한다. 커밋 단위 오차 차이의 95% 양측 부트스트랩 구간을 10,000회와 고정 시드 291로 계산한다. 상한이 0 이하이고 작업 평균 오차도 개선된 경우에만 직접 계산에 대한 이번 표본의 우세를 기록한다. 수집 불가 작업, 보류 및 정확한 실행 자료 해시를 보존한다.

[결과 291](../research/results/rtm-autoresearch-291.json)은 고유 커밋 29개의 공개 작업 42건을 GB10에서 재생했다. 예측 보류와 수집 제외는 0건이었다. 작업 평균절대오차는 RTM 39.971초, 직접 계산 39.982초, 최근 기록 평균 98.190초였고 적격 기준을 통과했다. 커밋 단위로 RTM에서 직접 계산을 뺀 평균절대오차 차이는 −0.0116초였고, 재표본 구간은 [−0.0177, −0.0057]초였다. 표본의 방향은 사전 기준을 충족했으나 작업당 약 0.01초 차이는 운영에서 작은 크기다. 보관된 공개 작업으로 후향 재생했으며 고객 적격 건수는 0건이다. [수집 원본](../research/results/rtm-autoresearch-291-evidence.json)

```sh
PYTHONPATH="$PWD:$PWD/research/runtime" python research/evaluations/rtm_ci_independent_window.py \
  --checkpoint "$rtm_checkpoint" --evidence research/results/rtm-autoresearch-291-evidence.json
```

## 실행 419 사전 등록 · 완료 전 공개 작업 예측

사전 고정한 계산 단계가 성공했고 전체 작업은 계속 진행 중인 첫 시도에서, GitHub가 제공한 작업 시작 시각·실제로 끝난 계산 단계의 시각·커밋에 고정된 실행 계획만 수집한다. 동결 RTM, 같은 관계의 직접 계산, 최근 12개 기록 평균이 동일한 관측을 사용한다. 작업이 끝나기 전에 예측 파일의 SHA-256을 GitHub PR에 게시하고 서버가 찍은 PR 생성 시각을 실제 작업 종료 시각과 대조한다. 종료 뒤에만 실제 시간과 절대오차를 결합한다. 단일 전향 사례는 누수 차단 절차의 검증으로 보존하며 12건의 성능 판정에는 별도 독립 모집단을 요구한다.

### 실행 419 결과

GB10에서 동결 모델이 563.993초, 직접 계산이 564.023초, 최근 평균이 595.500초를 예측했다. 예측 해시를 게시한 GitHub PR의 생성 시각은 21:35:01 UTC였고 서버 기록에서 본문 수정은 없었다. 전체 작업은 4분 33초 뒤인 21:39:34 UTC에 완료했고 실제 소요 시간은 503초였다. 각 절대오차는 60.993초, 61.023초, 92.500초였다. 실제 종료 전에 예측과 해시가 등록됐음을 확인했다. [예측 등록 PR](https://github.com/JDeun/relational-tool-memory/pull/271) · [실제 공개 작업](https://github.com/JDeun/relational-tool-memory/actions/runs/49397826828/job/152039120672) · [채점 결과](../research/results/rtm-autoresearch-419.json)

사후 채점기는 GitHub가 기록한 본문 생성·수정 시각을 확인한다. 종료 뒤 본문이 수정된 경우를 가정한 회귀 검사에서 기록을 거부했다. 추론 코드는 `504942c513678946ba565192c45f7e69eeb5831f`, 채점 코드는 `4c05f51cdbc1355cdf842f742e1b6e32cde8ec06`, 결과 SHA-256은 `b6ed7ad49e17aa49ea58220ff557778ac69277512ff4d03f75a5854e22565e43`이다. 공개 CI 한 건이며 승인 고객 표본은 0건이다. [GitHub PR 시각 필드](https://docs.github.com/en/graphql/reference/pulls)

```sh
python research/evaluations/rtm_ci_live_prediction.py --score-receipt 271 \
  --input research/results/rtm-autoresearch-419-input.json \
  --prediction research/results/rtm-autoresearch-419-prediction.json
```

## 실행 420 사전 등록 · 추가 공개 CI 구간

실행 291 이후인 2026-12-14 11:00∼21:00 UTC에 시작과 완료가 모두 포함된 최초 작업을 수집한다. 워크플로 실행의 생성 시각은 한 시간 앞부터 조회하고, 100건 이후 페이지까지 전체 목록과 고유 실행 수를 대조한다. 앞선 작업과 완료 전 예측 419는 제외한다. 실행 291의 동결 가중치·계획 해석·채점 규칙을 그대로 사용한다. 최근 기록 평균 대비 작업 및 커밋 균등 MAE 5% 개선, 직접 계산 대비 열화 5초 미만, 최소 12건·6커밋·90% 예측 반환율이 경로 유지 조건이다. 직접 계산 대비 실질 개선은 작업 평균 MAE 5초 개선과 커밋 부트스트랩 오차 차이 상한 −5초를 모두 요구한다. GitHub에서 보존한 완료 시각은 예측이 결정된 후 채점에만 사용한다. 공개 작업 기록의 후향 재생이며 고객 표본은 포함하지 않는다.

### 실행 420 결과

워크플로 실행 101건을 두 페이지에서 수집했다. 첫 시도 100건 중 한 작업은 시간 구간 밖이었고 고유 커밋 71개의 나머지 99건을 모두 채점했다. 모든 커밋의 작업 계획은 동일했다. 작업 균등 평균절대오차는 RTM 36.849초, 같은 관계의 직접 계산 36.856초, 고정 최근 기록 평균 103.753초였다. 커밋 균등 평균절대오차는 각각 36.517초, 36.524초, 104.669초였다. 기존 경로 유지 기준을 통과했다. 커밋 단위 직접 계산 대비 차이는 −0.0071초, 부트스트랩 구간은 [−0.0113, −0.0028]초였으며 사전 등록한 실질 개선 5초는 충족하지 못했다. 승인 고객 표본은 0건이다. [채점 결과](../research/results/rtm-autoresearch-420.json) · [공개 기록](../research/results/rtm-autoresearch-420-evidence.json)

GB10에서 실행한 코드는 `49d2ca43304b60a43afedc68f7157314ce06a8b6`이다. 결과 SHA-256은 `a8c23197a272f9a07f6bbec6a4c4e0851bb7ee3f0c01d1662503d93796543a6c`이다.

```sh
export PYTHONPATH="$PWD:$PWD/research/runtime"
python research/evaluations/rtm_ci_late_window.py --capture
python research/evaluations/rtm_ci_late_window.py --checkpoint "$rtm_checkpoint" \
  --evidence research/results/rtm-autoresearch-420-evidence.json
```

## 실행 421 사전 등록 · 이미 완료한 작업으로 보정

실행 420의 각 예측 시점에는 그 시점보다 엄격히 먼저 끝난 작업만 보정에 쓴다. 앞선 실험 291의 확인된 공개 작업으로 시작하고 실행 420의 관측은 실제 완료 순서로 추가한다. 평가 대상과 같은 커밋은 제외하며 이전 커밋 각각에서 가장 최근 완료 작업 하나를 골라 12개만 사용한다. 각 모델의 실제 소요 시간에서 자체 예측을 뺀 잔차의 중앙값을 동결 예측에 더한다. 같은 12개 작업의 소요 시간 중앙값과 관계 직접 계산의 동일 보정값을 함께 평가한다. 결과 공개 순서를 재현하며 변경한 모델은 학습하지 않는다.

보정 후보는 동결 RTM보다 평균절대오차가 5초 이상 낮고 커밋 부트스트랩 오차 차이 상한도 −5초 이하이어야 한다. 같은 시점의 소요 시간 중앙값보다 열화가 5초를 초과하면 폐기한다. 직접 계산 보정 대비 학습형의 실질 우위는 작업 평균절대오차 5초 이상 개선과 오차 차이 상한 −5초 이하를 모두 요구한다. 기준을 충족해도 제품 적용 전에는 새로운 전향 표본에서 재현한다.

### 실행 421 결과

실행 420의 99건에는 모두 그 직전에 종료된 다른 커밋 12개 이상이 있었다. 잔차를 보정한 RTM의 평균절대오차는 39.875초였고, 보정한 직접 계산은 39.874초, 같은 작업들의 소요 시간 중앙값은 121.278초였다. 보정한 RTM과 동결 RTM의 커밋 평균 오차 차이는 +3.143초, 부트스트랩 구간은 [−0.576, +6.931]초였다. 최근 오차를 일괄 보정하는 후보는 사전 기준에 미달해 채택하지 않았다. [실행 421](../research/results/rtm-autoresearch-421.json)

실행 코드는 `fc66b7363702b320ae7b34b88f748ff2843a278d`이고 결과 SHA-256은 `0930e1abeb8b64d2bdaf4bb383d10c468f0a137f22bf0868a80fe75882ac5e57`이다.

```sh
python research/evaluations/rtm_ci_rolling_correction.py \
  --predictions research/results/rtm-autoresearch-420.json \
  --evidence research/results/rtm-autoresearch-420-evidence.json
```

## 실행 422 사전 등록 · 운영 HTTP 경로 재현

실행 419에서 이미 해시를 고정한 입력을 GB10의 기본 제품 기동 명령과 인증된 운영 예측 API에 넣는다. 24회 요청의 확률 판독에 따른 소요 시간 값, 관측 시각, 지원 단계 수가 사전 등록한 응답과 정확히 같고 로컬 p95는 500ms 이하이어야 한다. 토큰 누락과 잘못된 계측 시간이 거부되고, 완료된 작업에 대해서는 보류하는지 확인한다. 시험 프로세스를 한 차례 강제 종료한 뒤 재기동에서 같은 응답을 요구한다. 전향 등록이 끝난 입력을 다시 사용하는 제품 경로 재생으로 집계한다.

### 실행 422 결과

GB10의 인증 HTTP 예측 24회와 프로세스 강제 종료 뒤 첫 응답에서 419의 원래 결과가 정확히 일치했다. 토큰을 빼면 401, 경과 시간보다 긴 계측값은 422였으며 완료 상태의 작업은 보류했다. 단일 순차 요청의 워밍업 후 p95는 397.90ms, 최초·재기동 준비 시간은 4.43초와 4.35초였다. 운영 HTTP 재생의 등록 기준을 충족했다. [실행 422](../research/results/rtm-autoresearch-422.json)

GB10 실행 코드는 `1f29c26543c00eaf1ff2082aafc0ea11ad02d363`이고 결과 SHA-256은 `bf91d01d354f5b84b0e1b9e047c1d0c6ada5e6a35b247c2afadf65a2edb98cb0`이다. 이전 구간 291의 자료도 이를 수집한 공개 API에서 다시 받아 기존 파일과 바이트 단위로 대조했다.

```sh
PYTHONPATH="$PWD:$PWD/research/runtime" \
  python research/evaluations/rtm_ci_http_receipt.py --checkpoint "$rtm_checkpoint" \
  --input research/results/rtm-autoresearch-419-input.json \
  --prediction research/results/rtm-autoresearch-419-prediction.json
```
