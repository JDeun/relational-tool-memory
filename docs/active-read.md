# 새 요청에서 확인할 도구 동작을 고를 수 있는가

## 497회차 사전 등록

[원래 구상](concept-freeze-v0.3.md)의 경험 보존·검증·수정과 전이의 약점을 따로 시험한다. [직전 검증](switch-interchange.md)은 문장별로 작업 번호를 아는 상태에서 읽을 위치를 다시 맞췄다. 이번에는 새 문장 하나만으로 고른 실험이 다음 관측을 바꾸게 한다. 독립적으로 실제 시계열에서 신뢰 회복이 유리한지도 알아본다. [autoresearch](https://github.com/karpathy/autoresearch)의 가설별 실험과 기록 원칙을 따른다. 아래 두 시험은 자체 평가다.

### A. 질문에 따라 실험을 선택하는 내부 기억

- [Function Vectors](https://arxiv.org/abs/2310.15213)의 [개입 코드](https://github.com/ericwtodd/function_vectors/blob/main/src/utils/intervention_utils.py), [Task Vectors](https://arxiv.org/abs/2310.15916)의 [공개 구현](https://github.com/roeehendel/icl_task_vectors)에서 예시가 달라져도 같은 기능을 나타내는 벡터를 전달한다는 발상을 취했다. 여기서는 헤드를 발굴하는 대신 실제 실행 예시로 마지막 블록의 잔차 벡터를 추정한다. [접선 커널](https://arxiv.org/abs/1806.07572)을 참고해 비선형 개입과 그 일차 근사를 직접 비교한다.
- [AALpy의 관측표](https://github.com/DES-Lab/AALpy/blob/master/aalpy/learning_algs/deterministic/ObservationTable.py)와 [의존적인 검사 선택](https://proceedings.mlr.press/v54/chen17b.html)을 참고했다. 참조 실행에서 네 설정을 구별하는 검사 결과를 저장한다. 동일한 검사에서 다른 결과를 낸 설정만 서로 구별한다. 유한 가설 네 개를 알려 준다. 전체 문법 발견이나 논문 알고리즘 재현은 아니다.
- 영문 [CSV](https://docs.python.org/3.13/library/csv.html) 24행의 실제 실행에서 따옴표와 이스케이프 두 설정에 따른 답을 학습한다. 다른 단어·위치·요청으로 만든 6행씩 두 묶음을 CSV와 [shlex](https://docs.python.org/3.13/library/shlex.html)에서 각각 실행한다. 시드 492101001~492101003. 영어·한국어와 보기 순서를 교차한다. 행마다 따옴표, 이스케이프 문자가 모두 있다. 필드 중간에 따옴표가 등장할 때는 두 도구의 규칙이 다르다. 두 기능이 모두 필요한 사례와 설정을 바꿔도 답이 유지되는 두 대조를 포함한다. **독립 입력은 시험 12행**이다. 같은 행의 변형과 가상 세계를 추가 표본으로 세지 않는다.
- Qwen3 0.6B·1.7B의 마지막 어텐션 뒤 상태 h에서 최종 A와 B 로짓의 차이를 m(h)라 한다. 훈련 48문장의 기울기 행렬 G와 설정별 실제 A/B 정답 부호 y를 사용한다. v = Gᵀ(GGᵀ + λI)⁻¹(2y − m), λ는 대각 평균의 0.01배다. 보지 못한 각 질문에서 m(h+v)를 네 설정별로 계산한다. 새 질문 묶음으로 읽기 위치나 계수를 맞추지 않는다. 증거가 바뀌면 남는 벡터와 표결 가중치가 바뀐다. 각 벡터의 개입은 모델 안에서 실행하고 표결과 검사 선택은 외부에서 계산한다.
- 대조는 베이스, 평균 벡터, 관계 반전, 같은 벡터의 일차 출력 보정, 질문 은닉 상태·문자 조각 회귀, 문자 검색, 실제 규칙의 직접 계산이다. 직접 계산은 공개 문법으로 네 가설을 국소 모의할 수 있다. 어느 경로도 현재 숨은 설정을 받지 않는다. 4개 가설을 직접 풀 수 있는 이 문제에서 직접 규칙은 기대 효용 상한이다. 이를 넘었다면 먼저 누출·채점 오류를 의심한다.
- 이전 설정은 균등, 두 기능이 각각 10% 확률로 변경되고 새 기록도 비트마다 독립적으로 10% 확률로 잘못 옮겨진다. 과거 실행, 실제 현재, 수신 기록의 64가지 조합을 확률 가중한다. 복제된 기록은 하나로 친다. 옛 기록과 수신 기록이 충돌하면 해당 비트의 사후확률은 1/2이다. [변화점 연구](https://arxiv.org/abs/0710.3742)를 참고한 한 전이의 유한 베이즈 모형이다. 변화율과 오류율은 알려 준다.
- 각 경로가 하나의 질문을 보고 **검사 생략, 따옴표 검사, 이스케이프 검사, 둘을 구별하는 복합 검사** 중 하나를 고른다. 마지막 세 가지는 질의와 다른 행을 실제 실행한다. 검사 비용은 각각 0, 0.06, 0.06, 0.12 정답 단위로 고정한다. 각 가설의 예측 부호를 사용해 검사 후 구분 가능한 집단별 정답 질량의 최댓값을 더하고 비용을 뺀다. 동률은 앞쪽 검사, 답 동률은 A로 정한다. 증거를 철회·재적용한 뒤 같은 관측에서 분포와 답이 복원되는지 확인한다.
- **예측과 종료 기준**. 내부 개입은 평균 벡터와 무검사보다 정확도와 비용 차감 효용이 높을 것으로 예상한다. 두 크기와 두 시험 각각에서 두 대조 및 일차 보정까지 모두 이겨야 비선형 읽기를 계속 채택 후보로 둔다. 원시 정확도, 질의별 검사 선택과 고침·잃음, 전이와 무관한 요청의 변화도 기록한다. 정답 번호만 외운 경우를 잡기 위해 선택지를 바꾼 두 형태를 동시에 맞히는 비율을 본다. 직접 계산을 포함한 전역 우위와 일반 능력 보존은 별도다. 기존 4B 자원 계측 기준을 완화하지 않는다.

### B. 답이 늦게 올 때 과거 경험의 신뢰 회복

- [River의 지연 평가](https://riverml.xyz/latest/api/evaluate/progressive-val-score/)와 [구현](https://github.com/online-ml/river/blob/main/river/evaluate/progressive_validation.py)을 따라 [Elec2 로더](https://github.com/online-ml/river/blob/main/river/datasets/elec2.py)의 공개 시계열 45,312건을 순서대로 쓴다. 같은 시점의 가격과 다른 입력은 일절 주지 않는다. 시점 t에서 t−1 또는 t−8까지만 공개한 이진 결과 이력으로 t를 예측한다. 두 지연은 독립 표본이 아니다. 기존 384건은 준비에 쓰고 나머지를 시간순 동수 두 구간으로 나눈다. 두 구간 사이에 상태는 이어 간다.
- 0·1·4차 조건부 빈도를 전체 또는 최근 384개 공개 사례에서 추정한다. 1/2 의사 빈도를 더한다. [Tracking the Best Expert](https://mwarmuth.bitbucket.io/pubs/J39.pdf)의 아이디어로 여섯 규칙의 사후 가중치 중 1/384을 매 공개 때 균등하게 재분배해 다시 쓰일 기회를 준다. 재분배 없는 베이즈 혼합, 고정 평균, 직전 확인값, 전체 빈도, 4차 장기·단기와 비교한다.
- **예측과 종료 기준**. 지연이 길수록 재분배의 이득이 클 것으로 예측한다. 각 지연의 전반·후반 모두에서 고정 베이즈보다 자연로그 손실이 작고 적중률이 낮아지지 않아야 채택한다. 다른 단순 대조보다도 좋은지 따로 본다. 정답 반전과 유지 시점을 분리한다. 확률은 백만분율 반올림, 동률은 양성이다. 정답을 늦게 공개하는 것 외의 개입은 없다. 이는 경험 신뢰 규칙의 외부 시험이다. 인과성이나 내부 신경망의 고유 이득으로 해석하지 않는다.

두 시험의 소스와 원본 예측을 연구 브랜치에 별도로 보존하고 새 환경에서 동일한 출력을 재현한 뒤 집계한다. 공개 시계열 원본은 재배포하지 않고 내려받을 주소와 검증 해시를 기록한다. 실패한 후보의 상수만 바꿔 같은 시험을 다시 채점하지 않는다.

## A 결과 · 검사 선택보다 먼저 무너진 기능 읽기

[0.6B 원본](../research/results/rtm-active-read-497/q06.json.xz)과 [1.7B 원본](../research/results/rtm-active-read-497/q17.json.xz)을 각기 다시 실행했다. [검산기](../research/evaluations/verify_active497.py)가 가설별 답에서 가능한 모든 결과별 응답표를 열거해서 선택과 가중치, 동률 처리까지 맞췄다. [유형별 결과](../research/results/rtm-active-read-497/summary.json)

| 방법 | 검사 전 정답률 | 검사 후 정답률 | 검사율 | 비용 차감 효용 | 보기 양쪽 동시 정답률 |
|---|---:|---:|---:|---:|---:|
| 베이스 두 모델 | 46.88% | 46.88% | 0% | 0.4688 | 18.75% / 8.33% |
| 0.6B 평균 벡터 | 49.48% | 49.48% | 0% | 0.4948 | 14.06% |
| 0.6B 내부 개입 | 46.70% | 46.15% | 17.06% | 0.4497 | 5.27% |
| 0.6B 일차 보정 | 47.77% | 47.17% | 16.13% | 0.4609 | 24.51% |
| 1.7B 평균 벡터 | 50.52% | 50.52% | 0% | 0.5052 | 18.23% |
| 1.7B 내부 개입 | 48.90% | 48.95% | 3.94% | 0.4869 | 18.74% |
| 1.7B 일차 보정 | 51.25% | 51.28% | 7.31% | 0.5080 | 23.42% |
| 문자 검색 | 55.62% | 56.65% | 12.19% | 0.5591 | 31.13% |
| 문자 회귀 | 58.22% | 60.23% | 18.00% | 0.5896 | 35.23% |
| 공개 문법 직접 계산 | 94.33% | 99.42% | 10.50% | 0.9876 | 99.42% |

- 새 입력 **12행**에서 표현과 선택지를 바꾼 96문장을 썼다. 각 모델에 5,824토큰이다. 각 문장의 64개 세계에 생성 확률을 적용한 기댓값이다. 검사율에는 현재 도구에 대한 추가 호출만 들어간다. 참조 실행과 가설별 네 번의 계산, 벡터 훈련, 직접 모의 비용은 포함하지 않았다. 검사 비용은 사전 고정한 가정이다. 시간이나 RSS 측정에 쓰지 않는다.
- 0.6B에서 검사로 고친 비율 3.67%보다 잃은 비율 4.21%가 컸다. 1.7B는 0.95%를 고치고 0.90%를 잃었다. 검사 후 0.6B의 두 묶음은 48.98%와 43.32%, 1.7B는 51.51%와 46.40%였다. 두 모델의 영문은 50.00%와 53.10%, 한국어는 42.30%와 44.80%였다. 관계를 반전하면 50.23%와 48.95%였다.
- **훈련 문장 자체에서도 실패했다.** 설정별 정답 192개 중 실제 비선형 개입은 96·105개, 같은 벡터 일차 보정은 140·146개를 맞혔다. 은닉 상태 회귀는 훈련 192개를 모두 맞혔지만 시험 384개 중 196개였다. 내부 개입은 177·188개였다. 틀린 예측을 검사 정책에 주면 합리적으로 검사를 골라도 제대로 고칠 수 없다. 표현 전이만의 문제로 돌릴 수 없다.
- 무관한 여덟 질문에 네 벡터를 각각 적용하자 32개 비교에서 베이스 답이 2·4개 바뀌었다. 정답 수도 16→14, 20→16이었다. 일반 능력 보존을 확인하지 못했다.
- **판정**. 이 최종 잔차 벡터 추정법은 기각한다. 정해진 작업 번호를 주지 않아도 검사 결과로 네 가설의 외부 가중치를 바꾸고 되돌릴 수 있었다. 관측 후 모델 내부 벡터는 고정되어 있었다. 기능을 학습하는 방법과 실제 확인의 가치를 분리한다. 검사 입력을 달리한 것만으로 과거 설정을 직접 조작한 인과 증명이 되지는 않는다.

## B 결과 · 실제 시계열의 신뢰 회복

[공개 ZIP](https://maxhalford.github.io/files/datasets/electricity.zip) SHA256은 `67f1717e40fca99f4dea6aa88c3de6ce47256c352635c66e3fe111da065407e9`다. [예측](../research/results/rtm-active-read-497/delayed.json.xz)을 다른 폴더에서 완전히 재생했다. [별도 코드](../research/evaluations/verify_delayed497.py)는 공개 시점으로 잘라낸 색인을 이분 탐색해서 지연 2개 × 규칙 7개 × 45,312건의 예측 확률 634,368개를 모두 확인했다. 같은 시계열에 대한 반복 계산이다. [구간별 원점수](../research/results/rtm-active-read-497/delayed_summary.json)

| 공개 지연 | 구간 | 고정 베이즈 정답 | 재분배 정답 | 고정 로그 손실 | 재분배 로그 손실 |
|---|---|---:|---:|---:|---:|
| 1 | 전반 | 18,962 | 18,952 | 0.413309 | 0.414064 |
| 1 | 후반 | 19,365 | 19,358 | 0.386009 | 0.386791 |
| 8 | 전반 | 13,323 | 13,387 | 0.669363 | 0.668846 |
| 8 | 후반 | 13,490 | 13,338 | 0.667796 | 0.670148 |

각 구간은 22,464건이다. 지연 8에서 전반에 얻은 64건을 후반에 152건 잃었다. 지연 1에서 단순 직전값이 38,332건으로 가장 많이 맞았지만 확률을 0.99로 고정해 로그 손실은 0.684672였다. 지연 8에서는 4차 장기가 26,957건으로 정답이 가장 많았고 고정 균등 혼합이 로그 손실 0.666381로 가장 낮았다.

**지나친 갱신의 대가**를 따로 셌다. 직전 시점과 결과가 달라진 6,596건에서 재분배는 고정 베이즈보다 39건과 21건을 순증했다. 그대로인 38,332건에서 56건과 109건을 순손실했다. 지연 8에서 마지막으로 공개된 결과를 기준으로 나누면 달라진 경우 1,851건을 더 맞히고 유지된 경우 1,939건을 잃었다. 바뀔 시점을 미리 안다는 가정은 허용하지 않았다. 두 지연 모두 평균 로그 손실이 커졌고 지연이 길수록 이득이 커진다는 예측도 틀렸다. 일정 비율로 신뢰를 회복하는 규칙은 기각한다. 가격 예측이나 인과관계의 일반 결론으로 확대하지 않는다.

## C 사전 등록 · 행동 직후와 시간 경과 후의 변화 구별

앞선 A에서는 개별 실행이 모델 벡터를 직접 고쳐 쓰지 않는다. 이번에는 새로 공개된 행동 결과 하나가 다음 질의에 쓰일 **행렬 자체를 바꾸도록** 한다. 출력만 고쳐도 같은 결과가 나오는지 정확한 분수로 검산한다.

[ByteSized32-State-Prediction 논문](https://arxiv.org/abs/2406.06485), [전이 수집 코드](https://github.com/cognitiveailab/GPT-simulator/blob/0d5a741146c9d156f92930d5254c0d5e16facc0d/data/get_game_states.py)와 [표본 선택 방식](https://github.com/cognitiveailab/GPT-simulator/blob/0d5a741146c9d156f92930d5254c0d5e16facc0d/data/split_test.py)을 확인했다. [공개 평가 자료](https://raw.githubusercontent.com/cognitiveailab/GPT-simulator/0d5a741146c9d156f92930d5254c0d5e16facc0d/data/test.zip) SHA256은 `c9f7adaa7c505bffa06ea60d9b8efc4206ce1c4bf8c71a374b21d24360a43137`다. 네트워크와 게임 실행 없이 기록된 장면에서 선택한다. 공개 자료의 전이를 차례로 공개하는 **자체 온라인 실험**이다. 원 논문의 전체 상태 생성 점수와 비교하지 않는다. 행동으로 변한 상태와 그대로인 상태를 따로 뽑은 자료라 자연 발생률을 추정할 수 없다.

- 환경마다 기억을 비운다. 행동 전 객체들의 ID, 이름, 유형, 속성, 소속 관계가 같은 행은 한 묶음으로 취급하고 모든 예측을 마치기까지 그 묶음의 정답을 가린다. 묶음은 최초 등장 순서로 처리한다. 다음 행동 문자열만 입력에 허용한다. 임의의 미래 객체·상태 ID·점수·완료 신호는 특징에서 뺀다. 행동 직후와 시간 경과 후에 각각 객체 상태가 달라졌는지 두 비트로 나타낸다. 점수 변화는 대상에서 제외한다.
- 한 장면에 여러 행동이 있으면 **즉시 변화 +1, 경과 뒤 변화 −1**을 목표로 행동 하나를 고른다. 전이 확률을 꾸며 내지 않고 네 부류 점수의 해당 선형 결합으로 정렬한다. 동률은 명령 문자열의 사전식 순서다. 가능한 효용이 갈리는 장면의 최선 행동 선택 수와 최선 대비 손실 합을 구한다. 장면 전체의 네 부류 적중, 변화 없는 예만 맞히는 문제를 피하기 위한 부류별 정답, 환경별 결과를 분리한다.
- [Fast Weight Programmers](https://arxiv.org/abs/2102.11174)와 [DeltaNet](https://arxiv.org/abs/2406.06484)의 [점진 갱신 구현](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/delta_rule/naive.py)을 참고했다. 명령의 동사·단어와 해당 객체의 유형 및 상태를 이진 키 k로 쓴다. W는 0에서 시작하고 현재 읽기는 Wᵀk다. 정답 벡터 y가 공개되면 W ← W + k(y − Wᵀk)ᵀ / (2 kᵀk)로 갱신한다. 개별 경험과 그로부터 다시 만들 수 있는 W를 함께 둔다. 이 작은 연관 기억층은 아직 Qwen의 일부가 아니다.
- 외부 계산에는 행렬 없이 과거 키와 현재 키의 교집합 크기로 같은 식을 계산하게 한다. 기억 없음, 동사별 빈도, 가장 가까운 과거 경험, 오차를 빼지 않는 가산식도 비교한다. 첫 묶음 이후 매번 직전 묶음 첫 기록의 즉시 효과 비트를 하나만 바꿔 잘못된 경험을 만든다. 원기록 정정·철회·재적용 때 전체 이력 재연산과 상태 및 답이 모두 같아야 한다. 합성 오류와 원자료의 관측을 구분한다.
- **예측과 기준**. 정정한 갱신식이 잘못된 기록과 단순 가산식보다 네 부류 정답이 많고 행동 선택 손실이 작을 것으로 예측한다. 한 조건이라도 실패하면 이번 갱신 규칙의 실용적 채택을 보류한다. 외부 동치식과 단 하나라도 다르면 검산에 실패한다. 일치해도 내부 구현의 고유 이득을 뜻하지 않는다. 후속 상태가 실제로 갈리는지 보는 기록 재생이며 새로운 도구를 실시간으로 조작하는 시험과 구분한다.

## C 결과 · 경험 정정은 도움이 됐고 외부에서도 같은 결과가 나왔다

실제 파일에는 31개 환경의 상태 전이 2,954건이 있다. 같은 시작 장면 264개 중 254개에 행동이 여러 개였다. 행동을 달리했을 때 보상이 다른 장면 228개에서 최선의 행동을 골랐는지 평가했다. 여러 행동의 효용이 같으면 그중 하나를 골라도 성공이다. 모든 실행이 같은 보상을 내는 장면의 손실은 0이다. [원본 예측과 상태 해시](../research/results/rtm-active-read-497/changes.json.xz) · [환경별 결과와 장면 필터](../research/results/rtm-active-read-497/changes_summary.json)

| 방법 | 전이 정답 / 2,954 | 최선 행동 / 228 | 최선 대비 손실 합 ↓ |
|---|---:|---:|---:|
| 기억 없음 | 1,818 | 58 | 179 |
| 동사별 빈도 | 1,891 | 83 | 151 |
| 유사한 경험 하나 검색 | **2,249** | 151 | 80 |
| 가산식 | 2,095 | 135 | 95 |
| 직전 묶음 첫 관측이 틀린 갱신식 | 2,100 | 148 | 81 |
| 정정된 갱신식 | 2,150 | **155** | **74** |
| 같은 연산의 외부 구현 | 2,150 | **155** | **74** |

- 잘못된 기록을 고치자 예측이 139번 바뀌었다. 오답 88개가 정답이 되고 정답 38개가 오답이 됐다. 13개는 다른 오답으로 바뀌었다. 고른 행동은 42번 달라졌다. 11번은 효용이 올랐고 4번은 낮아졌으며 27번은 유지됐다. 즉시 변화 적중은 2,324→2,378건, 시간 경과 변화 적중은 2,679→2,678건이었다. 모든 환경을 하나씩 제외해도 잘못된 기록과 가산식에 대한 두 사전 기준을 모두 통과했다. 고침의 이득이 모든 환경에서 생긴다는 뜻은 아니다.
- 네 가지 실제 부류를 무변화, 즉시만, 나중만, 둘 다 순으로 보면 1,818·654·335·147건이다. 정정된 갱신식은 각각 1,589·293·197·71건, 검색은 1,584·379·210·76건을 맞혔다. 즉시만 변한 경우 검색보다 86건 뒤졌다. 환경별 전이 정답 수는 검색에 5승 4무 22패다. 행동 선택과 전이 예측에서 순위가 달라졌다.
- **중복 명령 민감도**. 한 장면 안에 동일한 명령 문자열이 여러 번 나온 40개 장면을 채점에서 빼면, 선택의 가치가 있는 190개 장면에서 갱신식 130건, 검색 132건이며 손실은 각각 61이다. 이는 기존 예측을 부분집합으로 나눈 사후 진단이다. 과거 이력까지 제거해 재학습하지 않았다. 검색에 대한 행동 우위를 채택하지 않는다.
- **왜 동점인가**. 각 쓰기를 kᵢaᵢᵀ로 놓으면 새 키 q를 읽는 결과는 Σᵢ(qᵀkᵢ)aᵢ다. 여기서 aᵢ는 이전 쓰기들의 효과를 뺀 오차를 2‖kᵢ‖²로 나눈 벡터다. 행렬을 보존해도, 교집합 크기와 쓰기별 계수로 읽어도 같은 함수다. [두 구현](../research/evaluations/rtm_event_delta497.py)을 모든 전이에서 정확한 유리수로 대조했다. 상태의 정정·철회·재적용은 이력을 처음부터 다시 썼다. 갱신 비용을 절약한다는 근거는 없다.
- 2,954건은 새로 실행한 도구 호출이 아니다. 공개된 전이 기록에서 현재 장면의 후보 중 하나를 골라 평가했고, 이후에는 선택하지 않은 후보의 결과도 모든 방법에 공개했다. 다른 행동을 골랐을 때 다음 관측 자체가 달라지는 장기 실험은 남았다. 원래 구상의 관계 발견과 내부 학습을 검증하려면 규칙 이름과 보상 표식을 제거하고 개별 근거가 다음 행동의 실제 계산을 바꾼다는 추가 근거가 필요하다.

## 재현

맥 CPU, Python 3.13.13, PyTorch 2.15.0, Transformers 5.14.0, NumPy 2.5.5, gguf 0.19.0 환경을 사용했다. A는 [기존 로더](../research/evaluations/rtm_qwen3_stream.py)가 확인한 로컬 GGUF 두 개가 필요하다. B와 C는 표준 라이브러리만 사용한다. 원본 데이터는 위 링크에서 받은 뒤 지정된 해시와 맞아야 한다. 출력은 별도 임시 폴더에 보존한다. 외부 데이터 원본, 모델, 활성값은 저장소에 포함하지 않았다.

```sh
export PYTHONPATH=research/evaluations:tests
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d)
ev=research/evaluations
results=research/results/rtm-active-read-497
python -m unittest test_parser_cases497 test_probe497 test_direction497 test_stream_trust497 test_event_replay497 test_event_delta497
for tag in 06 17
do
  python "$ev/rtm_active497.py" "$tag" > "$out/q$tag.json"
done
python "$ev/rtm_stream_trust497.py" electricity.zip 67f1717e40fca99f4dea6aa88c3de6ce47256c352635c66e3fe111da065407e9 > "$out/delayed.json"
python "$ev/rtm_event_replay497.py" test.zip > "$out/changes.json"
python - "$out" "$results" <<'PY'
import lzma, pathlib, sys
a, b = map(pathlib.Path, sys.argv[1:])
for name in ("q06", "q17", "delayed", "changes"):
    assert (a/f"{name}.json").read_bytes() == lzma.decompress((b/f"{name}.json.xz").read_bytes())
PY
python "$ev/verify_active497.py" > "$out/summary.json"
python "$ev/verify_delayed497.py" electricity.zip > "$out/delayed_summary.json"
python "$ev/verify_events497.py" test.zip > "$out/changes_summary.json"
for report in summary delayed_summary changes_summary
do
  cmp "$out/$report.json" "$results/$report.json"
done
```

| 단계 | 사전 등록 | 구현 | 원본 | 검산 | 결과 |
|---|---|---|---|---|---|
| A | [7ca541307](https://github.com/JDeun/relational-tool-memory/commit/7ca5413075da546beb4847a92c7fe26e0ab1e88e) | [ded17c295](https://github.com/JDeun/relational-tool-memory/commit/ded17c29534d58359d284373522ba0775b5afbc1) | [7ec4f9aa0](https://github.com/JDeun/relational-tool-memory/commit/7ec4f9aa034cf0e78cec7cbc65cbf035afe9a047) · [ff5609274](https://github.com/JDeun/relational-tool-memory/commit/ff560927488a841d6c4ae58552659bd797635185) | [257f843f5](https://github.com/JDeun/relational-tool-memory/commit/257f843f5f0a5c1e2631ba5e5ef1ce2190ed93ba) | [7b4a774c9](https://github.com/JDeun/relational-tool-memory/commit/7b4a774c92ae6e18117900cf0628383375858ada) |
| B | [7ca541307](https://github.com/JDeun/relational-tool-memory/commit/7ca5413075da546beb4847a92c7fe26e0ab1e88e) | [5998f7a2b](https://github.com/JDeun/relational-tool-memory/commit/5998f7a2ba4e7377765e39f66d6bbcff05f39fbd) | [f9a68833d](https://github.com/JDeun/relational-tool-memory/commit/f9a68833d6c97a5a54bf9166ba4e73fba96b3ccc) | [cc5dc6d2d](https://github.com/JDeun/relational-tool-memory/commit/cc5dc6d2d584c71de4da999db708c009468131a5) | [f026b2a28](https://github.com/JDeun/relational-tool-memory/commit/f026b2a285336f4226bc3205153872694c7af569) |
| C | [b27f376b2](https://github.com/JDeun/relational-tool-memory/commit/b27f376b25f965d6ffe21c053d5c7bb9a54b5e17) | [097f866b1](https://github.com/JDeun/relational-tool-memory/commit/097f866b18839158a9ab0b5fa868f9d5320f37d1) | [b2e88592b](https://github.com/JDeun/relational-tool-memory/commit/b2e88592b338261147443a227c61736c7dd1bec0) | [c3e111943](https://github.com/JDeun/relational-tool-memory/commit/c3e1119439946e4ac3645283f4776d87017c5f78) | [a33ae09d2](https://github.com/JDeun/relational-tool-memory/commit/a33ae09d2fd6aa55fa6b091e35ae561f72f80279) |

[다음 실험에서 다르게 판단할 기준](rtm-research-map.md#497회에서-분리한-세-가지-질문)
