# 답을 내기 직전에 선택한 보고 전체를 읽히면

**새 규정 512건에서 내부 RTM은 367건을 맞혔다.** 같은 판독기에서 쓰기를 끄면 266건, 질문과 선택한 보고를 별도 입력으로 보존한 직접 판독은 399건이었다. 기억이 결정에 영향을 줬지만 강한 직접 계산을 이기지 못했다. 이 구현은 채택하지 않는다.

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/377e26ff631bc40a98fc4ba3f286597ee248b325) · [채점 전 원본 고정](https://github.com/JDeun/relational-tool-memory/commit/3c5ada4f95270e0144e8922d20b906db49e4140c) · [모델 내부 코드](../research/evaluations/rtm_repair_memodayspan_layer.py) · [추가 확인의 비용](decision-cap.md)

## 무엇을 바꿨나

이전에는 [보고를 읽은 뒤 표시 한 곳에 썼을 때](later-question.md) 후속 질문의 점수가 바뀌어도 최종 답은 같았다. [양쪽 결과의 차이를 따로 읽었을 때](paired-readout.md)는 두 방향의 계산이 필요했다. 이번에는 두 보고를 한 문맥에서 읽고 마지막 질문 토큰에서 한 출처만 골라 쓴다.

예를 들어 박물관에서 같은 입장권으로 당일 재입장이 가능한지 묻는다. 보고 A는 가능하다고 하고 보고 B는 입장권을 다시 사야 한다고 한다. 두 기관이 서로 다른 경험을 보유했으므로 기록을 따라가면 한쪽은 A, 다른 쪽은 B를 신뢰한다. 같은 보고가 들어와도 최종 답이 달라져야 한다. 두 보고가 일치하는 경우에는 두 기관이 같은 답을 내야 한다.

동결한 Qwen3.5-0.8B-Base의 17층에서 어텐션과 잔차를 더한 뒤 질문 끝의 상태를 $x$라 한다. 두 보고의 토큰 상태를 각각 출처 표기까지 포함해 평균한다. 개별 경험의 두 연결을 따라 선택한 평균을 $r$이라고 한다.

$$
u = x + 2 \frac{\lVert x\rVert_2}{\lVert r\rVert_2}r,\qquad h=u+\mathrm{MLP}(\mathrm{RMSNorm}(u))
$$

내부 경로는 $h$를 같은 언어별 릿지로 읽는다. 직접 경로에는 같은 보고, 질문, 출처 선택을 제공한다. 입력을 이어 붙인 직접 방식은 $[x,r]$의 두 부분에 서로 다른 계수를 학습할 수 있다. 이 방식의 입력 너비는 2,048로, 내부의 1,024보다 크다. 같은 너비로 $u$를 직접 읽는 대조도 포함했다. 훈련에는 R9192의 훈련 보고만 썼다.

## 두 기관이 다른 답을 내야 할 때

새로 만든 [박물관](../research/evaluations/rtm_repair_memodayspan_museum.py)과 [녹음실](../research/evaluations/rtm_repair_memodayspan_studio.py) 각 16개 규정을 한국어와 영어로 시험했다. 규정별·언어별로 두 보고의 정답이 00·01·10·11인 조합을 하나씩 넣었다. 서로 다른 256쌍을 두 기관에 적용한 512건이다. 이 과제의 수치는 이전 과제의 수치와 직접 비교하지 않는다.

| 판독 | 정상 / 512 | 오염 / 512 | 일치 정답 / 256 | 충돌 정답 / 256 | 충돌에서 다른 답 / 128 | 충돌에서 양쪽 정답 / 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 내부 17층 | 367 | 347 | 201 | 166 | 58 | 48 |
| 같은 판독기에서 쓰기 제거 | 266 | 266 | 138 | 128 | 0 | 0 |
| 16층 출처별 직접 | 357 | 337 | 208 | 149 | 67 | 44 |
| 17층 출처별 직접 | 356 | 332 | 208 | 148 | 56 | 38 |
| 선택한 보고 평균만 | 350 | 318 | 181 | 169 | 57 | 49 |
| 질문과 보고를 이어 붙임 | 399 | 365 | 220 | 179 | 55 | 53 |
| 수정한 MLP 입력 | 379 | 351 | 210 | 169 | 61 | 51 |
| 원래 17층 출력에 같은 이동량 추가 | 374 | 346 | 202 | 172 | 56 | 50 |

- 내부는 쓰기를 제거한 조건보다 101건 더 맞혔다. 규정 32개를 4,096회 짝 재표집한 95% 구간은 +81∼+120건이다. 이 비교에서 제거는 바뀐 표현으로 훈련한 판독기를 그대로 쓴다. 일반적인 베이스 모델과의 성능 차이로 해석할 수 없다.
- 내부는 가장 높은 직접 판독보다 32건 적었다 [−45, −21]. 수정한 입력을 바로 읽었을 때보다도 12건 적었다 [−22, −3]. 입력을 합치고 기존 MLP를 거치는 각 단계에서 줄어든 정답 수를 볼 수 있다. 각 방법에 판독기를 따로 학습해 기전의 원인을 한 가지로 확정할 수는 없다.
- 두 보고가 충돌하는 128쌍 중 기관별로 다른 결정을 낸 58쌍에서 두 기관 모두 맞힌 경우가 48쌍, 모두 틀린 경우가 10쌍이다. 같은 결정을 내린 70쌍은 한 기관만 맞혔다. 사전 기준은 각각 다른 답 64쌍 이상과 양쪽 정답 80쌍 이상이었다.
- 내부의 영어 정답은 203/256, 한국어는 164/256이었다. 질문과 보고를 이어 붙인 직접 판독은 각각 214/256, 185/256이었다. 이 자료에서 나타난 차이로 한정한다.

## 복원과 계산 범위

16개 규정에서 경험을 반대로 바꾸자 내부 결정은 84건 달라졌고 정답은 20건 줄었다. 경험을 되돌리면 모든 점수가 원래 값으로 돌아왔다. 첫 묶음의 전체 진입점과 마지막 단계 재실행 오차는 최대 약 0.00000048이었다. 다른 위치는 같았다. 비활성 일반 입력 24개의 전체 다음 토큰 점수 차이는 0이었다. 경험 조인의 구조는 제공했으므로 이 시험만으로 새로운 관계의 자율 발견이나 일반 대화 능력을 주장하지 않는다.

기관별로 한 번에 한 방향을 선택할 수 있다. 검산에서는 양쪽이 같은 첫 16층과 17층 어텐션을 공유하고, 마지막 단계는 둘 다 실행했다. 이 시간을 서비스 속도로 쓰지 않는다. [별도 측정](decision-cap.md)은 첫 단계가 이미 준비된 경우의 마지막 판독만 다룬다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9206 --last 9212
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayspan_train.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodayspan_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
```

[R9206](../research-history/experience-trust-followup.md#r9206-새-박물관과-녹음실-규정으로-한영-보고를-묶었다) · [R9207](../research-history/experience-trust-followup.md#r9207-이전-훈련-보고-구간의-평균을-질문-끝에서-선택했다) · [R9208](../research-history/experience-trust-followup.md#r9208-내부-쓰기와-직접-비교에-쓸-언어별-계수를-고정했다) · [R9209](../research-history/experience-trust-followup.md#r9209-실제-모델-진입점과-축약-실행-및-비활성-일반-질문을-검증했다) · [R9210](../research-history/experience-trust-followup.md#r9210-여덟-경로에서-정상-오염-정정의-점수와-결정을-남겼다) · [R9211](../research-history/experience-trust-followup.md#r9211-내부-쓰기는-제거보다-101건-더-맞히고-질문과-보고를-이어-붙인-방식보다-32건-덜-맞혔다) · [R9212](../research-history/experience-trust-followup.md#r9212-영향은-확인됐고-충돌-처리와-고유-이득은-기준-미달이었다)
