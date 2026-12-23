# 보고를 먼저 읽고 질문을 나중에 받으면 기억이 작동할까

**캐시의 정보는 질문까지 전달됐지만 최종 답은 달라지지 않았다.** 기억을 지웠을 때와 비교하면 512개 점수가 모두 달랐고, 예 또는 아니요로 바꾼 뒤에는 512건 모두 같았다. 보고가 충돌할 때 기관마다 다른 답을 내야 하는데, 두 기관을 모두 맞힌 경우는 128쌍 중 0쌍이었다. 이 구현의 채택을 보류한다.

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/40b86568a70b544161a605b04bc8e25f49921141) · [채점 전 고정한 원본](https://github.com/JDeun/relational-tool-memory/commit/4626d8daf75d6e3e63063786a9136df26d772aa2) · [캐시 교환 코드](../research/evaluations/rtm_repair_memodaylater_cache.py)

## 같은 질문에서 서로 다른 근거를 따라야 할 때

가령 망원경을 집에 가져가도 되는지 묻는다. 보고 A가 허용하고 B가 금지한다면, A를 따르는 관측회와 B를 따르는 관측회는 반대 답을 내야 한다. 두 보고가 모두 허용하면 어느 기관이든 같은 답을 내야 한다. 출처에 따라 일괄적으로 답을 뒤집는 방법도, 출처를 무시하는 방법도 두 조건을 동시에 만족하기 어렵다.

가상 관측회와 종자 교환소의 32개 규정을 영어와 한국어로 묻는다. 규정과 언어마다 보고를 네 쌍씩 배치해 256쌍을 만들었다. 두 기관의 개별 경험에 저장한 두 연결을 따라 출처를 고른다. 이 연결은 실험에서 제공한다. 모델이 두 기록의 인과관계를 스스로 발견하는 능력은 이 시험에서 평가하지 않았다.

동결한 Qwen3.5-0.8B-Base에서 보고 두 개를 다 읽은 직후 표시 토큰 한 곳만 수정했다. 17층에서 보고 A와 B의 끝 상태 차이 절반을 선택에 따라 더하거나 뺐다. 그다음에 들어오는 질문의 끝에서 학습한 선형 판독기로 답을 결정했다. 훈련에는 이전 시험의 보고만 썼다. 출처별 직접 판독기는 두 배의 계수를 허용한다.

## 판정 결과

| 판독 방법 | 정상 512건 | 오염 512건 | 일치 256건 | 충돌 256건 | 충돌에서 다른 답 128쌍 | 두 기관 모두 정답 128쌍 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 내부 20층 | 354 | 354 | 226 | 128 | 0 | 0 |
| 기억 제거 | 354 | 354 | 226 | 128 | 0 | 0 |
| 내부 18층 | 355 | 355 | 228 | 127 | 1 | 0 |
| 직접 17층 | 363 | 347 | 209 | 154 | 64 | 45 |
| 직접 18층 | 356 | 348 | 209 | 147 | 61 | 40 |
| 직접 20층 | 348 | 342 | 209 | 139 | 69 | 40 |
| 선택한 보고와 질문 | 351 | 323 | 193 | 158 | 64 | 47 |
| 두 보고와 질문 | 340 | 314 | 189 | 151 | 75 | 49 |
| 20층 이후에 같은 이동량 적용 | 359 | 345 | 210 | 149 | 55 | 38 |

오염 열만 16개 규정의 경험을 반대로 바꾼 상황이다. 채점 기준은 처음의 올바른 경험으로 고정했다. 정정 후에는 모든 방식에서 처음 점수가 그대로 돌아왔다. 내부 20층은 오염에도 기관을 구별하지 못했다. 점수 복원만으로 잘못된 경험을 감지했다고 볼 수 없다.

20층 내부와 17층 직접의 정답 차이는 −9건이다. 두 기관과 두 언어를 묶어 32개 규정을 4,096번 짝 재표집한 95% 구간은 −30∼+11건이다. 내부와 기억 제거의 차이는 정확히 0이다. 128쌍 중 80쌍 이상을 두 기관에서 모두 맞히고 제거보다 24건 이상 더 맞혀야 한다는 기준을 충족하지 못했다.

## 실제 캐시에서 확인한 범위

네 사례를 따로 호출했다. 17층까지의 저장 상태는 모두 같았고 18∼20층은 달랐다. 그 세 층의 캐시를 맞바꾸고 같은 질문을 입력하면 질문 끝 상태가 서로 바뀌었다. 재교환 후 원상 복원의 최대 오차도 0이었다. 질문에 기억을 다시 쓰지 않았다. A·B·제거를 포함한 12개 결정은 일괄 실행과 같았고, 최대 점수 오차는 약 0.000007이었다. 기억을 켜지 않은 일반 입력 24개의 다음 토큰 점수도 동일했다. 이 검사는 일반 대화 전반을 포괄하지 않는다.

훈련과 양방향 검산 시간은 개별 요청의 지연과 구분한다. 평가용 기록을 사용한 채점과 재검산은 다음 명령으로 재현한다. 별도 모델 호출에서는 고정한 Qwen 폴더와 새 출력 경로를 지정한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9192 --last 9198
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodaylater_train.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodaylater_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
```

[R9192](../research-history/experience-trust-followup.md#r9192-출처가-결정에-필요한-경우와-필요-없는-경우를-반씩-나눴다) · [R9193](../research-history/experience-trust-followup.md#r9193-보고를-모두-읽은-뒤-한-번만-표시-토큰에-썼다) · [R9194](../research-history/experience-trust-followup.md#r9194-공유-판독기와-출처별-판독기를-새-질문-평가-전에-고정했다) · [R9195](../research-history/experience-trust-followup.md#r9195-두-기관의-캐시를-교환하고-복원했다) · [R9196](../research-history/experience-trust-followup.md#r9196-내부-점수는-모두-달라졌으나-최종-판정은-같았다) · [R9197](../research-history/experience-trust-followup.md#r9197-두-출처가-충돌할-때-두-기관을-동시에-맞힌-쌍이-없었다) · [R9198](../research-history/experience-trust-followup.md#r9198-후속-질문으로-기억이-전달됐지만-결정-개선-기준에는-미달했다)
