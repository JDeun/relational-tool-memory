# 내부 상태만 읽을 때 늘어난 정답은 어디서 왔나

[앞선 실험](separate-gate.md)에서 가장 많이 맞힌 내부 단독 방식을 새 규정의 주 경로로 미리 선택했다. 신문과 보드게임 카페의 가상 규정 32개를 한영으로 구성해 두 기관에 각각 적용했다. 같은 17층의 동결 Qwen과 이전 판독 계수를 썼다. **내부 단독이 512건 중 359건을 맞혔다. 두 직접 방식보다 합계는 높았고, 두 기관이 서로 다른 답을 내야 할 때는 더 적게 맞혔다.**

[재시험 기준](https://github.com/JDeun/relational-tool-memory/commit/e87252e86ab0e747028701901dc0ad1289030c4e) · [신뢰 규칙과 구간 기준](https://github.com/JDeun/relational-tool-memory/commit/df579c2516d2d52535562a88d6c651839217d883) · [새 상태 고정](https://github.com/JDeun/relational-tool-memory/commit/d25b91f442ad6227ab922473edb873c937df84d3) · [처리 비용](first-cost.md)

## 첫 예측과 잘못된 경험의 정정

주 경로는 판독기에 선택한 보고를 따로 주지 않는다. 보고는 질문 마지막 위치의 MLP 값 변환에만 전달한다. 같은 판독기로 쓰기를 끄거나 반대 보고를 넣어 비교했다. 직접 두 방법은 동일한 보고를 각자의 학습된 판독기에서 읽는다.

| 방식 | 정상 512건 | 일치 256건 | 충돌 256건 | 충돌 양쪽 정답 128쌍 | 오염 | 복원 |
|---|---:|---:|---:|---:|---:|---:|
| 내부 단독 | 359 | 211 | 148 | 26 | 353 | 359 |
| 내부 끔 | 258 | 130 | 128 | 0 | 258 | 258 |
| 내부 반전 | 319 | 211 | 108 | 6 | 325 | 319 |
| 질문·보고 직접 | 347 | 195 | 152 | 35 | 327 | 347 |
| 원래 MLP·보고 직접 | 350 | 197 | 153 | 35 | 332 | 350 |

내부 단독은 원래 MLP·보고 직접보다 일치에서 14건 더 맞히고 충돌에서 5건 덜 맞혔다. 128쌍 중 서로 다른 답 32쌍과 양쪽 정답 26쌍은 기준 64쌍과 80쌍에 미달했다. 32개 규정을 짝 재표집한 95% 구간에서 내부 끔 대비 +101건 [84, 118]과 반전 대비 +40건 [20, 62]은 분명했다. 두 직접 대비 +12건 [−5, 29]과 +9건 [−9, 27]은 모두 0을 포함했다.

오염으로 내부 단독의 판정 44건이 바뀌었고 정정 후 원래 점수가 복원됐다. 일반 질의 24개의 다음 토큰 점수도 유지됐다. 증거를 모델 안에 쓰는 경로가 결과에 관여한다는 근거가 있다. 비교한 직접 방법보다 낫다는 판정은 보류한다.

## 경험을 언제 신뢰하는가

[앞서 수집한 회신과 변경 확률](soft-source.md)을 새 문항에 그대로 적용했다. 새 시험은 내부 단독을 읽으므로 이전 시험에서 바뀐 요소에는 문항과 판독 방법이 모두 포함된다. 세 변화 유형 12,288개 상황에 대한 수요 가중 평균이다.

| 512건당 정답 | 과거 고수 | 8곳 단일 | 8곳 가중 | 9곳 단일 | 9곳 가중 |
|---|---:|---:|---:|---:|---:|
| 내부 단독 | 340.06 | 356.36 | 353.59 | 357.35 | 354.99 |
| 내부 끔 | 258.13 | 258.13 | 258.13 | 258.13 | 258.13 |
| 질문·보고 직접 | 324.63 | 344.53 | 344.38 | 345.94 | 345.64 |
| 원래 MLP·보고 직접 | 327.31 | 347.43 | 348.11 | 348.81 | 348.97 |

여덟 곳을 확인하고 출처 하나를 택하면 과거 고수보다 16.30건 늘었다. 이력과 규정을 함께 재표집한 95% 구간은 7.57∼25.61건이었다. 두 점수를 섞으면 단일보다 여덟 곳에서 2.77건, 아홉 곳에서 2.37건 줄었다. 이중 구간은 각각 −6.42∼0.54건과 −5.48∼0.38건이다. 가중의 이득을 재현하지 못했다.

여덟 곳 가중에서 내부 단독은 원래 MLP·보고 직접보다 5.48건 높았다. 이력만 바꿔 뽑으면 구간이 3.12∼7.82건이지만 규정도 바꿔 뽑으면 −9.93∼22.30건으로 넓어진다. 같은 문항을 여러 변경 지도에 반복 적용한 횟수를 독립된 문항 수로 세면 안 된다.

## 재현

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9237 --last 9244
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayonly_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
```

[R9237](../research-history/experience-trust-followup.md#r9237-신문과-보드게임-카페에서-새-규정으로-재시험했다) · [R9238](../research-history/experience-trust-followup.md#r9238-동결-상태와-일반-입력-진단을-판독-전에-고정했다) · [R9239](../research-history/experience-trust-followup.md#r9239-판독기에-보고를-따로-주지-않고-내부-쓰기만-바꿨다) · [R9240](../research-history/experience-trust-followup.md#r9240-내부-단독은-합계가-높았지만-충돌-쌍에서-약했다) · [R9241](../research-history/experience-trust-followup.md#r9241-맞은-답을-일치와-충돌로-나눠-재검산했다)

[R9242](../research-history/experience-trust-followup.md#r9242-관측-이력은-유지하고-새-문항으로-신뢰-규칙을-옮겼다) · [R9243](../research-history/experience-trust-followup.md#r9243-가중의-이득은-재현되지-않았고-확인-후-단일-선택은-과거-고수보다-나았다) · [R9244](../research-history/experience-trust-followup.md#r9244-이력과-규정을-함께-뽑을-때의-수요를-다시-계산했다)
