# 같은 두 보고에서 질문에 맞는 사실을 고르는가

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/2967bbad879fae4f0b1e4bc7093e599f9ca7be8f) · [판독 계수 고정](https://github.com/JDeun/relational-tool-memory/commit/8bfb2330ac9d52711bc9ee0331f7c46712c47d93) · [평가 상태 고정](https://github.com/JDeun/relational-tool-memory/commit/c82d5b8c42aeb0fc626b46c2e6beedca52858812)

**Qwen3.5-0.8B-Base의 내부 기억은 제거 대비 66건을 더 맞혔다. 직접 판독 네 가지를 앞선 경우는 없었다.** 이 과제는 서로 다른 보고 두 개를 읽고 기관별로 예 또는 아니요를 고르는 합성 시험이다.

## 무엇을 바꿨나

여객선과 인형극장의 가상 규정 16개 상황에 두 가지 사실을 넣었다. 한 번에 한 사실만 바뀐 두 보고를 보여 준다. 예를 들어 첫 사실을 물으면 두 보고의 답이 다르고 둘째 사실을 물으면 같은 답이 된다. 두 기관은 과거 경험 두 단계를 연결해 서로 반대 보고를 신뢰한다. 보고 조합과 정답 비율로 답을 유추할 수 없도록 각 질문은 독립적으로 판독한다.

영어와 한국어, 질문 둘, 보고 쌍 넷, 기관 둘을 곱하면 상황당 32건이다. 학습에는 등반장과 빙상장 사례를 썼다. 모든 방법에 같은 언어별 릿지 학습과 동일 출처를 제공했다. 모델의 17층 어텐션 직후 두 상태의 평균을 m, 선택 상태를 s라 하면 내부 출력은 다음과 같다.

```text
h = s + down(SiLU(gate(norm(m))) × up(norm(s)))
```

## 512건에서의 결과

| 경로 | 정답 | 충돌 두 기관 모두 정답 / 128 | 두 질문과 두 기관 모두 정답 / 128 |
|---|---:|---:|---:|
| 내부 | 398 | 71 | 47 |
| 쓰기 제거 | 332 | 0 | 0 |
| 반대 출처 | 260 | 2 | 1 |
| 잔차에만 선택 반영 | 404 | 75 | 51 |
| 값에만 선택 반영 | 334 | 5 | 5 |
| 질문만 교환 | 304 | 25 | 4 |
| 직접 어텐션 상태 | 406 | 76 | 53 |
| 직접 블록 출력 | 404 | 74 | 50 |
| 직접 어텐션 상태와 평균 | 406 | 66 | 52 |
| 직접 블록 출력과 평균 | 401 | 66 | 47 |

상황 16개를 함께 짝 재표집한 95% 구간에서 내부는 제거 대비 +50∼+82건, 직접 어텐션 대비 −27∼+10건이었다. 충돌 두 기관 정답 80쌍과 두 질문·두 기관 정답 64개에 미달했다. 직접 우위도 기각했다. 오염 후 348건에서 정정 후 398건으로 돌아왔고 원래 점수도 일치했다. 미지정 일반 입력 24개의 다음 토큰 점수는 그대로였다. 자유 대화 일반화는 여기서 다루지 않았다.

같은 입력의 [판독 비용](reader-layout.md)과 [출처를 다시 확인한 효과](field-answers.md)를 따로 측정했다.

## 재현

QWEN_DIR는 [고정한 Qwen3.5-0.8B-Base](../research/runtime/qwen35_checkpoint.py)의 로컬 디렉터리다. 저장본 재계산과 새 측정을 분리한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9267 --last 9273
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayfocuspair_train.py "$QWEN_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodayfocuspair_qwen.py "$QWEN_DIR" "$NEW_OUTPUT"
```

[R9267](../research-history/experience-trust-followup.md#r9267-같은-두-보고에서-질문과-변경-사실을-교차한다) · [R9268](../research-history/experience-trust-followup.md#r9268-경험에-따라-잔차와-값-입력을-함께-바꾼다) · [R9269](../research-history/experience-trust-followup.md#r9269-두-질문용-판독기-다섯-개를-시험-전에-고정한다) · [R9270](../research-history/experience-trust-followup.md#r9270-여객선과-인형극장의-실제-모델-상태를-저장한다) · [R9271](../research-history/experience-trust-followup.md#r9271-보고를-고정한-채-질문과-출처를-바꾼다) · [R9272](../research-history/experience-trust-followup.md#r9272-기억을-쓰면-정답이-늘지만-직접-방식은-넘지-못했다) · [R9273](../research-history/experience-trust-followup.md#r9273-기관별-정정과-문항별-효과를-독립-계산한다)
