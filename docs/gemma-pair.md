# Gemma 4 E2B도 같은 보고에서 질문을 구분하는가

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/ed0a574a6ab57dfc50d19eafcb20023dc0931a0d) · [계수 고정](https://github.com/JDeun/relational-tool-memory/commit/2a90dd41af30a712135f336a30526ce9020725e9) · [평가 원본 고정](https://github.com/JDeun/relational-tool-memory/commit/8094d221777d59f219e8e9155cf55569403d2634)

**Gemma에서 관계에 따라 모델 내부에 출처를 반영하면 512건 중 정답이 354건에서 436건으로 늘었다.** 직접 어텐션은 446건이었다. [Qwen 시험](question-pair.md)과 문항을 공유하므로 두 모델에서 같은 문제가 어떻게 달라지는지를 본다.

| 동일한 정상 기록 | Qwen3.5-0.8B-Base | Gemma 4 E2B |
|---|---:|---:|
| 내부 RTM | 398 | 436 |
| 내부 쓰기 제거 | 332 | 354 |
| 직접 어텐션 | 406 | 446 |
| 직접 블록 | 404 | 430 |
| 어텐션과 평균 | 406 | 442 |
| 블록과 평균 | 401 | 422 |

## 모델별로 맞춘 부분

등반장과 빙상장만으로 언어별 릿지 판독기를 맞췄다. 출처 연결과 보고는 그대로 두고 Gemma 계수를 새로 맞춰 고정한 뒤 여객선과 인형극장으로 평가했다. 17층의 선택한 보고 잔차를 s, 두 보고 평균을 m, 피드포워드 전후 정규화를 N과 P로 둔다. G, U, D는 각각 게이트, 상향 및 하향 투영이다. 층별 추가 입력 직전의 상태는 다음 식으로 계산한다.

```text
h = s + P(D(act(G(N(m))) ⊙ U(N(s))))
```

P는 비선형이므로 평균에 대한 선형성 검사는 P 앞에서 수행했다. 실제 훅을 통한 첫 상황의 개입과 수동 계산, 전체 상황의 원래 블록과 평균 검산에서 허용 오차 0.0001을 지켰다. 개입하지 않은 일반 입력 24개의 다음 토큰 로짓은 같았다. 개입을 활성화한 일반 대화 성능은 이 검사로 판단할 수 없다.

## 채택 판정

Gemma에서 두 기관의 답이 다른 128쌍 중 85쌍을 양쪽 모두 맞혔다. 두 질문을 양 기관에서 전부 맞힌 경우는 128개 중 64개였다. 출처 반전은 266건, 질문 교환은 298건을 맞혔다. 16개 상황을 4,096회 짝 재표집한 내부와 쓰기 제거의 정답 차이는 +82건이고 95% 구간은 +69∼+96건이었다.

잘못된 경험을 넣으면 내부 정답은 348건까지 떨어졌다. 이때 쓰기 제거는 354건이었다. 경험을 원복하면 512건 모두 원래 점수와 판정이 복원됐다. 잘못된 경험을 모델이 스스로 알아냈다는 증거는 없다. 내부와 직접 어텐션 차이는 −10건(−23∼+5)으로 직접 네 방식 모두에 대해 8건 이상 개선하고 구간 하한도 양수여야 하는 기준에는 미달했다. [독립 문항과 학습 변경](question-training.md)에서 이어서 비교했다.

## 재현

저장한 원본을 이용한 재계산은 CPU에서 실행한다. 새 측정에는 단독 GB10과 CUDA PyTorch가 필요하다. `GEMMA_DIR`에는 [Gemma 4 E2B 검증 코드](../research/evaluations/rtm_repair_memodayfocusgem_train.py)의 파일과 리비전에 맞는 체크포인트를 지정한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python research/evaluations/rtm_repair_reproduce.py --first 9310 --last 9315
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
# 새 측정은 저장본과 다른 폴더에 쓴다
NEW_OUTPUT=$(mktemp -d)
python research/evaluations/rtm_repair_memodayfocusgem_train.py "$GEMMA_DIR" "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodayfocusgem_gemma.py "$GEMMA_DIR" "$NEW_OUTPUT"
```

[R9310](../research-history/experience-trust-followup.md#r9310-gemma의-두-질문-훈련-상태-수집) · [R9311](../research-history/experience-trust-followup.md#r9311-gemma-판독-계수-고정) · [R9312](../research-history/experience-trust-followup.md#r9312-두-질문의-gemma-평가-상태) · [R9313](../research-history/experience-trust-followup.md#r9313-gemma의-열-경로-비교) · [R9314](../research-history/experience-trust-followup.md#r9314-gemma에서-내부-쓰기의-효용-판정) · [R9315](../research-history/experience-trust-followup.md#r9315-gemma-이전-결과-재검산)
