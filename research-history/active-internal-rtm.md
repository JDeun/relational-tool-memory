# R684–691 내부 RTM의 검사 선택과 초기 기억 정정

[원래 설계 P10·P13·P14](../docs/concept-freeze-v0.3.md)와 [R683 결과](internal-rtm-readout-autoresearch.md)를 바탕으로 검사 선택과 최종 판독을 분리한다. 세 후보 중 하나를 고른 뒤에만 해당 검사 결과를 받을 수 있다. 승인 조건이 맞지 않으면 그 기회를 소진하며 빈 관측을 남긴다. 실패한 검사를 파서가 성공했다는 근거로 쓰지 않는다.

**중간 판정**  두 전향 시험 모두 동일 정보를 사용한 직접 계산을 내부 RTM이 안정적으로 앞선다는 근거를 확보하지 못했다. 기존 배포는 유지한다. R685는 어떤 검사를 선택할지, R689는 변경 전후 이력 한 쌍만 가지고 예측할 때의 오차를 평가한다. 서로 다른 시험이므로 두 점수의 절댓값으로 순위를 매기지 않는다.

## 사전 계획

- R684는 R679의 서명된 리비전 쌍과 승인·경로 정보에서만 1,024개 사전 분포를 복원한다. 원래의 추가 검사와 정답은 특성에서 제외한다. 새 검사 조건은 명시적 규칙과 입력을 짧은 영어 문장으로 나타낸다.
- 세 비목표 프로필 각각에 대해 검사 결과가 0과 1인 두 가지 가상의 기억을 만들고, 두 예측의 차이를 이용한다. 가설을 실제 관측으로 기록하지 않는다. 검사 결과가 1일 확률이 p이고 조건부 목표 실패 확률이 q₀, q₁일 때 기대 Brier 감소량은 p(1−p)(q₁−q₀)²이다. 동일 관계 분포에서 직접 합산과 실제 동결 모델 내부 주입으로 구한 q를 비교한다. 모든 선택기의 최종 판독을 정확 합산으로 통일해 선택 효과만 측정한다.
- Qwen 2B, OLMo 2 1B에 대해 조건 문장의 허용 여부를 A/B 로짓으로 읽는다. 두 선택지 순서를 뒤집어 차이를 평균하고, 온도 0.5, 1, 2로 확률을 계산한다. 내부 판독과 외부 직접 합산에 같은 언어 점수를 준다. 추가로 문장 무시, 검사 없이 예측, 승인 조건을 코드로 완전히 해석한 직접 계산을 공개한다. 코드 해석기는 등록한 문법에서만 쓸 수 있다.
- 개발 목적함수는 허용된 선택의 실제 직접 계산 기대 감소량 평균이다. 각 계열과 방식에 대해 온도를 고르고 전체에서 내부 후보 하나와 가장 좋은 외부 후보 하나를 고정한다. 동점은 이름순이다. 미래 목표 정답을 개발에 쓰지 않는다.
- R685는 새 정책과 네 종류의 새 조건을 사용한다. 첫째 선택을 봉인하고, 둘째 정책마다 한 번의 진단 후 결과 확률을 GitHub에 봉인하고, 셋째 16개 OpenAPI·MCP 스코프에서 보류한 목표 1,024건을 실행한다. 동일한 진단은 공유할 수 있다. 모든 정책은 자기 선택 결과만 반영한다. 공급자와 승인 조건은 통제된 연구 도구다.
- 내부 채택에는 문장을 무시한 직접 계산, 같은 언어 점수의 직접 계산, 개발에서 고정한 최상 외부 후보, 코드 해석 직접 계산 각각 대비 Brier 개선 0.002 이상, 도구·스코프별 쌍체 95% 구간 하한 양수, 미학습 구조에서 비열화, 1,024건과 일반 문항 612건의 로짓 보존을 요구한다. 조건을 완전히 아는 코드 해석기가 분포까지 맞추면 내부 후보가 기대값에서 이길 수 없다. 이 비교에는 강한 기준점 아래에서 어느 단계가 병목인지 분리하는 목적도 있다.

## R684 개발 결과와 결정

R679의 각 요청에서 승인·경로만 유지했다. 세 검사 각각의 두 결과에 조건을 건 6,144개 가상 상태 중 중복을 제거한 3,036개를 GB10에서 두 모델에 각각 주입했다. 검사 문장 224개의 언어 점수를 구했다. 두 방식 모두 Qwen 2B, 온도 0.5가 선택됐다. 같은 문장 점수 대조와 최상 외부 후보는 일치하므로 한 번의 비교로 센다.

| 방식 | 기대 Brier 감소량 |
| --- | ---: |
| 문장을 생략한 직접 계산 | 0.035307 |
| OLMo 2 1B 내부 최상 | 0.034427 |
| Qwen 2B 내부 최상 | 0.042398 |
| Qwen 2B 문장 점수와 직접 합산 | 0.042610 |
| 등록된 조건을 코드로 해석하고 직접 합산 | 0.048332 |

값은 학습된 관계 분포가 맞다고 가정한 기대 이득이다. 정답에서 측정한 개선은 R685에서 따로 평가한다. 도구별 조건은 의도적으로 만든 짧은 문장이다. 모든 후보가 같은 조건과 리비전 기록을 받고 신경 판독과 외부 판독이 같은 문장 점수를 쓴다. 검사 예산이 같으며 내부 판독에 추가 모델 계산이 든다. [전체 후보](../research/results/rtm-autoresearch-684-active.json) · [원시 판독](../research/results/rtm-autoresearch-684-active/)

## R685 전향 시험 결과

[검사 선택 공개](https://github.com/JDeun/relational-tool-memory/commit/3565cf3150260de96d9fa9e5595d359092861517) 후 선택한 진단만 실행했다. 서로 다른 정책이 같은 진단을 선택하면 서명된 관측 한 건을 공유했다. [목표 확률 공개](https://github.com/JDeun/relational-tool-memory/commit/e8055e586208a41c015be22c25e71924acf2a290) 후 16개 스코프에서 1,024회 목표를 실행했다. 검사와 목표는 Mac의 로컬 OpenAPI·MCP 공급자에서 실행했다. R677의 네 파서를 새 정책, 새 필드, 새 승인 조건에서 재사용했다. 모델 추론은 GB10에서 수행했다.

| 검사 선택 기준 | 허용된 검사 수 | 실제 Brier |
| --- | ---: | ---: |
| 검사 생략 | 0 | 0.224084 |
| 승인 문구 생략 후 직접 계산 | 553 | 0.183729 |
| Qwen 2B 문구 판단과 직접 계산 | 666 | 0.175556 |
| Qwen 2B 문구 판단과 내부 RTM | 666 | 0.175330 |
| 코드로 승인 조건을 판정하고 직접 계산 | 913 | 0.167757 |

내부 후보는 문구를 생략한 직접 계산 대비 0.008399 개선됐다. 쌍체 95% 구간은 [0.004440, 0.012328]이다. 동일 문구 점수를 준 직접 계산과는 144건에서 선택이 달랐다. 이때 내부 이득은 0.000226이고 구간은 [−0.001951, 0.002381]이다. 미학습 구조의 이득도 −0.000582에 그쳤다. 코드 해석 대조 대비 내부 이득은 −0.007573이고 구간은 [−0.011249, −0.003966]이다. 따라서 **내부 선택기 채택을 보류한다**. 문구 판단이 도구 선택에 기여했지만 내부 판독 고유의 우위는 입증하지 못했다.

구간은 8가지 구조와 4개 도구를 층으로 유지하고 각 층에서 두 스코프의 관측 묶음을 복원 추출해 10,000회 계산했다. 조건별 두 스코프에 한정된 추정치이며 다른 공급자로의 일반화에는 추가 표본이 필요하다. 모든 요청이 기존 신뢰도 기준에 도달했다. 두 모델 각각 일반 문항 612건에 대한 도구 실험 전후 답변 위치 로짓이 같았다. 서명과 기록을 Mac과 GB10에서 감사한 결과 JSON이 완전히 일치했다.

[원본](../research/results/rtm-autoresearch-685-active-evidence.json.gz) · [채점 결과](../research/results/rtm-autoresearch-685-active.json) · [선택 봉인](../research/results/rtm-autoresearch-685-select-commitment.json) · [목표 예측 봉인](../research/results/rtm-autoresearch-685-probe-commitment.json)

## R686 언어 판단 교체 시험 등록

R684의 검사 문장 3,072회 중 Qwen 2B의 허용 여부 정답은 2,103회였고 OLMo 2 1B는 1,570회였다. 조건 판단이 선택의 병목인지 확인하기 위해 OLMo 3 7B와 Gemma 4 12B의 동결 로짓으로 언어 점수만 바꾼다. 내부와 외부에 같은 언어 점수를 공급한다. 내부 관계 판독은 R684에서 고른 Qwen 2B로 고정한다. R684 자료에서 온도 0.5, 1, 2와 언어 모델을 고른 다음 R685의 사전 분포와 승인 조건에서 기대 감소량을 비교한다. 실제로 실행되지 않은 검사의 결과는 추정 점수로만 남긴다. 두 큰 모델은 이 실험에서 문장만 판정한다.

## R686 문장 전이 결과

OLMo 3 7B가 개발 단계에서 승인 문구 3,072회 중 2,289회를 맞혀 선택됐다. 새 조건에서는 Qwen 2B 2,300회, OLMo 3 7B 2,118회, Gemma 4 12B 1,787회, OLMo 2 1B 1,668회였다. 같은 문장을 여러 요청에서 재사용했고 개발과 전이 집단의 고유 문장은 각각 224개, 105개였다. 고른 OLMo 3 7B의 문구 점수에 Qwen 2B 내부 판독을 결합한 전이 기대 이득은 0.040755, 같은 문구 판단의 직접 계산은 0.041111이었다. 문구 판정기를 키우는 것만으로 개선이 유지되지 않았다. [전체 전이 결과](../research/results/rtm-autoresearch-686-semantic.json) · [문구별 원시 로짓 차이](../research/results/rtm-autoresearch-686-semantic/)

## R687 한 번의 검사로 가능한 최대 이득 계산 계획

R685의 각 요청에 대해 생성기의 숨겨진 추첨값을 읽지 않고, 등록한 구조별 마스크 분포 전체를 열거한다. 승인·경로·목표·조건이 주어졌을 때 가능한 모든 단일 검사와 검사 생략의 조건부 Brier를 계산한다. 실제 코드 해석 대조의 기대 오차에서 최적 선택과 최적 판독을 함께 허용한 기대 오차를 뺀다. 0.002에 못 미치면 같은 생성기와 같은 고정 요청에서 단일 검사 선택만 더 조정하는 실험은 우선순위를 낮춘다. 구체적인 관측 표본의 채점과 분리한다.

## R687 결과

R685의 고정된 입력에서 코드 해석과 직접 계산의 기대 Brier는 0.170771이었다. 생성 규칙을 아는 최적 선택·판독의 기대 Brier는 0.170227이다. 차이 0.000544 중 검사 선택에 0.000170, 선택한 뒤의 판독에 0.000374가 남았다. 이 생성기에서 같은 예산과 정보로 기준 0.002의 기대 이득을 얻을 수 없다. 개별 표본의 변동, 다른 도구와 불완전한 관계 학습에는 이 한계를 적용할 수 없다. [조건부 오차 열거](../research/results/rtm-autoresearch-687-active-bound.json)

## R688 적은 관측에서의 정정 시험 등록

변경이 발생한 직후에 관계가 바뀐 방식을 알 수 없는 상황을 시험한다. R669·R677·R679의 서명 이력에서 앞 0, 1, 2, 4, 8쌍만 허용하고 나머지 이력을 감춘다. 각 요청의 기존 서명된 현재 관측과 검사 선택을 고정한다. 기존 관계 가중치의 정확 합산과, 다른 두 집단에서 관측한 변화 가설의 사후 빈도를 새 사전분포로 재사용한 정확 합산을 비교한다. 사전 강도 1, 8, 32를 전부 기록한다. 목표 정답은 사전 학습에 쓰지 않는다. 출력은 연구용 강제 예측 점수다. 여덟 쌍 미만에서 제품이 보류하는 규칙을 유지한다.

## R688 결과와 R689 사전 등록

각 행은 동일한 서명 요청 3,072건을 쓴 재생 결과다. 전이 사전분포는 다른 두 집단의 32개 스코프에서 변화 가설의 사후 확률을 합하고 기존 사전분포를 강도 1로 더한 뒤 정규화했다. [전체 강도와 집단별 결과](../research/results/rtm-autoresearch-688-early.json)

| 제공한 리비전 쌍 | 기존 합산 | 전이 후 합산 |
| ---: | ---: | ---: |
| 0 | 0.223781 | 0.221513 |
| 1 | 0.162378 | 0.152361 |
| 2 | 0.151748 | 0.148500 |
| 4 | 0.149978 | 0.148160 |
| 8 | 0.147716 | 0.147716 |

R689는 세 집단 전체 48개 스코프의 사후 빈도를 고정하고 강도 1을 쓴다. 새 정책 16개 스코프와 새 스키마에서 첫 리비전 한 쌍만 수집한다. 승인 조건 조사와 비목표 검사 한 번을 모든 후보가 공유한다. 현재의 관측은 유지한다. 원래 사전의 합산과 전이 사전의 합산을 비교한다. 같은 전이 분포를 Qwen 2B와 OLMo 2 1B 내부에 넣어 계산한다. R684에 따라 Qwen을 주 후보, OLMo를 진단으로 지정한다. 1,024개 확률을 GitHub에 봉인한 뒤 보류된 결과를 실행한다.

전이 사전의 효용과 내부 판독 고유 이득은 각각 기존 합산, 전이 합산과 비교해 별도 채점한다. 개선 0.002 이상, 구조별 스코프 쌍체 95% 구간 하한 양수, 미학습 구조 비열화를 모두 요구한다. 내부 판독은 일반 문항 612개 로짓도 보존해야 한다. 관측 부족으로 제품 보류 조건에 해당하는 연구 전용 진단이다.

## R690 학습 이력에 없는 변경 유형의 영향 사전 계획

전이 이득이 같은 종류의 정책 변화가 반복되기 때문에 생기는지 검사한다. R688의 각 목표 스코프에 대해 다른 두 집단에서 같은 변경 종류를 모두 뺀 24개 이력과, 대신 다른 종류 하나를 뺀 24개 이력을 각각 쓴다. 다른 종류는 순환 순서로 고정한다. 변경 종류는 분할에만 쓰고 예측기 특성에서는 제외한다. 한 쌍, 두 쌍, 네 쌍마다 기존 합산과 강도 1, 8, 32의 전이 합산을 비교한다. 일치하는 변경이 빠지면 성능이 떨어질 수 있으므로 두 분할의 최대 손실이 작은 강도를 함께 기록한다. 양쪽 모두에서 기존 합산을 개선하지 못하면 보편적인 전이로 판정하지 않는다.

## R689 전향 시험과 R690 분할 결과

R689에서는 [목표 확률 봉인](https://github.com/JDeun/relational-tool-memory/commit/3179ffad520cb3b116a1c32fcf3d606d8aa4d21c) 후 Mac의 로컬 공급자에서 1,024개 목표를 실행했다. R669 파서를 새 정책으로 썼다. 전이 사전의 직접 합산은 기존 0.158952에서 0.155436으로 개선됐다. 개선 구간 [−0.001628, 0.008591]이 0을 포함하고 미학습 구조에서는 0.002146 악화됐다. Qwen 2B 내부 판독은 0.159433, OLMo 2 1B는 0.160438이었다. 같은 기억의 합산 대비 Qwen 이득의 구간은 [−0.005033, −0.002963]이다. 두 모델의 일반 문항 612개 로짓은 각각 보존됐다. Mac과 GB10에서 채점한 JSON이 일치했다. 두 채택 기준 모두 미달했다. [실행 원본](../research/results/rtm-autoresearch-689-early-evidence.json.gz) · [결과](../research/results/rtm-autoresearch-689-early.json) · [봉인](../research/results/rtm-autoresearch-689-forecast-commitment.json)

R690에서 과거 변경의 종류가 일치하는 이력을 보존했을 때 한 쌍의 전이 오차는 0.152941이었고 그 종류의 이력을 모두 제외하면 0.170243이었다. 기존 합산은 0.162378이다. 다른 두 강도도 이 약점을 해결하지 못했다. 2쌍과 4쌍에서도 방향이 같았다. [누락된 변경 종류별 결과](../research/results/rtm-autoresearch-690-prior-shift.json)

## R691 사전분포의 조건부 반영 계획

R690의 동일 분할에서 새 관측이 과거 이력에 부합할 때만 전이를 허용한다. 기존 사전 π와 새 관측의 기존 사후분포 b, 강도 1로 평활한 전이 사전 t에 대해 증거비는 Σ bᵢ tᵢ / πᵢ이다. 이 값이 1, 2, 4, 8 이상일 때만 전이하거나, 증거비를 사전 오즈 1, 1/4, 1/16과 곱한 사후 오즈로 두 분포를 혼합한다. 최종 출력은 직접 합산한다. 한 쌍의 개발 자료에서 두 분할 중 작은 개선량을 최대화한다. 양쪽에서 0.002 이상 개선할 수 있는지 검사한다. R689는 이미 결과가 공개되어 독립 채택 시험에 재사용하지 않는다.

## R691 개발 결과

증거비 2, 4, 8의 최소 개선량이 모두 0으로 같아 이름순으로 2를 선택했다. 한 쌍의 관측에서 변경 종류가 학습 이력에 있는 경우 기존 0.162378에서 0.156177로 개선됐다. 빠진 경우 기존과 같은 0.162378로 돌아왔다. 무조건적인 전이의 악화는 막았으나 두 경우 모두에서 0.002 이상 개선한다는 개발 기준에 미달했다. [모든 반영 규칙의 오차](../research/results/rtm-autoresearch-691-conditional-transfer.json)

## 재현과 검증

저장소 루트에서 기존 PyTorch 연구 환경을 사용한다. 아래 재생은 보관된 모델 출력과 서명 관측만 읽는다. Python의 검증문이 실행되도록 최적화 옵션을 끈다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
E=research/evaluations
R=research/results/rtm-autoresearch
python "$E/rtm_active_trial_checks.py" -v
python "$E/rtm_active_internal_memory.py" screen --proofs "$R"-684-active/dev-*.json.gz
python "$E/rtm_active_internal_trial.py" audit --data "$R-685-active-evidence.json.gz"
python "$E/rtm_active_semantic_transfer.py" screen --development "$R"-684-active/dev-*.json.gz \
  --data "$R-685-active-evidence.json.gz" --large "$R"-686-semantic/semantic-*.json.gz
python "$E/rtm_active_internal_bound.py" --data "$R-685-active-evidence.json.gz"
python "$E/rtm_early_revision_transfer.py"
python "$E/rtm_one_pair_trial.py" audit --data "$R-689-early-evidence.json.gz"
python "$E/rtm_revision_prior_shift.py"
python "$E/rtm_shift_evidence.py"
```

모델을 다시 계산하려면 GB10의 R671 공개 문항 묶음, R672 Qwen 2B 및 R675 OLMo 2 1B의 모델별 동결 브리지와 보정 보고서를 사용한다. [백본 검증과 버전](cross-backbone-autoresearch.md)에서 사용한 체크포인트다. 모델 추론에는 GPU가 필요하다. 새 출력 경로를 쓴다.

```sh
python "$E/rtm_active_internal_memory.py" dev --output "$OUT/dev.json.gz"
python "$E/rtm_active_internal_trial.py" prepare --output "$OUT/fresh.json.gz"
python "$E/rtm_one_pair_trial.py" prepare --output "$OUT/one.json.gz"
for model in olmo-1b qwen-2b; do
  for split in dev fresh one; do
    program=rtm_active_internal_memory
    if test "$split" = one; then program=rtm_one_pair_trial; fi
    python "$E/$program.py" infer --model "$model" --checkpoint "$CHECKPOINTS/$model" \
      --data "$OUT/$split.json.gz" --public "$PUBLIC" --report "$BRIDGES/$model.json" \
      --bridge "$BRIDGES/$model.safetensors" --output "$OUT/$split-$model.json.gz"
  done
done
for model in olmo3-7b gemma-12b; do
  python "$E/rtm_active_semantic_transfer.py" extract --model "$model" --checkpoint "$CHECKPOINTS/$model" \
    --data "$OUT/dev.json.gz" "$OUT/fresh.json.gz" --output "$OUT/semantic-$model.json.gz"
done
python "$E/rtm_active_internal_trial.py" select --data "$OUT/fresh.json.gz" \
  --development "$OUT"/dev-*.json.gz --proofs "$OUT"/fresh-*.json.gz --output "$OUT/selected.json.gz"
python "$E/rtm_one_pair_trial.py" seal --data "$OUT/one.json.gz" \
  --proofs "$OUT"/one-*.json.gz --output "$OUT/one-seal.json.gz"
```

변수 OUT은 빈 작업 경로, CHECKPOINTS는 모델별 디렉터리 부모, PUBLIC은 공개 문항 JSON, BRIDGES는 모델별 보정 보고서와 가중치 디렉터리다. R685의 select 출력 해시를 공개한 뒤 probe에 넘기고, probe의 해시를 공개한 뒤 outcomes에 넘긴다. R689는 seal의 해시를 공개한 뒤 outcomes에 넘긴다. 세 단계 모두 --published, --data, --output을 쓴다. 같은 고정 정책을 다시 실행한 결과는 재현으로만 분류한다.
