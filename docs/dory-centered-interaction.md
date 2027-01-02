# 확인한 근거와 현재 상태의 대응이 주는 효과

**추가 확인은 도움이 됐다. 하지만 그 결과를 모델 내부에 다시 쓰는 방식이 더 낫다는 증거는 부족했다.** 한 후보는 확인 직후 답을 바꾸지 않고도 이후 정답을 9개 늘렸다. 같은 구조를 새로 학습해 세 번 더 평가했을 때 이 차이는 1개, 1개, 0개로 줄었다.

맥에서 날짜와 시간대를 계산하는 합성 도구를 시험했다. 과거의 개별 성공·실패 기록 네 개와 그 결과를 설명할 수 있는 여섯 가지 해석을 함께 보관했다. 도구를 한 번 더 호출한 뒤 확인 응답이 어떤 상태를 지지하거나 약화했는지 수치로 남겼다. 이 값을 표지라고 부른다. 이후 관측이 올 때마다 표지도 함께 옮겼다.

[직전 실험](dory-trust-spread.md)에서는 상태별 표지를 똑같은 값으로 바꿔도 같은 오답을 고쳤다. 이번에는 현재 상태의 점수와 과거 표지에서 각각 평균을 뺀 뒤 두 값의 곱으로 기억을 갱신했다. 표지와 상태를 서로 독립적으로 다시 짝지으면 그 단계의 쓰기는 사라진다. 이미 상태에 반영된 확인의 영향은 남는다.

## 1,280건 중 두 항목을 모두 맞힌 수

| 평가 | 주 후보 P | 새 쓰기 제거 V | 이번 배율만 H | 별도 출력 적합 | 단일 직접 | 112칸 직접 | 단계 전수 | 소형 어댑터 |
|---|---|---|---|---|---|---|---|---|
| A1 | 890 | 890 | 890 | 890 | 891 | 888 | 888 | 879 |
| A2 | 871 | 871 | 871 | 871 | 873 | 868 | 871 | 863 |
| B1 | 891 | 888 | 890 | 888 | 888 | 886 | 889 | 883 |
| B2 | 861 | 863 | 862 | 864 | 859 | 862 | 861 | 854 |
| C1 | 933 | 933 | 932 | 933 | 935 | 931 | 925 | 928 |
| C2 | 924 | 923 | 924 | 924 | 922 | 923 | 923 | 894 |

1은 최초, 2는 독립 반복이다. 행마다 배선 8개에 이력 8개씩을 만들어 한 이력에서 20번 판단했다. 배선은 입력과 도구 결과를 연결하는 규칙이다. 각 행에서 후보와 대조가 받은 관측과 확인 응답은 같다. H는 이전 상태를 V에서 가져오고 현재 적용할 배율은 P에서 빌린다. 별도 출력 적합은 현재 답만 바꾸도록 따로 학습했다. 배선 집합이 다른 행끼리 적중 수를 직접 비교할 수 없다.

**A는 확인 표지와 현재 상태의 대응만으로 기억을 바꿨다.** 상태별 점수나 표지 중 하나라도 전부 같은 값이면 쓰기가 사라지도록 했다. 쓰기 직전 오답 278건에서 점수를 자유롭게 줄 수 있다고 가정해도 277건은 정답이 1위로 올라갈 수 없었다. 나머지 한 건은 학습한 점수가 기회를 놓쳤다. A와 쓰기를 처음부터 끈 경로는 2,560건 모두 같은 답을 골랐다.

**B는 두 신호가 결합한 효과를 최대 20배까지 키웠다.** 첫 쓰기를 생략해도 확인 직후에는 답이 같았다. 그 뒤로 첫 쓰기를 한 쪽이 9건과 1건 더 맞혔다. 단일 직접 계산보다도 전체 동시 적중이 3건과 2건 많았다. 하지만 반복 평가에서 처음부터 쓰기를 끈 경로보다 2건 뒤졌다. 첫 평가에서 이번 쓰기로 고친 세 건은 같은 직전 상태에서 점수만 쓰거나 표지만 써도 모두 맞혔다.

**C는 근거에 따라 기억 반영 강도를 학습했다.** 0이면 쓰기를 생략하고 1이면 B의 강도를 그대로 쓴다. 강도는 최초에 0.912~0.941, 반복에서 0.670~0.861이었다. 993회 중 한 번도 0.1 아래로 내려가지 않았다. 같은 평가에서 다시 학습한 B와 비교해 오답을 더 고치지도, 정답을 잃지도 않았다. 현재 근거를 얼마나 무시해야 하는지 학습했다는 증거는 부족하다.

## 확인의 가치와 쓰기의 가치를 나눠 보면

여섯 평가에서 확인 이후 3,017번 판단했다. 확인 응답의 정보만 뺀 경로에서 그 정보를 쓰는 V로 바꾸자 64건을 고치고 21건을 잃었다. **확인 자체의 순이득은 43건**이다. 이후 관측이 확인을 쓰지 않은 경로에 더 유리했던 952건에서도 V는 30건을 고치고 9건을 잃었다. 나중에 들어온 관측과 어긋난다고 해서 과거 확인을 바로 무시하면 유용한 정보도 잃을 수 있다.

B의 첫 쓰기를 유지한 경로와 그 한 번만 생략한 경로를 비교했다. C를 평가한 두 배선 집합에서도 B를 다시 적합했다. 네 평가 모두 확인 직후에 두 경로는 같은 답을 골랐다. 네 가지 답에 부여한 확률은 달라졌다.

| B를 학습한 배선 집합 | 첫 쓰기 덕분에 고침 | 잃음 | 순고침 | 단일 직접 대비 동시 적중 차이 |
|---|---|---|---|---|
| B1 | 10 | 1 | +9 | +3 |
| B2 | 1 | 0 | +1 | +2 |
| C1 | 1 | 0 | +1 | −2 |
| C2 | 0 | 0 | 0 | +2 |

마지막 평가에서 첫 쓰기를 유지했을 때 예측 확률의 평균 오차인 Brier도 커졌다. 다음에는 확인 직후 네 답의 확률까지 정확히 보존하고, 같은 답을 내는 내부 상태 사이에서만 질량을 옮겨 후속 예측을 시험한다.

세 후보 모두 소형 어댑터보다 각자의 두 평가에서 더 맞혔다. 전체와 배선을 하나씩 제외한 모든 비교에서 첫째·둘째·동시 적중이 각각 모든 채택 대조보다 많고 전체 Brier가 낮아야 한다는 기준은 통과하지 못했다. [설계와 검산](dory-experiment.md#확인한-근거와-현재-상태의-대응이-주는-효과)에서 사전 등록과 계산을 확인할 수 있다.

**맥의 합성 개발 시험이다.** Dory2.0 4B의 정확도, 실제 RTM 어댑터 대비 우위, 총시간과 전체·추가 피크 메모리 절감, 일반 대화와 다른 도구에서의 성능은 이번 시험으로 판정할 수 없다.

## 원본과 재현

| 실행 | 사전 등록 | 구현 | 결과 고정 | 파일 |
|---|---|---|---|---|
| ambleseaauk | [43186edb7](https://github.com/JDeun/relational-tool-memory/commit/43186edb767b80829b39c0f826ca025e5ea5bdb9) | [eaeef8abd](https://github.com/JDeun/relational-tool-memory/commit/eaeef8abd81b66ba30857e4949f65d13b8be9a91) | [bd5ecda8f](https://github.com/JDeun/relational-tool-memory/commit/bd5ecda8fbeeb7d73d38691b054a00d2258bdc74) | [코드](../research/evaluations/rtm_repair_memodaydory_ambleseaauk.py) · [검사](../tests/test_repair_memodaydory_ambleseaauk.py) · [결과](../research/results/rtm-dory2-ambleseaauk-43186edb7/ambleseaauk.json.xz) |
| amberhollowkite | [43186edb7](https://github.com/JDeun/relational-tool-memory/commit/43186edb767b80829b39c0f826ca025e5ea5bdb9) | [eaeef8abd](https://github.com/JDeun/relational-tool-memory/commit/eaeef8abd81b66ba30857e4949f65d13b8be9a91) | [8a1101652](https://github.com/JDeun/relational-tool-memory/commit/8a1101652f211a7e76bddfb4447981aa6ab44af4) | [코드](../research/evaluations/rtm_repair_memodaydory_amberhollowkite.py) · [검사](../tests/test_repair_memodaydory_amberhollowkite.py) · [결과](../research/results/rtm-dory2-amberhollowkite-43186edb7/amberhollowkite.json.xz) |
| berrycrestlark | [bea18e620](https://github.com/JDeun/relational-tool-memory/commit/bea18e62056270d0e7f6e25f3cd1b0ca54b4861e) | [f96507b03](https://github.com/JDeun/relational-tool-memory/commit/f96507b0362dd3f00a9cf6d4fc83c9df99daa262) | [53b9e4d1b](https://github.com/JDeun/relational-tool-memory/commit/53b9e4d1b69970b67654a747651ed4e2144b9f5f) | [코드](../research/evaluations/rtm_repair_memodaydory_berrycrestlark.py) · [검사](../tests/test_repair_memodaydory_berrycrestlark.py) · [결과](../research/results/rtm-dory2-berrycrestlark-bea18e620/berrycrestlark.json.xz) |
| coralcovewren | [bea18e620](https://github.com/JDeun/relational-tool-memory/commit/bea18e62056270d0e7f6e25f3cd1b0ca54b4861e) | [f96507b03](https://github.com/JDeun/relational-tool-memory/commit/f96507b0362dd3f00a9cf6d4fc83c9df99daa262) | [4283c4bc2](https://github.com/JDeun/relational-tool-memory/commit/4283c4bc2253bd4322257dbf9061ef306a2b4f2d) | [코드](../research/evaluations/rtm_repair_memodaydory_coralcovewren.py) · [검사](../tests/test_repair_memodaydory_coralcovewren.py) · [결과](../research/results/rtm-dory2-coralcovewren-bea18e620/coralcovewren.json.xz) |
| mistedbrookfinch | [2e356ed3d](https://github.com/JDeun/relational-tool-memory/commit/2e356ed3d9725cb99dfeeec23594026044a773dd) | [362d17384](https://github.com/JDeun/relational-tool-memory/commit/362d1738454b365a755354f870367c9ca806bcc1) | [c4b03d37a](https://github.com/JDeun/relational-tool-memory/commit/c4b03d37a1a3a764aef14322d094800757d5b192) | [코드](../research/evaluations/rtm_repair_memodaydory_mistedbrookfinch.py) · [검사](../tests/test_repair_memodaydory_mistedbrookfinch.py) · [결과](../research/results/rtm-dory2-mistedbrookfinch-2e356ed3d/mistedbrookfinch.json.xz) |
| prairiedawntern | [2e356ed3d](https://github.com/JDeun/relational-tool-memory/commit/2e356ed3d9725cb99dfeeec23594026044a773dd) | [362d17384](https://github.com/JDeun/relational-tool-memory/commit/362d1738454b365a755354f870367c9ca806bcc1) | [7c6fe04e5](https://github.com/JDeun/relational-tool-memory/commit/7c6fe04e5781601e65b91c1ec7de31b9eb71a6fe) | [코드](../research/evaluations/rtm_repair_memodaydory_prairiedawntern.py) · [검사](../tests/test_repair_memodaydory_prairiedawntern.py) · [결과](../research/results/rtm-dory2-prairiedawntern-2e356ed3d/prairiedawntern.json.xz) |

<details>
<summary>맥에서 단위 검사 9개와 6개 결과를 재현하는 명령</summary>

```sh
set -eu
export PYTHONPATH=research/evaluations:tests PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -m unittest test_repair_memodaydory_ambleseaauk test_repair_memodaydory_amberhollowkite test_repair_memodaydory_berrycrestlark test_repair_memodaydory_coralcovewren test_repair_memodaydory_mistedbrookfinch test_repair_memodaydory_prairiedawntern
tmp=$(mktemp -d)
python3 research/evaluations/rtm_repair_memodaydory_ambleseaauk.py > "$tmp/ambleseaauk.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-ambleseaauk-43186edb7/ambleseaauk.json.xz | cmp "$tmp/ambleseaauk.json" -
python3 research/evaluations/rtm_repair_memodaydory_amberhollowkite.py > "$tmp/amberhollowkite.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-amberhollowkite-43186edb7/amberhollowkite.json.xz | cmp "$tmp/amberhollowkite.json" -
python3 research/evaluations/rtm_repair_memodaydory_berrycrestlark.py > "$tmp/berrycrestlark.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-berrycrestlark-bea18e620/berrycrestlark.json.xz | cmp "$tmp/berrycrestlark.json" -
python3 research/evaluations/rtm_repair_memodaydory_coralcovewren.py > "$tmp/coralcovewren.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-coralcovewren-bea18e620/coralcovewren.json.xz | cmp "$tmp/coralcovewren.json" -
python3 research/evaluations/rtm_repair_memodaydory_mistedbrookfinch.py > "$tmp/mistedbrookfinch.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-mistedbrookfinch-2e356ed3d/mistedbrookfinch.json.xz | cmp "$tmp/mistedbrookfinch.json" -
python3 research/evaluations/rtm_repair_memodaydory_prairiedawntern.py > "$tmp/prairiedawntern.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-prairiedawntern-2e356ed3d/prairiedawntern.json.xz | cmp "$tmp/prairiedawntern.json" -
```

</details>

## 전체 비교표

1은 최초 평가, 2는 독립 반복이다. 적중은 첫 항목, 둘째 항목, 동시 적중 순이다. 변경·고침·잃음은 비교 대상에서 주 경로로 바꿀 때 최빈 답이 바뀐 수, 오답이 정답이 된 수, 정답이 오답이 된 수다. 배선 제외 최소 차이는 주 경로에서 비교 대상을 뺀 적중 차이의 열별 최솟값이다. Brier는 네 답의 예측 확률과 정답 표시의 제곱차를 합해 판독 수로 나눈 값이다. 반올림 전에 비교한다.

같은 이름의 대조는 접미사로 구분한다. 예를 들어 held_a483은 이번 A에 쓰인 대조이고 held_c482는 직전 C에 쓰인 대조다. 이번 후보의 대조부터 과거 비교 경로 순으로 정리했다.

| 원본 키 | 해석 |
|---|---|
| `switch` | P. 해당 평가의 주 후보 |
| `switch_check` | 같은 규칙의 외부 결합표 검산 |
| `interaction483 / normalized483` | 이번 A와 B를 후속 평가의 배선에서 다시 학습한 경로 |
| `constant / independent` | 학습 점수를 1로 대체 / 표지와 상태를 독립적으로 결합 |
| `scoreonly / tagonly` | 학습 점수만 사용 / 확인 표지만 사용 |
| `scorecenter / tagcenter / raw` | 점수만 중심화 / 표지만 중심화 / 둘 다 생략 |
| `fitscoreonly / fitscorecenter / fittagcenter` | 점수만 사용하거나 한쪽만 중심화하는 경로를 별도 학습 |
| `plain / opposite / nodir / fitnodir` | 점수 편차 1배 / 순위 방향 반전 / 순위 특징 제거 / 제거 뒤 재학습 |
| `fixed / minority` | B 계수로 A처럼 증폭 생략 / 빈도가 낮은 상태를 강화 |
| `always / invertgate` | C의 강도를 1로 고정 / 강도를 1에서 뺀 값 사용 |
| `flatgate / fitflatgate` | 항상 같은 학습 입력 사용 / 별도 적합 |
| `nohistory / fitnohistory` | 강도 계산에서 표지 평균과 분산 제거 / 별도 적합 |
| `spread482 / ranking482 / absolute482` | 482 A·B·C를 같은 배선에서 다시 학습 |
| `plain / common / against / offset` | 편차 1배 / 편차 제거 / 편차 −8배 / 공통 중심 제거 |
| `pooled / fitpooled` | 표지를 같은 시점의 평균으로 교체 / 별도 학습 |
| `unit / fitunit` | 표지를 일정하게 1로 교체 / 별도 학습 |
| `centered` | C의 넷째 특징에서 표지 평균을 다시 뺌 |
| `fitcommon` | 편차 제거 별도 적합 |
| `opposite / rawrank / fitrawrank` | 순위 방향 반전 / 평균 대비를 빼지 않음 / 후자를 별도 학습 |
| `provenance481 / detail481 / selective481` | 481 A·B·C를 같은 배선에서 다시 학습 |
| `nodir_c481 / fitnodir_c481` | 마지막 답 방향 특징만 제거 / 별도 학습 |
| `static / fitstatic` | T의 표지 위치를 유지 / 별도 적합 |
| `blind / fitblind` | 현재 판독 특징 제외 / 별도 적합 |
| `skipfirst / pulse` | T+1의 첫 쓰기만 생략 / 첫 쓰기만 적용 |
| `flip / reverse / roll` | T의 표지 부호 반전 / 최종 쓰기 방향 반전 / T의 배선을 한 칸 순환 |
| `sharing480 / separate480 / opposed480` | 480 A·B·C를 같은 배선에서 다시 학습 |
| `aligned_c480 / neutral_c480 / fitneutral_c480` | C의 공통 부호를 원래대로 유지 / 공통을 0으로 / 0으로 별도 적합 |
| `pool_b480 / rotate_b480` | 신뢰 하나로 공유 / 갱신한 신뢰를 한 배선씩 순환 |
| `half / fithalf` | 신뢰를 처음부터 1/2로 고정 / 별도 적합 |
| `own / shared` | 배선별 점수만 적용 / 모든 배선에 공통 점수만 적용 |
| `swap / fitswap` | 두 가설의 우도를 교환해 신뢰 갱신 / 별도 적합 |
| `recent / fitrecent` | 신뢰 갱신에 이번 관측만 사용 / 별도 적합 |
| `motion479 / compact479 / arrival479` | 479 A·B·C를 이번 배선에 다시 적합 |
| `source_c479` | C에서 같은 점수 계수로 출발지에 쓰기 |
| `unlink_c479 / fitunlink_c479` | 출발과 도착을 두 주변 질량의 곱으로 분리 / 별도 학습 |
| `prior_c479 / fitprior_c479` | 도착지만 관측 전 비율로 배정 / 별도 학습 |
| `bare_b479 / fitbare_b479` | B의 세 번째 특징 제거 / 별도 학습 |
| `duration_b479 / fitduration_b479` | B의 둘째 특징을 전체 누적 지지로 교체 / 별도 학습 |
| `pastonly` | J. 현재 점수만 0으로 바꾸고 P의 직전 상태는 유지 |
| `trust / fittrust` | 신뢰만 같은 직전 상태에서 무보정 전이로 갱신 / 별도 학습 |
| `wide / fitwide` | A에서 이동 점수를 네 배로 확대 / 별도 학습 |
| `coupled478 / contrast478 / split478` | 478 A·B·C를 같은 평가에서 다시 학습한 대조 |
| `held / open / fitopen` | 주 경로 점수를 직전 V에 적용해 답만 계산 / V 자체에서 기억을 누적해 답만 계산 / 후자를 별도 학습 |
| `zero / reverse / roll` | 관계 기억 제거 / 점수 반전 / 점수 한 배선씩 순환 |
| `noverify / freeze / last` | 확인 우도만 제외 / T에서 쓴 값 유지 / 직전 관측만 반영 |
| `shared / fitshared / fitlast` | 배선 공통 점수 / 공통 대조 별도 학습 / 직전만 별도 학습 |
| `cut` | T+1 답 직후 V로 복귀 |
| `plain_b478 / scaled_b478 / fixed_b478` | B의 입력 크기 변환 제거 / A의 신호에 변환 추가 / 변환한 누적값만 사용 |
| `fitplain_b478 / fitscaled_b478` | 각 변환 조건을 별도 학습 |
| `center_c478 / tied_c478 / swap_c478` | C의 평균 반전율 유지 / 유지와 이동의 반전율을 통일 / 조건 교환 |
| `fitcenter_c478 / fittied_c478` | C의 평균 반전율 유지와 반전율 통일을 각각 별도 학습 |
| `latent477` | 477 C를 새로 학습한 대조 |
| `held_c477 / fitheld_c477` | C에서 매번 V 단계에 점수를 한 번 적용해 답만 계산 / 별도 적합 |
| `noverify_c477 / prior_c477 / roll_c477` | C의 확인 대비 제거 / 현재 관측 두 특징 제거 / 9개 배선 점수 순환 |
| `shared_c477 / both_c477` | C의 배선 공통 점수 / 초기·중간 동시 강조 |
| `fitnoverify / fitprior / fitshared / fitboth` | C의 각 제한 아래 별도 적합 |
| `bind477` | 477 B를 새로 학습한 대조 |
| `mass_b477 / fixed_b477 / fitfixed_b477` | B에서 가시 질량 복귀 / V 전이 유지 / V 전이 유지 후 별도 적합 |
| `free_b477 / fitfree_b477` | B에서 평균 제약 해제 / 해제 후 별도 적합 |
| `prior_b477 / fitprior_b477 / roll_b477` | B에서 다음 관측의 두 특징 제거 / 제거 후 별도 적합 / 점수 순환 |
| `source477` | 477 A를 새로 학습한 대조 |
| `held / fitheld` | A·B에서 j+1 사후의 가시 질량비로 출력만 보정 / 출력만 별도 학습 |
| `cut / zero / reverse` | j+2 답 직후 V로 복귀 / 쓰기 제거 / 보정 반전 |
| `first / last` | A 훈련 배선 전반 / 후반만 따로 학습. 진단 전용 |
| `omit / prior / only` | A에서 상대 우도 제거 / 다음 관측의 두 특징 제거 / 상대 우도만 |
| `fitomit / fitprior / fitonly` | A에서 세 특징 제한을 각각 적용해 별도 적합 |
| `roll / double` | A에서 우도 순환 / 상대 우도로 한 번 더 가중 |
| `fork476 / quad476 / signed476` | 476 A / B / C를 각각 새로 학습 |
| `additive_b476 / learn_b476 / minus_b476` | 상호작용 제거 / 제거 후 별도 학습 / 상호작용 부호 반전 |
| `d_b476 / four_b476` | j+2부터 D 선택 / 두 결정을 독립으로 둔 네 출력 혼합 |
| `noverify / noobs / swap` | 476 C에서 확인 효과 제거 / j의 관측 효과 제거 / 두 계수 교환 |
| `held / raw` | 476 C의 칸별 배율을 매번 V의 사후에만 적용 / 답 확률에서 배율 재계산 |
| `fitnoverify / fitnoobs / fitheld / fitraw` | 476 C의 신호별 제거와 두 출력 대조를 각각 별도 학습 |
| `conditional473 / skip_a475` | V는 확인 사용, N은 확인 생략 |
| `n / h` | j+2부터 N으로 교체 / j 관측만 제외한 H로 교체 |
| `nov / non / noh` | V / N / H를 각각 빼고 나머지 비중을 정규화 |
| `reverse / uniform` | 특징 부호 반전 / 세 설명의 비중 균등 |
| `cut / late` | j+2 직후 V로 복구 / j+2 답을 낸 뒤에 결합 |
| `output / refit / update` | 같은 계수로 출력만 혼합 / 출력만 별도 학습 / 후속 우도에 따라 출력 비중 재계산 |
| `one475 / plane475 / local475` | 475 A / B / C |
| `zero / reverse / rotate` | 475 후보 쓰기 제거 / 방향 반전 / 배선 순환 |
| `cut / output / refit` | 475에서 T+1 판독 직후 상태 복구 / 출력에만 적용 / 출력만 별도 적합 |
| `fixed_b475 / locked_b475` | B에서 배선별 질량 유지 / 같은 조건 별도 적합 |
| `plain_c475 / learn_c475 / euclid_c475` | C에서 무학습 / 기초 신호를 뺀 별도 적합 / 투영 교체 |
| `skip` | 확인 생략 진단. 쓰기 제거와 비교 |
| `past474 / single474 / speed474` | 474 A / B / C |
| `zero_a474 / erase_a474` | 474 A의 보정 제거 / 상태와 해석의 연결 제거 |
| `reverse_a474 / no_check_a474` | 474 A의 보정 반전 / 확인 변화 특징 제거 |
| `start_a474 / static_a474 / output_a474` | 474 A의 초기 정보만 / 초기 정보로 별도 학습 / 출력에만 적용 |
| `zero_b474 / erase_b474` | 474 B의 보정 제거 / 상태와 해석의 연결 제거 |
| `reverse_b474 / no_check_b474` | 474 B의 보정 반전 / 확인 변화 특징 제거 |
| `start_b474 / unlimited_b474 / output_b474` | 474 B의 초기 정보로 별도 학습 / 지지 변화 배율 없이 별도 학습 / 출력에만 적용 |
| `record0_b474 ~ record3_b474` | 474 B의 선택을 과거 기록 순서별로 각각 고정 |
| `still_c474 / inverse_c474 / erase_c474` | 474 C의 속도 변화 제거 / 변화 반전 / 해석과 상태 연결 제거 |
| `start_c474 / no_check_c474` | 474 C의 초기 정보만 / 확인 변화 입력 제거 |
| `phase_c474 / short_c474` | 474 C의 단계 이동만 / 단기 이동만 변경 |
| `output_c474 / initial_c474 / shared_c474` | 474 C의 출력에만 적용 / 초기 정보로 별도 학습 / 공통 속도 별도 학습 |
| `conditional473 / edge473 / transfer473` | 473 A / B / C |
| `fixed_a473 / reverse_a473` | 473 A의 신뢰 고정 / 반전 |
| `remember_a473 / walk_a473` | 473 A의 단계 기억만 / 단기 규칙만 |
| `static_a473 / terminal_a473` | 473 A의 초기 비중 복귀 / 최종 단계만 |
| `output_a473` | 473 A의 두 규칙 독립 판독을 출력에서만 혼합 |
| `frozen_b473 / reverse_b473 / recent_b473` | 473 B의 쓰기 차단 / 부호 반전 / 최근 쓰기만 유지 |
| `permuted_b473 / static_b473 / output_b473` | 473 B의 배선 키 순환 / 따로 적합한 정적 전이 / 출력 보정 |
| `frozen_c473 / negative_c473 / last_c473` | 473 C의 쓰기 차단 / 부호 반전 / 최근 쓰기만 유지 |
| `scramble_c473 / swap_c473` | 473 C의 쓰기 키 순환 / 읽기·쓰기 키 교환 |
| `mean_c473 / shared_c473 / output_c473` | 473 C의 읽기 키 평균 / 평균으로 따로 적합 / 출력 한 번만 적용 |
| `forecast_a472 / phase_b472 / merge472` | 472 A / B / C |
| `fixed472 / reverse472` | 472 A의 고정 0.5 / 반대 증거 |
| `always472 / ignore472` | 472 A의 항상 사용 / 항상 무시 |
| `mean472 / null472 / inverse472` | 원인 사전 평균 / 공통 비트율 / 전환 반전 |
| `carry472 / output472` | 무시 때 원인 보존 / 이동 전 신뢰로 단독 예측을 출력에서 혼합 |
| `remember_b472 / walk_b472` | 472 B에서 지속적으로 단계 기억만 / 단기 배선만 |
| `locked_b472 / equal_b472 / opposite_b472` | 유지 확률 1 / 0.5 / 0.05 |
| `scrub_b472 / uniform_b472` | 단계 정보 삭제 / 균등 복귀 |
| `out_b472` | 472 B의 현재 사후 질량으로 단독 출력만 혼합 |
| `fixed_c472 / reverse_c472` | 472 C의 고정 0.5 / 신뢰 반전 |
| `remember_c472 / walk_c472` | 472 C의 단계 기억만 / 단기만 |
| `scrub_c472 / uniform_c472 / terminal_c472` | 472 C의 단계 정보 삭제 / 균등 복귀 / 최종 단계 복귀 |
| `out_c472` | 472 C의 현재 사후 신뢰로 단독 출력만 혼합 |
| `evidence471 / common_b471 / cells_c471` | 471 A / B / C |
| `dense_a471 / reverse471` | 471 A 전수 전개 / 반대 배정 |
| `remove471 / reflect471 / retain471` | 471 A 잔차 제거 / 반전 / 원인 보존 |
| `flat_b471 / opposite_b471` | 471 B 균등 / 반대 배정 |
| `null_b471 / null_flat471` | B에서 공통 비트율 r만 사용. 증거 / 균등 배정 |
| `mean_b471 / mean_flat471` | B에서 원인 사전 평균 전환율 사용. 증거 / 균등 배정 |
| `invert_b471` | B에서 원인별 전환 방향 반전 |
| `own_b471 / own_flat471` | 가설별 전이율과 원인별 비트율. 증거 / 균등 배정 |
| `own_null471 / own_null_flat471` | 가설별 전이율과 원인 무관 비트율. 증거 / 균등 배정 |
| `reverse_cell471 / invert_cell471` | 471 C의 원인별 배정 반전 / 전환 방향 반전 |
| `all_cell471 / none_cell471` | 471 C에서 한 번 전부 신뢰 / 한 번 전부 무시 |
| `null_cell471 / mean_cell471` | 471 C에서 공통 비트율 / 원인 사전 평균 비트율 |
| `ordered470 / dense470` | 470 C / 해당 배정 전수 직접 |
| `repair_switch` | 오류 위치를 추가로 제공한 P의 정정 |
| `switch_alternate` | 0번과 1번의 강제 교대 |
| `switch_erase` | 470 A에서 재개할 때 원인을 초기화 |
| `switch_drop / switch_inverse` | 470 A에서 잔차 제거 / 반전 |
| `persist_a470 / full_a470` | 같은 배선에서 470 A / 470 A의 전수 직접 |
| `revisit_b470 / reset_half470` | 유지율 0.95와 원인 보존 / 0.5와 재개 초기화 |
| `remove_b470 / reflect_b470` | 470 B에서 잔차 제거 / 반전 |
| `compact_b470 / full_b470` | 같은 배선에서 470 B / 470 B의 전수 직접 |
| `pooled_c470 / flat_c470` | 확인할 때 470 C와 같은 신뢰 총량을 공통 배정 / 절반 배정 |
| `reverse_c470 / retain_c470` | 470 C와 반대로 배정 / 470 C에서 재개 시 원인 보존 |
| `remove_c470 / reflect_c470` | 470 C에서 잔차 제거 / 반전 |
| `stage` | 469 C의 관측 우도 신뢰도 |
| `stage_full` | 원인과 28단계 전수 직접 계산 |
| `stage_wire` | 부호·비트·배선별로 단계 조건부를 공유 |
| `stage_drop / stage_first / stage_inverse` | 관계 항 제거 / 첫 전이만 복원 / 반전 |
| `phase112` | 원인 없는 112칸 단계 직접 계산 |
| `repair_stage` | 오류 위치를 제공한 469 C의 정정 진단 |
| `phase_a469 / fold469` | 같은 평가에서 재실행한 469 A / B |
| `fold_drop469 / fold_first469 / fold_inverse469` | 469 B에서 제거 / 첫 전이만 복원 / 반전 |
| `static469 / anti469` | 469 C에서 절반 고정 / 반대 신뢰도 |
| `remove469 / reflect469` | 469 C에서 원인 잔차 제거 / 반전 |
| `adaptive_full469` | 469 C와 같은 적응 규칙을 전수 직접 계산 |
| `answer_mean469 / answer_odds469` | 독립 112칸과 469 A의 출력을 반반 / 관측 우도로 혼합 |
| `early` | 468 C. 배선 주변으로 시작해 로그 우도로 관계 강도를 갱신 |
| `triplet` | 확인 전 제거, 이후 467 C |
| `neutral` | 확인 전후 제거 |
| `early_alone / early_opposite` | 확인 뒤 제거 / 반전 |
| `early_swap / early_project` | 확인 전 반전 / 첫 전이부터 467 C 압축 |
| `early_state / early_weight` | 확인 전 가설 안의 상태만 / 가설 비중만 468 C 사용 |
| `early_once` | 첫 전이 정확 복원, 이후 확인 전까지 추가 항 제거 |
| `early_exact / early_exact_head` | 처음부터 모든 갈래의 결합을 유지하고 확인 전이 뒤 합산, 이후에도 전체 결합 / 압축 |
| `adjust / full_neutral` | 단일 전체 직접 / 확인 전 항 제거 후 확인 직후부터 전체 결합 |
| `always468 / score468` | 동일 평가에서 468 A / B |
| `recent468 / opposite468` | 직전 로그비만 사용 / 누적 로그비 기준 반대 선택 |
| `half468 / anti468` | 고정 절반 / 평균 강도의 보수 |
| `updated / instant / adapter` | 465 C / 확인 뒤 직전 관계만 / 기존 소형 어댑터 |
| `repair_switch` | 실제 오류 위치를 추가로 제공한 주 후보의 정정 진단 |

<details>
<summary>1. 사전 등록한 대조 전체와 배선 제외 결과</summary>

첫 행은 후보, 다음 행은 사전 등록한 채택 대조다. 외부 수식 검산과 오류 위치를 알려 준 정정은 채택 비교에서 제외했다. 경로 뒤의 a483·b483·c483은 이번 세 후보를, a482·b482·c482는 직전 세 후보를 뜻한다. 각 평가의 배선 8개를 하나씩 제외하고 남은 7개에서 적중 차이의 최솟값을 기록했다.

| 평가 | 경로 | 첫째 / 둘째 / 동시 | 변경 / 고침 / 잃음 | Brier | 한 배선 제외 최소 차이 |
|---|---|---|---|---|---|
| A1 | `switch` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427151 | 0 / 0 / 0 |
| A1 | `adjust` | 1008 / 1016 / 891 | 32 / 10 / 11 | 0.424777 | -4 / -5 / -4 |
| A1 | `single_gate` | 1006 / 1014 / 888 | 32 / 11 / 9 | 0.424805 | -2 / -3 / -2 |
| A1 | `adapter` | 1002 / 1004 / 879 | 71 / 29 / 18 | 0.432327 | -3 / 4 / 4 |
| A1 | `neutral` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425334 | -2 / -1 / -1 |
| A1 | `output_gate` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425310 | -2 / -1 / -1 |
| A1 | `full_neutral` | 1004 / 1010 / 885 | 34 / 12 / 7 | 0.425268 | -1 / -1 / 0 |
| A1 | `full_gate` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425281 | -1 / 0 / 0 |
| A1 | `disabled` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425332 | -2 / -1 / -1 |
| A1 | `split_gate` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425327 | -1 / 0 / 0 |
| A1 | `mixture_neutral` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425214 | -1 / 0 / 0 |
| A1 | `mixture_gate` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425232 | -2 / -1 / -1 |
| A1 | `product_neutral` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425215 | -1 / 0 / 0 |
| A1 | `from_product` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425232 | -2 / -1 / -1 |
| A1 | `moment` | 1005 / 1011 / 886 | 33 / 11 / 7 | 0.425256 | -2 / -1 / -1 |
| A1 | `once` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425335 | -2 / -1 / -1 |
| A1 | `pre_trust` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425329 | -1 / 0 / 0 |
| A1 | `local` | 1007 / 1010 / 886 | 32 / 11 / 7 | 0.425393 | -3 / -2 / -2 |
| A1 | `common` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425335 | -2 / -1 / -1 |
| A1 | `reverse_trust` | 1005 / 1009 / 885 | 34 / 12 / 7 | 0.425445 | -2 / 0 / 0 |
| A1 | `swap_trust` | 1005 / 1009 / 885 | 31 / 11 / 6 | 0.425240 | -2 / 0 / -1 |
| A1 | `single_given` | 1006 / 1014 / 888 | 32 / 11 / 9 | 0.424815 | -2 / -3 / -2 |
| A1 | `full_given` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425271 | -1 / 0 / 0 |
| A1 | `single_common` | 1008 / 1016 / 891 | 32 / 10 / 11 | 0.424777 | -4 / -5 / -4 |
| A1 | `split_common` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425334 | -2 / -1 / -1 |
| A1 | `full_common` | 1005 / 1011 / 886 | 33 / 11 / 7 | 0.425286 | -2 / -1 / -1 |
| A1 | `gained` | 1006 / 1009 / 885 | 31 / 11 / 6 | 0.425287 | -2 / -1 / -1 |
| A1 | `online` | 1006 / 1010 / 885 | 33 / 12 / 7 | 0.425478 | -3 / -2 / -2 |
| A1 | `low_common` | 1006 / 1010 / 885 | 33 / 12 / 7 | 0.425482 | -3 / -2 / -2 |
| A1 | `centered` | 1006 / 1010 / 885 | 33 / 12 / 7 | 0.425486 | -3 / -2 / -2 |
| A1 | `ordered` | 1006 / 1010 / 885 | 33 / 12 / 7 | 0.425509 | -3 / -2 / -2 |
| A1 | `residual` | 1006 / 1010 / 885 | 33 / 12 / 7 | 0.425487 | -3 / -2 / -2 |
| A1 | `before_fixed` | 1004 / 1004 / 880 | 43 / 19 / 9 | 0.430650 | -3 / 2 / 1 |
| A1 | `before_soft` | 1004 / 1008 / 883 | 39 / 16 / 9 | 0.427674 | -3 / -2 / -2 |
| A1 | `before_choice` | 1004 / 1007 / 883 | 37 / 15 / 8 | 0.427074 | -3 / -1 / -2 |
| A1 | `past_median` | 1004 / 1004 / 880 | 43 / 19 / 9 | 0.430757 | -3 / 2 / 1 |
| A1 | `past_quantile` | 1004 / 1003 / 879 | 44 / 20 / 9 | 0.430666 | -3 / 3 / 2 |
| A1 | `past_choice` | 1004 / 1007 / 883 | 37 / 15 / 8 | 0.427093 | -3 / -1 / -2 |
| A1 | `output_d` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425302 | -2 / -1 / -1 |
| A1 | `constant` | 1003 / 1010 / 884 | 35 / 13 / 7 | 0.425501 | 0 / 0 / 1 |
| A1 | `single_constant` | 1006 / 1015 / 889 | 33 / 11 / 10 | 0.424979 | -2 / -4 / -2 |
| A1 | `scaled` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425346 | -2 / -1 / -1 |
| A1 | `single_scaled` | 1008 / 1016 / 891 | 32 / 10 / 11 | 0.424795 | -4 / -5 / -4 |
| A1 | `shadow` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425369 | -1 / 0 / 0 |
| A1 | `single_shadow` | 1006 / 1014 / 888 | 32 / 11 / 9 | 0.424842 | -2 / -3 / -2 |
| A1 | `immediate` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425366 | -1 / 0 / 0 |
| A1 | `single_immediate` | 1006 / 1014 / 888 | 32 / 11 / 9 | 0.424826 | -2 / -3 / -2 |
| A1 | `recent` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425327 | -2 / -1 / -1 |
| A1 | `priority` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425366 | -1 / 0 / 0 |
| A1 | `single_priority` | 1006 / 1014 / 888 | 32 / 11 / 9 | 0.424826 | -2 / -3 / -2 |
| A1 | `older` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425350 | -1 / 0 / 0 |
| A1 | `single_older` | 1005 / 1013 / 887 | 33 / 12 / 9 | 0.424845 | -1 / -3 / -1 |
| A1 | `mean_lag` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425329 | -1 / 0 / 0 |
| A1 | `single_mean_lag` | 1006 / 1014 / 888 | 32 / 11 / 9 | 0.424805 | -2 / -3 / -2 |
| A1 | `hold_lag` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425347 | -1 / 0 / 0 |
| A1 | `single_hold_lag` | 1006 / 1014 / 888 | 32 / 11 / 9 | 0.424826 | -2 / -3 / -2 |
| A1 | `independent_lag` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425329 | -1 / 0 / 0 |
| A1 | `single_independent_lag` | 1006 / 1014 / 888 | 32 / 11 / 9 | 0.424805 | -2 / -3 / -2 |
| A1 | `updated` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425329 | -1 / 0 / 0 |
| A1 | `instant` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425288 | -2 / -1 / -1 |
| A1 | `locked` | 1005 / 1011 / 886 | 33 / 11 / 7 | 0.425263 | -2 / -1 / -1 |
| A1 | `rho_only` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425333 | -2 / -1 / -1 |
| A1 | `first_only` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425397 | -2 / -1 / -1 |
| A1 | `no_first` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425231 | -1 / 0 / 0 |
| A1 | `inverse` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425363 | -2 / -1 / -1 |
| A1 | `mixed_start` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425231 | -1 / 0 / 0 |
| A1 | `signed466` | 1005 / 1011 / 886 | 33 / 11 / 7 | 0.425397 | -2 / -1 / -1 |
| A1 | `free466` | 1005 / 1011 / 886 | 33 / 11 / 7 | 0.425387 | -2 / -1 / -1 |
| A1 | `trust466` | 1005 / 1010 / 885 | 32 / 11 / 6 | 0.425372 | -2 / -1 / -1 |
| A1 | `unweighted` | 1006 / 1011 / 887 | 33 / 11 / 8 | 0.425296 | -3 / -1 / -2 |
| A1 | `current` | 1006 / 1011 / 887 | 33 / 11 / 8 | 0.425300 | -3 / -1 / -2 |
| A1 | `expected` | 1006 / 1011 / 887 | 33 / 11 / 8 | 0.425308 | -3 / -1 / -2 |
| A1 | `transfer` | 1006 / 1011 / 887 | 33 / 11 / 8 | 0.425297 | -3 / -1 / -2 |
| A1 | `orthogonal` | 1006 / 1011 / 887 | 33 / 11 / 8 | 0.425297 | -3 / -1 / -2 |
| A1 | `restricted` | 1006 / 1011 / 887 | 33 / 11 / 8 | 0.425297 | -3 / -1 / -2 |
| A1 | `robust` | 1006 / 1011 / 887 | 33 / 11 / 8 | 0.425297 | -3 / -1 / -2 |
| A1 | `parallel` | 1006 / 1011 / 887 | 33 / 11 / 8 | 0.425296 | -3 / -1 / -2 |
| A1 | `restore_b` | 1005 / 1011 / 886 | 33 / 11 / 7 | 0.425238 | -2 / -1 / -1 |
| A1 | `common_b` | 1004 / 1009 / 884 | 33 / 12 / 6 | 0.425348 | -1 / 0 / 0 |
| A1 | `triplet` | 1005 / 1011 / 886 | 33 / 11 / 7 | 0.425262 | -2 / -1 / -1 |
| A1 | `early_state` | 1008 / 1014 / 889 | 34 / 10 / 9 | 0.425167 | -4 / -3 / -3 |
| A1 | `early_weight` | 1005 / 1011 / 886 | 33 / 11 / 7 | 0.425262 | -2 / -1 / -1 |
| A1 | `early_alone` | 1008 / 1013 / 888 | 33 / 10 / 8 | 0.425231 | -4 / -3 / -3 |
| A1 | `early_opposite` | 1008 / 1013 / 888 | 33 / 10 / 8 | 0.425285 | -4 / -3 / -3 |
| A1 | `early_swap` | 1007 / 1012 / 889 | 34 / 11 / 10 | 0.425640 | -4 / -2 / -4 |
| A1 | `early_project` | 1006 / 1016 / 890 | 32 / 10 / 10 | 0.424885 | -3 / -5 / -4 |
| A1 | `early_once` | 1005 / 1011 / 886 | 33 / 11 / 7 | 0.425401 | -2 / -1 / -1 |
| A1 | `early_exact` | 1008 / 1016 / 891 | 32 / 10 / 11 | 0.424777 | -4 / -5 / -4 |
| A1 | `early_exact_head` | 1008 / 1016 / 891 | 32 / 10 / 11 | 0.424752 | -4 / -5 / -4 |
| A1 | `always468` | 1006 / 1016 / 890 | 32 / 10 / 10 | 0.424882 | -3 / -5 / -4 |
| A1 | `recent468` | 1006 / 1014 / 888 | 35 / 11 / 9 | 0.425147 | -2 / -4 / -2 |
| A1 | `opposite468` | 1007 / 1012 / 888 | 34 / 11 / 9 | 0.425322 | -4 / -2 / -3 |
| A1 | `score468` | 1006 / 1012 / 887 | 33 / 11 / 8 | 0.425077 | -2 / -2 / -1 |
| A1 | `half468` | 1008 / 1014 / 889 | 34 / 10 / 9 | 0.425169 | -4 / -3 / -3 |
| A1 | `anti468` | 1008 / 1014 / 889 | 34 / 10 / 9 | 0.425170 | -4 / -3 / -3 |
| A1 | `early` | 1008 / 1014 / 889 | 34 / 10 / 9 | 0.425166 | -4 / -3 / -3 |
| A1 | `stage_full` | 1005 / 1017 / 888 | 38 / 13 / 11 | 0.426232 | -2 / -7 / -4 |
| A1 | `stage_first` | 1005 / 1014 / 886 | 38 / 14 / 10 | 0.426972 | -1 / -5 / -2 |
| A1 | `stage_drop` | 1004 / 1015 / 886 | 39 / 14 / 10 | 0.426856 | 0 / -6 / -2 |
| A1 | `stage_inverse` | 1004 / 1016 / 888 | 44 / 16 / 14 | 0.427368 | 0 / -9 / -5 |
| A1 | `stage_wire` | 1004 / 1018 / 888 | 38 / 13 / 11 | 0.426263 | -1 / -8 / -4 |
| A1 | `phase112` | 1002 / 1015 / 888 | 13 / 6 / 4 | 0.429458 | 4 / -3 / 0 |
| A1 | `phase_a469` | 1004 / 1018 / 888 | 38 / 13 / 11 | 0.426258 | -1 / -8 / -4 |
| A1 | `fold469` | 1004 / 1018 / 888 | 38 / 13 / 11 | 0.426258 | -1 / -8 / -4 |
| A1 | `fold_first469` | 1005 / 1014 / 886 | 38 / 14 / 10 | 0.426965 | -1 / -5 / -2 |
| A1 | `fold_drop469` | 1004 / 1015 / 886 | 39 / 14 / 10 | 0.426846 | 0 / -6 / -2 |
| A1 | `fold_inverse469` | 1004 / 1016 / 888 | 44 / 16 / 14 | 0.427383 | 0 / -9 / -5 |
| A1 | `answer_mean469` | 1003 / 1017 / 886 | 32 / 12 / 8 | 0.427437 | 0 / -7 / -2 |
| A1 | `answer_odds469` | 1003 / 1017 / 886 | 32 / 12 / 8 | 0.427282 | 0 / -7 / -2 |
| A1 | `static469` | 1003 / 1018 / 888 | 27 / 10 / 8 | 0.427923 | 0 / -8 / -4 |
| A1 | `anti469` | 1003 / 1018 / 888 | 27 / 10 / 8 | 0.427860 | 0 / -8 / -4 |
| A1 | `remove469` | 1004 / 1015 / 887 | 27 / 10 / 7 | 0.428272 | 0 / -6 / -3 |
| A1 | `reflect469` | 1000 / 1016 / 885 | 28 / 11 / 6 | 0.428437 | 4 / -7 / -1 |
| A1 | `adaptive_full469` | 1004 / 1018 / 888 | 28 / 10 / 8 | 0.427942 | -1 / -8 / -4 |
| A1 | `stage` | 1004 / 1019 / 889 | 27 / 9 / 8 | 0.427962 | -1 / -9 / -5 |
| A1 | `switch_drop` | 1003 / 1017 / 887 | 27 / 10 / 7 | 0.428088 | 0 / -7 / -3 |
| A1 | `switch_inverse` | 1001 / 1016 / 886 | 27 / 11 / 7 | 0.428293 | 3 / -7 / -2 |
| A1 | `switch_erase` | 1004 / 1018 / 888 | 32 / 12 / 10 | 0.427800 | -1 / -8 / -4 |
| A1 | `switch_alternate` | 996 / 1018 / 885 | 28 / 10 / 5 | 0.428276 | 8 / -9 / -1 |
| A1 | `persist_a470` | 1003 / 1017 / 887 | 31 / 12 / 9 | 0.427719 | 0 / -7 / -3 |
| A1 | `full_a470` | 1002 / 1017 / 886 | 30 / 12 / 8 | 0.427665 | 1 / -7 / -2 |
| A1 | `revisit_b470` | 1003 / 1017 / 886 | 32 / 12 / 8 | 0.427479 | 0 / -7 / -2 |
| A1 | `reset_half470` | 1003 / 1017 / 886 | 29 / 11 / 7 | 0.427959 | 0 / -7 / -2 |
| A1 | `remove_b470` | 1001 / 1016 / 885 | 27 / 11 / 6 | 0.427988 | 2 / -6 / -1 |
| A1 | `reflect_b470` | 999 / 1013 / 883 | 30 / 14 / 7 | 0.428259 | 4 / -5 / 0 |
| A1 | `compact_b470` | 1003 / 1017 / 886 | 32 / 12 / 8 | 0.427502 | 0 / -7 / -2 |
| A1 | `full_b470` | 1003 / 1016 / 886 | 33 / 12 / 8 | 0.427438 | 0 / -6 / -2 |
| A1 | `pooled_c470` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427678 | 1 / -8 / -2 |
| A1 | `reverse_c470` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427751 | 1 / -8 / -2 |
| A1 | `flat_c470` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427685 | 1 / -8 / -2 |
| A1 | `retain_c470` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427611 | 1 / -8 / -2 |
| A1 | `remove_c470` | 1001 / 1016 / 885 | 27 / 11 / 6 | 0.428130 | 2 / -6 / -1 |
| A1 | `reflect_c470` | 999 / 1013 / 883 | 30 / 14 / 7 | 0.428410 | 4 / -5 / 0 |
| A1 | `ordered470` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427662 | 1 / -8 / -2 |
| A1 | `dense470` | 1002 / 1017 / 886 | 32 / 12 / 8 | 0.427572 | 1 / -7 / -2 |
| A1 | `retain471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427635 | 1 / -8 / -2 |
| A1 | `remove471` | 1001 / 1016 / 885 | 27 / 11 / 6 | 0.428144 | 2 / -6 / -1 |
| A1 | `reflect471` | 999 / 1013 / 883 | 30 / 14 / 7 | 0.428414 | 4 / -5 / 0 |
| A1 | `reverse471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427685 | 1 / -8 / -2 |
| A1 | `evidence471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427684 | 1 / -8 / -2 |
| A1 | `dense_a471` | 1002 / 1017 / 886 | 32 / 12 / 8 | 0.427598 | 1 / -7 / -2 |
| A1 | `flat_b471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427679 | 1 / -8 / -2 |
| A1 | `opposite_b471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427679 | 1 / -8 / -2 |
| A1 | `null_b471` | 1001 / 1017 / 886 | 28 / 12 / 8 | 0.428308 | 2 / -7 / -2 |
| A1 | `null_flat471` | 1001 / 1017 / 886 | 28 / 12 / 8 | 0.428308 | 2 / -7 / -2 |
| A1 | `mean_b471` | 1003 / 1018 / 887 | 31 / 11 / 8 | 0.427936 | 0 / -8 / -3 |
| A1 | `mean_flat471` | 1003 / 1018 / 887 | 31 / 11 / 8 | 0.427936 | 0 / -8 / -3 |
| A1 | `invert_b471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427914 | 1 / -8 / -2 |
| A1 | `own_b471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427677 | 1 / -8 / -2 |
| A1 | `own_flat471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427677 | 1 / -8 / -2 |
| A1 | `own_null471` | 1001 / 1017 / 886 | 28 / 12 / 8 | 0.428308 | 2 / -7 / -2 |
| A1 | `own_null_flat471` | 1001 / 1017 / 886 | 28 / 12 / 8 | 0.428308 | 2 / -7 / -2 |
| A1 | `common_b471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427678 | 1 / -8 / -2 |
| A1 | `reverse_cell471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427696 | 1 / -8 / -2 |
| A1 | `all_cell471` | 1004 / 1017 / 887 | 32 / 12 / 9 | 0.427458 | -1 / -7 / -3 |
| A1 | `none_cell471` | 1002 / 1017 / 887 | 27 / 11 / 8 | 0.428122 | 1 / -7 / -3 |
| A1 | `null_cell471` | 1001 / 1017 / 886 | 28 / 12 / 8 | 0.428308 | 2 / -7 / -2 |
| A1 | `mean_cell471` | 1003 / 1018 / 887 | 31 / 11 / 8 | 0.427936 | 0 / -8 / -3 |
| A1 | `invert_cell471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427931 | 1 / -8 / -2 |
| A1 | `cells_c471` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427662 | 1 / -8 / -2 |
| A1 | `fixed472` | 1002 / 1019 / 887 | 30 / 11 / 8 | 0.427896 | 1 / -9 / -3 |
| A1 | `reverse472` | 1003 / 1018 / 887 | 31 / 11 / 8 | 0.427901 | 0 / -8 / -3 |
| A1 | `always472` | 1004 / 1017 / 887 | 32 / 12 / 9 | 0.427337 | -1 / -7 / -3 |
| A1 | `ignore472` | 1001 / 1017 / 886 | 28 / 12 / 8 | 0.428308 | 2 / -7 / -2 |
| A1 | `mean472` | 1003 / 1018 / 887 | 31 / 11 / 8 | 0.427954 | 0 / -8 / -3 |
| A1 | `null472` | 1001 / 1017 / 886 | 28 / 12 / 8 | 0.428308 | 2 / -7 / -2 |
| A1 | `inverse472` | 1003 / 1018 / 887 | 31 / 11 / 8 | 0.427936 | 0 / -8 / -3 |
| A1 | `carry472` | 1003 / 1018 / 887 | 31 / 11 / 8 | 0.427804 | 0 / -8 / -3 |
| A1 | `output472` | 1002 / 1018 / 886 | 31 / 12 / 8 | 0.427658 | 1 / -8 / -2 |
| A1 | `forecast_a472` | 1002 / 1019 / 887 | 30 / 11 / 8 | 0.427856 | 1 / -9 / -3 |
| A1 | `remember_b472` | 1004 / 1015 / 890 | 13 / 5 / 5 | 0.429709 | 2 / -3 / -2 |
| A1 | `walk_b472` | 1006 / 1011 / 889 | 6 / 2 / 1 | 0.427748 | 0 / 0 / 0 |
| A1 | `locked_b472` | 1007 / 1012 / 890 | 3 / 1 / 1 | 0.427686 | 0 / -1 / -1 |
| A1 | `equal_b472` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426990 | 0 / 0 / 0 |
| A1 | `opposite_b472` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426979 | 0 / 0 / 0 |
| A1 | `scrub_b472` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427101 | 0 / 0 / 0 |
| A1 | `uniform_b472` | 1006 / 1012 / 889 | 2 / 1 / 0 | 0.427573 | 1 / -1 / 0 |
| A1 | `out_b472` | 1007 / 1012 / 890 | 3 / 1 / 1 | 0.427747 | 0 / -1 / -1 |
| A1 | `phase_b472` | 1006 / 1012 / 889 | 2 / 1 / 0 | 0.427406 | 1 / -1 / 0 |
| A1 | `fixed_c472` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426990 | 0 / 0 / 0 |
| A1 | `reverse_c472` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426979 | 0 / 0 / 0 |
| A1 | `remember_c472` | 1004 / 1015 / 890 | 13 / 5 / 5 | 0.429709 | 2 / -3 / -2 |
| A1 | `walk_c472` | 1006 / 1011 / 889 | 6 / 2 / 1 | 0.427748 | 0 / 0 / 0 |
| A1 | `scrub_c472` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427041 | 0 / 0 / 0 |
| A1 | `uniform_c472` | 1005 / 1010 / 887 | 3 / 3 / 0 | 0.427536 | 2 / 1 / 2 |
| A1 | `terminal_c472` | 1006 / 1011 / 888 | 9 / 4 / 2 | 0.427656 | 0 / 0 / 0 |
| A1 | `out_c472` | 1006 / 1012 / 889 | 4 / 2 / 1 | 0.427825 | 1 / -1 / 0 |
| A1 | `merge472` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427016 | 0 / 0 / 0 |
| A1 | `fixed_a473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426988 | 0 / 0 / 0 |
| A1 | `reverse_a473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426977 | 0 / 0 / 0 |
| A1 | `remember_a473` | 1005 / 1016 / 891 | 14 / 5 / 6 | 0.429722 | 1 / -4 / -3 |
| A1 | `walk_a473` | 1006 / 1011 / 889 | 6 / 2 / 1 | 0.427748 | 0 / 0 / 0 |
| A1 | `static_a473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427041 | 0 / 0 / 0 |
| A1 | `terminal_a473` | 1006 / 1011 / 888 | 9 / 4 / 2 | 0.427656 | 0 / 0 / 0 |
| A1 | `output_a473` | 1006 / 1012 / 889 | 4 / 2 / 1 | 0.427832 | 1 / -1 / 0 |
| A1 | `conditional473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `frozen_b473` | 994 / 1006 / 874 | 60 / 28 / 12 | 0.439954 | 9 / 0 / 10 |
| A1 | `reverse_b473` | 994 / 1002 / 872 | 67 / 32 / 14 | 0.445367 | 9 / 3 / 11 |
| A1 | `recent_b473` | 994 / 1005 / 874 | 59 / 28 / 12 | 0.439866 | 9 / 1 / 10 |
| A1 | `permuted_b473` | 1002 / 1011 / 885 | 48 / 16 / 11 | 0.429113 | 3 / -4 / 1 |
| A1 | `static_b473` | 991 / 1009 / 875 | 58 / 27 / 12 | 0.437448 | 12 / -1 / 9 |
| A1 | `output_b473` | 994 / 1006 / 874 | 60 / 28 / 12 | 0.439918 | 9 / 0 / 10 |
| A1 | `edge473` | 993 / 1005 / 873 | 59 / 28 / 11 | 0.439234 | 10 / 1 / 11 |
| A1 | `frozen_c473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `negative_c473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427104 | 0 / 0 / 0 |
| A1 | `last_c473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426981 | 0 / 0 / 0 |
| A1 | `scramble_c473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427002 | 0 / 0 / 0 |
| A1 | `swap_c473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427079 | 0 / 0 / 0 |
| A1 | `mean_c473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427009 | 0 / 0 / 0 |
| A1 | `output_c473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427006 | 0 / 0 / 0 |
| A1 | `shared_c473` | 1007 / 1012 / 890 | 1 / 0 / 0 | 0.426977 | 0 / 0 / 0 |
| A1 | `transfer473` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426968 | 0 / 0 / 0 |
| A1 | `zero_a474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `reverse_a474` | 1002 / 1015 / 886 | 11 / 6 / 2 | 0.429030 | 4 / -4 / 2 |
| A1 | `no_check_a474` | 1005 / 1016 / 890 | 14 / 6 / 6 | 0.426147 | 1 / -4 / -2 |
| A1 | `erase_a474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `start_a474` | 1003 / 1015 / 889 | 7 / 3 / 2 | 0.426034 | 3 / -4 / 0 |
| A1 | `static_a474` | 1006 / 1012 / 889 | 2 / 1 / 0 | 0.426459 | 1 / -1 / 0 |
| A1 | `output_a474` | 1005 / 1016 / 890 | 14 / 6 / 6 | 0.425985 | 1 / -4 / -2 |
| A1 | `past474` | 1005 / 1016 / 890 | 14 / 6 / 6 | 0.426141 | 1 / -4 / -2 |
| A1 | `zero_b474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `reverse_b474` | 1004 / 1011 / 886 | 4 / 4 / 0 | 0.428273 | 2 / 0 / 2 |
| A1 | `no_check_b474` | 1005 / 1014 / 889 | 4 / 2 / 1 | 0.426377 | 2 / -2 / 0 |
| A1 | `erase_b474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `start_b474` | 1005 / 1013 / 889 | 3 / 1 / 0 | 0.426784 | 1 / -1 / 0 |
| A1 | `unlimited_b474` | 1005 / 1015 / 890 | 8 / 2 / 2 | 0.427209 | 1 / -3 / -1 |
| A1 | `output_b474` | 1005 / 1014 / 889 | 4 / 2 / 1 | 0.426393 | 2 / -2 / 0 |
| A1 | `record0_b474` | 1008 / 1014 / 890 | 4 / 1 / 1 | 0.425738 | -1 / -2 / -1 |
| A1 | `record1_b474` | 1006 / 1014 / 889 | 5 / 2 / 1 | 0.426569 | 1 / -2 / 0 |
| A1 | `record2_b474` | 1005 / 1013 / 888 | 3 / 2 / 0 | 0.426876 | 2 / -1 / 1 |
| A1 | `record3_b474` | 1008 / 1014 / 890 | 4 / 1 / 1 | 0.427197 | -1 / -2 / -1 |
| A1 | `single474` | 1005 / 1014 / 889 | 4 / 2 / 1 | 0.426392 | 2 / -2 / 0 |
| A1 | `still_c474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `inverse_c474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427013 | 0 / 0 / 0 |
| A1 | `erase_c474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `start_c474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426921 | 0 / 0 / 0 |
| A1 | `no_check_c474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427022 | 0 / 0 / 0 |
| A1 | `short_c474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `phase_c474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427024 | 0 / 0 / 0 |
| A1 | `output_c474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427000 | 0 / 0 / 0 |
| A1 | `initial_c474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `shared_c474` | 1007 / 1012 / 890 | 5 / 2 / 2 | 0.426771 | 0 / -1 / -1 |
| A1 | `speed474` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427023 | 0 / 0 / 0 |
| A1 | `zero_a475` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `reverse_a475` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `rotate_a475` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427023 | 0 / 0 / 0 |
| A1 | `cut_a475` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `output_a475` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.426993 | 0 / 0 / 0 |
| A1 | `refit_a475` | 1009 / 1013 / 890 | 5 / 2 / 2 | 0.426756 | -1 / -2 / -1 |
| A1 | `one475` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `zero_b475` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `reverse_b475` | 1010 / 1011 / 891 | 2 / 0 / 1 | 0.426949 | -2 / 0 / -1 |
| A1 | `rotate_b475` | 1008 / 1011 / 890 | 4 / 2 / 2 | 0.426896 | -1 / 0 / -1 |
| A1 | `cut_b475` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427005 | 0 / 0 / 0 |
| A1 | `output_b475` | 1004 / 1010 / 886 | 6 / 4 / 0 | 0.427302 | 3 / 1 / 3 |
| A1 | `refit_b475` | 1009 / 1011 / 890 | 5 / 1 / 1 | 0.427123 | -2 / 0 / -1 |
| A1 | `fixed_b475` | 1006 / 1011 / 888 | 2 / 2 / 0 | 0.427029 | 1 / 0 / 1 |
| A1 | `locked_b475` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427013 | 0 / 0 / 0 |
| A1 | `plane475` | 1006 / 1010 / 888 | 3 / 2 / 0 | 0.427099 | 1 / 1 / 1 |
| A1 | `zero_c475` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `reverse_c475` | 1006 / 1011 / 888 | 4 / 3 / 1 | 0.427248 | 0 / 0 / 0 |
| A1 | `rotate_c475` | 1010 / 1011 / 890 | 7 / 2 / 2 | 0.427144 | -3 / 0 / -1 |
| A1 | `cut_c475` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426994 | 0 / 0 / 0 |
| A1 | `output_c475` | 1005 / 1013 / 889 | 4 / 2 / 1 | 0.426954 | 1 / -1 / 0 |
| A1 | `refit_c475` | 1004 / 1014 / 888 | 5 / 3 / 1 | 0.427182 | 2 / -2 / 1 |
| A1 | `plain_c475` | 1008 / 1011 / 889 | 8 / 3 / 2 | 0.426759 | -2 / -1 / -1 |
| A1 | `learn_c475` | 1010 / 1013 / 891 | 2 / 0 / 1 | 0.426800 | -2 / -1 / -1 |
| A1 | `euclid_c475` | 1007 / 1012 / 889 | 3 / 2 / 1 | 0.426806 | 0 / -1 / 0 |
| A1 | `local475` | 1009 / 1013 / 891 | 1 / 0 / 1 | 0.426830 | -1 / -1 / -1 |
| A1 | `skip_a475` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `n_a476` | 1001 / 1009 / 882 | 19 / 10 / 2 | 0.429628 | 3 / 0 / 5 |
| A1 | `h_a476` | 1005 / 1011 / 887 | 6 / 3 / 0 | 0.426949 | 1 / -1 / 1 |
| A1 | `uniform_a476` | 1005 / 1010 / 887 | 3 / 3 / 0 | 0.427366 | 2 / 1 / 2 |
| A1 | `nov_a476` | 1005 / 1011 / 887 | 6 / 3 / 0 | 0.426960 | 1 / -1 / 1 |
| A1 | `non_a476` | 1005 / 1011 / 887 | 5 / 3 / 0 | 0.426737 | 1 / 0 / 1 |
| A1 | `noh_a476` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427045 | 0 / 0 / 0 |
| A1 | `reverse_a476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426921 | 1 / 0 / 1 |
| A1 | `cut_a476` | 1008 / 1013 / 890 | 2 / 0 / 0 | 0.426997 | -1 / -1 / 0 |
| A1 | `late_a476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426755 | 1 / 0 / 1 |
| A1 | `output_a476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426732 | 1 / 0 / 1 |
| A1 | `update_a476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426742 | 1 / 0 / 1 |
| A1 | `refit_a476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426740 | 1 / 0 / 1 |
| A1 | `fork476` | 1005 / 1011 / 887 | 5 / 3 / 0 | 0.426745 | 1 / 0 / 1 |
| A1 | `n_b476` | 1001 / 1009 / 882 | 19 / 10 / 2 | 0.429628 | 3 / 0 / 5 |
| A1 | `h_b476` | 1005 / 1011 / 887 | 6 / 3 / 0 | 0.426949 | 1 / -1 / 1 |
| A1 | `uniform_b476` | 1005 / 1010 / 887 | 3 / 3 / 0 | 0.427366 | 2 / 1 / 2 |
| A1 | `nov_b476` | 1005 / 1011 / 887 | 6 / 3 / 0 | 0.426950 | 1 / -1 / 1 |
| A1 | `non_b476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426807 | 1 / 0 / 1 |
| A1 | `noh_b476` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427036 | 0 / 0 / 0 |
| A1 | `reverse_b476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426905 | 1 / 0 / 1 |
| A1 | `cut_b476` | 1008 / 1013 / 890 | 2 / 0 / 0 | 0.427001 | -1 / -1 / 0 |
| A1 | `late_b476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426815 | 1 / 0 / 1 |
| A1 | `output_b476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426799 | 1 / 0 / 1 |
| A1 | `update_b476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426807 | 1 / 0 / 1 |
| A1 | `refit_b476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426809 | 1 / 0 / 1 |
| A1 | `d_b476` | 1000 / 1009 / 882 | 19 / 10 / 2 | 0.430213 | 5 / -1 / 4 |
| A1 | `four_b476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426825 | 1 / 0 / 1 |
| A1 | `minus_b476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426822 | 1 / 0 / 1 |
| A1 | `additive_b476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426813 | 1 / 0 / 1 |
| A1 | `learn_b476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426784 | 1 / 0 / 1 |
| A1 | `quad476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426809 | 1 / 0 / 1 |
| A1 | `n_c476` | 1001 / 1009 / 882 | 19 / 10 / 2 | 0.429628 | 3 / 0 / 5 |
| A1 | `h_c476` | 1005 / 1011 / 887 | 6 / 3 / 0 | 0.426949 | 1 / -1 / 1 |
| A1 | `swap_c476` | 1002 / 1011 / 885 | 14 / 7 / 2 | 0.427796 | 2 / -1 / 2 |
| A1 | `noverify_c476` | 1005 / 1011 / 887 | 5 / 3 / 0 | 0.426619 | 1 / 0 / 1 |
| A1 | `noobs_c476` | 1005 / 1011 / 887 | 3 / 3 / 0 | 0.427275 | 1 / 0 / 1 |
| A1 | `reverse_c476` | 1007 / 1012 / 889 | 3 / 2 / 1 | 0.427049 | -1 / 0 / -1 |
| A1 | `cut_c476` | 1008 / 1013 / 890 | 2 / 0 / 0 | 0.426930 | -1 / -1 / 0 |
| A1 | `held_c476` | 1006 / 1011 / 888 | 8 / 4 / 2 | 0.427189 | 1 / 0 / 1 |
| A1 | `raw_c476` | 1004 / 1010 / 886 | 7 / 4 / 0 | 0.426846 | 2 / 0 / 2 |
| A1 | `fitnoverify_c476` | 1005 / 1010 / 887 | 5 / 3 / 0 | 0.426629 | 1 / 0 / 1 |
| A1 | `fitnoobs_c476` | 1009 / 1013 / 891 | 1 / 0 / 1 | 0.427233 | -1 / -1 / -1 |
| A1 | `fitheld_c476` | 1005 / 1013 / 887 | 8 / 4 / 1 | 0.427832 | 1 / -2 / 1 |
| A1 | `fitraw_c476` | 1007 / 1013 / 889 | 9 / 4 / 3 | 0.426642 | 0 / -2 / 0 |
| A1 | `signed476` | 1004 / 1010 / 886 | 6 / 4 / 0 | 0.426836 | 2 / 1 / 2 |
| A1 | `held_a477` | 1004 / 1012 / 884 | 14 / 8 / 2 | 0.428944 | 2 / -2 / 4 |
| A1 | `omit_a477` | 1005 / 1012 / 887 | 8 / 4 / 1 | 0.427567 | 1 / -3 / 0 |
| A1 | `prior_a477` | 1005 / 1012 / 887 | 8 / 4 / 1 | 0.427761 | 1 / -3 / 0 |
| A1 | `only_a477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427178 | 0 / 0 / 0 |
| A1 | `roll_a477` | 1005 / 1012 / 887 | 8 / 4 / 1 | 0.427640 | 1 / -3 / 0 |
| A1 | `double_a477` | 1007 / 1010 / 888 | 2 / 2 / 0 | 0.427512 | 0 / 0 / 0 |
| A1 | `reverse_a477` | 1007 / 1011 / 887 | 5 / 3 / 0 | 0.427060 | -1 / 0 / 1 |
| A1 | `cut_a477` | 1006 / 1014 / 889 | 4 / 1 / 0 | 0.426872 | 1 / -3 / 0 |
| A1 | `zero_a477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitheld_a477` | 1003 / 1012 / 883 | 15 / 9 / 2 | 0.429485 | 3 / -2 / 5 |
| A1 | `fitomit_a477` | 1005 / 1012 / 887 | 8 / 4 / 1 | 0.427533 | 1 / -3 / 0 |
| A1 | `fitprior_a477` | 1005 / 1012 / 887 | 8 / 4 / 1 | 0.427556 | 1 / -3 / 0 |
| A1 | `fitonly_a477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427043 | 0 / 0 / 0 |
| A1 | `source477` | 1004 / 1010 / 885 | 10 / 6 / 1 | 0.427733 | 2 / -1 / 2 |
| A1 | `held_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427011 | 0 / 0 / 0 |
| A1 | `free_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427020 | 0 / 0 / 0 |
| A1 | `prior_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427013 | 0 / 0 / 0 |
| A1 | `fixed_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427020 | 0 / 0 / 0 |
| A1 | `roll_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427018 | 0 / 0 / 0 |
| A1 | `mass_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `reverse_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427008 | 0 / 0 / 0 |
| A1 | `cut_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427017 | 0 / 0 / 0 |
| A1 | `zero_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitheld_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426984 | 0 / 0 / 0 |
| A1 | `fitfree_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427026 | 0 / 0 / 0 |
| A1 | `fitprior_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitfixed_b477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427021 | 0 / 0 / 0 |
| A1 | `bind477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427020 | 0 / 0 / 0 |
| A1 | `held_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426976 | 0 / 0 / 0 |
| A1 | `shared_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427020 | 0 / 0 / 0 |
| A1 | `prior_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426993 | 0 / 0 / 0 |
| A1 | `noverify_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427038 | 0 / 0 / 0 |
| A1 | `both_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427018 | 0 / 0 / 0 |
| A1 | `roll_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426991 | 0 / 0 / 0 |
| A1 | `reverse_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426999 | 0 / 0 / 0 |
| A1 | `cut_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427006 | 0 / 0 / 0 |
| A1 | `zero_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitheld_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426995 | 0 / 0 / 0 |
| A1 | `fitshared_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427015 | 0 / 0 / 0 |
| A1 | `fitprior_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426990 | 0 / 0 / 0 |
| A1 | `fitnoverify_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427035 | 0 / 0 / 0 |
| A1 | `fitboth_c477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `latent477` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427023 | 0 / 0 / 0 |
| A1 | `held_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `open_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `shared_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `last_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `freeze_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `reverse_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `roll_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `noverify_a478` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `cut_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `zero_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitopen_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitlast_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitshared_a478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `coupled478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `held_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `open_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `shared_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `last_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `freeze_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `reverse_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `roll_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `noverify_b478` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `cut_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `zero_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitopen_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitlast_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitshared_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `plain_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `scaled_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fixed_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427002 | 0 / 0 / 0 |
| A1 | `fitplain_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitscaled_b478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `contrast478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `held_c478` | 1006 / 1014 / 889 | 5 / 2 / 1 | 0.427046 | 1 / -3 / 0 |
| A1 | `open_c478` | 1004 / 1014 / 887 | 7 / 4 / 1 | 0.426921 | 3 / -3 / 2 |
| A1 | `shared_c478` | 1005 / 1015 / 889 | 10 / 4 / 3 | 0.427140 | 1 / -3 / 0 |
| A1 | `last_c478` | 1003 / 1011 / 885 | 12 / 6 / 1 | 0.428321 | 2 / -1 / 3 |
| A1 | `freeze_c478` | 1009 / 1015 / 892 | 10 / 3 / 5 | 0.426247 | -2 / -3 / -3 |
| A1 | `reverse_c478` | 1009 / 1008 / 888 | 15 / 6 / 4 | 0.428294 | -3 / 2 / 0 |
| A1 | `roll_c478` | 1000 / 1007 / 882 | 15 / 8 / 0 | 0.428307 | 6 / 2 / 5 |
| A1 | `noverify_c478` | 997 / 1007 / 875 | 31 / 20 / 5 | 0.434854 | 5 / 2 / 8 |
| A1 | `cut_c478` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427200 | 0 / 0 / 0 |
| A1 | `zero_c478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitopen_c478` | 1005 / 1014 / 888 | 6 / 3 / 1 | 0.426915 | 2 / -3 / 1 |
| A1 | `fitlast_c478` | 1002 / 1010 / 884 | 13 / 7 / 1 | 0.429017 | 3 / 0 / 3 |
| A1 | `fitshared_c478` | 1005 / 1014 / 889 | 11 / 4 / 3 | 0.427551 | 1 / -3 / 0 |
| A1 | `center_c478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427019 | 0 / 0 / 0 |
| A1 | `tied_c478` | 1006 / 1013 / 887 | 11 / 5 / 2 | 0.427932 | -1 / -2 / 1 |
| A1 | `swap_c478` | 1006 / 1014 / 889 | 7 / 2 / 1 | 0.426960 | 0 / -3 / 0 |
| A1 | `fitcenter_c478` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fittied_c478` | 1007 / 1013 / 888 | 12 / 5 / 3 | 0.427984 | -2 / -2 / 0 |
| A1 | `split478` | 1006 / 1013 / 887 | 11 / 5 / 2 | 0.427956 | -1 / -2 / 1 |
| A1 | `held_a479` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427061 | 0 / 0 / 0 |
| A1 | `open_a479` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427059 | 0 / 0 / 0 |
| A1 | `shared_a479` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427503 | 0 / 0 / 0 |
| A1 | `last_a479` | 1005 / 1012 / 887 | 3 / 3 / 0 | 0.427443 | 1 / 0 / 1 |
| A1 | `freeze_a479` | 1010 / 1011 / 891 | 3 / 1 / 2 | 0.428945 | -2 / 0 / -1 |
| A1 | `reverse_a479` | 1008 / 1011 / 890 | 1 / 0 / 0 | 0.426603 | 0 / 0 / 0 |
| A1 | `roll_a479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427223 | 0 / 0 / 0 |
| A1 | `noverify_a479` | 999 / 1004 / 876 | 38 / 21 / 7 | 0.435148 | 5 / 3 / 9 |
| A1 | `cut_a479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426960 | 0 / 0 / 0 |
| A1 | `zero_a479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_a479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427619 | 0 / 0 / 0 |
| A1 | `wide_a479` | 1005 / 1011 / 886 | 7 / 5 / 1 | 0.430291 | -1 / 0 / 0 |
| A1 | `trust_a479` | 1006 / 1012 / 888 | 2 / 2 / 0 | 0.427697 | 0 / 0 / 0 |
| A1 | `fitopen_a479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427033 | 0 / 0 / 0 |
| A1 | `fitlast_a479` | 1005 / 1012 / 887 | 3 / 3 / 0 | 0.427431 | 1 / 0 / 1 |
| A1 | `fitshared_a479` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427744 | 0 / 0 / 0 |
| A1 | `fitwide_a479` | 1005 / 1011 / 886 | 4 / 4 / 0 | 0.428224 | 0 / 0 / 1 |
| A1 | `fittrust_a479` | 1006 / 1012 / 888 | 2 / 2 / 0 | 0.427664 | 0 / 0 / 0 |
| A1 | `motion479` | 1006 / 1012 / 888 | 2 / 2 / 0 | 0.427713 | 0 / 0 / 0 |
| A1 | `held_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427061 | 0 / 0 / 0 |
| A1 | `open_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427060 | 0 / 0 / 0 |
| A1 | `shared_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427421 | 0 / 0 / 0 |
| A1 | `last_b479` | 1006 / 1012 / 888 | 2 / 2 / 0 | 0.427339 | 1 / 0 / 1 |
| A1 | `freeze_b479` | 1010 / 1011 / 891 | 3 / 1 / 2 | 0.428482 | -2 / 0 / -1 |
| A1 | `reverse_b479` | 1008 / 1011 / 890 | 1 / 0 / 0 | 0.426614 | 0 / 0 / 0 |
| A1 | `roll_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427276 | 0 / 0 / 0 |
| A1 | `noverify_b479` | 999 / 1004 / 876 | 38 / 21 / 7 | 0.435052 | 5 / 3 / 9 |
| A1 | `cut_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426971 | 0 / 0 / 0 |
| A1 | `zero_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427559 | 0 / 0 / 0 |
| A1 | `wide_b479` | 1006 / 1011 / 887 | 8 / 5 / 2 | 0.430390 | -2 / 0 / -1 |
| A1 | `trust_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427635 | 0 / 0 / 0 |
| A1 | `fitopen_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427058 | 0 / 0 / 0 |
| A1 | `fitlast_b479` | 1005 / 1012 / 887 | 3 / 3 / 0 | 0.427431 | 1 / 0 / 1 |
| A1 | `fitshared_b479` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427747 | 0 / 0 / 0 |
| A1 | `fitwide_b479` | 1005 / 1011 / 886 | 4 / 4 / 0 | 0.428675 | 0 / 0 / 1 |
| A1 | `fittrust_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427608 | 0 / 0 / 0 |
| A1 | `bare_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427292 | 0 / 0 / 0 |
| A1 | `duration_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427643 | 0 / 0 / 0 |
| A1 | `fitbare_b479` | 1006 / 1011 / 887 | 3 / 3 / 0 | 0.427977 | 0 / 0 / 1 |
| A1 | `fitduration_b479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427647 | 0 / 0 / 0 |
| A1 | `compact479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427643 | 0 / 0 / 0 |
| A1 | `held_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427059 | 0 / 0 / 0 |
| A1 | `open_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427058 | 0 / 0 / 0 |
| A1 | `shared_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427364 | 0 / 0 / 0 |
| A1 | `last_c479` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427303 | 0 / 0 / 0 |
| A1 | `freeze_c479` | 1009 / 1012 / 891 | 1 / 0 / 1 | 0.428203 | -1 / 0 / -1 |
| A1 | `reverse_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426607 | 0 / 0 / 0 |
| A1 | `roll_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427273 | 0 / 0 / 0 |
| A1 | `noverify_c479` | 999 / 1004 / 876 | 38 / 21 / 7 | 0.435012 | 5 / 3 / 9 |
| A1 | `cut_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426978 | 0 / 0 / 0 |
| A1 | `zero_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427494 | 0 / 0 / 0 |
| A1 | `wide_c479` | 1006 / 1012 / 887 | 7 / 5 / 2 | 0.429816 | -2 / -1 / -1 |
| A1 | `trust_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427561 | 0 / 0 / 0 |
| A1 | `fitopen_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427057 | 0 / 0 / 0 |
| A1 | `fitlast_c479` | 1005 / 1012 / 887 | 3 / 3 / 0 | 0.427500 | 1 / 0 / 1 |
| A1 | `fitshared_c479` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427789 | 0 / 0 / 0 |
| A1 | `fitwide_c479` | 1005 / 1011 / 886 | 4 / 4 / 0 | 0.428393 | 0 / 0 / 1 |
| A1 | `fittrust_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427537 | 0 / 0 / 0 |
| A1 | `source_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427540 | 0 / 0 / 0 |
| A1 | `unlink_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427478 | 0 / 0 / 0 |
| A1 | `prior_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427515 | 0 / 0 / 0 |
| A1 | `fitunlink_c479` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427691 | 0 / 0 / 0 |
| A1 | `fitprior_c479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427624 | 0 / 0 / 0 |
| A1 | `arrival479` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427567 | 0 / 0 / 0 |
| A1 | `held_a480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427057 | 0 / 0 / 0 |
| A1 | `open_a480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427054 | 0 / 0 / 0 |
| A1 | `half_a480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `swap_a480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `recent_a480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `own_a480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427852 | 0 / 0 / 0 |
| A1 | `shared_a480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427560 | 0 / 0 / 0 |
| A1 | `last_a480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427385 | 0 / 0 / 0 |
| A1 | `freeze_a480` | 1009 / 1011 / 890 | 2 / 1 / 1 | 0.428336 | -1 / 0 / -1 |
| A1 | `reverse_a480` | 1007 / 1011 / 889 | 2 / 1 / 0 | 0.426660 | 0 / 0 / 0 |
| A1 | `roll_a480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427299 | 0 / 0 / 0 |
| A1 | `noverify_a480` | 999 / 1004 / 876 | 38 / 21 / 7 | 0.435052 | 5 / 3 / 9 |
| A1 | `cut_a480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426976 | 0 / 0 / 0 |
| A1 | `zero_a480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_a480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427605 | 0 / 0 / 0 |
| A1 | `fitopen_a480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427041 | 0 / 0 / 0 |
| A1 | `fithalf_a480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `fitswap_a480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `fitrecent_a480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `sharing480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `held_b480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427057 | 0 / 0 / 0 |
| A1 | `open_b480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427054 | 0 / 0 / 0 |
| A1 | `half_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `swap_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427703 | 0 / 0 / 0 |
| A1 | `recent_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `own_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427852 | 0 / 0 / 0 |
| A1 | `shared_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427560 | 0 / 0 / 0 |
| A1 | `last_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427385 | 0 / 0 / 0 |
| A1 | `freeze_b480` | 1009 / 1011 / 890 | 2 / 1 / 1 | 0.428336 | -1 / 0 / -1 |
| A1 | `reverse_b480` | 1007 / 1011 / 889 | 2 / 1 / 0 | 0.426660 | 0 / 0 / 0 |
| A1 | `roll_b480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427299 | 0 / 0 / 0 |
| A1 | `noverify_b480` | 999 / 1004 / 876 | 38 / 21 / 7 | 0.435052 | 5 / 3 / 9 |
| A1 | `cut_b480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426976 | 0 / 0 / 0 |
| A1 | `zero_b480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_b480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427605 | 0 / 0 / 0 |
| A1 | `fitopen_b480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427041 | 0 / 0 / 0 |
| A1 | `fithalf_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `fitswap_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `fitrecent_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `pool_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `rotate_b480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `separate480` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427704 | 0 / 0 / 0 |
| A1 | `held_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `open_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `half_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `swap_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `recent_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `own_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427013 | 0 / 0 / 0 |
| A1 | `shared_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427015 | 0 / 0 / 0 |
| A1 | `last_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `freeze_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427013 | 0 / 0 / 0 |
| A1 | `reverse_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `roll_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `noverify_c480` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `cut_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `zero_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitopen_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fithalf_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitswap_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitrecent_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitneutral_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427276 | 0 / 0 / 0 |
| A1 | `aligned_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427013 | 0 / 0 / 0 |
| A1 | `neutral_c480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `opposed480` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `held_a481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426949 | 0 / 0 / 0 |
| A1 | `open_a481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426947 | 0 / 0 / 0 |
| A1 | `static_a481` | 1010 / 1013 / 892 | 5 / 1 / 3 | 0.426871 | -3 / -2 / -3 |
| A1 | `blind_a481` | 1010 / 1013 / 891 | 2 / 0 / 1 | 0.426891 | -2 / -1 / -1 |
| A1 | `flip_a481` | 1005 / 1011 / 888 | 6 / 4 / 2 | 0.427421 | 1 / 0 / 0 |
| A1 | `reverse_a481` | 1005 / 1011 / 888 | 6 / 4 / 2 | 0.427403 | 1 / 0 / 0 |
| A1 | `roll_a481` | 1008 / 1008 / 886 | 9 / 5 / 1 | 0.428676 | -1 / 2 / 1 |
| A1 | `noverify_a481` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `cut_a481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426995 | 0 / 0 / 0 |
| A1 | `zero_a481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_a481` | 1010 / 1012 / 891 | 4 / 1 / 2 | 0.426899 | -2 / -1 / -2 |
| A1 | `skipfirst_a481` | 1009 / 1012 / 890 | 3 / 1 / 1 | 0.426900 | -1 / -1 / -1 |
| A1 | `pulse_a481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426940 | 0 / 0 / 0 |
| A1 | `fitopen_a481` | 1007 / 1011 / 889 | 1 / 1 / 0 | 0.427063 | 0 / 0 / 0 |
| A1 | `fitstatic_a481` | 1009 / 1010 / 890 | 9 / 3 / 3 | 0.427711 | -3 / 0 / -2 |
| A1 | `fitblind_a481` | 1010 / 1012 / 891 | 4 / 1 / 2 | 0.426870 | -2 / -1 / -2 |
| A1 | `provenance481` | 1011 / 1013 / 892 | 5 / 1 / 3 | 0.426856 | -3 / -2 / -3 |
| A1 | `held_b481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426902 | 0 / 0 / 0 |
| A1 | `open_b481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426897 | 0 / 0 / 0 |
| A1 | `static_b481` | 1009 / 1009 / 889 | 13 / 6 / 5 | 0.428159 | -2 / 1 / -1 |
| A1 | `blind_b481` | 1010 / 1013 / 891 | 6 / 2 / 3 | 0.426821 | -2 / -2 / -2 |
| A1 | `flip_b481` | 1006 / 1007 / 885 | 9 / 6 / 1 | 0.427848 | -1 / 3 / 2 |
| A1 | `reverse_b481` | 1006 / 1007 / 885 | 9 / 6 / 1 | 0.427772 | -1 / 3 / 2 |
| A1 | `roll_b481` | 1007 / 1005 / 883 | 14 / 9 / 2 | 0.429593 | -2 / 1 / 0 |
| A1 | `noverify_b481` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `cut_b481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426983 | 0 / 0 / 0 |
| A1 | `zero_b481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_b481` | 1010 / 1014 / 891 | 7 / 2 / 3 | 0.426860 | -2 / -2 / -2 |
| A1 | `skipfirst_b481` | 1010 / 1014 / 891 | 7 / 2 / 3 | 0.426856 | -2 / -2 / -2 |
| A1 | `pulse_b481` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.426890 | 0 / 0 / 0 |
| A1 | `fitopen_b481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitstatic_b481` | 1008 / 1008 / 888 | 14 / 7 / 5 | 0.428704 | -2 / 1 / -1 |
| A1 | `fitblind_b481` | 1010 / 1014 / 891 | 7 / 2 / 3 | 0.426824 | -2 / -2 / -2 |
| A1 | `detail481` | 1009 / 1014 / 890 | 7 / 2 / 2 | 0.426796 | -2 / -2 / -1 |
| A1 | `held_c481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426944 | 0 / 0 / 0 |
| A1 | `open_c481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426940 | 0 / 0 / 0 |
| A1 | `static_c481` | 1008 / 1009 / 889 | 11 / 6 / 5 | 0.429238 | -2 / 0 / -2 |
| A1 | `blind_c481` | 1008 / 1013 / 890 | 4 / 2 / 2 | 0.426883 | -1 / -2 / -1 |
| A1 | `flip_c481` | 1006 / 1009 / 887 | 6 / 4 / 1 | 0.427620 | 0 / 2 / 1 |
| A1 | `reverse_c481` | 1005 / 1009 / 886 | 7 / 5 / 1 | 0.427590 | 0 / 2 / 1 |
| A1 | `roll_c481` | 1009 / 1010 / 888 | 15 / 7 / 5 | 0.429271 | -3 / -1 / -3 |
| A1 | `noverify_c481` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `cut_c481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426987 | 0 / 0 / 0 |
| A1 | `zero_c481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_c481` | 1009 / 1013 / 890 | 5 / 2 / 2 | 0.426907 | -1 / -2 / -1 |
| A1 | `skipfirst_c481` | 1009 / 1013 / 890 | 5 / 2 / 2 | 0.426915 | -1 / -2 / -1 |
| A1 | `pulse_c481` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.426917 | 0 / 0 / 0 |
| A1 | `nodir_c481` | 1010 / 1013 / 891 | 6 / 2 / 3 | 0.426871 | -2 / -2 / -2 |
| A1 | `fitopen_c481` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427015 | 0 / 0 / 0 |
| A1 | `fitstatic_c481` | 1010 / 1009 / 890 | 12 / 5 / 5 | 0.428141 | -3 / 1 / -2 |
| A1 | `fitblind_c481` | 1008 / 1013 / 890 | 2 / 1 / 1 | 0.426887 | 0 / -1 / 0 |
| A1 | `fitnodir_c481` | 1010 / 1013 / 891 | 6 / 2 / 3 | 0.426866 | -2 / -2 / -2 |
| A1 | `selective481` | 1010 / 1013 / 891 | 6 / 2 / 3 | 0.426872 | -2 / -2 / -2 |
| A1 | `held_a482` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427042 | 0 / 0 / 0 |
| A1 | `open_a482` | 1007 / 1012 / 889 | 1 / 1 / 0 | 0.427051 | 0 / 0 / 0 |
| A1 | `static_a482` | 1007 / 1007 / 887 | 10 / 6 / 3 | 0.429774 | -1 / 1 / -1 |
| A1 | `blind_a482` | 1007 / 1011 / 889 | 4 / 2 / 1 | 0.427372 | 0 / 0 / 0 |
| A1 | `flip_a482` | 1007 / 1010 / 888 | 5 / 3 / 1 | 0.427772 | -1 / 1 / 0 |
| A1 | `reverse_a482` | 1005 / 1009 / 884 | 10 / 7 / 1 | 0.427686 | 0 / 1 / 3 |
| A1 | `roll_a482` | 1004 / 1007 / 882 | 16 / 11 / 3 | 0.429739 | 0 / -1 / 0 |
| A1 | `noverify_a482` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `cut_a482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426962 | 0 / 0 / 0 |
| A1 | `zero_a482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_a482` | 1009 / 1013 / 891 | 4 / 1 / 2 | 0.427126 | -1 / -2 / -1 |
| A1 | `skipfirst_a482` | 1008 / 1012 / 890 | 5 / 2 / 2 | 0.427212 | -1 / -1 / -1 |
| A1 | `pulse_a482` | 1008 / 1013 / 890 | 2 / 1 / 1 | 0.426974 | 0 / -1 / 0 |
| A1 | `nodir_a482` | 1007 / 1013 / 890 | 6 / 2 / 2 | 0.427215 | 0 / -2 / -1 |
| A1 | `plain_a482` | 1008 / 1013 / 889 | 11 / 3 / 2 | 0.427038 | -1 / -2 / -1 |
| A1 | `common_a482` | 1008 / 1013 / 889 | 11 / 3 / 2 | 0.427010 | -1 / -2 / -1 |
| A1 | `against_a482` | 1008 / 1013 / 888 | 8 / 3 / 1 | 0.426744 | -1 / -2 / 0 |
| A1 | `offset_a482` | 1009 / 1012 / 891 | 7 / 2 / 3 | 0.427900 | -2 / -1 / -2 |
| A1 | `fitopen_a482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427124 | 0 / 0 / 0 |
| A1 | `fitstatic_a482` | 1004 / 1010 / 886 | 15 / 7 / 3 | 0.429104 | 2 / 0 / 2 |
| A1 | `fitblind_a482` | 1008 / 1012 / 890 | 5 / 2 / 2 | 0.427372 | -1 / -1 / -1 |
| A1 | `fitnodir_a482` | 1007 / 1013 / 890 | 6 / 2 / 2 | 0.427298 | 0 / -2 / -1 |
| A1 | `fitcommon_a482` | 1009 / 1014 / 890 | 7 / 2 / 2 | 0.426796 | -2 / -2 / -1 |
| A1 | `spread482` | 1008 / 1012 / 890 | 5 / 2 / 2 | 0.427242 | -1 / -1 / -1 |
| A1 | `held_b482` | 1008 / 1013 / 890 | 2 / 1 / 1 | 0.427046 | 0 / -1 / 0 |
| A1 | `open_b482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427114 | 0 / 0 / 0 |
| A1 | `static_b482` | 1007 / 1009 / 888 | 10 / 6 / 4 | 0.428857 | -1 / -1 / -2 |
| A1 | `blind_b482` | 1011 / 1011 / 892 | 4 / 0 / 2 | 0.427539 | -3 / -1 / -2 |
| A1 | `flip_b482` | 1009 / 1010 / 890 | 5 / 2 / 2 | 0.427804 | -2 / 1 / -1 |
| A1 | `reverse_b482` | 1006 / 1012 / 885 | 16 / 8 / 3 | 0.427612 | 0 / -1 / 2 |
| A1 | `roll_b482` | 1008 / 1011 / 887 | 15 / 8 / 5 | 0.429199 | -2 / -2 / -2 |
| A1 | `noverify_b482` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `cut_b482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426984 | 0 / 0 / 0 |
| A1 | `zero_b482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_b482` | 1009 / 1014 / 891 | 3 / 1 / 2 | 0.427054 | -1 / -2 / -1 |
| A1 | `skipfirst_b482` | 1008 / 1013 / 890 | 4 / 2 / 2 | 0.427170 | -1 / -2 / -1 |
| A1 | `pulse_b482` | 1008 / 1013 / 890 | 2 / 1 / 1 | 0.426988 | 0 / -1 / 0 |
| A1 | `nodir_b482` | 1009 / 1011 / 890 | 6 / 2 / 2 | 0.427354 | -2 / -1 / -1 |
| A1 | `plain_b482` | 1008 / 1013 / 889 | 11 / 3 / 2 | 0.427021 | -1 / -2 / -1 |
| A1 | `common_b482` | 1008 / 1013 / 889 | 11 / 3 / 2 | 0.426947 | -1 / -2 / -1 |
| A1 | `against_b482` | 1008 / 1013 / 889 | 9 / 3 / 2 | 0.426778 | -1 / -2 / -1 |
| A1 | `offset_b482` | 1009 / 1012 / 891 | 7 / 2 / 3 | 0.427825 | -2 / -1 / -2 |
| A1 | `opposite_b482` | 1005 / 1011 / 887 | 9 / 5 / 2 | 0.427569 | 2 / -1 / 2 |
| A1 | `rawrank_b482` | 1010 / 1011 / 890 | 7 / 2 / 2 | 0.427092 | -2 / -1 / -1 |
| A1 | `fitopen_b482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427140 | 0 / 0 / 0 |
| A1 | `fitstatic_b482` | 1006 / 1009 / 887 | 17 / 8 / 5 | 0.429881 | 0 / 0 / 0 |
| A1 | `fitblind_b482` | 1008 / 1012 / 890 | 5 / 2 / 2 | 0.427372 | -1 / -1 / -1 |
| A1 | `fitnodir_b482` | 1007 / 1013 / 890 | 6 / 2 / 2 | 0.427298 | 0 / -2 / -1 |
| A1 | `fitcommon_b482` | 1009 / 1014 / 890 | 7 / 2 / 2 | 0.426797 | -2 / -2 / -1 |
| A1 | `fitrawrank_b482` | 1008 / 1012 / 890 | 5 / 2 / 2 | 0.427135 | -1 / -1 / -1 |
| A1 | `ranking482` | 1008 / 1013 / 890 | 4 / 2 / 2 | 0.427159 | -1 / -2 / -1 |
| A1 | `held_c482` | 1007 / 1012 / 889 | 3 / 2 / 1 | 0.426701 | 0 / -1 / 0 |
| A1 | `open_c482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426928 | 0 / 0 / 0 |
| A1 | `static_c482` | 1007 / 1010 / 889 | 9 / 5 / 4 | 0.429218 | -1 / -1 / -2 |
| A1 | `blind_c482` | 1009 / 1012 / 890 | 3 / 1 / 1 | 0.427419 | -1 / -1 / 0 |
| A1 | `flip_c482` | 1007 / 1009 / 888 | 5 / 3 / 1 | 0.427794 | 0 / 2 / 1 |
| A1 | `reverse_c482` | 1002 / 1011 / 882 | 20 / 10 / 2 | 0.428750 | 3 / 0 / 4 |
| A1 | `roll_c482` | 1003 / 1006 / 880 | 18 / 13 / 3 | 0.435065 | 2 / 2 / 4 |
| A1 | `noverify_c482` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `cut_c482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426983 | 0 / 0 / 0 |
| A1 | `zero_c482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_c482` | 1009 / 1013 / 891 | 5 / 2 / 3 | 0.426379 | -2 / -2 / -2 |
| A1 | `skipfirst_c482` | 1010 / 1014 / 892 | 4 / 1 / 3 | 0.426177 | -2 / -2 / -2 |
| A1 | `pulse_c482` | 1007 / 1012 / 889 | 3 / 2 / 1 | 0.426836 | 0 / -1 / 0 |
| A1 | `nodir_c482` | 1007 / 1013 / 890 | 6 / 2 / 2 | 0.427093 | 0 / -2 / -1 |
| A1 | `plain_c482` | 1007 / 1014 / 889 | 10 / 3 / 2 | 0.426933 | 0 / -3 / -1 |
| A1 | `common_c482` | 1008 / 1013 / 889 | 11 / 3 / 2 | 0.426929 | -1 / -2 / -1 |
| A1 | `against_c482` | 1006 / 1012 / 888 | 9 / 4 / 2 | 0.426804 | 1 / -1 / 0 |
| A1 | `offset_c482` | 1009 / 1009 / 889 | 8 / 4 / 3 | 0.426903 | -2 / 1 / 0 |
| A1 | `opposite_c482` | 1005 / 1013 / 887 | 17 / 7 / 4 | 0.427511 | 2 / -3 / 2 |
| A1 | `rawrank_c482` | 1010 / 1012 / 890 | 10 / 3 / 3 | 0.426305 | -3 / -1 / -1 |
| A1 | `pooled_c482` | 1007 / 1010 / 889 | 5 / 3 / 2 | 0.426347 | -1 / 1 / -1 |
| A1 | `unit_c482` | 1004 / 1012 / 888 | 19 / 7 / 5 | 0.430767 | -1 / -1 / -3 |
| A1 | `centered_c482` | 1008 / 1012 / 890 | 5 / 2 / 2 | 0.427003 | -1 / -1 / -1 |
| A1 | `fitopen_c482` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426793 | 0 / 0 / 0 |
| A1 | `fitstatic_c482` | 1008 / 1008 / 888 | 15 / 7 / 5 | 0.431010 | -2 / 1 / -1 |
| A1 | `fitblind_c482` | 1008 / 1012 / 890 | 5 / 2 / 2 | 0.427372 | -1 / -1 / -1 |
| A1 | `fitnodir_c482` | 1007 / 1013 / 890 | 6 / 2 / 2 | 0.427298 | 0 / -2 / -1 |
| A1 | `fitcommon_c482` | 1009 / 1014 / 890 | 7 / 2 / 2 | 0.426797 | -2 / -2 / -1 |
| A1 | `fitrawrank_c482` | 1009 / 1012 / 891 | 6 / 2 / 3 | 0.426315 | -2 / -1 / -2 |
| A1 | `fitpooled_c482` | 1007 / 1011 / 889 | 3 / 2 / 1 | 0.426428 | 0 / 0 / 0 |
| A1 | `fitunit_c482` | 1007 / 1011 / 889 | 10 / 5 / 4 | 0.425927 | -2 / 0 / -2 |
| A1 | `absolute482` | 1009 / 1012 / 891 | 6 / 2 / 3 | 0.426153 | -2 / -1 / -2 |
| A1 | `held_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427060 | 0 / 0 / 0 |
| A1 | `open_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427058 | 0 / 0 / 0 |
| A1 | `static_a483` | 1009 / 1010 / 890 | 3 / 1 / 1 | 0.427261 | -2 / 1 / -1 |
| A1 | `blind_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427020 | 0 / 0 / 0 |
| A1 | `flip_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426887 | 0 / 0 / 0 |
| A1 | `reverse_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426887 | 0 / 0 / 0 |
| A1 | `roll_a483` | 1006 / 1011 / 888 | 2 / 2 / 0 | 0.427207 | 1 / 0 / 1 |
| A1 | `noverify_a483` | 998 / 1003 / 875 | 37 / 21 / 6 | 0.434748 | 6 / 4 / 10 |
| A1 | `cut_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427024 | 0 / 0 / 0 |
| A1 | `zero_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `pastonly_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427106 | 0 / 0 / 0 |
| A1 | `skipfirst_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427124 | 0 / 0 / 0 |
| A1 | `pulse_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427041 | 0 / 0 / 0 |
| A1 | `nodir_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427020 | 0 / 0 / 0 |
| A1 | `plain_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427038 | 0 / 0 / 0 |
| A1 | `opposite_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.426885 | 0 / 0 / 0 |
| A1 | `scoreonly_a483` | 1009 / 1011 / 891 | 6 / 2 / 3 | 0.426060 | -2 / 0 / -2 |
| A1 | `tagonly_a483` | 1009 / 1012 / 890 | 5 / 2 / 2 | 0.426833 | -1 / -1 / -1 |
| A1 | `tagcenter_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427139 | 0 / 0 / 0 |
| A1 | `scorecenter_a483` | 1008 / 1011 / 890 | 2 / 1 / 1 | 0.426967 | -1 / 0 / -1 |
| A1 | `raw_a483` | 1008 / 1011 / 890 | 2 / 1 / 1 | 0.426959 | -1 / 0 / -1 |
| A1 | `independent_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `constant_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `fitopen_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427021 | 0 / 0 / 0 |
| A1 | `fitscoreonly_a483` | 1008 / 1012 / 890 | 6 / 3 / 3 | 0.426261 | -1 / -1 / -1 |
| A1 | `fittagcenter_a483` | 1009 / 1012 / 890 | 1 / 0 / 0 | 0.426988 | -1 / 0 / 0 |
| A1 | `fitscorecenter_a483` | 1007 / 1011 / 889 | 3 / 2 / 1 | 0.427019 | 0 / 0 / 0 |
| A1 | `fitnodir_a483` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427014 | 0 / 0 / 0 |
| A1 | `switch_check` | 1008 / 1012 / 890 | 0 / 0 / 0 | 0.427151 | 0 / 0 / 0 |
| A1 | `repair_switch` | 1007 / 1017 / 892 | 22 / 6 / 8 | 0.423239 | -2 / -7 / -3 |
| A2 | `switch` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447871 | 0 / 0 / 0 |
| A2 | `adjust` | 1030 / 991 / 873 | 26 / 5 / 7 | 0.448619 | -7 / 3 / -3 |
| A2 | `single_gate` | 1028 / 991 / 872 | 24 / 5 / 6 | 0.448670 | -5 / 3 / -2 |
| A2 | `adapter` | 1019 / 998 / 863 | 70 / 25 / 17 | 0.458268 | 0 / -3 / 3 |
| A2 | `neutral` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448322 | -4 / 2 / -2 |
| A2 | `output_gate` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448365 | -3 / 3 / -1 |
| A2 | `full_neutral` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448395 | -4 / 2 / -2 |
| A2 | `full_gate` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448464 | -3 / 3 / -1 |
| A2 | `disabled` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448322 | -4 / 2 / -2 |
| A2 | `split_gate` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448408 | -3 / 3 / -1 |
| A2 | `mixture_neutral` | 1027 / 992 / 872 | 19 / 5 / 6 | 0.448322 | -5 / 2 / -3 |
| A2 | `mixture_gate` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448397 | -3 / 3 / -1 |
| A2 | `product_neutral` | 1027 / 992 / 872 | 19 / 5 / 6 | 0.448322 | -5 / 2 / -3 |
| A2 | `from_product` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448397 | -3 / 3 / -1 |
| A2 | `moment` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448415 | -4 / 2 / -2 |
| A2 | `once` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448323 | -4 / 2 / -2 |
| A2 | `pre_trust` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448408 | -3 / 3 / -1 |
| A2 | `local` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448628 | -4 / 2 / -2 |
| A2 | `common` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448323 | -4 / 2 / -2 |
| A2 | `reverse_trust` | 1026 / 993 / 872 | 19 / 5 / 6 | 0.448298 | -4 / 1 / -3 |
| A2 | `swap_trust` | 1025 / 992 / 870 | 17 / 5 / 4 | 0.448450 | -3 / 2 / -1 |
| A2 | `single_given` | 1029 / 990 / 872 | 25 / 5 / 6 | 0.448719 | -6 / 4 / -2 |
| A2 | `full_given` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448468 | -3 / 3 / -1 |
| A2 | `single_common` | 1030 / 991 / 873 | 26 / 5 / 7 | 0.448636 | -7 / 3 / -3 |
| A2 | `split_common` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448323 | -4 / 2 / -2 |
| A2 | `full_common` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448399 | -4 / 2 / -2 |
| A2 | `gained` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448591 | -4 / 2 / -2 |
| A2 | `online` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448829 | -4 / 2 / -2 |
| A2 | `low_common` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448827 | -4 / 2 / -2 |
| A2 | `centered` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448826 | -4 / 2 / -2 |
| A2 | `ordered` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448821 | -4 / 2 / -2 |
| A2 | `residual` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448824 | -4 / 2 / -2 |
| A2 | `before_fixed` | 1028 / 991 / 872 | 21 / 6 / 7 | 0.452430 | -6 / 2 / -3 |
| A2 | `before_soft` | 1028 / 991 / 872 | 21 / 6 / 7 | 0.450774 | -6 / 2 / -3 |
| A2 | `before_choice` | 1026 / 992 / 871 | 22 / 7 / 7 | 0.450029 | -4 / 2 / -2 |
| A2 | `past_median` | 1028 / 991 / 872 | 21 / 6 / 7 | 0.452313 | -6 / 2 / -3 |
| A2 | `past_quantile` | 1028 / 991 / 872 | 21 / 6 / 7 | 0.452338 | -6 / 2 / -3 |
| A2 | `past_choice` | 1025 / 990 / 869 | 20 / 7 / 5 | 0.450067 | -3 / 4 / 0 |
| A2 | `output_d` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448366 | -3 / 3 / -1 |
| A2 | `constant` | 1027 / 994 / 873 | 20 / 5 / 7 | 0.448207 | -5 / 0 / -4 |
| A2 | `single_constant` | 1030 / 991 / 873 | 26 / 5 / 7 | 0.448490 | -7 / 3 / -3 |
| A2 | `scaled` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448312 | -4 / 2 / -2 |
| A2 | `single_scaled` | 1030 / 991 / 873 | 26 / 5 / 7 | 0.448609 | -7 / 3 / -3 |
| A2 | `shadow` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448411 | -3 / 3 / -1 |
| A2 | `single_shadow` | 1028 / 991 / 872 | 24 / 5 / 6 | 0.448673 | -5 / 3 / -2 |
| A2 | `immediate` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448422 | -3 / 3 / -1 |
| A2 | `single_immediate` | 1028 / 991 / 872 | 24 / 5 / 6 | 0.448674 | -5 / 3 / -2 |
| A2 | `recent` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448393 | -3 / 3 / -1 |
| A2 | `priority` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448422 | -3 / 3 / -1 |
| A2 | `single_priority` | 1028 / 991 / 872 | 24 / 5 / 6 | 0.448674 | -5 / 3 / -2 |
| A2 | `older` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448388 | -4 / 2 / -2 |
| A2 | `single_older` | 1029 / 992 / 873 | 25 / 5 / 7 | 0.448652 | -6 / 2 / -3 |
| A2 | `mean_lag` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448408 | -3 / 3 / -1 |
| A2 | `single_mean_lag` | 1028 / 991 / 872 | 24 / 5 / 6 | 0.448670 | -5 / 3 / -2 |
| A2 | `hold_lag` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448380 | -3 / 3 / -1 |
| A2 | `single_hold_lag` | 1028 / 991 / 872 | 24 / 5 / 6 | 0.448632 | -5 / 3 / -2 |
| A2 | `independent_lag` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448408 | -3 / 3 / -1 |
| A2 | `single_independent_lag` | 1028 / 991 / 872 | 24 / 5 / 6 | 0.448670 | -5 / 3 / -2 |
| A2 | `updated` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448408 | -3 / 3 / -1 |
| A2 | `instant` | 1027 / 993 / 873 | 20 / 5 / 7 | 0.448382 | -5 / 1 / -4 |
| A2 | `locked` | 1027 / 992 / 872 | 19 / 5 / 6 | 0.448404 | -5 / 2 / -3 |
| A2 | `rho_only` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448322 | -4 / 2 / -2 |
| A2 | `first_only` | 1026 / 993 / 872 | 19 / 5 / 6 | 0.448387 | -4 / 1 / -3 |
| A2 | `no_first` | 1027 / 992 / 872 | 19 / 5 / 6 | 0.448331 | -5 / 2 / -3 |
| A2 | `inverse` | 1025 / 991 / 870 | 17 / 5 / 4 | 0.448235 | -3 / 3 / -1 |
| A2 | `mixed_start` | 1027 / 992 / 872 | 19 / 5 / 6 | 0.448331 | -5 / 2 / -3 |
| A2 | `signed466` | 1025 / 994 / 872 | 18 / 5 / 6 | 0.448371 | -3 / 0 / -3 |
| A2 | `free466` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448381 | -4 / 2 / -2 |
| A2 | `trust466` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448368 | -4 / 2 / -2 |
| A2 | `unweighted` | 1025 / 994 / 872 | 18 / 5 / 6 | 0.448381 | -3 / 0 / -3 |
| A2 | `current` | 1025 / 994 / 872 | 18 / 5 / 6 | 0.448380 | -3 / 0 / -3 |
| A2 | `expected` | 1025 / 993 / 871 | 17 / 5 / 5 | 0.448401 | -3 / 1 / -2 |
| A2 | `transfer` | 1025 / 993 / 871 | 17 / 5 / 5 | 0.448386 | -3 / 1 / -2 |
| A2 | `orthogonal` | 1025 / 993 / 871 | 17 / 5 / 5 | 0.448386 | -3 / 1 / -2 |
| A2 | `restricted` | 1025 / 993 / 871 | 17 / 5 / 5 | 0.448386 | -3 / 1 / -2 |
| A2 | `robust` | 1025 / 993 / 871 | 17 / 5 / 5 | 0.448386 | -3 / 1 / -2 |
| A2 | `parallel` | 1025 / 994 / 872 | 18 / 5 / 6 | 0.448380 | -3 / 0 / -3 |
| A2 | `restore_b` | 1027 / 992 / 872 | 19 / 5 / 6 | 0.448406 | -5 / 2 / -3 |
| A2 | `common_b` | 1026 / 992 / 871 | 18 / 5 / 5 | 0.448330 | -4 / 2 / -2 |
| A2 | `triplet` | 1027 / 992 / 872 | 19 / 5 / 6 | 0.448404 | -5 / 2 / -3 |
| A2 | `early_state` | 1030 / 994 / 875 | 23 / 5 / 9 | 0.448419 | -8 / 0 / -6 |
| A2 | `early_weight` | 1027 / 992 / 872 | 19 / 5 / 6 | 0.448404 | -5 / 2 / -3 |
| A2 | `early_alone` | 1029 / 994 / 874 | 22 / 5 / 8 | 0.448303 | -7 / 0 / -5 |
| A2 | `early_opposite` | 1028 / 993 / 873 | 21 / 5 / 7 | 0.448218 | -6 / 1 / -4 |
| A2 | `early_swap` | 1023 / 996 / 872 | 19 / 6 / 7 | 0.448240 | -1 / -2 / -3 |
| A2 | `early_project` | 1032 / 995 / 876 | 25 / 4 / 9 | 0.448570 | -8 / -2 / -6 |
| A2 | `early_once` | 1025 / 994 / 872 | 19 / 5 / 6 | 0.448296 | -3 / 0 / -3 |
| A2 | `early_exact` | 1030 / 991 / 873 | 26 / 5 / 7 | 0.448619 | -7 / 3 / -3 |
| A2 | `early_exact_head` | 1030 / 991 / 873 | 26 / 5 / 7 | 0.448666 | -7 / 3 / -3 |
| A2 | `always468` | 1032 / 995 / 876 | 25 / 4 / 9 | 0.448571 | -8 / -2 / -6 |
| A2 | `recent468` | 1032 / 994 / 876 | 23 / 4 / 9 | 0.448581 | -9 / 0 / -6 |
| A2 | `opposite468` | 1026 / 996 / 874 | 23 / 5 / 8 | 0.448234 | -4 / -2 / -5 |
| A2 | `score468` | 1031 / 995 / 875 | 21 / 4 / 8 | 0.448485 | -8 / -1 / -5 |
| A2 | `half468` | 1030 / 994 / 875 | 23 / 5 / 9 | 0.448417 | -8 / 0 / -6 |
| A2 | `anti468` | 1030 / 994 / 875 | 23 / 5 / 9 | 0.448416 | -8 / 0 / -6 |
| A2 | `early` | 1030 / 994 / 875 | 23 / 5 / 9 | 0.448419 | -8 / 0 / -6 |
| A2 | `stage_full` | 1029 / 990 / 871 | 36 / 9 / 9 | 0.448783 | -5 / 3 / -2 |
| A2 | `stage_first` | 1030 / 991 / 872 | 33 / 9 / 10 | 0.448437 | -8 / 2 / -3 |
| A2 | `stage_drop` | 1030 / 991 / 871 | 29 / 9 / 9 | 0.448594 | -8 / 3 / -2 |
| A2 | `stage_inverse` | 1022 / 995 / 870 | 30 / 11 / 10 | 0.448901 | -1 / 0 / -1 |
| A2 | `stage_wire` | 1034 / 991 / 874 | 38 / 8 / 11 | 0.448708 | -10 / -1 / -5 |
| A2 | `phase112` | 1022 / 994 / 868 | 16 / 8 / 5 | 0.448486 | 0 / 1 / 1 |
| A2 | `phase_a469` | 1034 / 991 / 874 | 38 / 8 / 11 | 0.448705 | -10 / -1 / -5 |
| A2 | `fold469` | 1034 / 991 / 874 | 38 / 8 / 11 | 0.448726 | -10 / -1 / -5 |
| A2 | `fold_first469` | 1029 / 992 / 872 | 32 / 9 / 10 | 0.448445 | -7 / 2 / -3 |
| A2 | `fold_drop469` | 1030 / 991 / 871 | 29 / 9 / 9 | 0.448596 | -8 / 3 / -2 |
| A2 | `fold_inverse469` | 1022 / 995 / 870 | 30 / 11 / 10 | 0.448885 | -1 / 0 / -1 |
| A2 | `answer_mean469` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448382 | -8 / -1 / -5 |
| A2 | `answer_odds469` | 1031 / 992 / 873 | 28 / 8 / 10 | 0.448242 | -7 / 0 / -4 |
| A2 | `static469` | 1025 / 995 / 871 | 23 / 9 / 9 | 0.448390 | -2 / -1 / -2 |
| A2 | `anti469` | 1025 / 995 / 871 | 23 / 9 / 9 | 0.448404 | -2 / -1 / -2 |
| A2 | `remove469` | 1022 / 991 / 866 | 18 / 9 / 4 | 0.448490 | 0 / 4 / 3 |
| A2 | `reflect469` | 1025 / 993 / 869 | 19 / 8 / 6 | 0.448554 | -3 / 2 / 0 |
| A2 | `adaptive_full469` | 1025 / 994 / 871 | 24 / 9 / 9 | 0.448345 | -3 / 1 / -2 |
| A2 | `stage` | 1025 / 995 / 871 | 23 / 9 / 9 | 0.448376 | -2 / -1 / -2 |
| A2 | `switch_drop` | 1023 / 990 / 866 | 19 / 9 / 4 | 0.448478 | -1 / 5 / 3 |
| A2 | `switch_inverse` | 1023 / 994 / 869 | 23 / 9 / 7 | 0.448574 | -1 / 1 / 0 |
| A2 | `switch_erase` | 1028 / 995 / 873 | 25 / 8 / 10 | 0.448476 | -5 / -1 / -4 |
| A2 | `switch_alternate` | 1026 / 997 / 871 | 21 / 8 / 8 | 0.448513 | -3 / -2 / -2 |
| A2 | `persist_a470` | 1027 / 997 / 873 | 23 / 8 / 10 | 0.448379 | -4 / -3 / -4 |
| A2 | `full_a470` | 1028 / 995 / 873 | 25 / 8 / 10 | 0.448360 | -5 / -1 / -4 |
| A2 | `revisit_b470` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448293 | -8 / -1 / -5 |
| A2 | `reset_half470` | 1027 / 997 / 873 | 23 / 8 / 10 | 0.448544 | -4 / -3 / -4 |
| A2 | `remove_b470` | 1023 / 990 / 866 | 19 / 9 / 4 | 0.448388 | -1 / 5 / 3 |
| A2 | `reflect_b470` | 1022 / 996 / 870 | 25 / 9 / 8 | 0.448539 | 0 / -1 / -1 |
| A2 | `compact_b470` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448303 | -8 / -1 / -5 |
| A2 | `full_b470` | 1028 / 994 / 873 | 26 / 8 / 10 | 0.448299 | -5 / 0 / -4 |
| A2 | `pooled_c470` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448326 | -8 / -1 / -5 |
| A2 | `reverse_c470` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448292 | -8 / -1 / -5 |
| A2 | `flat_c470` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448325 | -8 / -1 / -5 |
| A2 | `retain_c470` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448283 | -8 / -1 / -5 |
| A2 | `remove_c470` | 1023 / 990 / 866 | 19 / 9 / 4 | 0.448412 | -1 / 5 / 3 |
| A2 | `reflect_c470` | 1022 / 996 / 870 | 25 / 9 / 8 | 0.448570 | 0 / -1 / -1 |
| A2 | `ordered470` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448302 | -8 / -1 / -5 |
| A2 | `dense470` | 1028 / 994 / 873 | 26 / 8 / 10 | 0.448316 | -5 / 0 / -4 |
| A2 | `retain471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448307 | -8 / -1 / -5 |
| A2 | `remove471` | 1023 / 990 / 866 | 19 / 9 / 4 | 0.448436 | -1 / 5 / 3 |
| A2 | `reflect471` | 1022 / 996 / 870 | 25 / 9 / 8 | 0.448593 | 0 / -1 / -1 |
| A2 | `reverse471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448325 | -8 / -1 / -5 |
| A2 | `evidence471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448325 | -8 / -1 / -5 |
| A2 | `dense_a471` | 1028 / 994 / 873 | 26 / 8 / 10 | 0.448338 | -5 / 0 / -4 |
| A2 | `flat_b471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448319 | -8 / -1 / -5 |
| A2 | `opposite_b471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448319 | -8 / -1 / -5 |
| A2 | `null_b471` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448343 | -6 / -1 / -4 |
| A2 | `null_flat471` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448343 | -6 / -1 / -4 |
| A2 | `mean_b471` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448344 | -6 / -1 / -4 |
| A2 | `mean_flat471` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448344 | -6 / -1 / -4 |
| A2 | `invert_b471` | 1031 / 994 / 874 | 28 / 8 / 11 | 0.448367 | -7 / -2 / -5 |
| A2 | `own_b471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448318 | -8 / -1 / -5 |
| A2 | `own_flat471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448318 | -8 / -1 / -5 |
| A2 | `own_null471` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448343 | -6 / -1 / -4 |
| A2 | `own_null_flat471` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448343 | -6 / -1 / -4 |
| A2 | `common_b471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448319 | -8 / -1 / -5 |
| A2 | `reverse_cell471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448321 | -8 / -1 / -5 |
| A2 | `all_cell471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448340 | -8 / -1 / -5 |
| A2 | `none_cell471` | 1031 / 994 / 874 | 28 / 8 / 11 | 0.448333 | -7 / -2 / -5 |
| A2 | `null_cell471` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448343 | -6 / -1 / -4 |
| A2 | `mean_cell471` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448344 | -6 / -1 / -4 |
| A2 | `invert_cell471` | 1031 / 994 / 874 | 28 / 8 / 11 | 0.448376 | -7 / -2 / -5 |
| A2 | `cells_c471` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448318 | -8 / -1 / -5 |
| A2 | `fixed472` | 1031 / 994 / 874 | 28 / 8 / 11 | 0.448341 | -7 / -2 / -5 |
| A2 | `reverse472` | 1031 / 994 / 874 | 28 / 8 / 11 | 0.448341 | -7 / -2 / -5 |
| A2 | `always472` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448329 | -8 / -1 / -5 |
| A2 | `ignore472` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448343 | -6 / -1 / -4 |
| A2 | `mean472` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448346 | -6 / -1 / -4 |
| A2 | `null472` | 1030 / 993 / 873 | 27 / 8 / 10 | 0.448343 | -6 / -1 / -4 |
| A2 | `inverse472` | 1030 / 994 / 873 | 27 / 8 / 10 | 0.448368 | -6 / -2 / -4 |
| A2 | `carry472` | 1031 / 994 / 874 | 28 / 8 / 11 | 0.448316 | -7 / -2 / -5 |
| A2 | `output472` | 1032 / 993 / 874 | 29 / 8 / 11 | 0.448322 | -8 / -1 / -5 |
| A2 | `forecast_a472` | 1031 / 994 / 874 | 28 / 8 / 11 | 0.448340 | -7 / -2 / -5 |
| A2 | `remember_b472` | 1026 / 997 / 871 | 14 / 6 / 6 | 0.448451 | -3 / -2 / -2 |
| A2 | `walk_b472` | 1024 / 997 / 871 | 2 / 1 / 1 | 0.448434 | -1 / 0 / -1 |
| A2 | `locked_b472` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447694 | -1 / -1 / -1 |
| A2 | `equal_b472` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447811 | 0 / 0 / 0 |
| A2 | `opposite_b472` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447719 | 0 / 0 / 0 |
| A2 | `scrub_b472` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447317 | 0 / 0 / 0 |
| A2 | `uniform_b472` | 1023 / 997 / 871 | 1 / 0 / 0 | 0.447491 | 0 / 0 / 0 |
| A2 | `out_b472` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447748 | -1 / -1 / -1 |
| A2 | `phase_b472` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447786 | 0 / 0 / 0 |
| A2 | `fixed_c472` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447811 | 0 / 0 / 0 |
| A2 | `reverse_c472` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447837 | 0 / 0 / 0 |
| A2 | `remember_c472` | 1026 / 997 / 871 | 14 / 6 / 6 | 0.448451 | -3 / -2 / -2 |
| A2 | `walk_c472` | 1024 / 997 / 871 | 2 / 1 / 1 | 0.448434 | -1 / 0 / -1 |
| A2 | `scrub_c472` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447692 | 0 / 0 / 0 |
| A2 | `uniform_c472` | 1025 / 997 / 872 | 1 / 0 / 1 | 0.447216 | -1 / 0 / -1 |
| A2 | `terminal_c472` | 1027 / 999 / 876 | 7 / 0 / 5 | 0.447505 | -4 / -3 / -5 |
| A2 | `out_c472` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447734 | 0 / 0 / 0 |
| A2 | `merge472` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447818 | 0 / 0 / 0 |
| A2 | `fixed_a473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447810 | 0 / 0 / 0 |
| A2 | `reverse_a473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447835 | 0 / 0 / 0 |
| A2 | `remember_a473` | 1026 / 997 / 871 | 14 / 6 / 6 | 0.448448 | -3 / -2 / -2 |
| A2 | `walk_a473` | 1024 / 997 / 871 | 2 / 1 / 1 | 0.448434 | -1 / 0 / -1 |
| A2 | `static_a473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447692 | 0 / 0 / 0 |
| A2 | `terminal_a473` | 1027 / 999 / 876 | 7 / 0 / 5 | 0.447505 | -4 / -3 / -5 |
| A2 | `output_a473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447733 | 0 / 0 / 0 |
| A2 | `conditional473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `frozen_b473` | 1021 / 991 / 866 | 67 / 23 / 18 | 0.459583 | 0 / 2 / 1 |
| A2 | `reverse_b473` | 1017 / 982 / 855 | 84 / 37 / 21 | 0.468687 | 3 / 11 / 10 |
| A2 | `recent_b473` | 1019 / 990 / 865 | 64 / 22 / 16 | 0.459381 | 2 / 3 / 2 |
| A2 | `permuted_b473` | 1027 / 990 / 869 | 74 / 25 / 23 | 0.456042 | -5 / 3 / 0 |
| A2 | `static_b473` | 1025 / 993 / 868 | 59 / 19 / 16 | 0.454421 | -4 / 0 / -1 |
| A2 | `output_b473` | 1019 / 991 / 866 | 63 / 21 / 16 | 0.458645 | 2 / 2 / 1 |
| A2 | `edge473` | 1018 / 989 / 864 | 60 / 21 / 14 | 0.458589 | 3 / 4 / 3 |
| A2 | `frozen_c473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `negative_c473` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.448019 | 0 / 0 / 0 |
| A2 | `last_c473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447760 | 0 / 0 / 0 |
| A2 | `scramble_c473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447683 | 0 / 0 / 0 |
| A2 | `swap_c473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447679 | 0 / 0 / 0 |
| A2 | `mean_c473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447694 | 0 / 0 / 0 |
| A2 | `output_c473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447812 | 0 / 0 / 0 |
| A2 | `shared_c473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447538 | 0 / 0 / 0 |
| A2 | `transfer473` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447627 | 0 / 0 / 0 |
| A2 | `zero_a474` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_a474` | 1021 / 995 / 868 | 15 / 7 / 4 | 0.450652 | 1 / 0 / 2 |
| A2 | `no_check_a474` | 1026 / 1003 / 877 | 16 / 2 / 8 | 0.447829 | -4 / -7 / -7 |
| A2 | `erase_a474` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `start_a474` | 1027 / 1004 / 878 | 17 / 2 / 9 | 0.447986 | -5 / -8 / -8 |
| A2 | `static_a474` | 1024 / 1004 / 876 | 20 / 4 / 9 | 0.449299 | -2 / -8 / -6 |
| A2 | `output_a474` | 1026 / 1003 / 877 | 16 / 2 / 8 | 0.447794 | -4 / -7 / -7 |
| A2 | `past474` | 1026 / 1003 / 877 | 16 / 2 / 8 | 0.447805 | -4 / -7 / -7 |
| A2 | `zero_b474` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_b474` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.448633 | 0 / 0 / 0 |
| A2 | `no_check_b474` | 1025 / 1000 / 873 | 4 / 1 / 3 | 0.447193 | -2 / -3 / -3 |
| A2 | `erase_b474` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `start_b474` | 1019 / 1002 / 868 | 45 / 17 / 14 | 0.452746 | 0 / -7 / 0 |
| A2 | `unlimited_b474` | 1020 / 1002 / 868 | 39 / 15 / 12 | 0.451887 | -1 / -7 / 0 |
| A2 | `output_b474` | 1026 / 1000 / 874 | 3 / 0 / 3 | 0.447204 | -2 / -3 / -3 |
| A2 | `record0_b474` | 1026 / 1000 / 874 | 3 / 0 / 3 | 0.447164 | -2 / -3 / -3 |
| A2 | `record1_b474` | 1025 / 1000 / 873 | 4 / 1 / 3 | 0.447175 | -2 / -3 / -3 |
| A2 | `record2_b474` | 1026 / 1000 / 874 | 3 / 0 / 3 | 0.447202 | -2 / -3 / -3 |
| A2 | `record3_b474` | 1026 / 1000 / 874 | 3 / 0 / 3 | 0.447317 | -2 / -3 / -3 |
| A2 | `single474` | 1025 / 1000 / 873 | 4 / 1 / 3 | 0.447195 | -2 / -3 / -3 |
| A2 | `still_c474` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `inverse_c474` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447725 | 0 / 0 / 0 |
| A2 | `erase_c474` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `start_c474` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447857 | 0 / 0 / 0 |
| A2 | `no_check_c474` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447885 | 0 / 0 / 0 |
| A2 | `short_c474` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447882 | 0 / 0 / 0 |
| A2 | `phase_c474` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447827 | 0 / 0 / 0 |
| A2 | `output_c474` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447799 | 0 / 0 / 0 |
| A2 | `initial_c474` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447845 | 0 / 0 / 0 |
| A2 | `shared_c474` | 1028 / 993 / 870 | 6 / 2 / 1 | 0.446667 | -4 / 2 / 0 |
| A2 | `speed474` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447885 | 0 / 0 / 0 |
| A2 | `zero_a475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_a475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447821 | 0 / 0 / 0 |
| A2 | `rotate_a475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447820 | 0 / 0 / 0 |
| A2 | `cut_a475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447808 | 0 / 0 / 0 |
| A2 | `output_a475` | 1023 / 998 / 871 | 1 / 0 / 0 | 0.447917 | 0 / -1 / 0 |
| A2 | `refit_a475` | 1023 / 998 / 871 | 1 / 0 / 0 | 0.447809 | 0 / -1 / 0 |
| A2 | `one475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447813 | 0 / 0 / 0 |
| A2 | `zero_b475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_b475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447601 | 0 / 0 / 0 |
| A2 | `rotate_b475` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447811 | 0 / 0 / 0 |
| A2 | `cut_b475` | 1023 / 996 / 870 | 1 / 1 / 0 | 0.447877 | 0 / 0 / 0 |
| A2 | `output_b475` | 1022 / 996 / 869 | 2 / 2 / 0 | 0.447668 | 1 / 0 / 1 |
| A2 | `refit_b475` | 1024 / 999 / 872 | 4 / 1 / 2 | 0.447412 | -1 / -2 / -1 |
| A2 | `fixed_b475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447858 | 0 / 0 / 0 |
| A2 | `locked_b475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447797 | 0 / 0 / 0 |
| A2 | `plane475` | 1022 / 996 / 869 | 2 / 2 / 0 | 0.448101 | 1 / 0 / 1 |
| A2 | `zero_c475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_c475` | 1020 / 996 / 866 | 6 / 5 / 0 | 0.450244 | 2 / 0 / 4 |
| A2 | `rotate_c475` | 1026 / 993 / 871 | 5 / 1 / 1 | 0.449024 | -3 / 3 / -1 |
| A2 | `cut_c475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447609 | 0 / 0 / 0 |
| A2 | `output_c475` | 1025 / 999 / 873 | 6 / 2 / 4 | 0.447746 | -1 / -2 / -2 |
| A2 | `refit_c475` | 1025 / 998 / 872 | 5 / 2 / 3 | 0.448221 | -1 / -1 / -1 |
| A2 | `plain_c475` | 1026 / 999 / 873 | 2 / 0 / 2 | 0.447129 | -2 / -2 / -2 |
| A2 | `learn_c475` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447820 | 0 / 0 / 0 |
| A2 | `euclid_c475` | 1026 / 999 / 874 | 5 / 1 / 4 | 0.446725 | -2 / -2 / -3 |
| A2 | `local475` | 1026 / 1000 / 874 | 3 / 0 / 3 | 0.446416 | -2 / -3 / -3 |
| A2 | `skip_a475` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `n_a476` | 1020 / 994 / 865 | 10 / 7 / 1 | 0.453882 | 2 / 2 / 4 |
| A2 | `h_a476` | 1027 / 999 / 876 | 5 / 0 / 5 | 0.447879 | -3 / -2 / -5 |
| A2 | `uniform_a476` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.449098 | 0 / 0 / 1 |
| A2 | `nov_a476` | 1021 / 994 / 866 | 9 / 6 / 1 | 0.451848 | 1 / 2 / 3 |
| A2 | `non_a476` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447744 | 0 / 0 / 0 |
| A2 | `noh_a476` | 1022 / 996 / 868 | 3 / 3 / 0 | 0.450172 | 0 / 0 / 1 |
| A2 | `reverse_a476` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.449084 | 0 / 0 / 1 |
| A2 | `cut_a476` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.447743 | 0 / 0 / 1 |
| A2 | `late_a476` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.449706 | 0 / 0 / 1 |
| A2 | `output_a476` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.449495 | 0 / 0 / 1 |
| A2 | `update_a476` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.449800 | 0 / 0 / 1 |
| A2 | `refit_a476` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.449516 | 0 / 0 / 1 |
| A2 | `fork476` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.449790 | 0 / 0 / 1 |
| A2 | `n_b476` | 1020 / 994 / 865 | 10 / 7 / 1 | 0.453882 | 2 / 2 / 4 |
| A2 | `h_b476` | 1027 / 999 / 876 | 5 / 0 / 5 | 0.447879 | -3 / -2 / -5 |
| A2 | `uniform_b476` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.449098 | 0 / 0 / 1 |
| A2 | `nov_b476` | 1021 / 994 / 866 | 9 / 6 / 1 | 0.452661 | 1 / 2 / 3 |
| A2 | `non_b476` | 1025 / 997 / 872 | 1 / 0 / 1 | 0.447738 | -1 / 0 / -1 |
| A2 | `noh_b476` | 1019 / 994 / 864 | 7 / 7 / 0 | 0.451865 | 3 / 2 / 5 |
| A2 | `reverse_b476` | 1021 / 995 / 867 | 4 / 4 / 0 | 0.451053 | 1 / 1 / 2 |
| A2 | `cut_b476` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.447889 | 0 / 0 / 1 |
| A2 | `late_b476` | 1020 / 994 / 865 | 6 / 6 / 0 | 0.451148 | 2 / 2 / 4 |
| A2 | `output_b476` | 1021 / 994 / 866 | 5 / 5 / 0 | 0.450939 | 1 / 2 / 3 |
| A2 | `update_b476` | 1021 / 994 / 866 | 5 / 5 / 0 | 0.451258 | 1 / 2 / 3 |
| A2 | `refit_b476` | 1020 / 994 / 865 | 6 / 6 / 0 | 0.451093 | 2 / 2 / 4 |
| A2 | `d_b476` | 1022 / 994 / 867 | 10 / 6 / 2 | 0.453326 | 0 / 2 / 2 |
| A2 | `four_b476` | 1020 / 994 / 865 | 6 / 6 / 0 | 0.451552 | 2 / 2 / 4 |
| A2 | `minus_b476` | 1022 / 994 / 867 | 4 / 4 / 0 | 0.450844 | 1 / 2 / 3 |
| A2 | `additive_b476` | 1022 / 994 / 867 | 4 / 4 / 0 | 0.451113 | 1 / 2 / 3 |
| A2 | `learn_b476` | 1022 / 994 / 867 | 4 / 4 / 0 | 0.450778 | 1 / 2 / 3 |
| A2 | `quad476` | 1021 / 994 / 866 | 5 / 5 / 0 | 0.451248 | 1 / 2 / 3 |
| A2 | `n_c476` | 1020 / 994 / 865 | 10 / 7 / 1 | 0.453882 | 2 / 2 / 4 |
| A2 | `h_c476` | 1027 / 999 / 876 | 5 / 0 / 5 | 0.447879 | -3 / -2 / -5 |
| A2 | `swap_c476` | 1025 / 999 / 874 | 3 / 0 / 3 | 0.447643 | -1 / -2 / -3 |
| A2 | `noverify_c476` | 1022 / 996 / 868 | 3 / 3 / 0 | 0.448783 | 1 / 0 / 2 |
| A2 | `noobs_c476` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.448247 | 0 / 0 / 0 |
| A2 | `reverse_c476` | 1024 / 998 / 871 | 12 / 5 / 5 | 0.449085 | -2 / -2 / -2 |
| A2 | `cut_c476` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.448286 | 0 / 0 / 0 |
| A2 | `held_c476` | 1022 / 997 / 869 | 2 / 2 / 0 | 0.449361 | 1 / 0 / 1 |
| A2 | `raw_c476` | 1023 / 1000 / 870 | 9 / 4 / 3 | 0.447548 | 0 / -3 / 0 |
| A2 | `fitnoverify_c476` | 1022 / 996 / 868 | 3 / 3 / 0 | 0.448942 | 1 / 0 / 2 |
| A2 | `fitnoobs_c476` | 1024 / 997 / 871 | 2 / 1 / 1 | 0.448225 | -1 / 0 / -1 |
| A2 | `fitheld_c476` | 1022 / 997 / 869 | 2 / 2 / 0 | 0.448700 | 1 / 0 / 1 |
| A2 | `fitraw_c476` | 1024 / 1001 / 872 | 5 / 1 / 2 | 0.447287 | -1 / -4 / -2 |
| A2 | `signed476` | 1022 / 997 / 869 | 2 / 2 / 0 | 0.448914 | 1 / 0 / 1 |
| A2 | `held_a477` | 1023 / 999 / 870 | 9 / 4 / 3 | 0.450883 | 0 / -3 / 0 |
| A2 | `omit_a477` | 1023 / 998 / 871 | 6 / 3 / 3 | 0.450445 | 0 / -2 / -1 |
| A2 | `prior_a477` | 1023 / 996 / 869 | 4 / 3 / 1 | 0.450368 | 0 / 0 / 1 |
| A2 | `only_a477` | 1025 / 997 / 871 | 2 / 1 / 1 | 0.450655 | -1 / -1 / -1 |
| A2 | `roll_a477` | 1024 / 998 / 872 | 5 / 2 / 3 | 0.450783 | -1 / -2 / -2 |
| A2 | `double_a477` | 1025 / 999 / 873 | 4 / 1 / 3 | 0.447537 | -2 / -2 / -3 |
| A2 | `reverse_a477` | 1024 / 996 / 869 | 6 / 3 / 1 | 0.447950 | -1 / 0 / 1 |
| A2 | `cut_a477` | 1023 / 996 / 869 | 4 / 3 / 1 | 0.449017 | 0 / 0 / 1 |
| A2 | `zero_a477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitheld_a477` | 1025 / 998 / 872 | 3 / 1 / 2 | 0.449177 | -2 / -1 / -2 |
| A2 | `fitomit_a477` | 1023 / 998 / 871 | 6 / 3 / 3 | 0.450590 | 0 / -2 / -1 |
| A2 | `fitprior_a477` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.448617 | 0 / 0 / 1 |
| A2 | `fitonly_a477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.448730 | 0 / 0 / 0 |
| A2 | `source477` | 1023 / 997 / 869 | 5 / 3 / 1 | 0.450993 | 0 / -1 / 1 |
| A2 | `held_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447833 | 0 / 0 / 0 |
| A2 | `free_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447833 | 0 / 0 / 0 |
| A2 | `prior_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447823 | 0 / 0 / 0 |
| A2 | `fixed_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447831 | 0 / 0 / 0 |
| A2 | `roll_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447813 | 0 / 0 / 0 |
| A2 | `mass_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `reverse_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447804 | 0 / 0 / 0 |
| A2 | `cut_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447820 | 0 / 0 / 0 |
| A2 | `zero_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitheld_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447828 | 0 / 0 / 0 |
| A2 | `fitfree_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `fitprior_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447821 | 0 / 0 / 0 |
| A2 | `fitfixed_b477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447830 | 0 / 0 / 0 |
| A2 | `bind477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447829 | 0 / 0 / 0 |
| A2 | `held_c477` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447947 | 0 / 0 / 0 |
| A2 | `shared_c477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447855 | 0 / 0 / 0 |
| A2 | `prior_c477` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447826 | 0 / 0 / 0 |
| A2 | `noverify_c477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447814 | 0 / 0 / 0 |
| A2 | `both_c477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447826 | 0 / 0 / 0 |
| A2 | `roll_c477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447798 | 0 / 0 / 0 |
| A2 | `reverse_c477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447798 | 0 / 0 / 0 |
| A2 | `cut_c477` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `zero_c477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitheld_c477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447758 | 0 / 0 / 0 |
| A2 | `fitshared_c477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447813 | 0 / 0 / 0 |
| A2 | `fitprior_c477` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447820 | 0 / 0 / 0 |
| A2 | `fitnoverify_c477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447863 | 0 / 0 / 0 |
| A2 | `fitboth_c477` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `latent477` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447866 | 0 / 0 / 0 |
| A2 | `held_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `open_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `shared_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `last_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `freeze_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `roll_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `noverify_a478` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `zero_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitopen_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitlast_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitshared_a478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `coupled478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `held_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `open_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `shared_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `last_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `freeze_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `roll_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `noverify_b478` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `zero_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitopen_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitlast_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitshared_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `plain_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `scaled_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fixed_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447820 | 0 / 0 / 0 |
| A2 | `fitplain_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitscaled_b478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `contrast478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `held_c478` | 1028 / 998 / 874 | 7 / 0 / 3 | 0.447416 | -5 / -2 / -3 |
| A2 | `open_c478` | 1027 / 996 / 872 | 5 / 0 / 1 | 0.447944 | -4 / 0 / -1 |
| A2 | `shared_c478` | 1026 / 997 / 872 | 4 / 0 / 1 | 0.447911 | -3 / -1 / -1 |
| A2 | `last_c478` | 1028 / 998 / 874 | 8 / 0 / 3 | 0.447257 | -4 / -2 / -3 |
| A2 | `freeze_c478` | 1026 / 998 / 874 | 5 / 0 / 3 | 0.447536 | -2 / -2 / -3 |
| A2 | `reverse_c478` | 1024 / 1000 / 874 | 5 / 0 / 3 | 0.448107 | -2 / -3 / -3 |
| A2 | `roll_c478` | 1025 / 996 / 872 | 3 / 0 / 1 | 0.448645 | -1 / 0 / -1 |
| A2 | `noverify_c478` | 1014 / 989 / 856 | 40 / 19 / 4 | 0.458885 | 5 / 6 / 11 |
| A2 | `cut_c478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447588 | 0 / 0 / 0 |
| A2 | `zero_c478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitopen_c478` | 1026 / 997 / 872 | 4 / 0 / 1 | 0.447703 | -3 / -1 / -1 |
| A2 | `fitlast_c478` | 1028 / 998 / 874 | 8 / 0 / 3 | 0.447297 | -4 / -2 / -3 |
| A2 | `fitshared_c478` | 1027 / 997 / 873 | 5 / 0 / 2 | 0.447856 | -3 / -1 / -2 |
| A2 | `center_c478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447837 | 0 / 0 / 0 |
| A2 | `tied_c478` | 1028 / 998 / 874 | 8 / 0 / 3 | 0.447382 | -4 / -2 / -3 |
| A2 | `swap_c478` | 1027 / 994 / 871 | 3 / 0 / 0 | 0.448001 | -3 / 2 / 0 |
| A2 | `fitcenter_c478` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fittied_c478` | 1028 / 998 / 874 | 8 / 0 / 3 | 0.447421 | -4 / -2 / -3 |
| A2 | `split478` | 1028 / 998 / 874 | 8 / 0 / 3 | 0.447323 | -4 / -2 / -3 |
| A2 | `held_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `open_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `shared_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447818 | 0 / 0 / 0 |
| A2 | `last_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `freeze_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `roll_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `noverify_a479` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `zero_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `wide_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447819 | 0 / 0 / 0 |
| A2 | `trust_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitopen_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitlast_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitshared_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447781 | 0 / 0 / 0 |
| A2 | `fitwide_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447727 | 0 / 0 / 0 |
| A2 | `fittrust_a479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `motion479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `held_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `open_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `shared_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `last_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `freeze_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `roll_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `noverify_b479` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `zero_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `wide_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `trust_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitopen_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitlast_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitshared_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447763 | 0 / 0 / 0 |
| A2 | `fitwide_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fittrust_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `bare_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `duration_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitbare_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitduration_b479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `compact479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `held_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `open_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `shared_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `last_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `freeze_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `roll_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `noverify_c479` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `zero_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `wide_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `trust_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitopen_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitlast_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitshared_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447779 | 0 / 0 / 0 |
| A2 | `fitwide_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `fittrust_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `source_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `unlink_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `prior_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitunlink_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitprior_c479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `arrival479` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `held_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `open_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `half_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `swap_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `recent_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `own_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `shared_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `last_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `freeze_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `roll_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `noverify_a480` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `zero_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `fitopen_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fithalf_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `fitswap_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `fitrecent_a480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `sharing480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `held_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `open_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `half_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `swap_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `recent_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `own_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `shared_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `last_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `freeze_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `roll_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `noverify_b480` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `zero_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `fitopen_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fithalf_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `fitswap_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `fitrecent_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `pool_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `rotate_b480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `separate480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `held_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `open_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `half_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `swap_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `recent_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `own_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `shared_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447816 | 0 / 0 / 0 |
| A2 | `last_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `freeze_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `reverse_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `roll_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `noverify_c480` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `zero_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitopen_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fithalf_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitswap_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitrecent_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitneutral_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `aligned_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `neutral_c480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `opposed480` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `held_a481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447668 | -1 / -1 / -1 |
| A2 | `open_a481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447749 | -1 / -1 / -1 |
| A2 | `static_a481` | 1024 / 998 / 872 | 3 / 1 / 2 | 0.448447 | -1 / -2 / -2 |
| A2 | `blind_a481` | 1022 / 996 / 868 | 5 / 3 / 0 | 0.449560 | 1 / 0 / 2 |
| A2 | `flip_a481` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.448287 | 0 / 0 / 1 |
| A2 | `reverse_a481` | 1022 / 996 / 868 | 3 / 3 / 0 | 0.448687 | 1 / 0 / 2 |
| A2 | `roll_a481` | 1022 / 996 / 869 | 4 / 3 / 1 | 0.450473 | 1 / 0 / 1 |
| A2 | `noverify_a481` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_a481` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447805 | 0 / 0 / 0 |
| A2 | `zero_a481` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_a481` | 1025 / 999 / 873 | 2 / 0 / 2 | 0.447332 | -1 / -2 / -2 |
| A2 | `skipfirst_a481` | 1025 / 999 / 873 | 2 / 0 / 2 | 0.447375 | -1 / -2 / -2 |
| A2 | `pulse_a481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447667 | -1 / -1 / -1 |
| A2 | `fitopen_a481` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447751 | 0 / 0 / 0 |
| A2 | `fitstatic_a481` | 1024 / 998 / 872 | 3 / 1 / 2 | 0.447844 | -1 / -2 / -2 |
| A2 | `fitblind_a481` | 1025 / 999 / 873 | 2 / 0 / 2 | 0.447370 | -1 / -2 / -2 |
| A2 | `provenance481` | 1025 / 999 / 873 | 2 / 0 / 2 | 0.447235 | -1 / -2 / -2 |
| A2 | `held_b481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447795 | -1 / -1 / -1 |
| A2 | `open_b481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447828 | -1 / -1 / -1 |
| A2 | `static_b481` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.449320 | -1 / -1 / -1 |
| A2 | `blind_b481` | 1022 / 996 / 868 | 3 / 3 / 0 | 0.448823 | 1 / 0 / 2 |
| A2 | `flip_b481` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.448077 | 0 / 0 / 1 |
| A2 | `reverse_b481` | 1022 / 996 / 868 | 3 / 3 / 0 | 0.448330 | 1 / 0 / 2 |
| A2 | `roll_b481` | 1022 / 998 / 871 | 7 / 3 / 3 | 0.449825 | 1 / -2 / -1 |
| A2 | `noverify_b481` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_b481` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447818 | 0 / 0 / 0 |
| A2 | `zero_b481` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_b481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447635 | -1 / -1 / -1 |
| A2 | `skipfirst_b481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447667 | -1 / -1 / -1 |
| A2 | `pulse_b481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447799 | -1 / -1 / -1 |
| A2 | `fitopen_b481` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447801 | 0 / 0 / 0 |
| A2 | `fitstatic_b481` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.448537 | -1 / -1 / -1 |
| A2 | `fitblind_b481` | 1024 / 997 / 871 | 2 / 1 / 1 | 0.447670 | -1 / -1 / -1 |
| A2 | `detail481` | 1024 / 997 / 871 | 2 / 1 / 1 | 0.447622 | -1 / -1 / -1 |
| A2 | `held_c481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447721 | -1 / -1 / -1 |
| A2 | `open_c481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447725 | -1 / -1 / -1 |
| A2 | `static_c481` | 1025 / 996 / 871 | 4 / 2 / 2 | 0.447949 | -1 / 0 / -1 |
| A2 | `blind_c481` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447532 | -2 / -1 / -2 |
| A2 | `flip_c481` | 1022 / 995 / 867 | 6 / 5 / 1 | 0.449093 | 0 / 1 / 2 |
| A2 | `reverse_c481` | 1022 / 997 / 868 | 5 / 4 / 1 | 0.448651 | 1 / -1 / 2 |
| A2 | `roll_c481` | 1024 / 998 / 872 | 7 / 2 / 3 | 0.450061 | -1 / -2 / -2 |
| A2 | `noverify_c481` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_c481` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447806 | 0 / 0 / 0 |
| A2 | `zero_c481` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_c481` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447501 | -2 / -1 / -2 |
| A2 | `skipfirst_c481` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447516 | -2 / -1 / -2 |
| A2 | `pulse_c481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447722 | -1 / -1 / -1 |
| A2 | `nodir_c481` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447462 | -2 / -1 / -2 |
| A2 | `fitopen_c481` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447724 | -1 / -1 / -1 |
| A2 | `fitstatic_c481` | 1025 / 996 / 871 | 4 / 2 / 2 | 0.447985 | -1 / 0 / -1 |
| A2 | `fitblind_c481` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447441 | -2 / -1 / -2 |
| A2 | `fitnodir_c481` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447465 | -2 / -1 / -2 |
| A2 | `selective481` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447459 | -2 / -1 / -2 |
| A2 | `held_a482` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447736 | -1 / -1 / -1 |
| A2 | `open_a482` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447732 | -1 / -1 / -1 |
| A2 | `static_a482` | 1025 / 996 / 871 | 4 / 2 / 2 | 0.448272 | -1 / 0 / -1 |
| A2 | `blind_a482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447554 | -2 / -1 / -2 |
| A2 | `flip_a482` | 1022 / 996 / 867 | 6 / 5 / 1 | 0.449556 | 1 / 0 / 3 |
| A2 | `reverse_a482` | 1022 / 997 / 868 | 5 / 4 / 1 | 0.448501 | 1 / -1 / 2 |
| A2 | `roll_a482` | 1026 / 996 / 872 | 7 / 2 / 3 | 0.448142 | -2 / -1 / -2 |
| A2 | `noverify_a482` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_a482` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447800 | 0 / 0 / 0 |
| A2 | `zero_a482` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_a482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447674 | -2 / -1 / -2 |
| A2 | `skipfirst_a482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447689 | -2 / -1 / -2 |
| A2 | `pulse_a482` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447720 | -1 / -1 / -1 |
| A2 | `nodir_a482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447481 | -2 / -1 / -2 |
| A2 | `plain_a482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447639 | -2 / -1 / -2 |
| A2 | `common_a482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447638 | -2 / -1 / -2 |
| A2 | `against_a482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447631 | -2 / -1 / -2 |
| A2 | `offset_a482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447724 | -2 / -1 / -2 |
| A2 | `fitopen_a482` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447738 | -1 / -1 / -1 |
| A2 | `fitstatic_a482` | 1025 / 996 / 871 | 4 / 2 / 2 | 0.448413 | -1 / 0 / -1 |
| A2 | `fitblind_a482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447482 | -2 / -1 / -2 |
| A2 | `fitnodir_a482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447491 | -2 / -1 / -2 |
| A2 | `fitcommon_a482` | 1024 / 997 / 871 | 2 / 1 / 1 | 0.447602 | -1 / -1 / -1 |
| A2 | `spread482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447636 | -2 / -1 / -2 |
| A2 | `held_b482` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447844 | -1 / -1 / -1 |
| A2 | `open_b482` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447837 | 0 / 0 / 0 |
| A2 | `static_b482` | 1025 / 996 / 872 | 6 / 2 / 3 | 0.448686 | -1 / 0 / -2 |
| A2 | `blind_b482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447536 | -2 / -1 / -2 |
| A2 | `flip_b482` | 1024 / 998 / 870 | 5 / 3 / 2 | 0.448489 | -1 / -2 / 0 |
| A2 | `reverse_b482` | 1023 / 997 / 869 | 4 / 3 / 1 | 0.448105 | 0 / -1 / 1 |
| A2 | `roll_b482` | 1024 / 994 / 870 | 10 / 4 / 3 | 0.448899 | -1 / 0 / -1 |
| A2 | `noverify_b482` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_b482` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447872 | 0 / 0 / 0 |
| A2 | `zero_b482` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_b482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447772 | -2 / -1 / -2 |
| A2 | `skipfirst_b482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447746 | -2 / -1 / -2 |
| A2 | `pulse_b482` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447835 | -1 / -1 / -1 |
| A2 | `nodir_b482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447573 | -2 / -1 / -2 |
| A2 | `plain_b482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447643 | -2 / -1 / -2 |
| A2 | `common_b482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447635 | -2 / -1 / -2 |
| A2 | `against_b482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447786 | -2 / -1 / -2 |
| A2 | `offset_b482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447876 | -2 / -1 / -2 |
| A2 | `opposite_b482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447522 | -2 / -1 / -2 |
| A2 | `rawrank_b482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447604 | -2 / -1 / -2 |
| A2 | `fitopen_b482` | 1023 / 996 / 870 | 1 / 1 / 0 | 0.447873 | 0 / 0 / 0 |
| A2 | `fitstatic_b482` | 1025 / 996 / 871 | 4 / 2 / 2 | 0.448548 | -1 / 0 / -1 |
| A2 | `fitblind_b482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447482 | -2 / -1 / -2 |
| A2 | `fitnodir_b482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447491 | -2 / -1 / -2 |
| A2 | `fitcommon_b482` | 1024 / 997 / 871 | 2 / 1 / 1 | 0.447602 | -1 / -1 / -1 |
| A2 | `fitrawrank_b482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447641 | -2 / -1 / -2 |
| A2 | `ranking482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447812 | -2 / -1 / -2 |
| A2 | `held_c482` | 1025 / 997 / 871 | 2 / 1 / 1 | 0.448678 | -1 / -1 / -1 |
| A2 | `open_c482` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.448637 | 0 / 0 / 0 |
| A2 | `static_c482` | 1027 / 999 / 876 | 7 / 1 / 6 | 0.447658 | -3 / -2 / -5 |
| A2 | `blind_c482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447545 | -2 / -1 / -2 |
| A2 | `flip_c482` | 1024 / 996 / 869 | 8 / 5 / 3 | 0.448855 | -2 / 0 / 0 |
| A2 | `reverse_c482` | 1025 / 992 / 867 | 15 / 8 / 4 | 0.448392 | -2 / 2 / 2 |
| A2 | `roll_c482` | 1024 / 993 / 869 | 15 / 7 / 5 | 0.450287 | -2 / 1 / -1 |
| A2 | `noverify_c482` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_c482` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.448086 | 0 / 0 / 0 |
| A2 | `zero_c482` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_c482` | 1025 / 997 / 871 | 2 / 1 / 1 | 0.447418 | -1 / -1 / -1 |
| A2 | `skipfirst_c482` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.448092 | -1 / -1 / -1 |
| A2 | `pulse_c482` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.448013 | -1 / -1 / -1 |
| A2 | `nodir_c482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447563 | -2 / -1 / -2 |
| A2 | `plain_c482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447644 | -2 / -1 / -2 |
| A2 | `common_c482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447636 | -2 / -1 / -2 |
| A2 | `against_c482` | 1026 / 997 / 872 | 13 / 5 / 6 | 0.448110 | -3 / -4 / -4 |
| A2 | `offset_c482` | 1025 / 996 / 871 | 4 / 2 / 2 | 0.448315 | -2 / 0 / -1 |
| A2 | `opposite_c482` | 1024 / 995 / 870 | 9 / 4 / 3 | 0.447875 | -1 / -1 / -1 |
| A2 | `rawrank_c482` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.448114 | -1 / -1 / -1 |
| A2 | `pooled_c482` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.448291 | 0 / 0 / 0 |
| A2 | `unit_c482` | 1024 / 997 / 872 | 9 / 4 / 5 | 0.452529 | -1 / -2 / -3 |
| A2 | `centered_c482` | 1025 / 997 / 872 | 3 / 1 / 2 | 0.447790 | -2 / -1 / -2 |
| A2 | `fitopen_c482` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.448737 | 0 / 0 / 0 |
| A2 | `fitstatic_c482` | 1027 / 999 / 876 | 7 / 1 / 6 | 0.447681 | -3 / -2 / -5 |
| A2 | `fitblind_c482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447482 | -2 / -1 / -2 |
| A2 | `fitnodir_c482` | 1026 / 998 / 873 | 2 / 0 / 2 | 0.447491 | -2 / -1 / -2 |
| A2 | `fitcommon_c482` | 1024 / 997 / 871 | 2 / 1 / 1 | 0.447602 | -1 / -1 / -1 |
| A2 | `fitrawrank_c482` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.448036 | -1 / -1 / -1 |
| A2 | `fitpooled_c482` | 1023 / 995 / 869 | 2 / 2 / 0 | 0.448656 | 0 / 1 / 1 |
| A2 | `fitunit_c482` | 1023 / 995 / 869 | 6 / 4 / 2 | 0.451443 | 0 / 0 / 1 |
| A2 | `absolute482` | 1025 / 997 / 871 | 2 / 1 / 1 | 0.448419 | -1 / -1 / -1 |
| A2 | `held_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447814 | 0 / 0 / 0 |
| A2 | `open_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447815 | 0 / 0 / 0 |
| A2 | `static_a483` | 1025 / 996 / 871 | 1 / 0 / 0 | 0.447755 | -1 / 0 / 0 |
| A2 | `blind_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447820 | 0 / 0 / 0 |
| A2 | `flip_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447756 | 0 / 0 / 0 |
| A2 | `reverse_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447756 | 0 / 0 / 0 |
| A2 | `roll_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447629 | 0 / 0 / 0 |
| A2 | `noverify_a483` | 1011 / 995 / 857 | 32 / 18 / 4 | 0.459193 | 8 / 0 / 10 |
| A2 | `cut_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447823 | 0 / 0 / 0 |
| A2 | `zero_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `pastonly_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447875 | 0 / 0 / 0 |
| A2 | `skipfirst_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447847 | 0 / 0 / 0 |
| A2 | `pulse_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447840 | 0 / 0 / 0 |
| A2 | `nodir_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447819 | 0 / 0 / 0 |
| A2 | `plain_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447823 | 0 / 0 / 0 |
| A2 | `opposite_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447790 | 0 / 0 / 0 |
| A2 | `scoreonly_a483` | 1026 / 994 / 869 | 13 / 5 / 3 | 0.448163 | -4 / 0 / 0 |
| A2 | `tagonly_a483` | 1025 / 998 / 872 | 1 / 0 / 1 | 0.447727 | -1 / -1 / -1 |
| A2 | `tagcenter_a483` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447951 | 0 / 0 / 0 |
| A2 | `scorecenter_a483` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.447855 | 0 / 0 / 1 |
| A2 | `raw_a483` | 1022 / 996 / 868 | 3 / 3 / 0 | 0.447933 | 1 / 0 / 2 |
| A2 | `independent_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `constant_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `fitopen_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447813 | 0 / 0 / 0 |
| A2 | `fitscoreonly_a483` | 1023 / 996 / 869 | 2 / 2 / 0 | 0.448669 | 0 / 0 / 1 |
| A2 | `fittagcenter_a483` | 1023 / 997 / 870 | 1 / 1 / 0 | 0.447856 | 0 / 0 / 0 |
| A2 | `fitscorecenter_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447717 | 0 / 0 / 0 |
| A2 | `fitnodir_a483` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447817 | 0 / 0 / 0 |
| A2 | `switch_check` | 1024 / 997 / 871 | 0 / 0 / 0 | 0.447871 | 0 / 0 / 0 |
| A2 | `repair_switch` | 1026 / 1000 / 874 | 14 / 4 / 7 | 0.446005 | -4 / -4 / -5 |
| B1 | `switch` | 1023 / 1010 / 891 | 0 / 0 / 0 | 0.429794 | 0 / 0 / 0 |
| B1 | `adjust` | 1014 / 1013 / 888 | 32 / 12 / 9 | 0.430390 | 6 / -6 / 0 |
| B1 | `single_gate` | 1015 / 1014 / 889 | 31 / 11 / 9 | 0.430348 | 6 / -6 / 0 |
| B1 | `adapter` | 1013 / 1005 / 883 | 77 / 33 / 25 | 0.437279 | 5 / 0 / 4 |
| B1 | `neutral` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430692 | 8 / -2 / 3 |
| B1 | `output_gate` | 1012 / 1008 / 885 | 31 / 14 / 8 | 0.430622 | 8 / -2 / 3 |
| B1 | `full_neutral` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430595 | 8 / -3 / 2 |
| B1 | `full_gate` | 1012 / 1009 / 886 | 32 / 14 / 9 | 0.430562 | 8 / -3 / 2 |
| B1 | `disabled` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430692 | 8 / -2 / 3 |
| B1 | `split_gate` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430636 | 7 / -1 / 3 |
| B1 | `mixture_neutral` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430659 | 8 / -3 / 2 |
| B1 | `mixture_gate` | 1012 / 1009 / 886 | 32 / 14 / 9 | 0.430611 | 8 / -3 / 2 |
| B1 | `product_neutral` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430659 | 8 / -3 / 2 |
| B1 | `from_product` | 1012 / 1009 / 886 | 32 / 14 / 9 | 0.430611 | 8 / -3 / 2 |
| B1 | `moment` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430588 | 8 / -3 / 2 |
| B1 | `once` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430696 | 8 / -2 / 3 |
| B1 | `pre_trust` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430633 | 7 / -1 / 3 |
| B1 | `local` | 1016 / 1013 / 889 | 31 / 12 / 10 | 0.430491 | 5 / -5 / 0 |
| B1 | `common` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430696 | 8 / -2 / 3 |
| B1 | `reverse_trust` | 1013 / 1008 / 886 | 33 / 15 / 10 | 0.430784 | 7 / -2 / 2 |
| B1 | `swap_trust` | 1012 / 1009 / 886 | 33 / 14 / 9 | 0.430776 | 8 / -2 / 3 |
| B1 | `single_given` | 1014 / 1013 / 888 | 30 / 11 / 8 | 0.430359 | 6 / -6 / 0 |
| B1 | `full_given` | 1012 / 1009 / 886 | 32 / 14 / 9 | 0.430560 | 8 / -3 / 2 |
| B1 | `single_common` | 1015 / 1014 / 889 | 31 / 11 / 9 | 0.430405 | 6 / -6 / 0 |
| B1 | `split_common` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430696 | 8 / -2 / 3 |
| B1 | `full_common` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430606 | 8 / -2 / 3 |
| B1 | `gained` | 1012 / 1008 / 885 | 31 / 14 / 8 | 0.431127 | 9 / -1 / 4 |
| B1 | `online` | 1014 / 1011 / 887 | 31 / 13 / 9 | 0.430863 | 7 / -3 / 2 |
| B1 | `low_common` | 1014 / 1011 / 887 | 31 / 13 / 9 | 0.430880 | 7 / -3 / 2 |
| B1 | `centered` | 1014 / 1011 / 887 | 31 / 13 / 9 | 0.430877 | 7 / -3 / 2 |
| B1 | `ordered` | 1014 / 1011 / 887 | 31 / 13 / 9 | 0.430867 | 7 / -3 / 2 |
| B1 | `residual` | 1014 / 1011 / 887 | 31 / 13 / 9 | 0.430876 | 7 / -3 / 2 |
| B1 | `before_fixed` | 1014 / 1008 / 885 | 34 / 16 / 10 | 0.433487 | 6 / -1 / 2 |
| B1 | `before_soft` | 1013 / 1009 / 885 | 32 / 15 / 9 | 0.432070 | 7 / -1 / 3 |
| B1 | `before_choice` | 1013 / 1011 / 886 | 32 / 14 / 9 | 0.431761 | 7 / -3 / 3 |
| B1 | `past_median` | 1014 / 1009 / 886 | 33 / 15 / 10 | 0.433355 | 6 / -2 / 1 |
| B1 | `past_quantile` | 1014 / 1009 / 886 | 33 / 15 / 10 | 0.433312 | 6 / -2 / 1 |
| B1 | `past_choice` | 1012 / 1010 / 885 | 31 / 14 / 8 | 0.431723 | 8 / -3 / 3 |
| B1 | `output_d` | 1012 / 1008 / 885 | 31 / 14 / 8 | 0.430620 | 8 / -2 / 3 |
| B1 | `constant` | 1013 / 1009 / 886 | 30 / 13 / 8 | 0.430472 | 7 / -3 / 2 |
| B1 | `single_constant` | 1014 / 1013 / 888 | 30 / 11 / 8 | 0.430191 | 6 / -6 / 0 |
| B1 | `scaled` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430679 | 8 / -2 / 3 |
| B1 | `single_scaled` | 1014 / 1013 / 888 | 32 / 12 / 9 | 0.430377 | 6 / -6 / 0 |
| B1 | `shadow` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430699 | 7 / -1 / 3 |
| B1 | `single_shadow` | 1015 / 1014 / 889 | 31 / 11 / 9 | 0.430411 | 6 / -6 / 0 |
| B1 | `immediate` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430609 | 7 / -1 / 3 |
| B1 | `single_immediate` | 1015 / 1014 / 889 | 31 / 11 / 9 | 0.430318 | 6 / -6 / 0 |
| B1 | `recent` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430690 | 7 / -1 / 3 |
| B1 | `priority` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430609 | 7 / -1 / 3 |
| B1 | `single_priority` | 1015 / 1014 / 889 | 31 / 11 / 9 | 0.430318 | 6 / -6 / 0 |
| B1 | `older` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430662 | 7 / -1 / 3 |
| B1 | `single_older` | 1014 / 1014 / 889 | 33 / 12 / 10 | 0.430373 | 6 / -7 / -1 |
| B1 | `mean_lag` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430633 | 7 / -1 / 3 |
| B1 | `single_mean_lag` | 1015 / 1014 / 889 | 31 / 11 / 9 | 0.430348 | 6 / -6 / 0 |
| B1 | `hold_lag` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430620 | 7 / -1 / 3 |
| B1 | `single_hold_lag` | 1015 / 1015 / 890 | 32 / 11 / 10 | 0.430333 | 6 / -7 / -1 |
| B1 | `independent_lag` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430633 | 7 / -1 / 3 |
| B1 | `single_independent_lag` | 1015 / 1014 / 889 | 31 / 11 / 9 | 0.430348 | 6 / -6 / 0 |
| B1 | `updated` | 1013 / 1007 / 885 | 30 / 14 / 8 | 0.430633 | 7 / -1 / 3 |
| B1 | `instant` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430688 | 8 / -2 / 3 |
| B1 | `locked` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430578 | 8 / -3 / 2 |
| B1 | `rho_only` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430692 | 8 / -2 / 3 |
| B1 | `first_only` | 1013 / 1008 / 886 | 31 / 14 / 9 | 0.430621 | 7 / -2 / 2 |
| B1 | `no_first` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430647 | 8 / -3 / 2 |
| B1 | `inverse` | 1012 / 1007 / 885 | 31 / 14 / 8 | 0.430805 | 8 / -1 / 3 |
| B1 | `mixed_start` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430647 | 8 / -3 / 2 |
| B1 | `signed466` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430616 | 8 / -2 / 3 |
| B1 | `free466` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430607 | 8 / -2 / 3 |
| B1 | `trust466` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430619 | 8 / -2 / 3 |
| B1 | `unweighted` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430628 | 8 / -3 / 2 |
| B1 | `current` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430629 | 8 / -3 / 2 |
| B1 | `expected` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430637 | 8 / -3 / 2 |
| B1 | `transfer` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430630 | 8 / -3 / 2 |
| B1 | `orthogonal` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430630 | 8 / -3 / 2 |
| B1 | `restricted` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430629 | 8 / -3 / 2 |
| B1 | `robust` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430628 | 8 / -3 / 2 |
| B1 | `parallel` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430628 | 8 / -3 / 2 |
| B1 | `restore_b` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430580 | 8 / -3 / 2 |
| B1 | `common_b` | 1013 / 1009 / 886 | 32 / 14 / 9 | 0.430648 | 8 / -2 / 3 |
| B1 | `triplet` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430579 | 8 / -3 / 2 |
| B1 | `early_state` | 1013 / 1010 / 887 | 32 / 13 / 9 | 0.430468 | 7 / -4 / 1 |
| B1 | `early_weight` | 1013 / 1010 / 887 | 33 / 14 / 10 | 0.430577 | 8 / -3 / 2 |
| B1 | `early_alone` | 1014 / 1010 / 887 | 30 / 12 / 8 | 0.430570 | 7 / -3 / 2 |
| B1 | `early_opposite` | 1014 / 1009 / 887 | 30 / 12 / 8 | 0.430674 | 7 / -2 / 2 |
| B1 | `early_swap` | 1013 / 1008 / 885 | 31 / 15 / 9 | 0.430696 | 5 / -1 / 2 |
| B1 | `early_project` | 1013 / 1012 / 887 | 31 / 12 / 8 | 0.430368 | 7 / -5 / 1 |
| B1 | `early_once` | 1015 / 1012 / 889 | 31 / 12 / 10 | 0.430521 | 6 / -5 / 0 |
| B1 | `early_exact` | 1014 / 1013 / 888 | 32 / 12 / 9 | 0.430390 | 6 / -6 / 0 |
| B1 | `early_exact_head` | 1013 / 1012 / 887 | 31 / 12 / 8 | 0.430388 | 7 / -5 / 1 |
| B1 | `always468` | 1013 / 1012 / 887 | 31 / 12 / 8 | 0.430368 | 7 / -5 / 1 |
| B1 | `recent468` | 1013 / 1009 / 886 | 33 / 14 / 9 | 0.430623 | 7 / -3 / 2 |
| B1 | `opposite468` | 1014 / 1012 / 888 | 31 / 12 / 9 | 0.430709 | 6 / -5 / 0 |
| B1 | `score468` | 1014 / 1010 / 887 | 32 / 13 / 9 | 0.430335 | 7 / -3 / 2 |
| B1 | `half468` | 1013 / 1010 / 887 | 32 / 13 / 9 | 0.430468 | 7 / -4 / 1 |
| B1 | `anti468` | 1013 / 1010 / 887 | 32 / 13 / 9 | 0.430469 | 7 / -4 / 1 |
| B1 | `early` | 1013 / 1010 / 887 | 32 / 13 / 9 | 0.430466 | 7 / -4 / 1 |
| B1 | `stage_full` | 1016 / 1016 / 889 | 37 / 14 / 12 | 0.431444 | 3 / -7 / -1 |
| B1 | `stage_first` | 1019 / 1011 / 888 | 35 / 15 / 12 | 0.431864 | 1 / -3 / -1 |
| B1 | `stage_drop` | 1021 / 1012 / 890 | 33 / 14 / 13 | 0.431941 | -1 / -5 / -3 |
| B1 | `stage_inverse` | 1018 / 1010 / 886 | 37 / 18 / 13 | 0.432371 | 2 / -3 / 1 |
| B1 | `stage_wire` | 1016 / 1015 / 888 | 36 / 14 / 11 | 0.431410 | 3 / -7 / -1 |
| B1 | `phase112` | 1017 / 1009 / 886 | 24 / 13 / 8 | 0.431482 | 3 / -1 / 1 |
| B1 | `phase_a469` | 1016 / 1015 / 888 | 36 / 14 / 11 | 0.431416 | 3 / -7 / -1 |
| B1 | `fold469` | 1016 / 1015 / 888 | 36 / 14 / 11 | 0.431403 | 3 / -7 / -1 |
| B1 | `fold_first469` | 1019 / 1010 / 888 | 34 / 15 / 12 | 0.431854 | 1 / -3 / -1 |
| B1 | `fold_drop469` | 1020 / 1011 / 889 | 34 / 15 / 13 | 0.431935 | 0 / -4 / -2 |
| B1 | `fold_inverse469` | 1018 / 1010 / 886 | 37 / 18 / 13 | 0.432358 | 2 / -3 / 1 |
| B1 | `answer_mean469` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431235 | -1 / -7 / -5 |
| B1 | `answer_odds469` | 1019 / 1016 / 892 | 30 / 11 / 12 | 0.431091 | 1 / -8 / -4 |
| B1 | `static469` | 1022 / 1015 / 893 | 30 / 12 / 14 | 0.431345 | -1 / -7 / -5 |
| B1 | `anti469` | 1022 / 1015 / 893 | 28 / 11 / 13 | 0.431422 | -1 / -7 / -5 |
| B1 | `remove469` | 1019 / 1012 / 890 | 29 / 13 / 12 | 0.431394 | 1 / -5 / -3 |
| B1 | `reflect469` | 1021 / 1014 / 892 | 27 / 11 / 12 | 0.431513 | 0 / -6 / -4 |
| B1 | `adaptive_full469` | 1021 / 1015 / 892 | 30 / 12 / 13 | 0.431264 | -1 / -7 / -5 |
| B1 | `stage` | 1021 / 1014 / 892 | 29 / 12 / 13 | 0.431262 | -1 / -6 / -5 |
| B1 | `switch_drop` | 1021 / 1014 / 892 | 27 / 11 / 12 | 0.431408 | 0 / -6 / -4 |
| B1 | `switch_inverse` | 1023 / 1015 / 894 | 25 / 9 / 12 | 0.431558 | -2 / -7 / -6 |
| B1 | `switch_erase` | 1021 / 1016 / 893 | 30 / 11 / 13 | 0.431239 | -1 / -8 / -5 |
| B1 | `switch_alternate` | 1019 / 1011 / 890 | 31 / 14 / 13 | 0.431650 | 1 / -4 / -3 |
| B1 | `persist_a470` | 1021 / 1016 / 893 | 30 / 11 / 13 | 0.431236 | -1 / -8 / -5 |
| B1 | `full_a470` | 1020 / 1016 / 892 | 30 / 11 / 12 | 0.431237 | 0 / -7 / -4 |
| B1 | `revisit_b470` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431125 | -1 / -7 / -5 |
| B1 | `reset_half470` | 1022 / 1015 / 893 | 30 / 12 / 14 | 0.431338 | -1 / -7 / -5 |
| B1 | `remove_b470` | 1024 / 1016 / 895 | 24 / 8 / 12 | 0.431374 | -3 / -8 / -7 |
| B1 | `reflect_b470` | 1023 / 1015 / 894 | 25 / 9 / 12 | 0.431543 | -2 / -7 / -6 |
| B1 | `compact_b470` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431126 | -1 / -7 / -5 |
| B1 | `full_b470` | 1020 / 1015 / 892 | 28 / 10 / 11 | 0.431138 | 0 / -6 / -4 |
| B1 | `pooled_c470` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431067 | -1 / -7 / -5 |
| B1 | `reverse_c470` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431090 | -1 / -7 / -5 |
| B1 | `flat_c470` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431080 | -1 / -7 / -5 |
| B1 | `retain_c470` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431051 | -1 / -7 / -5 |
| B1 | `remove_c470` | 1024 / 1016 / 895 | 24 / 8 / 12 | 0.431272 | -3 / -8 / -7 |
| B1 | `reflect_c470` | 1023 / 1015 / 894 | 25 / 9 / 12 | 0.431420 | -2 / -7 / -6 |
| B1 | `ordered470` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431053 | -1 / -7 / -5 |
| B1 | `dense470` | 1021 / 1016 / 893 | 29 / 10 / 12 | 0.431060 | -1 / -7 / -5 |
| B1 | `retain471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431079 | -1 / -7 / -5 |
| B1 | `remove471` | 1024 / 1016 / 895 | 24 / 8 / 12 | 0.431293 | -3 / -8 / -7 |
| B1 | `reflect471` | 1023 / 1015 / 894 | 25 / 9 / 12 | 0.431435 | -2 / -7 / -6 |
| B1 | `reverse471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431080 | -1 / -7 / -5 |
| B1 | `evidence471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431080 | -1 / -7 / -5 |
| B1 | `dense_a471` | 1021 / 1016 / 893 | 29 / 10 / 12 | 0.431088 | -1 / -7 / -5 |
| B1 | `flat_b471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431081 | -1 / -7 / -5 |
| B1 | `opposite_b471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431081 | -1 / -7 / -5 |
| B1 | `null_b471` | 1019 / 1014 / 891 | 30 / 12 / 12 | 0.431108 | 1 / -6 / -3 |
| B1 | `null_flat471` | 1019 / 1014 / 891 | 30 / 12 / 12 | 0.431108 | 1 / -6 / -3 |
| B1 | `mean_b471` | 1020 / 1014 / 892 | 29 / 11 / 12 | 0.431107 | 0 / -6 / -4 |
| B1 | `mean_flat471` | 1020 / 1014 / 892 | 29 / 11 / 12 | 0.431107 | 0 / -6 / -4 |
| B1 | `invert_b471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431038 | -1 / -7 / -5 |
| B1 | `own_b471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431085 | -1 / -7 / -5 |
| B1 | `own_flat471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431085 | -1 / -7 / -5 |
| B1 | `own_null471` | 1019 / 1014 / 891 | 30 / 12 / 12 | 0.431107 | 1 / -6 / -3 |
| B1 | `own_null_flat471` | 1019 / 1014 / 891 | 30 / 12 / 12 | 0.431108 | 1 / -6 / -3 |
| B1 | `common_b471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431082 | -1 / -7 / -5 |
| B1 | `reverse_cell471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431076 | -1 / -7 / -5 |
| B1 | `all_cell471` | 1021 / 1015 / 892 | 30 / 11 / 12 | 0.431125 | -1 / -6 / -4 |
| B1 | `none_cell471` | 1019 / 1014 / 891 | 30 / 12 / 12 | 0.431089 | 1 / -6 / -3 |
| B1 | `null_cell471` | 1019 / 1014 / 891 | 30 / 12 / 12 | 0.431108 | 1 / -6 / -3 |
| B1 | `mean_cell471` | 1020 / 1014 / 892 | 29 / 11 / 12 | 0.431107 | 0 / -6 / -4 |
| B1 | `invert_cell471` | 1020 / 1014 / 892 | 29 / 11 / 12 | 0.431034 | 0 / -6 / -4 |
| B1 | `cells_c471` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431087 | -1 / -7 / -5 |
| B1 | `fixed472` | 1021 / 1016 / 893 | 29 / 10 / 12 | 0.431112 | -1 / -7 / -5 |
| B1 | `reverse472` | 1021 / 1016 / 893 | 29 / 10 / 12 | 0.431117 | -1 / -7 / -5 |
| B1 | `always472` | 1021 / 1016 / 893 | 31 / 11 / 13 | 0.431116 | -1 / -6 / -4 |
| B1 | `ignore472` | 1019 / 1014 / 891 | 30 / 12 / 12 | 0.431108 | 1 / -6 / -3 |
| B1 | `mean472` | 1020 / 1015 / 892 | 30 / 11 / 12 | 0.431106 | 0 / -6 / -4 |
| B1 | `null472` | 1019 / 1014 / 891 | 30 / 12 / 12 | 0.431108 | 1 / -6 / -3 |
| B1 | `inverse472` | 1020 / 1014 / 892 | 29 / 11 / 12 | 0.431058 | 0 / -6 / -4 |
| B1 | `carry472` | 1021 / 1016 / 893 | 29 / 10 / 12 | 0.431112 | -1 / -7 / -5 |
| B1 | `output472` | 1021 / 1015 / 893 | 28 / 10 / 12 | 0.431086 | -1 / -7 / -5 |
| B1 | `forecast_a472` | 1021 / 1016 / 893 | 29 / 10 / 12 | 0.431113 | -1 / -7 / -5 |
| B1 | `remember_b472` | 1018 / 1008 / 886 | 23 / 13 / 8 | 0.431483 | 2 / 0 / 1 |
| B1 | `walk_b472` | 1017 / 1008 / 888 | 19 / 9 / 6 | 0.430192 | 4 / -1 / 1 |
| B1 | `locked_b472` | 1018 / 1013 / 889 | 13 / 6 / 4 | 0.429120 | 3 / -4 / 0 |
| B1 | `equal_b472` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429088 | 3 / -3 / 1 |
| B1 | `opposite_b472` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429112 | 3 / -3 / 1 |
| B1 | `scrub_b472` | 1019 / 1012 / 889 | 11 / 5 / 3 | 0.428819 | 3 / -4 / 0 |
| B1 | `uniform_b472` | 1019 / 1013 / 890 | 12 / 5 / 4 | 0.429028 | 3 / -4 / 0 |
| B1 | `out_b472` | 1018 / 1013 / 889 | 13 / 6 / 4 | 0.429207 | 3 / -4 / 0 |
| B1 | `phase_b472` | 1019 / 1014 / 891 | 11 / 4 / 4 | 0.429114 | 3 / -4 / -1 |
| B1 | `fixed_c472` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429088 | 3 / -3 / 1 |
| B1 | `reverse_c472` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429083 | 3 / -3 / 1 |
| B1 | `remember_c472` | 1018 / 1008 / 886 | 23 / 13 / 8 | 0.431483 | 2 / 0 / 1 |
| B1 | `walk_c472` | 1017 / 1008 / 888 | 19 / 9 / 6 | 0.430192 | 4 / -1 / 1 |
| B1 | `scrub_c472` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429072 | 3 / -3 / 1 |
| B1 | `uniform_c472` | 1018 / 1011 / 889 | 15 / 7 / 5 | 0.429437 | 3 / -2 / 0 |
| B1 | `terminal_c472` | 1019 / 1012 / 889 | 13 / 6 / 4 | 0.429074 | 3 / -3 / 0 |
| B1 | `out_c472` | 1018 / 1012 / 888 | 14 / 7 / 4 | 0.429185 | 3 / -3 / 1 |
| B1 | `merge472` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429117 | 3 / -3 / 1 |
| B1 | `fixed_a473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429089 | 3 / -3 / 1 |
| B1 | `reverse_a473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429084 | 3 / -3 / 1 |
| B1 | `remember_a473` | 1018 / 1008 / 886 | 23 / 13 / 8 | 0.431508 | 2 / 0 / 1 |
| B1 | `walk_a473` | 1017 / 1008 / 888 | 19 / 9 / 6 | 0.430192 | 4 / -1 / 1 |
| B1 | `static_a473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429072 | 3 / -3 / 1 |
| B1 | `terminal_a473` | 1019 / 1012 / 889 | 13 / 6 / 4 | 0.429075 | 3 / -3 / 0 |
| B1 | `output_a473` | 1018 / 1012 / 888 | 14 / 7 / 4 | 0.429196 | 3 / -3 / 1 |
| B1 | `conditional473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `frozen_b473` | 1004 / 1005 / 876 | 59 / 30 / 15 | 0.435630 | 13 / 2 / 9 |
| B1 | `reverse_b473` | 1003 / 1004 / 875 | 60 / 31 / 15 | 0.436071 | 14 / 3 / 10 |
| B1 | `recent_b473` | 1005 / 1004 / 876 | 57 / 29 / 14 | 0.435628 | 12 / 3 / 9 |
| B1 | `permuted_b473` | 1021 / 1019 / 891 | 68 / 25 / 25 | 0.444269 | -2 / -10 / -3 |
| B1 | `static_b473` | 1005 / 1005 / 875 | 55 / 29 / 13 | 0.435766 | 11 / 3 / 10 |
| B1 | `output_b473` | 1004 / 1004 / 875 | 58 / 30 / 14 | 0.435892 | 13 / 3 / 10 |
| B1 | `edge473` | 1005 / 1003 / 875 | 57 / 30 / 14 | 0.435527 | 12 / 4 / 10 |
| B1 | `frozen_c473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `negative_c473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429244 | 3 / -3 / 1 |
| B1 | `last_c473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429049 | 3 / -3 / 1 |
| B1 | `scramble_c473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429080 | 3 / -3 / 1 |
| B1 | `swap_c473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429092 | 3 / -3 / 1 |
| B1 | `mean_c473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429130 | 3 / -3 / 1 |
| B1 | `output_c473` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429093 | 3 / -3 / 1 |
| B1 | `shared_c473` | 1018 / 1011 / 887 | 13 / 7 / 3 | 0.429266 | 3 / -3 / 2 |
| B1 | `transfer473` | 1018 / 1011 / 887 | 13 / 7 / 3 | 0.429058 | 3 / -3 / 2 |
| B1 | `zero_a474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `reverse_a474` | 1024 / 1007 / 890 | 31 / 12 / 11 | 0.430993 | -3 / 0 / -1 |
| B1 | `no_check_a474` | 1022 / 1003 / 886 | 27 / 13 / 8 | 0.431127 | -1 / 3 / 3 |
| B1 | `erase_a474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `start_a474` | 1022 / 1004 / 887 | 25 / 12 / 8 | 0.430603 | -1 / 3 / 2 |
| B1 | `static_a474` | 1022 / 1004 / 887 | 25 / 12 / 8 | 0.430766 | -1 / 3 / 2 |
| B1 | `output_a474` | 1022 / 1005 / 887 | 26 / 13 / 9 | 0.431300 | -1 / 3 / 2 |
| B1 | `past474` | 1022 / 1005 / 887 | 26 / 13 / 9 | 0.431188 | -1 / 3 / 2 |
| B1 | `zero_b474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `reverse_b474` | 1020 / 1013 / 890 | 13 / 5 / 4 | 0.429285 | 2 / -5 / -1 |
| B1 | `no_check_b474` | 1020 / 1011 / 889 | 13 / 6 / 4 | 0.428542 | 2 / -3 / 0 |
| B1 | `erase_b474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `start_b474` | 1020 / 1005 / 886 | 27 / 12 / 7 | 0.430230 | 1 / 2 / 2 |
| B1 | `unlimited_b474` | 1018 / 1010 / 888 | 16 / 8 / 5 | 0.430271 | 3 / -3 / 0 |
| B1 | `output_b474` | 1020 / 1011 / 889 | 13 / 6 / 4 | 0.428609 | 2 / -3 / 0 |
| B1 | `record0_b474` | 1019 / 1011 / 888 | 14 / 7 / 4 | 0.426559 | 3 / -3 / 1 |
| B1 | `record1_b474` | 1019 / 1009 / 887 | 15 / 8 / 4 | 0.427486 | 3 / -2 / 2 |
| B1 | `record2_b474` | 1020 / 1011 / 889 | 13 / 6 / 4 | 0.428114 | 2 / -3 / 0 |
| B1 | `record3_b474` | 1019 / 1010 / 888 | 14 / 7 / 4 | 0.426701 | 2 / -3 / 0 |
| B1 | `single474` | 1020 / 1011 / 889 | 13 / 6 / 4 | 0.428588 | 2 / -3 / 0 |
| B1 | `still_c474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `inverse_c474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `erase_c474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `start_c474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `no_check_c474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `short_c474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `phase_c474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `output_c474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `initial_c474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `shared_c474` | 1020 / 1014 / 891 | 13 / 5 / 5 | 0.428321 | 2 / -4 / -1 |
| B1 | `speed474` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `zero_a475` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `reverse_a475` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429147 | 3 / -3 / 1 |
| B1 | `rotate_a475` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429129 | 3 / -3 / 1 |
| B1 | `cut_a475` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429103 | 3 / -3 / 1 |
| B1 | `output_a475` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429088 | 3 / -3 / 1 |
| B1 | `refit_a475` | 1020 / 1008 / 887 | 12 / 6 / 2 | 0.429144 | 2 / 0 / 2 |
| B1 | `one475` | 1020 / 1012 / 889 | 11 / 5 / 3 | 0.429100 | 2 / -3 / 1 |
| B1 | `zero_b475` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `reverse_b475` | 1018 / 1011 / 888 | 14 / 7 / 4 | 0.429005 | 4 / -3 / 1 |
| B1 | `rotate_b475` | 1019 / 1012 / 889 | 15 / 7 / 5 | 0.429082 | 3 / -4 / 0 |
| B1 | `cut_b475` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.429219 | 2 / -3 / 1 |
| B1 | `output_b475` | 1021 / 1011 / 889 | 14 / 6 / 4 | 0.429073 | 1 / -2 / 0 |
| B1 | `refit_b475` | 1020 / 1013 / 890 | 10 / 4 / 3 | 0.428933 | 2 / -4 / 0 |
| B1 | `fixed_b475` | 1018 / 1011 / 888 | 14 / 7 / 4 | 0.429138 | 4 / -3 / 1 |
| B1 | `locked_b475` | 1018 / 1011 / 888 | 14 / 7 / 4 | 0.429044 | 4 / -3 / 1 |
| B1 | `plane475` | 1020 / 1013 / 890 | 14 / 6 / 5 | 0.429304 | 2 / -4 / 0 |
| B1 | `zero_c475` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `reverse_c475` | 1014 / 1009 / 885 | 18 / 9 / 3 | 0.431490 | 5 / -2 / 1 |
| B1 | `rotate_c475` | 1017 / 1011 / 887 | 19 / 8 / 4 | 0.430507 | 4 / -2 / 2 |
| B1 | `cut_c475` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.429039 | 2 / -3 / 1 |
| B1 | `output_c475` | 1018 / 1012 / 890 | 16 / 6 / 5 | 0.428924 | 3 / -3 / 0 |
| B1 | `refit_c475` | 1019 / 1013 / 891 | 17 / 6 / 6 | 0.428773 | 2 / -4 / -1 |
| B1 | `plain_c475` | 1020 / 1015 / 892 | 14 / 5 / 6 | 0.428625 | 2 / -6 / -2 |
| B1 | `learn_c475` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429120 | 3 / -3 / 1 |
| B1 | `euclid_c475` | 1020 / 1016 / 893 | 15 / 5 / 7 | 0.428415 | 2 / -7 / -3 |
| B1 | `local475` | 1020 / 1015 / 892 | 14 / 5 / 6 | 0.428626 | 2 / -6 / -2 |
| B1 | `skip_a475` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `n_a476` | 1015 / 1004 / 881 | 24 / 13 / 3 | 0.433080 | 4 / 3 / 4 |
| B1 | `h_a476` | 1025 / 1012 / 892 | 12 / 3 / 4 | 0.428545 | -3 / -3 / -2 |
| B1 | `uniform_a476` | 1020 / 1009 / 887 | 14 / 7 / 3 | 0.429355 | 2 / -1 / 2 |
| B1 | `nov_a476` | 1023 / 1010 / 889 | 19 / 7 / 5 | 0.429354 | -2 / -1 / 0 |
| B1 | `non_a476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429106 | 3 / -3 / 1 |
| B1 | `noh_a476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429125 | 3 / -3 / 1 |
| B1 | `reverse_a476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429113 | 3 / -3 / 1 |
| B1 | `cut_a476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `late_a476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429114 | 3 / -3 / 1 |
| B1 | `output_a476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429109 | 3 / -3 / 1 |
| B1 | `update_a476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429113 | 3 / -3 / 1 |
| B1 | `refit_a476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429111 | 3 / -3 / 1 |
| B1 | `fork476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429113 | 3 / -3 / 1 |
| B1 | `n_b476` | 1015 / 1004 / 881 | 24 / 13 / 3 | 0.433080 | 4 / 3 / 4 |
| B1 | `h_b476` | 1025 / 1012 / 892 | 12 / 3 / 4 | 0.428545 | -3 / -3 / -2 |
| B1 | `uniform_b476` | 1020 / 1009 / 887 | 14 / 7 / 3 | 0.429355 | 2 / -1 / 2 |
| B1 | `nov_b476` | 1024 / 1009 / 889 | 18 / 7 / 5 | 0.429259 | -2 / -1 / 0 |
| B1 | `non_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429106 | 3 / -3 / 1 |
| B1 | `noh_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429124 | 3 / -3 / 1 |
| B1 | `reverse_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429112 | 3 / -3 / 1 |
| B1 | `cut_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `late_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429113 | 3 / -3 / 1 |
| B1 | `output_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429109 | 3 / -3 / 1 |
| B1 | `update_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429112 | 3 / -3 / 1 |
| B1 | `refit_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429111 | 3 / -3 / 1 |
| B1 | `d_b476` | 1016 / 1006 / 882 | 25 / 13 / 4 | 0.432029 | 3 / 1 / 3 |
| B1 | `four_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429109 | 3 / -3 / 1 |
| B1 | `minus_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429112 | 3 / -3 / 1 |
| B1 | `additive_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429112 | 3 / -3 / 1 |
| B1 | `learn_b476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429112 | 3 / -3 / 1 |
| B1 | `quad476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429112 | 3 / -3 / 1 |
| B1 | `n_c476` | 1015 / 1004 / 881 | 24 / 13 / 3 | 0.433080 | 4 / 3 / 4 |
| B1 | `h_c476` | 1025 / 1012 / 892 | 12 / 3 / 4 | 0.428545 | -3 / -3 / -2 |
| B1 | `swap_c476` | 1018 / 1011 / 889 | 16 / 7 / 5 | 0.430882 | 4 / -3 / 0 |
| B1 | `noverify_c476` | 1018 / 1010 / 887 | 14 / 7 / 3 | 0.430534 | 4 / -2 / 2 |
| B1 | `noobs_c476` | 1020 / 1012 / 891 | 15 / 6 / 6 | 0.429491 | 2 / -4 / -2 |
| B1 | `reverse_c476` | 1018 / 1006 / 882 | 25 / 12 / 3 | 0.434111 | 2 / 1 / 3 |
| B1 | `cut_c476` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429933 | 3 / -3 / 1 |
| B1 | `held_c476` | 1017 / 1010 / 887 | 19 / 9 / 5 | 0.432800 | 4 / -2 / 2 |
| B1 | `raw_c476` | 1018 / 1011 / 889 | 30 / 14 / 12 | 0.432998 | 3 / -3 / 0 |
| B1 | `fitnoverify_c476` | 1018 / 1010 / 887 | 14 / 7 / 3 | 0.430537 | 4 / -2 / 2 |
| B1 | `fitnoobs_c476` | 1020 / 1012 / 891 | 15 / 6 / 6 | 0.429490 | 2 / -4 / -2 |
| B1 | `fitheld_c476` | 1020 / 1012 / 890 | 16 / 7 / 6 | 0.429105 | 1 / -4 / 0 |
| B1 | `fitraw_c476` | 1017 / 1009 / 885 | 18 / 10 / 4 | 0.430953 | 4 / -2 / 3 |
| B1 | `signed476` | 1018 / 1011 / 889 | 16 / 7 / 5 | 0.430877 | 4 / -3 / 0 |
| B1 | `held_a477` | 1018 / 1011 / 889 | 18 / 8 / 6 | 0.431323 | 3 / -3 / 0 |
| B1 | `omit_a477` | 1019 / 1013 / 890 | 15 / 7 / 6 | 0.429317 | 2 / -5 / -1 |
| B1 | `prior_a477` | 1018 / 1009 / 888 | 15 / 7 / 4 | 0.429973 | 3 / -1 / 1 |
| B1 | `only_a477` | 1014 / 1006 / 882 | 20 / 12 / 3 | 0.431146 | 7 / 1 / 6 |
| B1 | `roll_a477` | 1019 / 1013 / 890 | 17 / 8 / 7 | 0.429094 | 3 / -5 / -1 |
| B1 | `double_a477` | 1018 / 1011 / 887 | 13 / 7 / 3 | 0.429248 | 4 / -3 / 2 |
| B1 | `reverse_a477` | 1013 / 1007 / 880 | 27 / 14 / 3 | 0.436566 | 7 / -1 / 7 |
| B1 | `cut_a477` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429290 | 3 / -2 / 2 |
| B1 | `zero_a477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitheld_a477` | 1019 / 1012 / 890 | 18 / 8 / 7 | 0.431449 | 2 / -4 / -1 |
| B1 | `fitomit_a477` | 1017 / 1011 / 888 | 19 / 9 / 6 | 0.429871 | 4 / -3 / 1 |
| B1 | `fitprior_a477` | 1019 / 1010 / 889 | 14 / 6 / 4 | 0.429738 | 3 / -2 / 0 |
| B1 | `fitonly_a477` | 1019 / 1009 / 886 | 15 / 8 / 3 | 0.429426 | 3 / -1 / 3 |
| B1 | `source477` | 1018 / 1010 / 888 | 16 / 8 / 5 | 0.429843 | 3 / -3 / 0 |
| B1 | `held_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `free_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `prior_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fixed_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `roll_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `mass_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `reverse_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `cut_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `zero_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitheld_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitfree_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429124 | 3 / -3 / 1 |
| B1 | `fitprior_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitfixed_b477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `bind477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `held_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429433 | 3 / -3 / 1 |
| B1 | `shared_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429165 | 3 / -3 / 1 |
| B1 | `prior_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429150 | 3 / -3 / 1 |
| B1 | `noverify_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429228 | 3 / -3 / 1 |
| B1 | `both_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429113 | 3 / -3 / 1 |
| B1 | `roll_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429252 | 3 / -3 / 1 |
| B1 | `reverse_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429102 | 3 / -3 / 1 |
| B1 | `cut_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429157 | 3 / -3 / 1 |
| B1 | `zero_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitheld_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429372 | 3 / -3 / 1 |
| B1 | `fitshared_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitprior_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitnoverify_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429246 | 3 / -3 / 1 |
| B1 | `fitboth_c477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `latent477` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429250 | 3 / -3 / 1 |
| B1 | `held_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `open_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `shared_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `last_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `freeze_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `reverse_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `roll_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `noverify_a478` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `cut_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `zero_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitopen_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitlast_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitshared_a478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `coupled478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `held_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `open_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `shared_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `last_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `freeze_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `reverse_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `roll_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `noverify_b478` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `cut_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `zero_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitopen_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitlast_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitshared_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `plain_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `scaled_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fixed_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429092 | 3 / -3 / 1 |
| B1 | `fitplain_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitscaled_b478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `contrast478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `held_c478` | 1021 / 1012 / 890 | 12 / 5 / 4 | 0.429680 | 1 / -3 / 0 |
| B1 | `open_c478` | 1021 / 1012 / 890 | 12 / 5 / 4 | 0.429493 | 1 / -3 / 0 |
| B1 | `shared_c478` | 1021 / 1014 / 891 | 17 / 7 / 7 | 0.428740 | 1 / -5 / -1 |
| B1 | `last_c478` | 1021 / 1014 / 891 | 19 / 8 / 8 | 0.429947 | 1 / -6 / -2 |
| B1 | `freeze_c478` | 1021 / 1013 / 890 | 21 / 9 / 8 | 0.429744 | 1 / -4 / 0 |
| B1 | `reverse_c478` | 1018 / 1009 / 886 | 17 / 9 / 4 | 0.430256 | 3 / -1 / 3 |
| B1 | `roll_c478` | 1020 / 1013 / 889 | 16 / 7 / 5 | 0.429663 | 2 / -4 / 1 |
| B1 | `noverify_c478` | 1010 / 1005 / 874 | 47 / 26 / 9 | 0.439052 | 6 / -2 / 4 |
| B1 | `cut_c478` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.429335 | 2 / -3 / 1 |
| B1 | `zero_c478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitopen_c478` | 1022 / 1012 / 891 | 14 / 5 / 5 | 0.429071 | 0 / -3 / -1 |
| B1 | `fitlast_c478` | 1021 / 1014 / 891 | 17 / 7 / 7 | 0.429364 | 1 / -5 / -2 |
| B1 | `fitshared_c478` | 1024 / 1015 / 894 | 18 / 6 / 9 | 0.428837 | -2 / -6 / -4 |
| B1 | `center_c478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429106 | 3 / -3 / 1 |
| B1 | `tied_c478` | 1021 / 1014 / 891 | 17 / 7 / 7 | 0.429746 | 1 / -5 / -2 |
| B1 | `swap_c478` | 1022 / 1014 / 892 | 16 / 6 / 7 | 0.428969 | 0 / -5 / -2 |
| B1 | `fitcenter_c478` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fittied_c478` | 1021 / 1014 / 891 | 17 / 7 / 7 | 0.429817 | 1 / -5 / -2 |
| B1 | `split478` | 1021 / 1014 / 891 | 17 / 7 / 7 | 0.429756 | 1 / -5 / -2 |
| B1 | `held_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429111 | 3 / -3 / 1 |
| B1 | `open_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429111 | 3 / -3 / 1 |
| B1 | `shared_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429123 | 3 / -3 / 1 |
| B1 | `last_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429130 | 3 / -3 / 1 |
| B1 | `freeze_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429019 | 3 / -3 / 1 |
| B1 | `reverse_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429104 | 3 / -3 / 1 |
| B1 | `roll_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429090 | 3 / -3 / 1 |
| B1 | `noverify_a479` | 1011 / 1004 / 874 | 46 / 25 / 8 | 0.438914 | 6 / 0 / 5 |
| B1 | `cut_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429120 | 3 / -3 / 1 |
| B1 | `zero_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429151 | 3 / -3 / 1 |
| B1 | `wide_a479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429324 | 3 / -2 / 2 |
| B1 | `trust_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429148 | 3 / -3 / 1 |
| B1 | `fitopen_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitlast_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429143 | 3 / -3 / 1 |
| B1 | `fitshared_a479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429213 | 3 / -2 / 2 |
| B1 | `fitwide_a479` | 1017 / 1010 / 887 | 14 / 7 / 3 | 0.429375 | 4 / -2 / 2 |
| B1 | `fittrust_a479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429119 | 3 / -3 / 1 |
| B1 | `motion479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429145 | 3 / -3 / 1 |
| B1 | `held_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429117 | 3 / -3 / 1 |
| B1 | `open_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429117 | 3 / -3 / 1 |
| B1 | `shared_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429125 | 3 / -3 / 1 |
| B1 | `last_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429126 | 3 / -3 / 1 |
| B1 | `freeze_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429037 | 3 / -3 / 1 |
| B1 | `reverse_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429098 | 3 / -3 / 1 |
| B1 | `roll_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429099 | 3 / -3 / 1 |
| B1 | `noverify_b479` | 1011 / 1004 / 874 | 46 / 25 / 8 | 0.438923 | 6 / 0 / 5 |
| B1 | `cut_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429119 | 3 / -3 / 1 |
| B1 | `zero_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429147 | 3 / -3 / 1 |
| B1 | `wide_b479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429291 | 3 / -2 / 2 |
| B1 | `trust_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429150 | 3 / -3 / 1 |
| B1 | `fitopen_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitlast_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429143 | 3 / -3 / 1 |
| B1 | `fitshared_b479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429211 | 3 / -2 / 2 |
| B1 | `fitwide_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429248 | 3 / -3 / 1 |
| B1 | `fittrust_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429119 | 3 / -3 / 1 |
| B1 | `bare_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429133 | 3 / -3 / 1 |
| B1 | `duration_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429146 | 3 / -3 / 1 |
| B1 | `fitbare_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429123 | 3 / -3 / 1 |
| B1 | `fitduration_b479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429146 | 3 / -3 / 1 |
| B1 | `compact479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429146 | 3 / -3 / 1 |
| B1 | `held_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429112 | 3 / -3 / 1 |
| B1 | `open_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429112 | 3 / -3 / 1 |
| B1 | `shared_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429168 | 3 / -3 / 1 |
| B1 | `last_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429184 | 3 / -3 / 1 |
| B1 | `freeze_c479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429033 | 3 / -2 / 2 |
| B1 | `reverse_c479` | 1020 / 1011 / 888 | 14 / 7 / 4 | 0.429111 | 2 / -3 / 1 |
| B1 | `roll_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429078 | 3 / -3 / 1 |
| B1 | `noverify_c479` | 1011 / 1004 / 874 | 46 / 25 / 8 | 0.438856 | 6 / 0 / 5 |
| B1 | `cut_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429124 | 3 / -3 / 1 |
| B1 | `zero_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429256 | 3 / -3 / 1 |
| B1 | `wide_c479` | 1018 / 1008 / 887 | 15 / 7 / 3 | 0.431400 | 3 / -1 / 1 |
| B1 | `trust_c479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429274 | 3 / -2 / 2 |
| B1 | `fitopen_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitlast_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429153 | 3 / -3 / 1 |
| B1 | `fitshared_c479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429202 | 3 / -2 / 2 |
| B1 | `fitwide_c479` | 1017 / 1010 / 887 | 14 / 7 / 3 | 0.429463 | 4 / -2 / 2 |
| B1 | `fittrust_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429232 | 3 / -3 / 1 |
| B1 | `source_c479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429295 | 3 / -2 / 2 |
| B1 | `unlink_c479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429149 | 3 / -2 / 2 |
| B1 | `prior_c479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429287 | 3 / -2 / 2 |
| B1 | `fitunlink_c479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429194 | 3 / -2 / 2 |
| B1 | `fitprior_c479` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429170 | 3 / -3 / 1 |
| B1 | `arrival479` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429264 | 3 / -2 / 2 |
| B1 | `held_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429109 | 3 / -3 / 1 |
| B1 | `open_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429109 | 3 / -3 / 1 |
| B1 | `half_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `swap_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `recent_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `own_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429263 | 3 / -3 / 1 |
| B1 | `shared_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429168 | 3 / -3 / 1 |
| B1 | `last_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429163 | 3 / -3 / 1 |
| B1 | `freeze_a480` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.428989 | 3 / -2 / 2 |
| B1 | `reverse_a480` | 1019 / 1010 / 887 | 13 / 7 / 3 | 0.429108 | 3 / -2 / 2 |
| B1 | `roll_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429088 | 3 / -3 / 1 |
| B1 | `noverify_a480` | 1011 / 1004 / 874 | 46 / 25 / 8 | 0.438874 | 6 / 0 / 5 |
| B1 | `cut_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429123 | 3 / -3 / 1 |
| B1 | `zero_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429216 | 3 / -3 / 1 |
| B1 | `fitopen_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fithalf_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `fitswap_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `fitrecent_a480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `sharing480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `held_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429109 | 3 / -3 / 1 |
| B1 | `open_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429109 | 3 / -3 / 1 |
| B1 | `half_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `swap_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `recent_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `own_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429263 | 3 / -3 / 1 |
| B1 | `shared_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429168 | 3 / -3 / 1 |
| B1 | `last_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429163 | 3 / -3 / 1 |
| B1 | `freeze_b480` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.428989 | 3 / -2 / 2 |
| B1 | `reverse_b480` | 1019 / 1010 / 887 | 13 / 7 / 3 | 0.429108 | 3 / -2 / 2 |
| B1 | `roll_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429088 | 3 / -3 / 1 |
| B1 | `noverify_b480` | 1011 / 1004 / 874 | 46 / 25 / 8 | 0.438874 | 6 / 0 / 5 |
| B1 | `cut_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429123 | 3 / -3 / 1 |
| B1 | `zero_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429216 | 3 / -3 / 1 |
| B1 | `fitopen_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fithalf_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `fitswap_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `fitrecent_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `pool_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `rotate_b480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `separate480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429215 | 3 / -3 / 1 |
| B1 | `held_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429117 | 3 / -3 / 1 |
| B1 | `open_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429117 | 3 / -3 / 1 |
| B1 | `half_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429114 | 3 / -3 / 1 |
| B1 | `swap_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429114 | 3 / -3 / 1 |
| B1 | `recent_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429114 | 3 / -3 / 1 |
| B1 | `own_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429110 | 3 / -3 / 1 |
| B1 | `shared_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429120 | 3 / -3 / 1 |
| B1 | `last_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429116 | 3 / -3 / 1 |
| B1 | `freeze_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429120 | 3 / -3 / 1 |
| B1 | `reverse_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429122 | 3 / -3 / 1 |
| B1 | `roll_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429121 | 3 / -3 / 1 |
| B1 | `noverify_c480` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438938 | 7 / 0 / 5 |
| B1 | `cut_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `zero_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429115 | 3 / -3 / 1 |
| B1 | `fitopen_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fithalf_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429115 | 3 / -3 / 1 |
| B1 | `fitswap_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429115 | 3 / -3 / 1 |
| B1 | `fitrecent_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429114 | 3 / -3 / 1 |
| B1 | `fitneutral_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `aligned_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429113 | 3 / -3 / 1 |
| B1 | `neutral_c480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429114 | 3 / -3 / 1 |
| B1 | `opposed480` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429114 | 3 / -3 / 1 |
| B1 | `held_a481` | 1020 / 1013 / 890 | 11 / 5 / 4 | 0.428609 | 2 / -5 / -1 |
| B1 | `open_a481` | 1020 / 1013 / 890 | 11 / 5 / 4 | 0.428555 | 2 / -5 / -1 |
| B1 | `static_a481` | 1019 / 1015 / 891 | 16 / 6 / 6 | 0.429085 | 2 / -5 / -1 |
| B1 | `blind_a481` | 1019 / 1015 / 892 | 12 / 4 / 5 | 0.428208 | 3 / -5 / -2 |
| B1 | `flip_a481` | 1013 / 1008 / 883 | 23 / 11 / 3 | 0.437606 | 6 / 0 / 3 |
| B1 | `reverse_a481` | 1013 / 1008 / 883 | 23 / 11 / 3 | 0.437608 | 6 / 0 / 3 |
| B1 | `roll_a481` | 1017 / 1012 / 888 | 34 / 15 / 12 | 0.434126 | 2 / -6 / -2 |
| B1 | `noverify_a481` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `cut_a481` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429052 | 3 / -3 / 1 |
| B1 | `zero_a481` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_a481` | 1020 / 1014 / 892 | 11 / 4 / 5 | 0.428282 | 2 / -4 / -2 |
| B1 | `skipfirst_a481` | 1020 / 1014 / 892 | 11 / 4 / 5 | 0.428246 | 2 / -4 / -2 |
| B1 | `pulse_a481` | 1020 / 1013 / 890 | 11 / 5 / 4 | 0.428563 | 2 / -5 / -1 |
| B1 | `fitopen_a481` | 1020 / 1013 / 890 | 11 / 5 / 4 | 0.428631 | 2 / -5 / -1 |
| B1 | `fitstatic_a481` | 1020 / 1012 / 890 | 11 / 5 / 4 | 0.428003 | 2 / -3 / -1 |
| B1 | `fitblind_a481` | 1019 / 1015 / 892 | 12 / 4 / 5 | 0.428221 | 3 / -5 / -2 |
| B1 | `provenance481` | 1019 / 1015 / 892 | 12 / 4 / 5 | 0.428226 | 3 / -5 / -2 |
| B1 | `held_b481` | 1021 / 1014 / 891 | 12 / 5 / 5 | 0.428592 | 1 / -5 / -1 |
| B1 | `open_b481` | 1021 / 1014 / 891 | 12 / 5 / 5 | 0.428534 | 1 / -5 / -1 |
| B1 | `static_b481` | 1019 / 1015 / 892 | 20 / 7 / 8 | 0.429820 | 2 / -6 / -2 |
| B1 | `blind_b481` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428087 | 1 / -7 / -4 |
| B1 | `flip_b481` | 1016 / 1006 / 884 | 20 / 10 / 3 | 0.437117 | 4 / 1 / 2 |
| B1 | `reverse_b481` | 1016 / 1006 / 884 | 20 / 10 / 3 | 0.437118 | 4 / 1 / 2 |
| B1 | `roll_b481` | 1021 / 1012 / 889 | 28 / 12 / 10 | 0.433318 | 0 / -5 / -1 |
| B1 | `noverify_b481` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `cut_b481` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.429011 | 2 / -3 / 1 |
| B1 | `zero_b481` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_b481` | 1021 / 1015 / 893 | 10 / 3 / 5 | 0.428234 | 1 / -5 / -3 |
| B1 | `skipfirst_b481` | 1020 / 1014 / 892 | 11 / 4 / 5 | 0.428213 | 2 / -5 / -2 |
| B1 | `pulse_b481` | 1021 / 1014 / 891 | 12 / 5 / 5 | 0.428529 | 1 / -5 / -1 |
| B1 | `fitopen_b481` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429119 | 3 / -3 / 1 |
| B1 | `fitstatic_b481` | 1021 / 1016 / 893 | 12 / 4 / 6 | 0.428546 | 1 / -6 / -3 |
| B1 | `fitblind_b481` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428121 | 1 / -7 / -4 |
| B1 | `detail481` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428118 | 1 / -7 / -4 |
| B1 | `held_c481` | 1021 / 1014 / 891 | 12 / 5 / 5 | 0.428598 | 1 / -5 / -1 |
| B1 | `open_c481` | 1021 / 1014 / 891 | 12 / 5 / 5 | 0.428544 | 1 / -5 / -1 |
| B1 | `static_c481` | 1019 / 1015 / 892 | 20 / 7 / 8 | 0.429836 | 2 / -6 / -2 |
| B1 | `blind_c481` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428078 | 1 / -7 / -4 |
| B1 | `flip_c481` | 1016 / 1007 / 885 | 20 / 10 / 4 | 0.436603 | 4 / 1 / 2 |
| B1 | `reverse_c481` | 1016 / 1006 / 884 | 20 / 10 / 3 | 0.437011 | 4 / 1 / 2 |
| B1 | `roll_c481` | 1021 / 1012 / 889 | 28 / 12 / 10 | 0.433246 | 0 / -5 / -1 |
| B1 | `noverify_c481` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `cut_c481` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.429013 | 2 / -3 / 1 |
| B1 | `zero_c481` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_c481` | 1021 / 1015 / 893 | 10 / 3 / 5 | 0.428230 | 1 / -5 / -3 |
| B1 | `skipfirst_c481` | 1020 / 1014 / 892 | 11 / 4 / 5 | 0.428209 | 2 / -5 / -2 |
| B1 | `pulse_c481` | 1021 / 1014 / 891 | 12 / 5 / 5 | 0.428535 | 1 / -5 / -1 |
| B1 | `nodir_c481` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428114 | 1 / -7 / -4 |
| B1 | `fitopen_c481` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitstatic_c481` | 1019 / 1009 / 888 | 15 / 6 / 3 | 0.430472 | 2 / -1 / 1 |
| B1 | `fitblind_c481` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428109 | 1 / -7 / -4 |
| B1 | `fitnodir_c481` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428112 | 1 / -7 / -4 |
| B1 | `selective481` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428114 | 1 / -7 / -4 |
| B1 | `held_a482` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.428937 | 2 / -3 / 1 |
| B1 | `open_a482` | 1019 / 1011 / 888 | 14 / 7 / 4 | 0.428976 | 3 / -2 / 1 |
| B1 | `static_a482` | 1022 / 1014 / 892 | 18 / 7 / 8 | 0.430016 | -1 / -5 / -2 |
| B1 | `blind_a482` | 1020 / 1010 / 889 | 16 / 7 / 5 | 0.429257 | 2 / -1 / 0 |
| B1 | `flip_a482` | 1020 / 1008 / 888 | 15 / 7 / 4 | 0.430323 | 2 / 0 / 1 |
| B1 | `reverse_a482` | 1018 / 1012 / 889 | 12 / 5 / 3 | 0.430582 | 3 / -3 / 1 |
| B1 | `roll_a482` | 1021 / 1007 / 886 | 24 / 12 / 7 | 0.432131 | -1 / 0 / 0 |
| B1 | `noverify_a482` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `cut_a482` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.429120 | 2 / -3 / 1 |
| B1 | `zero_a482` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_a482` | 1021 / 1012 / 891 | 14 / 5 / 5 | 0.428489 | 1 / -3 / -1 |
| B1 | `skipfirst_a482` | 1021 / 1012 / 891 | 14 / 5 / 5 | 0.428443 | 1 / -3 / -1 |
| B1 | `pulse_a482` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.428994 | 2 / -3 / 1 |
| B1 | `nodir_a482` | 1022 / 1013 / 892 | 15 / 5 / 6 | 0.428376 | 0 / -4 / -2 |
| B1 | `plain_a482` | 1022 / 1016 / 894 | 11 / 3 / 6 | 0.428017 | 0 / -6 / -4 |
| B1 | `common_a482` | 1021 / 1015 / 893 | 12 / 4 / 6 | 0.428010 | 1 / -5 / -3 |
| B1 | `against_a482` | 1019 / 1014 / 890 | 12 / 5 / 4 | 0.428901 | 3 / -5 / 0 |
| B1 | `offset_a482` | 1019 / 1008 / 887 | 16 / 8 / 4 | 0.429812 | 3 / 0 / 2 |
| B1 | `fitopen_a482` | 1019 / 1009 / 887 | 14 / 7 / 3 | 0.429229 | 3 / -1 / 2 |
| B1 | `fitstatic_a482` | 1019 / 1010 / 888 | 14 / 7 / 4 | 0.429758 | 3 / -2 / 1 |
| B1 | `fitblind_a482` | 1020 / 1009 / 888 | 15 / 7 / 4 | 0.429466 | 2 / 0 / 1 |
| B1 | `fitnodir_a482` | 1022 / 1013 / 892 | 15 / 5 / 6 | 0.428559 | 0 / -4 / -2 |
| B1 | `fitcommon_a482` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428119 | 1 / -7 / -4 |
| B1 | `spread482` | 1022 / 1013 / 892 | 15 / 5 / 6 | 0.428373 | 0 / -4 / -2 |
| B1 | `held_b482` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.428881 | 2 / -3 / 1 |
| B1 | `open_b482` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.428992 | 2 / -3 / 1 |
| B1 | `static_b482` | 1022 / 1015 / 893 | 17 / 6 / 8 | 0.429600 | -1 / -6 / -3 |
| B1 | `blind_b482` | 1022 / 1013 / 892 | 15 / 5 / 6 | 0.428838 | 0 / -4 / -2 |
| B1 | `flip_b482` | 1021 / 1006 / 887 | 16 / 7 / 3 | 0.430533 | 1 / 2 / 2 |
| B1 | `reverse_b482` | 1018 / 1010 / 888 | 14 / 6 / 3 | 0.431100 | 3 / -1 / 1 |
| B1 | `roll_b482` | 1021 / 1009 / 887 | 22 / 10 / 6 | 0.432122 | 0 / -2 / 0 |
| B1 | `noverify_b482` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `cut_b482` | 1020 / 1012 / 889 | 13 / 6 / 4 | 0.429123 | 2 / -3 / 1 |
| B1 | `zero_b482` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_b482` | 1021 / 1015 / 892 | 9 / 3 / 4 | 0.428213 | 1 / -5 / -2 |
| B1 | `skipfirst_b482` | 1022 / 1015 / 893 | 10 / 3 / 5 | 0.428168 | 0 / -5 / -3 |
| B1 | `pulse_b482` | 1020 / 1013 / 890 | 12 / 5 / 4 | 0.428896 | 2 / -4 / 0 |
| B1 | `nodir_b482` | 1022 / 1016 / 893 | 10 / 3 / 5 | 0.428125 | 0 / -6 / -3 |
| B1 | `plain_b482` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428042 | 1 / -7 / -4 |
| B1 | `common_b482` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428043 | 1 / -7 / -4 |
| B1 | `against_b482` | 1020 / 1015 / 891 | 13 / 5 / 5 | 0.428816 | 2 / -5 / -1 |
| B1 | `offset_b482` | 1019 / 1008 / 887 | 16 / 8 / 4 | 0.429806 | 3 / 0 / 2 |
| B1 | `opposite_b482` | 1023 / 1016 / 894 | 11 / 3 / 6 | 0.428133 | -1 / -6 / -4 |
| B1 | `rawrank_b482` | 1023 / 1016 / 894 | 9 / 2 / 5 | 0.427988 | -1 / -6 / -4 |
| B1 | `fitopen_b482` | 1019 / 1010 / 888 | 14 / 7 / 4 | 0.429197 | 3 / -2 / 1 |
| B1 | `fitstatic_b482` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429325 | 4 / -2 / 2 |
| B1 | `fitblind_b482` | 1020 / 1009 / 888 | 15 / 7 / 4 | 0.429466 | 2 / 0 / 1 |
| B1 | `fitnodir_b482` | 1022 / 1013 / 892 | 15 / 5 / 6 | 0.428559 | 0 / -4 / -2 |
| B1 | `fitcommon_b482` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428119 | 1 / -7 / -4 |
| B1 | `fitrawrank_b482` | 1022 / 1007 / 888 | 16 / 8 / 5 | 0.429794 | -1 / 0 / -1 |
| B1 | `ranking482` | 1022 / 1016 / 893 | 10 / 3 / 5 | 0.428106 | 0 / -6 / -3 |
| B1 | `held_c482` | 1019 / 1010 / 889 | 22 / 11 / 9 | 0.429085 | 1 / -3 / -2 |
| B1 | `open_c482` | 1022 / 1012 / 892 | 23 / 10 / 11 | 0.428693 | -2 / -4 / -4 |
| B1 | `static_c482` | 1022 / 1010 / 889 | 22 / 10 / 8 | 0.429266 | -2 / -1 / -1 |
| B1 | `blind_c482` | 1023 / 1016 / 894 | 13 / 4 / 7 | 0.428146 | -1 / -6 / -4 |
| B1 | `flip_c482` | 1020 / 1004 / 886 | 23 / 11 / 6 | 0.429872 | -2 / 2 / -1 |
| B1 | `reverse_c482` | 1018 / 1011 / 889 | 17 / 8 / 6 | 0.431966 | 2 / -3 / -2 |
| B1 | `roll_c482` | 1015 / 1007 / 883 | 28 / 14 / 6 | 0.433617 | 2 / 0 / 2 |
| B1 | `noverify_c482` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `cut_c482` | 1020 / 1013 / 890 | 14 / 6 / 5 | 0.429020 | 2 / -4 / 0 |
| B1 | `zero_c482` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_c482` | 1021 / 1012 / 891 | 13 / 5 / 5 | 0.428883 | 1 / -4 / -2 |
| B1 | `skipfirst_c482` | 1016 / 1010 / 887 | 19 / 10 / 6 | 0.429043 | 4 / -2 / 1 |
| B1 | `pulse_c482` | 1020 / 1013 / 890 | 14 / 6 / 5 | 0.429112 | 2 / -4 / 0 |
| B1 | `nodir_c482` | 1023 / 1016 / 894 | 9 / 2 / 5 | 0.428016 | -1 / -6 / -4 |
| B1 | `plain_c482` | 1021 / 1018 / 895 | 13 / 3 / 7 | 0.428089 | 1 / -8 / -5 |
| B1 | `common_c482` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428025 | 1 / -7 / -4 |
| B1 | `against_c482` | 1020 / 1015 / 892 | 13 / 5 / 6 | 0.429319 | 2 / -5 / -2 |
| B1 | `offset_c482` | 1022 / 1012 / 891 | 22 / 8 / 8 | 0.428941 | -1 / -2 / -2 |
| B1 | `opposite_c482` | 1022 / 1015 / 893 | 10 / 3 / 5 | 0.428494 | 0 / -5 / -3 |
| B1 | `rawrank_c482` | 1020 / 1009 / 889 | 26 / 12 / 10 | 0.429314 | -1 / -1 / -2 |
| B1 | `pooled_c482` | 1016 / 1011 / 888 | 22 / 10 / 7 | 0.429427 | 4 / -3 / 0 |
| B1 | `unit_c482` | 1015 / 1014 / 885 | 42 / 18 / 12 | 0.434818 | 4 / -4 / 3 |
| B1 | `centered_c482` | 1020 / 1014 / 892 | 12 / 4 / 5 | 0.428095 | 2 / -4 / -2 |
| B1 | `fitopen_c482` | 1018 / 1011 / 888 | 14 / 7 / 4 | 0.428974 | 4 / -3 / 1 |
| B1 | `fitstatic_c482` | 1016 / 1012 / 888 | 22 / 11 / 8 | 0.428923 | 3 / -5 / -1 |
| B1 | `fitblind_c482` | 1020 / 1009 / 888 | 15 / 7 / 4 | 0.429466 | 2 / 0 / 1 |
| B1 | `fitnodir_c482` | 1022 / 1013 / 892 | 15 / 5 / 6 | 0.428559 | 0 / -4 / -2 |
| B1 | `fitcommon_c482` | 1021 / 1017 / 894 | 12 / 3 / 6 | 0.428119 | 1 / -7 / -4 |
| B1 | `fitrawrank_c482` | 1019 / 1011 / 890 | 22 / 10 / 9 | 0.429110 | 0 / -3 / -3 |
| B1 | `fitpooled_c482` | 1019 / 1010 / 889 | 20 / 9 / 7 | 0.429529 | 1 / -1 / -1 |
| B1 | `fitunit_c482` | 1022 / 1013 / 893 | 17 / 6 / 8 | 0.428861 | -1 / -3 / -3 |
| B1 | `absolute482` | 1018 / 1010 / 889 | 22 / 10 / 8 | 0.429003 | 2 / -2 / -1 |
| B1 | `held_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429047 | 3 / -3 / 1 |
| B1 | `open_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429052 | 3 / -3 / 1 |
| B1 | `static_a483` | 1018 / 1011 / 888 | 14 / 7 / 4 | 0.428978 | 4 / -3 / 1 |
| B1 | `blind_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429105 | 3 / -3 / 1 |
| B1 | `flip_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429195 | 3 / -3 / 1 |
| B1 | `reverse_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429195 | 3 / -3 / 1 |
| B1 | `roll_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.428881 | 3 / -3 / 1 |
| B1 | `noverify_a483` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `cut_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429096 | 3 / -3 / 1 |
| B1 | `zero_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_a483` | 1019 / 1012 / 889 | 11 / 5 / 3 | 0.429100 | 3 / -4 / 0 |
| B1 | `skipfirst_a483` | 1019 / 1012 / 889 | 11 / 5 / 3 | 0.429107 | 3 / -4 / 0 |
| B1 | `pulse_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429048 | 3 / -3 / 1 |
| B1 | `nodir_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429106 | 3 / -3 / 1 |
| B1 | `plain_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429029 | 3 / -3 / 1 |
| B1 | `opposite_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429169 | 3 / -3 / 1 |
| B1 | `scoreonly_a483` | 1022 / 1012 / 891 | 22 / 9 / 9 | 0.429205 | -3 / -4 / -4 |
| B1 | `tagonly_a483` | 1020 / 1014 / 891 | 10 / 4 / 4 | 0.428426 | 2 / -5 / -1 |
| B1 | `tagcenter_a483` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429213 | 4 / -2 / 2 |
| B1 | `scorecenter_a483` | 1019 / 1012 / 889 | 15 / 7 / 5 | 0.429004 | 3 / -4 / 0 |
| B1 | `raw_a483` | 1019 / 1011 / 888 | 16 / 8 / 5 | 0.429159 | 3 / -3 / 1 |
| B1 | `independent_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `constant_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fitopen_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429153 | 3 / -3 / 1 |
| B1 | `fitscoreonly_a483` | 1021 / 1011 / 891 | 20 / 8 / 8 | 0.429759 | -1 / -2 / -2 |
| B1 | `fittagcenter_a483` | 1018 / 1010 / 887 | 13 / 7 / 3 | 0.429195 | 4 / -2 / 2 |
| B1 | `fitscorecenter_a483` | 1019 / 1013 / 890 | 12 / 5 / 4 | 0.429039 | 3 / -5 / -1 |
| B1 | `fitnodir_a483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429117 | 3 / -3 / 1 |
| B1 | `interaction483` | 1019 / 1012 / 889 | 11 / 5 / 3 | 0.429030 | 3 / -4 / 0 |
| B1 | `held_b483` | 1021 / 1012 / 890 | 10 / 5 / 4 | 0.428924 | 1 / -4 / -1 |
| B1 | `open_b483` | 1022 / 1012 / 891 | 10 / 4 / 4 | 0.428415 | 0 / -2 / -1 |
| B1 | `static_b483` | 1025 / 1009 / 890 | 13 / 6 / 5 | 0.429859 | -3 / 0 / -1 |
| B1 | `blind_b483` | 1018 / 1009 / 886 | 15 / 8 / 3 | 0.433659 | 3 / 0 / 2 |
| B1 | `flip_b483` | 1022 / 1013 / 893 | 16 / 5 / 7 | 0.429353 | 0 / -4 / -3 |
| B1 | `reverse_b483` | 1022 / 1013 / 893 | 16 / 5 / 7 | 0.429353 | 0 / -4 / -3 |
| B1 | `roll_b483` | 1021 / 1008 / 887 | 12 / 6 / 2 | 0.430458 | 1 / 1 / 2 |
| B1 | `noverify_b483` | 1010 / 1004 / 874 | 46 / 25 / 8 | 0.438939 | 7 / 0 / 5 |
| B1 | `cut_b483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.428914 | 3 / -3 / 1 |
| B1 | `zero_b483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `pastonly_b483` | 1019 / 1009 / 888 | 4 / 3 / 0 | 0.430314 | 3 / 0 / 2 |
| B1 | `skipfirst_b483` | 1014 / 1005 / 882 | 16 / 10 / 1 | 0.431821 | 6 / 2 / 5 |
| B1 | `pulse_b483` | 1020 / 1012 / 890 | 12 / 5 / 4 | 0.428525 | 2 / -4 / -1 |
| B1 | `nodir_b483` | 1018 / 1009 / 886 | 15 / 8 / 3 | 0.434541 | 3 / 0 / 2 |
| B1 | `plain_b483` | 1021 / 1015 / 892 | 7 / 2 / 3 | 0.429520 | 1 / -5 / -2 |
| B1 | `opposite_b483` | 1020 / 1012 / 891 | 16 / 6 / 6 | 0.429986 | 2 / -3 / -1 |
| B1 | `scoreonly_b483` | 1013 / 1012 / 886 | 40 / 16 / 11 | 0.433739 | 6 / -4 / 1 |
| B1 | `tagonly_b483` | 1021 / 1015 / 892 | 12 / 4 / 5 | 0.430558 | 0 / -6 / -3 |
| B1 | `tagcenter_b483` | 1019 / 1006 / 884 | 12 / 8 / 1 | 0.431243 | 2 / 1 / 5 |
| B1 | `scorecenter_b483` | 1018 / 1002 / 884 | 28 / 13 / 6 | 0.429559 | -1 / 4 / 0 |
| B1 | `raw_b483` | 1019 / 1006 / 888 | 26 / 10 / 7 | 0.430579 | -1 / 1 / -2 |
| B1 | `independent_b483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `constant_b483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429118 | 3 / -3 / 1 |
| B1 | `fixed_b483` | 1019 / 1012 / 889 | 11 / 5 / 3 | 0.429072 | 3 / -4 / 0 |
| B1 | `minority_b483` | 1022 / 1009 / 891 | 13 / 6 / 6 | 0.430816 | -1 / -2 / -3 |
| B1 | `fitopen_b483` | 1019 / 1010 / 888 | 12 / 6 / 3 | 0.430140 | 3 / -2 / 1 |
| B1 | `fitscoreonly_b483` | 1013 / 1014 / 889 | 33 / 13 / 11 | 0.429763 | 6 / -6 / -1 |
| B1 | `fittagcenter_b483` | 1020 / 1008 / 887 | 9 / 6 / 2 | 0.430202 | 1 / 0 / 2 |
| B1 | `fitscorecenter_b483` | 1019 / 1006 / 887 | 26 / 11 / 7 | 0.429807 | -1 / 2 / -1 |
| B1 | `fitnodir_b483` | 1019 / 1011 / 888 | 12 / 6 / 3 | 0.429112 | 3 / -3 / 1 |
| B1 | `switch_check` | 1023 / 1010 / 891 | 0 / 0 / 0 | 0.429794 | 0 / 0 / 0 |
| B1 | `repair_switch` | 1030 / 1022 / 900 | 18 / 3 / 12 | 0.423346 | -8 / -12 / -9 |
| B2 | `switch` | 1004 / 980 / 861 | 0 / 0 / 0 | 0.450651 | 0 / 0 / 0 |
| B2 | `adjust` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450131 | 3 / -5 / 1 |
| B2 | `single_gate` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450023 | 3 / -5 / 1 |
| B2 | `adapter` | 998 / 975 / 854 | 80 / 26 / 19 | 0.456096 | 4 / 0 / 2 |
| B2 | `neutral` | 997 / 979 / 858 | 31 / 8 / 5 | 0.450799 | 2 / -1 / 1 |
| B2 | `output_gate` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450716 | 3 / -2 / 1 |
| B2 | `full_neutral` | 995 / 980 / 857 | 30 / 8 / 4 | 0.450681 | 4 / -2 / 2 |
| B2 | `full_gate` | 995 / 981 / 858 | 31 / 8 / 5 | 0.450565 | 4 / -2 / 1 |
| B2 | `disabled` | 997 / 979 / 858 | 31 / 8 / 5 | 0.450799 | 2 / -1 / 1 |
| B2 | `split_gate` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450694 | 3 / -2 / 1 |
| B2 | `mixture_neutral` | 995 / 981 / 858 | 31 / 8 / 5 | 0.450704 | 3 / -3 / 1 |
| B2 | `mixture_gate` | 994 / 982 / 858 | 32 / 8 / 5 | 0.450588 | 4 / -3 / 1 |
| B2 | `product_neutral` | 995 / 981 / 858 | 31 / 8 / 5 | 0.450704 | 3 / -3 / 1 |
| B2 | `from_product` | 994 / 982 / 858 | 32 / 8 / 5 | 0.450588 | 4 / -3 / 1 |
| B2 | `moment` | 995 / 980 / 857 | 30 / 8 / 4 | 0.450690 | 4 / -2 / 2 |
| B2 | `once` | 997 / 979 / 858 | 31 / 8 / 5 | 0.450798 | 2 / -1 / 1 |
| B2 | `pre_trust` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450693 | 3 / -2 / 1 |
| B2 | `local` | 997 / 979 / 856 | 32 / 10 / 5 | 0.451503 | 2 / -1 / 2 |
| B2 | `common` | 997 / 979 / 858 | 31 / 8 / 5 | 0.450798 | 2 / -1 / 1 |
| B2 | `reverse_trust` | 997 / 978 / 857 | 30 / 8 / 4 | 0.450925 | 2 / 0 / 2 |
| B2 | `swap_trust` | 996 / 979 / 857 | 31 / 8 / 4 | 0.450897 | 3 / -1 / 2 |
| B2 | `single_given` | 997 / 983 / 860 | 33 / 7 / 6 | 0.450002 | 2 / -5 / 0 |
| B2 | `full_given` | 995 / 981 / 858 | 31 / 8 / 5 | 0.450567 | 4 / -2 / 1 |
| B2 | `single_common` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450138 | 3 / -5 / 1 |
| B2 | `split_common` | 997 / 979 / 858 | 31 / 8 / 5 | 0.450798 | 2 / -1 / 1 |
| B2 | `full_common` | 995 / 980 / 857 | 30 / 8 / 4 | 0.450690 | 4 / -2 / 2 |
| B2 | `gained` | 997 / 979 / 858 | 31 / 8 / 5 | 0.451181 | 2 / -1 / 1 |
| B2 | `online` | 995 / 977 / 856 | 29 / 9 / 4 | 0.451365 | 4 / 0 / 2 |
| B2 | `low_common` | 995 / 977 / 856 | 29 / 9 / 4 | 0.451449 | 4 / 0 / 2 |
| B2 | `centered` | 995 / 977 / 856 | 29 / 9 / 4 | 0.451450 | 4 / 0 / 2 |
| B2 | `ordered` | 995 / 977 / 856 | 29 / 9 / 4 | 0.451454 | 4 / 0 / 2 |
| B2 | `residual` | 995 / 977 / 856 | 29 / 9 / 4 | 0.451453 | 4 / 0 / 2 |
| B2 | `before_fixed` | 995 / 977 / 855 | 32 / 12 / 6 | 0.457658 | 4 / 0 / 3 |
| B2 | `before_soft` | 996 / 978 / 856 | 32 / 11 / 6 | 0.454327 | 3 / -1 / 2 |
| B2 | `before_choice` | 997 / 977 / 857 | 30 / 9 / 5 | 0.451263 | 2 / 0 / 1 |
| B2 | `past_median` | 994 / 977 / 854 | 30 / 12 / 5 | 0.457684 | 5 / 1 / 4 |
| B2 | `past_quantile` | 995 / 976 / 854 | 31 / 12 / 5 | 0.457711 | 4 / 2 / 4 |
| B2 | `past_choice` | 995 / 979 / 857 | 30 / 9 / 5 | 0.451258 | 4 / -1 / 1 |
| B2 | `output_d` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450716 | 3 / -2 / 1 |
| B2 | `constant` | 996 / 979 / 857 | 29 / 8 / 4 | 0.450898 | 3 / -1 / 2 |
| B2 | `single_constant` | 995 / 983 / 858 | 34 / 8 / 5 | 0.450249 | 4 / -5 / 1 |
| B2 | `scaled` | 997 / 979 / 858 | 31 / 8 / 5 | 0.450811 | 2 / -1 / 1 |
| B2 | `single_scaled` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450149 | 3 / -5 / 1 |
| B2 | `shadow` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450704 | 3 / -2 / 1 |
| B2 | `single_shadow` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450030 | 3 / -5 / 1 |
| B2 | `immediate` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450737 | 3 / -2 / 1 |
| B2 | `single_immediate` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450065 | 3 / -5 / 1 |
| B2 | `recent` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450705 | 3 / -2 / 1 |
| B2 | `priority` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450737 | 3 / -2 / 1 |
| B2 | `single_priority` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450065 | 3 / -5 / 1 |
| B2 | `older` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450603 | 3 / -2 / 1 |
| B2 | `single_older` | 996 / 983 / 859 | 33 / 7 / 5 | 0.449918 | 3 / -5 / 1 |
| B2 | `mean_lag` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450693 | 3 / -2 / 1 |
| B2 | `single_mean_lag` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450023 | 3 / -5 / 1 |
| B2 | `hold_lag` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450674 | 3 / -2 / 1 |
| B2 | `single_hold_lag` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450012 | 3 / -5 / 1 |
| B2 | `independent_lag` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450693 | 3 / -2 / 1 |
| B2 | `single_independent_lag` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450023 | 3 / -5 / 1 |
| B2 | `updated` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450693 | 3 / -2 / 1 |
| B2 | `instant` | 995 / 981 / 858 | 31 / 8 / 5 | 0.450729 | 3 / -3 / 1 |
| B2 | `locked` | 995 / 980 / 857 | 30 / 8 / 4 | 0.450687 | 4 / -2 / 2 |
| B2 | `rho_only` | 997 / 979 / 858 | 31 / 8 / 5 | 0.450799 | 2 / -1 / 1 |
| B2 | `first_only` | 996 / 979 / 857 | 31 / 8 / 4 | 0.450753 | 3 / -1 / 2 |
| B2 | `no_first` | 995 / 981 / 858 | 31 / 8 / 5 | 0.450712 | 3 / -3 / 1 |
| B2 | `inverse` | 996 / 980 / 857 | 32 / 8 / 4 | 0.451032 | 2 / -2 / 2 |
| B2 | `mixed_start` | 995 / 981 / 858 | 31 / 8 / 5 | 0.450712 | 3 / -3 / 1 |
| B2 | `signed466` | 995 / 980 / 857 | 30 / 8 / 4 | 0.450772 | 4 / -2 / 2 |
| B2 | `free466` | 995 / 980 / 857 | 30 / 8 / 4 | 0.450768 | 4 / -2 / 2 |
| B2 | `trust466` | 996 / 979 / 857 | 31 / 8 / 4 | 0.450738 | 3 / -1 / 2 |
| B2 | `unweighted` | 996 / 980 / 858 | 30 / 8 / 5 | 0.450684 | 3 / -2 / 1 |
| B2 | `current` | 996 / 980 / 858 | 30 / 8 / 5 | 0.450686 | 3 / -2 / 1 |
| B2 | `expected` | 996 / 980 / 858 | 30 / 8 / 5 | 0.450685 | 3 / -2 / 1 |
| B2 | `transfer` | 996 / 980 / 858 | 30 / 8 / 5 | 0.450687 | 3 / -2 / 1 |
| B2 | `orthogonal` | 996 / 980 / 858 | 30 / 8 / 5 | 0.450687 | 3 / -2 / 1 |
| B2 | `restricted` | 996 / 980 / 858 | 30 / 8 / 5 | 0.450687 | 3 / -2 / 1 |
| B2 | `robust` | 996 / 980 / 858 | 30 / 8 / 5 | 0.450687 | 3 / -2 / 1 |
| B2 | `parallel` | 996 / 980 / 858 | 30 / 8 / 5 | 0.450684 | 3 / -2 / 1 |
| B2 | `restore_b` | 995 / 980 / 857 | 30 / 8 / 4 | 0.450674 | 4 / -2 / 2 |
| B2 | `common_b` | 996 / 979 / 857 | 31 / 8 / 4 | 0.450801 | 3 / -1 / 2 |
| B2 | `triplet` | 995 / 980 / 857 | 30 / 8 / 4 | 0.450687 | 4 / -2 / 2 |
| B2 | `early_state` | 995 / 980 / 857 | 32 / 8 / 4 | 0.450652 | 3 / -2 / 2 |
| B2 | `early_weight` | 995 / 980 / 857 | 30 / 8 / 4 | 0.450687 | 4 / -2 / 2 |
| B2 | `early_alone` | 996 / 980 / 858 | 32 / 8 / 5 | 0.450763 | 2 / -2 / 1 |
| B2 | `early_opposite` | 996 / 980 / 857 | 32 / 8 / 4 | 0.450997 | 2 / -2 / 2 |
| B2 | `early_swap` | 995 / 985 / 859 | 33 / 8 / 6 | 0.450989 | 4 / -6 / 1 |
| B2 | `early_project` | 995 / 982 / 857 | 34 / 9 / 5 | 0.450308 | 4 / -4 / 2 |
| B2 | `early_once` | 995 / 980 / 857 | 30 / 8 / 4 | 0.450804 | 4 / -2 / 1 |
| B2 | `early_exact` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450131 | 3 / -5 / 1 |
| B2 | `early_exact_head` | 996 / 983 / 859 | 33 / 7 / 5 | 0.450134 | 3 / -5 / 1 |
| B2 | `always468` | 995 / 982 / 857 | 34 / 9 / 5 | 0.450309 | 4 / -4 / 2 |
| B2 | `recent468` | 995 / 978 / 856 | 32 / 9 / 4 | 0.450466 | 4 / 0 / 2 |
| B2 | `opposite468` | 996 / 983 / 859 | 33 / 8 / 6 | 0.450470 | 2 / -4 / 0 |
| B2 | `score468` | 995 / 978 / 856 | 32 / 9 / 4 | 0.450896 | 4 / 0 / 2 |
| B2 | `half468` | 995 / 980 / 857 | 32 / 8 / 4 | 0.450652 | 3 / -2 / 2 |
| B2 | `anti468` | 995 / 980 / 857 | 32 / 8 / 4 | 0.450652 | 3 / -2 / 2 |
| B2 | `early` | 995 / 980 / 857 | 32 / 8 / 4 | 0.450652 | 3 / -2 / 2 |
| B2 | `stage_full` | 998 / 985 / 861 | 30 / 7 / 7 | 0.451829 | 3 / -8 / -2 |
| B2 | `stage_first` | 995 / 980 / 858 | 29 / 10 / 7 | 0.452896 | 4 / -3 / -1 |
| B2 | `stage_drop` | 996 / 981 / 859 | 28 / 9 / 7 | 0.452787 | 4 / -4 / -1 |
| B2 | `stage_inverse` | 999 / 982 / 860 | 29 / 9 / 8 | 0.453610 | 2 / -5 / -1 |
| B2 | `stage_wire` | 994 / 986 / 859 | 32 / 9 / 7 | 0.452025 | 6 / -9 / 0 |
| B2 | `phase112` | 1001 / 983 / 862 | 16 / 4 / 5 | 0.452384 | 1 / -5 / -2 |
| B2 | `phase_a469` | 995 / 985 / 859 | 31 / 9 / 7 | 0.452020 | 6 / -8 / 0 |
| B2 | `fold469` | 994 / 986 / 859 | 32 / 9 / 7 | 0.452033 | 6 / -9 / 0 |
| B2 | `fold_first469` | 996 / 981 / 859 | 28 / 9 / 7 | 0.452905 | 3 / -4 / -2 |
| B2 | `fold_drop469` | 996 / 981 / 859 | 28 / 9 / 7 | 0.452787 | 4 / -4 / -1 |
| B2 | `fold_inverse469` | 999 / 982 / 860 | 29 / 9 / 8 | 0.453643 | 2 / -5 / -1 |
| B2 | `answer_mean469` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452097 | 3 / -7 / -2 |
| B2 | `answer_odds469` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452087 | 3 / -7 / -2 |
| B2 | `static469` | 996 / 986 / 861 | 25 / 6 / 6 | 0.452439 | 4 / -9 / -3 |
| B2 | `anti469` | 996 / 986 / 861 | 25 / 6 / 6 | 0.452429 | 4 / -9 / -3 |
| B2 | `remove469` | 998 / 986 / 862 | 23 / 5 / 6 | 0.452631 | 3 / -9 / -3 |
| B2 | `reflect469` | 999 / 987 / 863 | 24 / 5 / 7 | 0.452779 | 2 / -10 / -4 |
| B2 | `adaptive_full469` | 997 / 985 / 861 | 24 / 6 / 6 | 0.452430 | 3 / -8 / -3 |
| B2 | `stage` | 997 / 985 / 861 | 24 / 6 / 6 | 0.452448 | 3 / -8 / -3 |
| B2 | `switch_drop` | 1000 / 986 / 863 | 21 / 4 / 6 | 0.452556 | 1 / -9 / -3 |
| B2 | `switch_inverse` | 999 / 985 / 862 | 24 / 6 / 7 | 0.452808 | 2 / -8 / -3 |
| B2 | `switch_erase` | 997 / 985 / 861 | 26 / 6 / 6 | 0.452307 | 3 / -8 / -3 |
| B2 | `switch_alternate` | 995 / 985 / 860 | 26 / 7 / 6 | 0.452739 | 4 / -8 / -3 |
| B2 | `persist_a470` | 996 / 984 / 860 | 27 / 7 / 6 | 0.452283 | 4 / -7 / -2 |
| B2 | `full_a470` | 997 / 985 / 861 | 26 / 6 / 6 | 0.452242 | 3 / -8 / -2 |
| B2 | `revisit_b470` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452123 | 3 / -7 / -2 |
| B2 | `reset_half470` | 998 / 988 / 863 | 23 / 4 / 6 | 0.452463 | 2 / -11 / -3 |
| B2 | `remove_b470` | 1001 / 985 / 863 | 20 / 4 / 6 | 0.452501 | 1 / -8 / -3 |
| B2 | `reflect_b470` | 998 / 984 / 861 | 25 / 7 / 7 | 0.452864 | 3 / -7 / -2 |
| B2 | `compact_b470` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452126 | 3 / -7 / -2 |
| B2 | `full_b470` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452042 | 3 / -7 / -2 |
| B2 | `pooled_c470` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452218 | 3 / -7 / -2 |
| B2 | `reverse_c470` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452194 | 3 / -7 / -2 |
| B2 | `flat_c470` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452218 | 3 / -7 / -2 |
| B2 | `retain_c470` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452177 | 3 / -7 / -2 |
| B2 | `remove_c470` | 1001 / 985 / 863 | 20 / 4 / 6 | 0.452531 | 1 / -8 / -3 |
| B2 | `reflect_c470` | 998 / 984 / 861 | 25 / 7 / 7 | 0.452858 | 3 / -7 / -2 |
| B2 | `ordered470` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452195 | 3 / -7 / -2 |
| B2 | `dense470` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452121 | 3 / -7 / -2 |
| B2 | `retain471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452201 | 3 / -7 / -2 |
| B2 | `remove471` | 1001 / 985 / 863 | 20 / 4 / 6 | 0.452555 | 1 / -8 / -3 |
| B2 | `reflect471` | 998 / 984 / 861 | 25 / 7 / 7 | 0.452883 | 3 / -7 / -2 |
| B2 | `reverse471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452218 | 3 / -7 / -2 |
| B2 | `evidence471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452218 | 3 / -7 / -2 |
| B2 | `dense_a471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452144 | 3 / -7 / -2 |
| B2 | `flat_b471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452220 | 3 / -7 / -2 |
| B2 | `opposite_b471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452220 | 3 / -7 / -2 |
| B2 | `null_b471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452293 | 3 / -7 / -2 |
| B2 | `null_flat471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452293 | 3 / -7 / -2 |
| B2 | `mean_b471` | 998 / 985 / 862 | 26 / 6 / 7 | 0.452291 | 3 / -8 / -3 |
| B2 | `mean_flat471` | 998 / 985 / 862 | 26 / 6 / 7 | 0.452291 | 3 / -8 / -3 |
| B2 | `invert_b471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452424 | 3 / -7 / -2 |
| B2 | `own_b471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452219 | 3 / -7 / -2 |
| B2 | `own_flat471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452219 | 3 / -7 / -2 |
| B2 | `own_null471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452294 | 3 / -7 / -2 |
| B2 | `own_null_flat471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452293 | 3 / -7 / -2 |
| B2 | `common_b471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452220 | 3 / -7 / -2 |
| B2 | `reverse_cell471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452238 | 3 / -7 / -2 |
| B2 | `all_cell471` | 997 / 985 / 861 | 24 / 6 / 6 | 0.452174 | 4 / -7 / -2 |
| B2 | `none_cell471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452285 | 3 / -7 / -2 |
| B2 | `null_cell471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452293 | 3 / -7 / -2 |
| B2 | `mean_cell471` | 998 / 985 / 862 | 26 / 6 / 7 | 0.452291 | 3 / -8 / -3 |
| B2 | `invert_cell471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452446 | 3 / -7 / -2 |
| B2 | `cells_c471` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452203 | 3 / -7 / -2 |
| B2 | `fixed472` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452229 | 3 / -7 / -2 |
| B2 | `reverse472` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452228 | 3 / -7 / -2 |
| B2 | `always472` | 997 / 985 / 861 | 24 / 6 / 6 | 0.452163 | 4 / -7 / -2 |
| B2 | `ignore472` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452293 | 3 / -7 / -2 |
| B2 | `mean472` | 998 / 985 / 862 | 26 / 6 / 7 | 0.452290 | 3 / -8 / -3 |
| B2 | `null472` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452293 | 3 / -7 / -2 |
| B2 | `inverse472` | 998 / 985 / 862 | 26 / 6 / 7 | 0.452368 | 3 / -8 / -3 |
| B2 | `carry472` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452202 | 3 / -7 / -2 |
| B2 | `output472` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452222 | 3 / -7 / -2 |
| B2 | `forecast_a472` | 998 / 984 / 861 | 25 / 6 / 6 | 0.452231 | 3 / -7 / -2 |
| B2 | `remember_b472` | 1002 / 982 / 862 | 17 / 4 / 5 | 0.452724 | 0 / -5 / -2 |
| B2 | `walk_b472` | 1003 / 984 / 863 | 20 / 2 / 4 | 0.450327 | -3 / -4 / -3 |
| B2 | `locked_b472` | 1003 / 982 / 862 | 12 / 1 / 2 | 0.451095 | -2 / -3 / -1 |
| B2 | `equal_b472` | 1003 / 984 / 864 | 10 / 0 / 3 | 0.449734 | -2 / -4 / -3 |
| B2 | `opposite_b472` | 1003 / 985 / 865 | 11 / 0 / 4 | 0.449613 | -2 / -5 / -4 |
| B2 | `scrub_b472` | 1003 / 984 / 864 | 10 / 0 / 3 | 0.449617 | -2 / -4 / -3 |
| B2 | `uniform_b472` | 1002 / 983 / 862 | 12 / 1 / 2 | 0.450500 | -1 / -3 / -1 |
| B2 | `out_b472` | 1003 / 982 / 862 | 12 / 1 / 2 | 0.450844 | -2 / -3 / -1 |
| B2 | `phase_b472` | 1002 / 982 / 862 | 11 / 1 / 2 | 0.450703 | -1 / -3 / -1 |
| B2 | `fixed_c472` | 1003 / 984 / 864 | 10 / 0 / 3 | 0.449734 | -2 / -4 / -3 |
| B2 | `reverse_c472` | 1003 / 984 / 864 | 10 / 0 / 3 | 0.449762 | -2 / -4 / -3 |
| B2 | `remember_c472` | 1002 / 982 / 862 | 17 / 4 / 5 | 0.452724 | 0 / -5 / -2 |
| B2 | `walk_c472` | 1003 / 984 / 863 | 20 / 2 / 4 | 0.450327 | -3 / -4 / -3 |
| B2 | `scrub_c472` | 1003 / 984 / 864 | 10 / 0 / 3 | 0.449621 | -2 / -4 / -3 |
| B2 | `uniform_c472` | 1003 / 982 / 862 | 11 / 1 / 2 | 0.449381 | -1 / -4 / -2 |
| B2 | `terminal_c472` | 1007 / 986 / 864 | 18 / 1 / 4 | 0.449928 | -6 / -7 / -3 |
| B2 | `out_c472` | 1003 / 982 / 862 | 12 / 1 / 2 | 0.450643 | -2 / -3 / -1 |
| B2 | `merge472` | 1003 / 984 / 864 | 10 / 0 / 3 | 0.449808 | -2 / -4 / -3 |
| B2 | `fixed_a473` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449734 | -1 / -4 / -2 |
| B2 | `reverse_a473` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449761 | -1 / -4 / -2 |
| B2 | `remember_a473` | 1001 / 983 / 862 | 16 / 4 / 5 | 0.452724 | 1 / -5 / -2 |
| B2 | `walk_a473` | 1003 / 984 / 863 | 20 / 2 / 4 | 0.450327 | -3 / -4 / -3 |
| B2 | `static_a473` | 1003 / 984 / 864 | 10 / 0 / 3 | 0.449621 | -2 / -4 / -3 |
| B2 | `terminal_a473` | 1007 / 986 / 864 | 18 / 1 / 4 | 0.449928 | -6 / -7 / -3 |
| B2 | `output_a473` | 1003 / 982 / 862 | 12 / 1 / 2 | 0.450643 | -2 / -3 / -1 |
| B2 | `conditional473` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `frozen_b473` | 1001 / 979 / 859 | 71 / 25 / 23 | 0.451824 | -3 / -5 / -4 |
| B2 | `reverse_b473` | 999 / 977 / 857 | 78 / 28 / 24 | 0.454115 | -1 / -5 / -3 |
| B2 | `recent_b473` | 999 / 979 / 858 | 73 / 26 / 23 | 0.451113 | -2 / -5 / -3 |
| B2 | `permuted_b473` | 1001 / 978 / 859 | 72 / 24 / 22 | 0.459968 | -4 / -6 / -6 |
| B2 | `static_b473` | 1002 / 981 / 861 | 68 / 21 / 21 | 0.449145 | -1 / -6 / -5 |
| B2 | `output_b473` | 1001 / 979 / 859 | 71 / 25 / 23 | 0.451325 | -2 / -5 / -4 |
| B2 | `edge473` | 1002 / 979 / 858 | 69 / 24 / 21 | 0.450616 | -3 / -5 / -4 |
| B2 | `frozen_c473` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `negative_c473` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449447 | -1 / -4 / -2 |
| B2 | `last_c473` | 1003 / 984 / 864 | 10 / 0 / 3 | 0.449938 | -2 / -4 / -3 |
| B2 | `scramble_c473` | 1003 / 985 / 865 | 11 / 0 / 4 | 0.450112 | -2 / -5 / -4 |
| B2 | `swap_c473` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.450124 | -1 / -4 / -2 |
| B2 | `mean_c473` | 1002 / 982 / 862 | 9 / 0 / 1 | 0.450033 | -1 / -3 / -1 |
| B2 | `output_c473` | 1003 / 984 / 864 | 10 / 0 / 3 | 0.449841 | -2 / -4 / -3 |
| B2 | `shared_c473` | 1002 / 983 / 863 | 10 / 0 / 2 | 0.450165 | -1 / -4 / -2 |
| B2 | `transfer473` | 1002 / 982 / 862 | 9 / 0 / 1 | 0.450198 | -1 / -3 / -1 |
| B2 | `zero_a474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `reverse_a474` | 1005 / 981 / 862 | 34 / 9 / 10 | 0.452007 | -3 / -3 / -3 |
| B2 | `no_check_a474` | 1004 / 985 / 862 | 17 / 3 / 4 | 0.453504 | -2 / -7 / -3 |
| B2 | `erase_a474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `start_a474` | 1005 / 986 / 865 | 14 / 1 / 5 | 0.451866 | -3 / -7 / -5 |
| B2 | `static_a474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449807 | -1 / -4 / -2 |
| B2 | `output_a474` | 1004 / 986 / 863 | 18 / 3 / 5 | 0.453630 | -2 / -8 / -4 |
| B2 | `past474` | 1004 / 985 / 862 | 17 / 3 / 4 | 0.453494 | -2 / -7 / -3 |
| B2 | `zero_b474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `reverse_b474` | 1002 / 985 / 864 | 11 / 0 / 3 | 0.450287 | -1 / -6 / -3 |
| B2 | `no_check_b474` | 1004 / 983 / 861 | 14 / 2 / 2 | 0.450855 | -3 / -4 / -1 |
| B2 | `erase_b474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `start_b474` | 1001 / 984 / 862 | 18 / 2 / 3 | 0.450388 | 0 / -5 / -2 |
| B2 | `unlimited_b474` | 1000 / 983 / 860 | 15 / 3 / 2 | 0.452072 | 1 / -4 / 0 |
| B2 | `output_b474` | 1003 / 985 / 862 | 15 / 2 / 3 | 0.450871 | -2 / -6 / -2 |
| B2 | `record0_b474` | 1003 / 983 / 863 | 10 / 0 / 2 | 0.449940 | -2 / -4 / -2 |
| B2 | `record1_b474` | 1004 / 983 / 863 | 11 / 0 / 2 | 0.449820 | -3 / -4 / -2 |
| B2 | `record2_b474` | 1005 / 983 / 862 | 13 / 1 / 2 | 0.450149 | -4 / -4 / -2 |
| B2 | `record3_b474` | 1004 / 983 / 862 | 13 / 1 / 2 | 0.450704 | -3 / -4 / -1 |
| B2 | `single474` | 1004 / 983 / 861 | 14 / 2 / 2 | 0.450873 | -3 / -4 / -1 |
| B2 | `still_c474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `inverse_c474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449735 | -1 / -4 / -2 |
| B2 | `erase_c474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `start_c474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449805 | -1 / -4 / -2 |
| B2 | `no_check_c474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449859 | -1 / -4 / -2 |
| B2 | `short_c474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449847 | -1 / -4 / -2 |
| B2 | `phase_c474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449826 | -1 / -4 / -2 |
| B2 | `output_c474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449838 | -1 / -4 / -2 |
| B2 | `initial_c474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `shared_c474` | 1002 / 986 / 863 | 13 / 1 / 3 | 0.449228 | 0 / -7 / -3 |
| B2 | `speed474` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449860 | -1 / -4 / -2 |
| B2 | `zero_a475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `reverse_a475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449868 | -1 / -4 / -2 |
| B2 | `rotate_a475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449812 | -1 / -4 / -2 |
| B2 | `cut_a475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449803 | -1 / -4 / -2 |
| B2 | `output_a475` | 1003 / 982 / 863 | 10 / 0 / 2 | 0.449751 | -2 / -4 / -2 |
| B2 | `refit_a475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449746 | -1 / -4 / -2 |
| B2 | `one475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449770 | -1 / -4 / -2 |
| B2 | `zero_b475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `reverse_b475` | 1000 / 982 / 862 | 12 / 2 / 3 | 0.449950 | 1 / -3 / -2 |
| B2 | `rotate_b475` | 1001 / 985 / 863 | 11 / 1 / 3 | 0.449975 | 0 / -6 / -3 |
| B2 | `cut_b475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449744 | -1 / -4 / -2 |
| B2 | `output_b475` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.449618 | 0 / -5 / -2 |
| B2 | `refit_b475` | 1002 / 982 / 862 | 10 / 1 / 2 | 0.449964 | -1 / -3 / -2 |
| B2 | `fixed_b475` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.449753 | 0 / -5 / -2 |
| B2 | `locked_b475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449765 | -1 / -4 / -2 |
| B2 | `plane475` | 1003 / 982 / 863 | 12 / 0 / 2 | 0.449810 | -2 / -4 / -2 |
| B2 | `zero_c475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `reverse_c475` | 1003 / 982 / 863 | 13 / 2 / 4 | 0.450186 | -1 / -3 / -3 |
| B2 | `rotate_c475` | 1003 / 982 / 863 | 12 / 1 / 3 | 0.448913 | -1 / -4 / -3 |
| B2 | `cut_c475` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.450495 | -1 / -4 / -2 |
| B2 | `output_c475` | 1004 / 980 / 861 | 13 / 3 / 3 | 0.455946 | -1 / -2 / -2 |
| B2 | `refit_c475` | 1005 / 980 / 861 | 14 / 3 / 3 | 0.456943 | -2 / -2 / -2 |
| B2 | `plain_c475` | 1005 / 980 / 861 | 10 / 1 / 1 | 0.450979 | -3 / -2 / -1 |
| B2 | `learn_c475` | 1005 / 977 / 860 | 11 / 2 / 1 | 0.452621 | -2 / 0 / -1 |
| B2 | `euclid_c475` | 1006 / 979 / 861 | 9 / 1 / 1 | 0.451647 | -3 / -1 / -1 |
| B2 | `local475` | 1006 / 979 / 861 | 9 / 1 / 1 | 0.451720 | -3 / -1 / -1 |
| B2 | `skip_a475` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `n_a476` | 1004 / 981 / 862 | 19 / 5 / 6 | 0.452255 | -1 / -2 / -1 |
| B2 | `h_a476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450739 | -1 / -4 / -1 |
| B2 | `uniform_a476` | 1004 / 982 / 863 | 10 / 0 / 2 | 0.450165 | -2 / -3 / -2 |
| B2 | `nov_a476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450737 | -1 / -4 / -1 |
| B2 | `non_a476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450564 | -1 / -4 / -1 |
| B2 | `noh_a476` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449803 | -1 / -4 / -2 |
| B2 | `reverse_a476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450484 | -1 / -4 / -1 |
| B2 | `cut_a476` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449783 | -1 / -4 / -2 |
| B2 | `late_a476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450630 | -1 / -4 / -1 |
| B2 | `output_a476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450625 | -1 / -4 / -1 |
| B2 | `update_a476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450545 | -1 / -4 / -1 |
| B2 | `refit_a476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450623 | -1 / -4 / -1 |
| B2 | `fork476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450563 | -1 / -4 / -1 |
| B2 | `n_b476` | 1004 / 981 / 862 | 19 / 5 / 6 | 0.452255 | -1 / -2 / -1 |
| B2 | `h_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450739 | -1 / -4 / -1 |
| B2 | `uniform_b476` | 1004 / 982 / 863 | 10 / 0 / 2 | 0.450165 | -2 / -3 / -2 |
| B2 | `nov_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450737 | -1 / -4 / -1 |
| B2 | `non_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450530 | -1 / -4 / -1 |
| B2 | `noh_b476` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449804 | -1 / -4 / -2 |
| B2 | `reverse_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450534 | -1 / -4 / -1 |
| B2 | `cut_b476` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449769 | -1 / -4 / -2 |
| B2 | `late_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450613 | -1 / -4 / -1 |
| B2 | `output_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450607 | -1 / -4 / -1 |
| B2 | `update_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450507 | -1 / -4 / -1 |
| B2 | `refit_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450606 | -1 / -4 / -1 |
| B2 | `d_b476` | 1002 / 981 / 860 | 21 / 6 / 5 | 0.452891 | 0 / -2 / 0 |
| B2 | `four_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450606 | -1 / -4 / -1 |
| B2 | `minus_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450528 | -1 / -4 / -1 |
| B2 | `additive_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450528 | -1 / -4 / -1 |
| B2 | `learn_b476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450529 | -1 / -4 / -1 |
| B2 | `quad476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450528 | -1 / -4 / -1 |
| B2 | `n_c476` | 1004 / 981 / 862 | 19 / 5 / 6 | 0.452255 | -1 / -2 / -1 |
| B2 | `h_c476` | 1002 / 983 / 861 | 13 / 2 / 2 | 0.450739 | -1 / -4 / -1 |
| B2 | `swap_c476` | 1001 / 982 / 859 | 26 / 9 / 7 | 0.454203 | 2 / -3 / 0 |
| B2 | `noverify_c476` | 1003 / 983 / 860 | 17 / 4 / 3 | 0.451357 | -2 / -5 / -2 |
| B2 | `noobs_c476` | 1003 / 984 / 864 | 9 / 0 / 3 | 0.450083 | -2 / -4 / -3 |
| B2 | `reverse_c476` | 1002 / 981 / 862 | 12 / 2 / 3 | 0.450420 | 1 / -3 / -2 |
| B2 | `cut_c476` | 1004 / 984 / 865 | 11 / 0 / 4 | 0.449928 | -3 / -5 / -4 |
| B2 | `held_c476` | 1003 / 983 / 860 | 22 / 7 / 6 | 0.454708 | -2 / -5 / -2 |
| B2 | `raw_c476` | 1002 / 982 / 861 | 19 / 5 / 5 | 0.452354 | -1 / -5 / -4 |
| B2 | `fitnoverify_c476` | 1003 / 983 / 860 | 17 / 4 / 3 | 0.451384 | -2 / -5 / -2 |
| B2 | `fitnoobs_c476` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.450446 | -1 / -4 / -2 |
| B2 | `fitheld_c476` | 1002 / 984 / 860 | 24 / 7 / 6 | 0.454208 | -2 / -6 / -2 |
| B2 | `fitraw_c476` | 1001 / 978 / 857 | 16 / 7 / 3 | 0.455975 | 1 / -1 / 2 |
| B2 | `signed476` | 1004 / 984 / 863 | 17 / 3 / 5 | 0.451628 | -3 / -6 / -5 |
| B2 | `held_a477` | 1003 / 981 / 863 | 13 / 1 / 3 | 0.454521 | -1 / -3 / -3 |
| B2 | `omit_a477` | 1004 / 984 / 864 | 16 / 1 / 4 | 0.451661 | -3 / -5 / -4 |
| B2 | `prior_a477` | 1003 / 983 / 860 | 22 / 5 / 4 | 0.453201 | -2 / -5 / -1 |
| B2 | `only_a477` | 1002 / 981 / 863 | 13 / 1 / 3 | 0.449249 | -1 / -3 / -3 |
| B2 | `roll_a477` | 1004 / 982 / 864 | 18 / 1 / 4 | 0.451642 | -3 / -3 / -4 |
| B2 | `double_a477` | 1003 / 982 / 861 | 11 / 2 / 2 | 0.450436 | -1 / -3 / -1 |
| B2 | `reverse_a477` | 1003 / 984 / 863 | 13 / 3 / 5 | 0.451327 | -1 / -6 / -3 |
| B2 | `cut_a477` | 1002 / 983 / 864 | 12 / 0 / 3 | 0.450295 | -2 / -4 / -3 |
| B2 | `zero_a477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitheld_a477` | 1003 / 980 / 862 | 14 / 2 / 3 | 0.453760 | -1 / -2 / -2 |
| B2 | `fitomit_a477` | 1004 / 983 / 863 | 17 / 2 / 4 | 0.452142 | -3 / -4 / -3 |
| B2 | `fitprior_a477` | 1003 / 983 / 860 | 19 / 4 / 3 | 0.452545 | -2 / -5 / -1 |
| B2 | `fitonly_a477` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449544 | 0 / -5 / -3 |
| B2 | `source477` | 1003 / 984 / 865 | 15 / 1 / 5 | 0.451051 | -2 / -5 / -4 |
| B2 | `held_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449807 | -1 / -4 / -2 |
| B2 | `free_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `prior_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fixed_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `roll_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `mass_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `reverse_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `cut_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `zero_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitheld_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449807 | -1 / -4 / -2 |
| B2 | `fitfree_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449829 | -1 / -4 / -2 |
| B2 | `fitprior_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitfixed_b477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `bind477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `held_c477` | 1002 / 984 / 863 | 10 / 0 / 2 | 0.449611 | -1 / -4 / -2 |
| B2 | `shared_c477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449842 | -1 / -4 / -2 |
| B2 | `prior_c477` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449866 | 0 / -5 / -3 |
| B2 | `noverify_c477` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449844 | 0 / -5 / -3 |
| B2 | `both_c477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449816 | -1 / -4 / -2 |
| B2 | `roll_c477` | 1002 / 983 / 864 | 11 / 0 / 3 | 0.449701 | -1 / -4 / -3 |
| B2 | `reverse_c477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449748 | -1 / -4 / -2 |
| B2 | `cut_c477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449836 | -1 / -4 / -2 |
| B2 | `zero_c477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitheld_c477` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449833 | 0 / -4 / -2 |
| B2 | `fitshared_c477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449791 | -1 / -4 / -2 |
| B2 | `fitprior_c477` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449864 | 0 / -5 / -3 |
| B2 | `fitnoverify_c477` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449748 | -1 / -5 / -3 |
| B2 | `fitboth_c477` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `latent477` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449883 | 0 / -5 / -3 |
| B2 | `held_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `open_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `shared_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `last_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `freeze_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `reverse_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `roll_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `noverify_a478` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `cut_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `zero_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitopen_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitlast_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitshared_a478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `coupled478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `held_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `open_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `shared_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `last_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `freeze_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `reverse_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `roll_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `noverify_b478` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `cut_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `zero_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitopen_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitlast_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitshared_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `plain_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `scaled_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fixed_b478` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449772 | -1 / -5 / -3 |
| B2 | `fitplain_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitscaled_b478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `contrast478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `held_c478` | 1000 / 984 / 862 | 11 / 1 / 2 | 0.449745 | 1 / -5 / -2 |
| B2 | `open_c478` | 999 / 984 / 862 | 13 / 1 / 2 | 0.449684 | 1 / -5 / -2 |
| B2 | `shared_c478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449887 | -1 / -4 / -2 |
| B2 | `last_c478` | 1001 / 982 / 862 | 13 / 1 / 2 | 0.450206 | -1 / -3 / -2 |
| B2 | `freeze_c478` | 1000 / 984 / 863 | 13 / 1 / 3 | 0.450447 | 0 / -6 / -3 |
| B2 | `reverse_c478` | 1001 / 986 / 865 | 15 / 1 / 5 | 0.450026 | -1 / -8 / -4 |
| B2 | `roll_c478` | 1001 / 983 / 863 | 10 / 0 / 2 | 0.450104 | -1 / -4 / -2 |
| B2 | `noverify_c478` | 1003 / 979 / 861 | 37 / 11 / 11 | 0.453928 | -1 / -2 / -3 |
| B2 | `cut_c478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449741 | -1 / -4 / -2 |
| B2 | `zero_c478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitopen_c478` | 999 / 984 / 862 | 13 / 1 / 2 | 0.449716 | 1 / -5 / -2 |
| B2 | `fitlast_c478` | 1003 / 982 / 863 | 12 / 1 / 3 | 0.450058 | -2 / -3 / -3 |
| B2 | `fitshared_c478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.450073 | -1 / -4 / -2 |
| B2 | `center_c478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449788 | -1 / -4 / -2 |
| B2 | `tied_c478` | 999 / 984 / 862 | 12 / 1 / 2 | 0.450298 | 1 / -5 / -2 |
| B2 | `swap_c478` | 1004 / 981 / 863 | 11 / 0 / 2 | 0.450069 | -3 / -3 / -2 |
| B2 | `fitcenter_c478` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fittied_c478` | 999 / 984 / 862 | 12 / 1 / 2 | 0.450317 | 1 / -5 / -2 |
| B2 | `split478` | 999 / 985 / 862 | 12 / 1 / 2 | 0.450314 | 1 / -6 / -2 |
| B2 | `held_a479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449966 | 0 / -3 / -2 |
| B2 | `open_a479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449964 | 0 / -3 / -2 |
| B2 | `shared_a479` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449743 | 0 / -4 / -3 |
| B2 | `last_a479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449571 | 0 / -3 / -2 |
| B2 | `freeze_a479` | 1005 / 987 / 867 | 14 / 1 / 7 | 0.450034 | -2 / -8 / -7 |
| B2 | `reverse_a479` | 1003 / 984 / 863 | 12 / 1 / 3 | 0.450205 | -2 / -5 / -3 |
| B2 | `roll_a479` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.449596 | 0 / -5 / -2 |
| B2 | `noverify_a479` | 1003 / 977 / 857 | 39 / 15 / 11 | 0.453547 | -1 / 1 / 0 |
| B2 | `cut_a479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449922 | 0 / -3 / -2 |
| B2 | `zero_a479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_a479` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449460 | -1 / -5 / -3 |
| B2 | `wide_a479` | 1001 / 981 / 860 | 30 / 12 / 11 | 0.453868 | 1 / -3 / -1 |
| B2 | `trust_a479` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449629 | 0 / -4 / -3 |
| B2 | `fitopen_a479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitlast_a479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449566 | 0 / -3 / -2 |
| B2 | `fitshared_a479` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449741 | 0 / -4 / -3 |
| B2 | `fitwide_a479` | 1002 / 983 / 863 | 10 / 1 / 3 | 0.449676 | 0 / -4 / -3 |
| B2 | `fittrust_a479` | 1002 / 984 / 864 | 11 / 1 / 4 | 0.449639 | 0 / -5 / -4 |
| B2 | `motion479` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449626 | 0 / -4 / -3 |
| B2 | `held_b479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449872 | 0 / -3 / -2 |
| B2 | `open_b479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449871 | 0 / -3 / -2 |
| B2 | `shared_b479` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449868 | 0 / -4 / -3 |
| B2 | `last_b479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449590 | 0 / -3 / -2 |
| B2 | `freeze_b479` | 1004 / 987 / 866 | 13 / 1 / 6 | 0.449878 | -1 / -8 / -6 |
| B2 | `reverse_b479` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450118 | -2 / -4 / -2 |
| B2 | `roll_b479` | 1001 / 985 / 864 | 11 / 0 / 3 | 0.449573 | 0 / -6 / -3 |
| B2 | `noverify_b479` | 1004 / 980 / 860 | 40 / 14 / 13 | 0.453712 | -1 / -2 / -2 |
| B2 | `cut_b479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449906 | 0 / -3 / -2 |
| B2 | `zero_b479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_b479` | 1003 / 986 / 866 | 11 / 0 / 5 | 0.449676 | -1 / -7 / -5 |
| B2 | `wide_b479` | 999 / 982 / 859 | 29 / 12 / 10 | 0.453620 | 3 / -3 / 0 |
| B2 | `trust_b479` | 1001 / 986 / 865 | 13 / 1 / 5 | 0.449770 | 1 / -7 / -5 |
| B2 | `fitopen_b479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitlast_b479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449566 | 0 / -3 / -2 |
| B2 | `fitshared_b479` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449882 | 0 / -4 / -3 |
| B2 | `fitwide_b479` | 1001 / 986 / 865 | 13 / 1 / 5 | 0.449844 | 1 / -7 / -5 |
| B2 | `fittrust_b479` | 1001 / 986 / 865 | 13 / 1 / 5 | 0.449776 | 1 / -7 / -5 |
| B2 | `bare_b479` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449749 | -1 / -5 / -3 |
| B2 | `duration_b479` | 1001 / 986 / 865 | 13 / 1 / 5 | 0.449774 | 1 / -7 / -5 |
| B2 | `fitbare_b479` | 1001 / 985 / 864 | 12 / 1 / 4 | 0.449759 | 1 / -6 / -4 |
| B2 | `fitduration_b479` | 1001 / 986 / 865 | 13 / 1 / 5 | 0.449774 | 1 / -7 / -5 |
| B2 | `compact479` | 1001 / 986 / 865 | 13 / 1 / 5 | 0.449774 | 1 / -7 / -5 |
| B2 | `held_c479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449840 | -1 / -4 / -2 |
| B2 | `open_c479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449841 | -1 / -4 / -2 |
| B2 | `shared_c479` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449855 | -1 / -5 / -3 |
| B2 | `last_c479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449621 | -1 / -4 / -2 |
| B2 | `freeze_c479` | 1004 / 986 / 866 | 11 / 0 / 5 | 0.449550 | -2 / -7 / -5 |
| B2 | `reverse_c479` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.449962 | -2 / -4 / -2 |
| B2 | `roll_c479` | 1000 / 983 / 862 | 11 / 1 / 2 | 0.449762 | 1 / -5 / -2 |
| B2 | `noverify_c479` | 1004 / 979 / 860 | 38 / 13 / 12 | 0.453653 | -1 / -1 / -2 |
| B2 | `cut_c479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449860 | -1 / -4 / -2 |
| B2 | `zero_c479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_c479` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449698 | -1 / -5 / -3 |
| B2 | `wide_c479` | 1002 / 986 / 866 | 15 / 2 / 7 | 0.450769 | 0 / -7 / -6 |
| B2 | `trust_c479` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449740 | -1 / -5 / -3 |
| B2 | `fitopen_c479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitlast_c479` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449501 | 0 / -3 / -2 |
| B2 | `fitshared_c479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitwide_c479` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449748 | 0 / -4 / -3 |
| B2 | `fittrust_c479` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449741 | 0 / -4 / -3 |
| B2 | `source_c479` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449751 | 0 / -4 / -3 |
| B2 | `unlink_c479` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449885 | -1 / -5 / -3 |
| B2 | `prior_c479` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449775 | 0 / -4 / -3 |
| B2 | `fitunlink_c479` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitprior_c479` | 1002 / 985 / 865 | 12 / 1 / 5 | 0.449815 | 0 / -6 / -5 |
| B2 | `arrival479` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449745 | -1 / -5 / -3 |
| B2 | `held_a480` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449882 | 0 / -3 / -2 |
| B2 | `open_a480` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449882 | 0 / -3 / -2 |
| B2 | `half_a480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `swap_a480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `recent_a480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `own_a480` | 1001 / 986 / 865 | 13 / 1 / 5 | 0.449780 | 1 / -7 / -5 |
| B2 | `shared_a480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449874 | 0 / -4 / -3 |
| B2 | `last_a480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449636 | 0 / -4 / -3 |
| B2 | `freeze_a480` | 1002 / 985 / 865 | 13 / 1 / 5 | 0.449823 | 0 / -6 / -5 |
| B2 | `reverse_a480` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450034 | -2 / -4 / -2 |
| B2 | `roll_a480` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.449652 | 0 / -5 / -2 |
| B2 | `noverify_a480` | 1003 / 979 / 859 | 39 / 14 / 12 | 0.453632 | 0 / -1 / -1 |
| B2 | `cut_a480` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449927 | 0 / -3 / -2 |
| B2 | `zero_a480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_a480` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449717 | -1 / -5 / -3 |
| B2 | `fitopen_a480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fithalf_a480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `fitswap_a480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449818 | 0 / -4 / -3 |
| B2 | `fitrecent_a480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `sharing480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449820 | 0 / -4 / -3 |
| B2 | `held_b480` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449881 | 0 / -3 / -2 |
| B2 | `open_b480` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449881 | 0 / -3 / -2 |
| B2 | `half_b480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `swap_b480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `recent_b480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `own_b480` | 1001 / 986 / 865 | 13 / 1 / 5 | 0.449779 | 1 / -7 / -5 |
| B2 | `shared_b480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449873 | 0 / -4 / -3 |
| B2 | `last_b480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449636 | 0 / -4 / -3 |
| B2 | `freeze_b480` | 1002 / 985 / 865 | 13 / 1 / 5 | 0.449822 | 0 / -6 / -5 |
| B2 | `reverse_b480` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450033 | -2 / -4 / -2 |
| B2 | `roll_b480` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.449653 | 0 / -5 / -2 |
| B2 | `noverify_b480` | 1003 / 979 / 859 | 39 / 14 / 12 | 0.453632 | 0 / -1 / -1 |
| B2 | `cut_b480` | 1001 / 982 / 862 | 10 / 1 / 2 | 0.449927 | 0 / -3 / -2 |
| B2 | `zero_b480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_b480` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449717 | -1 / -5 / -3 |
| B2 | `fitopen_b480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fithalf_b480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `fitswap_b480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449818 | 0 / -4 / -3 |
| B2 | `fitrecent_b480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `pool_b480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `rotate_b480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `separate480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449819 | 0 / -4 / -3 |
| B2 | `held_c480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449806 | -1 / -4 / -2 |
| B2 | `open_c480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449802 | -1 / -4 / -2 |
| B2 | `half_c480` | 1003 / 986 / 866 | 11 / 0 / 5 | 0.449622 | -1 / -7 / -5 |
| B2 | `swap_c480` | 1003 / 986 / 866 | 11 / 0 / 5 | 0.449625 | -1 / -7 / -5 |
| B2 | `recent_c480` | 1003 / 986 / 866 | 11 / 0 / 5 | 0.449638 | -1 / -7 / -5 |
| B2 | `own_c480` | 999 / 985 / 864 | 15 / 2 / 5 | 0.450016 | 3 / -7 / -4 |
| B2 | `shared_c480` | 1003 / 982 / 861 | 12 / 2 / 2 | 0.450073 | -2 / -3 / -1 |
| B2 | `last_c480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449574 | -1 / -4 / -2 |
| B2 | `freeze_c480` | 1004 / 986 / 866 | 11 / 0 / 5 | 0.449321 | -2 / -7 / -5 |
| B2 | `reverse_c480` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449889 | -1 / -5 / -3 |
| B2 | `roll_c480` | 1001 / 985 / 864 | 11 / 0 / 3 | 0.449631 | 0 / -6 / -3 |
| B2 | `noverify_c480` | 1004 / 978 / 859 | 39 / 14 / 12 | 0.453747 | -2 / 0 / -2 |
| B2 | `cut_c480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449831 | -1 / -4 / -2 |
| B2 | `zero_c480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_c480` | 1003 / 986 / 866 | 11 / 0 / 5 | 0.449606 | -1 / -7 / -5 |
| B2 | `fitopen_c480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fithalf_c480` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449663 | -1 / -5 / -3 |
| B2 | `fitswap_c480` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449698 | -1 / -4 / -2 |
| B2 | `fitrecent_c480` | 1002 / 984 / 864 | 10 / 0 / 3 | 0.449666 | -1 / -5 / -3 |
| B2 | `fitneutral_c480` | 1001 / 983 / 863 | 11 / 1 / 3 | 0.449733 | 0 / -4 / -3 |
| B2 | `aligned_c480` | 1001 / 986 / 865 | 13 / 1 / 5 | 0.449962 | 1 / -7 / -5 |
| B2 | `neutral_c480` | 1001 / 986 / 865 | 13 / 1 / 5 | 0.449743 | 1 / -7 / -5 |
| B2 | `opposed480` | 1003 / 986 / 866 | 11 / 0 / 5 | 0.449620 | -1 / -7 / -5 |
| B2 | `held_a481` | 1001 / 983 / 862 | 11 / 1 / 2 | 0.450088 | 0 / -4 / -2 |
| B2 | `open_a481` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450117 | -2 / -4 / -2 |
| B2 | `static_a481` | 1006 / 979 / 860 | 15 / 3 / 2 | 0.457436 | -3 / -2 / -1 |
| B2 | `blind_a481` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.450910 | -3 / -4 / -3 |
| B2 | `flip_a481` | 1005 / 982 / 862 | 17 / 3 / 4 | 0.453514 | -3 / -3 / -3 |
| B2 | `reverse_a481` | 1005 / 982 / 862 | 17 / 3 / 4 | 0.453516 | -3 / -3 / -3 |
| B2 | `roll_a481` | 1007 / 984 / 865 | 27 / 4 / 8 | 0.449517 | -6 / -6 / -7 |
| B2 | `noverify_a481` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `cut_a481` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449939 | -1 / -4 / -2 |
| B2 | `zero_a481` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_a481` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.450610 | -3 / -4 / -3 |
| B2 | `skipfirst_a481` | 1004 / 982 / 862 | 10 / 1 / 2 | 0.450728 | -2 / -3 / -2 |
| B2 | `pulse_a481` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450096 | -2 / -4 / -2 |
| B2 | `fitopen_a481` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitstatic_a481` | 1005 / 981 / 863 | 10 / 1 / 3 | 0.452899 | -2 / -3 / -3 |
| B2 | `fitblind_a481` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.450987 | -3 / -4 / -3 |
| B2 | `provenance481` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.450994 | -3 / -4 / -3 |
| B2 | `held_b481` | 1002 / 982 / 862 | 12 / 1 / 2 | 0.450136 | -1 / -4 / -2 |
| B2 | `open_b481` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450164 | -2 / -4 / -2 |
| B2 | `static_b481` | 1006 / 979 / 860 | 15 / 3 / 2 | 0.457323 | -3 / -1 / -1 |
| B2 | `blind_b481` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451097 | -2 / -4 / -3 |
| B2 | `flip_b481` | 1004 / 984 / 863 | 17 / 3 / 5 | 0.453288 | -2 / -4 / -4 |
| B2 | `reverse_b481` | 1004 / 984 / 863 | 17 / 3 / 5 | 0.453285 | -2 / -4 / -4 |
| B2 | `roll_b481` | 1006 / 982 / 863 | 26 / 6 / 8 | 0.450203 | -4 / -4 / -5 |
| B2 | `noverify_b481` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `cut_b481` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449933 | -1 / -4 / -2 |
| B2 | `zero_b481` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_b481` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.450728 | -3 / -4 / -3 |
| B2 | `skipfirst_b481` | 1005 / 981 / 862 | 11 / 1 / 2 | 0.450854 | -3 / -3 / -2 |
| B2 | `pulse_b481` | 1004 / 982 / 862 | 12 / 1 / 2 | 0.450141 | -3 / -4 / -2 |
| B2 | `fitopen_b481` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450137 | -2 / -4 / -2 |
| B2 | `fitstatic_b481` | 1006 / 985 / 864 | 16 / 1 / 4 | 0.455562 | -4 / -6 / -4 |
| B2 | `fitblind_b481` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451113 | -2 / -4 / -3 |
| B2 | `detail481` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451126 | -2 / -4 / -3 |
| B2 | `held_c481` | 1002 / 982 / 862 | 12 / 1 / 2 | 0.450136 | -1 / -4 / -2 |
| B2 | `open_c481` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450164 | -2 / -4 / -2 |
| B2 | `static_c481` | 1006 / 979 / 860 | 15 / 3 / 2 | 0.457327 | -3 / -1 / -1 |
| B2 | `blind_c481` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.451095 | -3 / -4 / -3 |
| B2 | `flip_c481` | 1004 / 984 / 863 | 17 / 3 / 5 | 0.453285 | -2 / -4 / -4 |
| B2 | `reverse_c481` | 1004 / 984 / 863 | 17 / 3 / 5 | 0.453286 | -2 / -4 / -4 |
| B2 | `roll_c481` | 1006 / 982 / 863 | 26 / 6 / 8 | 0.450210 | -4 / -4 / -5 |
| B2 | `noverify_c481` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `cut_c481` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449933 | -1 / -4 / -2 |
| B2 | `zero_c481` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_c481` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.450728 | -3 / -4 / -3 |
| B2 | `skipfirst_c481` | 1005 / 981 / 862 | 11 / 1 / 2 | 0.450853 | -3 / -3 / -2 |
| B2 | `pulse_c481` | 1004 / 982 / 862 | 12 / 1 / 2 | 0.450141 | -3 / -4 / -2 |
| B2 | `nodir_c481` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451126 | -2 / -4 / -3 |
| B2 | `fitopen_c481` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450134 | -2 / -4 / -2 |
| B2 | `fitstatic_c481` | 1005 / 982 / 862 | 15 / 2 / 3 | 0.453549 | -3 / -5 / -3 |
| B2 | `fitblind_c481` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451113 | -2 / -4 / -3 |
| B2 | `fitnodir_c481` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451126 | -2 / -4 / -3 |
| B2 | `selective481` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451126 | -2 / -4 / -3 |
| B2 | `held_a482` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.450042 | 0 / -5 / -2 |
| B2 | `open_a482` | 1001 / 985 / 863 | 11 / 0 / 2 | 0.450060 | 0 / -5 / -2 |
| B2 | `static_a482` | 1004 / 984 / 863 | 16 / 1 / 3 | 0.452407 | -2 / -6 / -3 |
| B2 | `blind_a482` | 1004 / 982 / 862 | 12 / 1 / 2 | 0.451051 | -2 / -4 / -1 |
| B2 | `flip_a482` | 1004 / 984 / 863 | 17 / 3 / 5 | 0.452405 | -2 / -4 / -4 |
| B2 | `reverse_a482` | 1005 / 983 / 864 | 12 / 2 / 5 | 0.450229 | -2 / -4 / -4 |
| B2 | `roll_a482` | 1004 / 986 / 866 | 19 / 2 / 7 | 0.447938 | -2 / -7 / -6 |
| B2 | `noverify_a482` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `cut_a482` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449869 | -1 / -4 / -2 |
| B2 | `zero_a482` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_a482` | 1005 / 982 / 862 | 13 / 1 / 2 | 0.451043 | -3 / -4 / -2 |
| B2 | `skipfirst_a482` | 1005 / 982 / 862 | 13 / 1 / 2 | 0.451133 | -3 / -4 / -2 |
| B2 | `pulse_a482` | 1002 / 983 / 863 | 11 / 0 / 2 | 0.449949 | -1 / -5 / -2 |
| B2 | `nodir_a482` | 1004 / 982 / 862 | 12 / 1 / 2 | 0.451390 | -2 / -4 / -2 |
| B2 | `plain_a482` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451124 | -2 / -4 / -3 |
| B2 | `common_a482` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451120 | -2 / -4 / -3 |
| B2 | `against_a482` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.451103 | -3 / -4 / -3 |
| B2 | `offset_a482` | 1004 / 983 / 862 | 11 / 1 / 2 | 0.451198 | -1 / -4 / -1 |
| B2 | `fitopen_a482` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.449822 | 0 / -5 / -2 |
| B2 | `fitstatic_a482` | 1005 / 978 / 859 | 13 / 3 / 1 | 0.452649 | -2 / -1 / 0 |
| B2 | `fitblind_a482` | 1005 / 981 / 862 | 11 / 1 / 2 | 0.451395 | -3 / -3 / -2 |
| B2 | `fitnodir_a482` | 1004 / 982 / 862 | 12 / 1 / 2 | 0.451431 | -2 / -4 / -2 |
| B2 | `fitcommon_a482` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451126 | -2 / -4 / -3 |
| B2 | `spread482` | 1004 / 982 / 862 | 12 / 1 / 2 | 0.451388 | -2 / -4 / -2 |
| B2 | `held_b482` | 1001 / 984 / 862 | 12 / 1 / 2 | 0.450012 | 0 / -5 / -2 |
| B2 | `open_b482` | 1003 / 983 / 862 | 13 / 1 / 2 | 0.450018 | -2 / -5 / -2 |
| B2 | `static_b482` | 1001 / 978 / 857 | 23 / 6 / 2 | 0.454862 | 1 / 0 / 1 |
| B2 | `blind_b482` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451093 | -2 / -4 / -3 |
| B2 | `flip_b482` | 1005 / 984 / 864 | 14 / 2 / 5 | 0.449942 | -2 / -4 / -4 |
| B2 | `reverse_b482` | 1005 / 984 / 864 | 16 / 2 / 5 | 0.451631 | -2 / -4 / -4 |
| B2 | `roll_b482` | 1007 / 981 / 864 | 30 / 6 / 9 | 0.449397 | -6 / -4 / -5 |
| B2 | `noverify_b482` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `cut_b482` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449887 | -1 / -4 / -2 |
| B2 | `zero_b482` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_b482` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.450773 | -3 / -4 / -3 |
| B2 | `skipfirst_b482` | 1005 / 981 / 862 | 11 / 1 / 2 | 0.450740 | -3 / -3 / -2 |
| B2 | `pulse_b482` | 1004 / 982 / 862 | 12 / 1 / 2 | 0.450047 | -3 / -4 / -2 |
| B2 | `nodir_b482` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451128 | -2 / -4 / -3 |
| B2 | `plain_b482` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451119 | -2 / -4 / -3 |
| B2 | `common_b482` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451126 | -2 / -4 / -3 |
| B2 | `against_b482` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.451176 | -3 / -4 / -3 |
| B2 | `offset_b482` | 1004 / 981 / 862 | 10 / 1 / 2 | 0.450287 | -2 / -4 / -2 |
| B2 | `opposite_b482` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.451159 | -3 / -4 / -3 |
| B2 | `rawrank_b482` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.451065 | -3 / -4 / -3 |
| B2 | `fitopen_b482` | 1003 / 981 / 861 | 11 / 1 / 1 | 0.449979 | -2 / -3 / -1 |
| B2 | `fitstatic_b482` | 1004 / 985 / 863 | 14 / 1 / 3 | 0.451560 | -2 / -6 / -3 |
| B2 | `fitblind_b482` | 1005 / 981 / 862 | 11 / 1 / 2 | 0.451395 | -3 / -3 / -2 |
| B2 | `fitnodir_b482` | 1004 / 982 / 862 | 12 / 1 / 2 | 0.451431 | -2 / -4 / -2 |
| B2 | `fitcommon_b482` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451126 | -2 / -4 / -3 |
| B2 | `fitrawrank_b482` | 1004 / 982 / 862 | 12 / 1 / 2 | 0.451439 | -2 / -4 / -2 |
| B2 | `ranking482` | 1005 / 981 / 862 | 11 / 1 / 2 | 0.451046 | -3 / -3 / -2 |
| B2 | `held_c482` | 1001 / 979 / 860 | 19 / 5 / 4 | 0.450222 | 1 / -1 / 0 |
| B2 | `open_c482` | 1003 / 980 / 861 | 25 / 6 / 6 | 0.449850 | -1 / -3 / -2 |
| B2 | `static_c482` | 1002 / 978 / 860 | 23 / 6 / 5 | 0.451439 | 1 / 0 / 0 |
| B2 | `blind_c482` | 1006 / 981 / 863 | 10 / 0 / 2 | 0.450658 | -3 / -3 / -2 |
| B2 | `flip_c482` | 1005 / 983 / 863 | 24 / 6 / 8 | 0.450138 | -2 / -5 / -3 |
| B2 | `reverse_c482` | 1002 / 981 / 862 | 14 / 3 / 4 | 0.450972 | 1 / -3 / -2 |
| B2 | `roll_c482` | 1005 / 979 / 863 | 35 / 11 / 13 | 0.452026 | -3 / -2 / -4 |
| B2 | `noverify_c482` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `cut_c482` | 1000 / 981 / 861 | 11 / 2 / 2 | 0.450189 | 1 / -2 / -1 |
| B2 | `zero_c482` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_c482` | 1006 / 983 / 864 | 13 / 1 / 4 | 0.450225 | -3 / -5 / -4 |
| B2 | `skipfirst_c482` | 1008 / 983 / 865 | 22 / 3 / 7 | 0.450324 | -5 / -5 / -5 |
| B2 | `pulse_c482` | 1000 / 982 / 860 | 14 / 3 / 2 | 0.450045 | 1 / -3 / 0 |
| B2 | `nodir_c482` | 1005 / 983 / 863 | 12 / 0 / 2 | 0.450844 | -3 / -4 / -2 |
| B2 | `plain_c482` | 1006 / 982 / 864 | 16 / 2 / 5 | 0.450642 | -3 / -4 / -4 |
| B2 | `common_c482` | 1005 / 982 / 863 | 12 / 1 / 3 | 0.450895 | -3 / -4 / -3 |
| B2 | `against_c482` | 1002 / 980 / 861 | 14 / 2 / 2 | 0.451761 | -1 / -2 / -1 |
| B2 | `offset_c482` | 1003 / 981 / 862 | 23 / 6 / 7 | 0.450415 | 0 / -4 / -3 |
| B2 | `opposite_c482` | 1004 / 980 / 862 | 12 / 1 / 2 | 0.451506 | -3 / -2 / -2 |
| B2 | `rawrank_c482` | 1003 / 979 / 859 | 22 / 6 / 4 | 0.450911 | -2 / -1 / 0 |
| B2 | `pooled_c482` | 1001 / 982 / 861 | 24 / 6 / 6 | 0.449990 | 0 / -3 / -2 |
| B2 | `unit_c482` | 996 / 976 / 853 | 46 / 17 / 9 | 0.462089 | 4 / 1 / 5 |
| B2 | `centered_c482` | 1006 / 980 / 861 | 10 / 1 / 1 | 0.450817 | -3 / -2 / -1 |
| B2 | `fitopen_c482` | 1003 / 980 / 860 | 24 / 6 / 5 | 0.449709 | -2 / -3 / -1 |
| B2 | `fitstatic_c482` | 1004 / 981 / 860 | 16 / 3 / 2 | 0.452114 | -2 / -4 / -1 |
| B2 | `fitblind_c482` | 1005 / 981 / 862 | 11 / 1 / 2 | 0.451395 | -3 / -3 / -2 |
| B2 | `fitnodir_c482` | 1004 / 982 / 862 | 12 / 1 / 2 | 0.451431 | -2 / -4 / -2 |
| B2 | `fitcommon_c482` | 1004 / 982 / 863 | 11 / 1 / 3 | 0.451126 | -2 / -4 / -3 |
| B2 | `fitrawrank_c482` | 1004 / 979 / 861 | 24 / 6 / 6 | 0.451155 | -2 / -2 / -2 |
| B2 | `fitpooled_c482` | 1004 / 982 / 863 | 21 / 5 / 7 | 0.450096 | -2 / -3 / -3 |
| B2 | `fitunit_c482` | 1004 / 970 / 852 | 37 / 15 / 6 | 0.455642 | -2 / 5 / 5 |
| B2 | `absolute482` | 1005 / 981 / 862 | 25 / 6 / 7 | 0.450420 | -3 / -3 / -3 |
| B2 | `held_a483` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.449815 | 0 / -5 / -2 |
| B2 | `open_a483` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.449813 | 0 / -5 / -2 |
| B2 | `static_a483` | 1004 / 983 / 863 | 11 / 0 / 2 | 0.450025 | -3 / -4 / -2 |
| B2 | `blind_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449805 | -1 / -4 / -2 |
| B2 | `flip_a483` | 1000 / 983 / 862 | 11 / 1 / 2 | 0.449789 | 1 / -5 / -2 |
| B2 | `reverse_a483` | 1000 / 983 / 862 | 11 / 1 / 2 | 0.449789 | 1 / -5 / -2 |
| B2 | `roll_a483` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.449734 | 0 / -5 / -2 |
| B2 | `noverify_a483` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `cut_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449806 | -1 / -4 / -2 |
| B2 | `zero_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449824 | -1 / -4 / -2 |
| B2 | `skipfirst_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449834 | -1 / -4 / -2 |
| B2 | `pulse_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449805 | -1 / -4 / -2 |
| B2 | `nodir_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449805 | -1 / -4 / -2 |
| B2 | `plain_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449811 | -1 / -4 / -2 |
| B2 | `opposite_a483` | 1000 / 983 / 862 | 11 / 1 / 2 | 0.449784 | 1 / -5 / -2 |
| B2 | `scoreonly_a483` | 1004 / 986 / 866 | 16 / 1 / 6 | 0.449889 | -3 / -8 / -6 |
| B2 | `tagonly_a483` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450051 | -2 / -4 / -2 |
| B2 | `tagcenter_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449820 | -1 / -4 / -2 |
| B2 | `scorecenter_a483` | 1002 / 987 / 865 | 13 / 0 / 4 | 0.449766 | -1 / -7 / -4 |
| B2 | `raw_a483` | 1002 / 987 / 865 | 13 / 0 / 4 | 0.449761 | -1 / -7 / -4 |
| B2 | `independent_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `constant_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fitopen_a483` | 1001 / 984 / 863 | 10 / 0 / 2 | 0.449811 | 0 / -5 / -2 |
| B2 | `fitscoreonly_a483` | 1004 / 985 / 864 | 22 / 4 / 7 | 0.449952 | -3 / -7 / -4 |
| B2 | `fittagcenter_a483` | 1003 / 983 / 862 | 11 / 1 / 2 | 0.450022 | -2 / -4 / -2 |
| B2 | `fitscorecenter_a483` | 1003 / 986 / 865 | 14 / 1 / 5 | 0.449775 | -2 / -7 / -5 |
| B2 | `fitnodir_a483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `interaction483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449831 | -1 / -4 / -2 |
| B2 | `held_b483` | 1003 / 983 / 862 | 8 / 0 / 1 | 0.449896 | -1 / -3 / -1 |
| B2 | `open_b483` | 1005 / 983 / 863 | 8 / 0 / 2 | 0.450230 | -3 / -3 / -2 |
| B2 | `static_b483` | 1007 / 981 / 863 | 10 / 2 / 4 | 0.453009 | -4 / -3 / -3 |
| B2 | `blind_b483` | 1001 / 982 / 862 | 9 / 1 / 2 | 0.450021 | 1 / -4 / -2 |
| B2 | `flip_b483` | 1003 / 980 / 860 | 16 / 3 / 2 | 0.453648 | -2 / -2 / 0 |
| B2 | `reverse_b483` | 1003 / 980 / 860 | 16 / 3 / 2 | 0.453648 | -2 / -2 / 0 |
| B2 | `roll_b483` | 1007 / 982 / 864 | 9 / 0 / 3 | 0.450144 | -4 / -4 / -3 |
| B2 | `noverify_b483` | 1004 / 979 / 860 | 36 / 12 / 11 | 0.453716 | -2 / -1 / -2 |
| B2 | `cut_b483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449802 | -1 / -4 / -2 |
| B2 | `zero_b483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `pastonly_b483` | 1005 / 982 / 863 | 5 / 0 / 2 | 0.450163 | -1 / -3 / -2 |
| B2 | `skipfirst_b483` | 1005 / 978 / 860 | 4 / 1 / 0 | 0.451478 | -1 / 1 / 0 |
| B2 | `pulse_b483` | 1004 / 982 / 863 | 7 / 0 / 2 | 0.449712 | -2 / -3 / -2 |
| B2 | `nodir_b483` | 1003 / 979 / 861 | 6 / 1 / 1 | 0.450002 | 0 / -1 / -1 |
| B2 | `plain_b483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449780 | -1 / -4 / -2 |
| B2 | `opposite_b483` | 1004 / 982 / 863 | 5 / 0 / 2 | 0.449656 | -1 / -3 / -2 |
| B2 | `scoreonly_b483` | 1004 / 974 / 854 | 45 / 17 / 10 | 0.456813 | -3 / 4 / 4 |
| B2 | `tagonly_b483` | 1001 / 979 / 859 | 14 / 4 / 2 | 0.456089 | 1 / -1 / 1 |
| B2 | `tagcenter_b483` | 1006 / 983 / 865 | 12 / 2 / 6 | 0.449247 | -3 / -3 / -4 |
| B2 | `scorecenter_b483` | 999 / 979 / 858 | 19 / 9 / 6 | 0.453137 | 3 / -2 / 1 |
| B2 | `raw_b483` | 1002 / 980 / 861 | 30 / 11 / 11 | 0.450882 | 1 / -3 / -2 |
| B2 | `independent_b483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `constant_b483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449808 | -1 / -4 / -2 |
| B2 | `fixed_b483` | 1002 / 983 / 863 | 9 / 0 / 2 | 0.449846 | -1 / -4 / -2 |
| B2 | `minority_b483` | 1007 / 985 / 866 | 16 / 1 / 6 | 0.451094 | -5 / -6 / -5 |
| B2 | `fitopen_b483` | 1003 / 985 / 864 | 10 / 0 / 3 | 0.450084 | -1 / -6 / -3 |
| B2 | `fitscoreonly_b483` | 1003 / 977 / 858 | 39 / 13 / 10 | 0.458570 | -2 / 1 / 1 |
| B2 | `fittagcenter_b483` | 1001 / 979 / 859 | 14 / 4 / 2 | 0.455961 | 1 / -1 / 1 |
| B2 | `fitscorecenter_b483` | 1006 / 979 / 861 | 35 / 10 / 10 | 0.452224 | -4 / -2 / -2 |
| B2 | `fitnodir_b483` | 1004 / 980 / 862 | 6 / 1 / 2 | 0.450858 | -1 / -1 / -1 |
| B2 | `switch_check` | 1004 / 980 / 861 | 0 / 0 / 0 | 0.450651 | 0 / 0 / 0 |
| B2 | `repair_switch` | 1006 / 986 / 867 | 19 / 3 / 9 | 0.447337 | -5 / -6 / -7 |
| C1 | `switch` | 1060 / 1033 / 933 | 0 / 0 / 0 | 0.396080 | 0 / 0 / 0 |
| C1 | `adjust` | 1057 / 1033 / 935 | 21 / 5 / 7 | 0.395244 | 0 / -1 / -4 |
| C1 | `single_gate` | 1058 / 1033 / 936 | 22 / 5 / 8 | 0.395190 | -1 / -1 / -5 |
| C1 | `adapter` | 1049 / 1029 / 928 | 57 / 23 / 18 | 0.398734 | 5 / 1 / 2 |
| C1 | `neutral` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394997 | -1 / -2 / -3 |
| C1 | `output_gate` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394976 | -1 / -2 / -3 |
| C1 | `full_neutral` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394964 | 0 / -1 / -2 |
| C1 | `full_gate` | 1058 / 1033 / 935 | 19 / 4 / 6 | 0.394894 | -1 / -1 / -3 |
| C1 | `disabled` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394996 | -1 / -2 / -3 |
| C1 | `split_gate` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394927 | -1 / -2 / -3 |
| C1 | `mixture_neutral` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394981 | -1 / -2 / -3 |
| C1 | `mixture_gate` | 1059 / 1034 / 936 | 18 / 3 / 6 | 0.394917 | -2 / -2 / -4 |
| C1 | `product_neutral` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394981 | -1 / -2 / -3 |
| C1 | `from_product` | 1059 / 1034 / 936 | 18 / 3 / 6 | 0.394917 | -2 / -2 / -4 |
| C1 | `moment` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394966 | 0 / -1 / -2 |
| C1 | `once` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.395000 | -1 / -2 / -3 |
| C1 | `pre_trust` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394927 | -1 / -2 / -3 |
| C1 | `local` | 1058 / 1034 / 934 | 16 / 3 / 4 | 0.394305 | 0 / -1 / -2 |
| C1 | `common` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.395000 | -1 / -2 / -3 |
| C1 | `reverse_trust` | 1059 / 1033 / 936 | 19 / 3 / 6 | 0.395040 | -2 / -1 / -4 |
| C1 | `swap_trust` | 1058 / 1033 / 935 | 17 / 3 / 5 | 0.395142 | -1 / -1 / -3 |
| C1 | `single_given` | 1058 / 1033 / 936 | 22 / 5 / 8 | 0.395182 | -1 / -1 / -5 |
| C1 | `full_given` | 1058 / 1033 / 935 | 19 / 4 / 6 | 0.394898 | -1 / -1 / -3 |
| C1 | `single_common` | 1058 / 1033 / 936 | 23 / 5 / 8 | 0.395254 | -1 / -1 / -4 |
| C1 | `split_common` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394999 | -1 / -2 / -3 |
| C1 | `full_common` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394969 | 0 / -1 / -2 |
| C1 | `gained` | 1058 / 1035 / 935 | 18 / 3 / 5 | 0.395024 | -1 / -2 / -3 |
| C1 | `online` | 1058 / 1034 / 934 | 16 / 3 / 4 | 0.394111 | 0 / -1 / -2 |
| C1 | `low_common` | 1058 / 1034 / 934 | 16 / 3 / 4 | 0.394091 | 0 / -1 / -2 |
| C1 | `centered` | 1058 / 1034 / 934 | 16 / 3 / 4 | 0.394092 | 0 / -1 / -2 |
| C1 | `ordered` | 1058 / 1034 / 934 | 16 / 3 / 4 | 0.394090 | 0 / -1 / -2 |
| C1 | `residual` | 1058 / 1034 / 934 | 16 / 3 / 4 | 0.394094 | 0 / -1 / -2 |
| C1 | `before_fixed` | 1057 / 1031 / 930 | 21 / 7 / 4 | 0.395459 | 1 / 0 / 1 |
| C1 | `before_soft` | 1058 / 1032 / 932 | 19 / 5 / 4 | 0.393956 | 0 / 0 / 0 |
| C1 | `before_choice` | 1058 / 1032 / 932 | 19 / 5 / 4 | 0.395542 | 0 / -1 / -1 |
| C1 | `past_median` | 1060 / 1029 / 931 | 22 / 7 / 5 | 0.395529 | -2 / 1 / 0 |
| C1 | `past_quantile` | 1060 / 1029 / 931 | 22 / 7 / 5 | 0.395545 | -2 / 1 / 0 |
| C1 | `past_choice` | 1057 / 1033 / 932 | 18 / 5 / 4 | 0.395533 | 1 / -1 / -1 |
| C1 | `output_d` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394969 | -1 / -2 / -3 |
| C1 | `constant` | 1060 / 1033 / 936 | 19 / 3 / 6 | 0.395095 | -3 / -1 / -4 |
| C1 | `single_constant` | 1057 / 1033 / 935 | 22 / 5 / 7 | 0.395345 | -1 / -1 / -4 |
| C1 | `scaled` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394995 | -1 / -2 / -3 |
| C1 | `single_scaled` | 1057 / 1033 / 935 | 21 / 5 / 7 | 0.395243 | 0 / -1 / -4 |
| C1 | `shadow` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394926 | -1 / -2 / -3 |
| C1 | `single_shadow` | 1058 / 1033 / 936 | 22 / 5 / 8 | 0.395190 | -1 / -1 / -5 |
| C1 | `immediate` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394941 | -1 / -2 / -3 |
| C1 | `single_immediate` | 1058 / 1033 / 936 | 22 / 5 / 8 | 0.395202 | -1 / -1 / -5 |
| C1 | `recent` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394957 | -1 / -2 / -3 |
| C1 | `priority` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394941 | -1 / -2 / -3 |
| C1 | `single_priority` | 1058 / 1033 / 936 | 22 / 5 / 8 | 0.395202 | -1 / -1 / -5 |
| C1 | `older` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394977 | -1 / -2 / -3 |
| C1 | `single_older` | 1058 / 1033 / 936 | 22 / 5 / 8 | 0.395237 | -1 / -1 / -5 |
| C1 | `mean_lag` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394926 | -1 / -2 / -3 |
| C1 | `single_mean_lag` | 1058 / 1033 / 936 | 22 / 5 / 8 | 0.395190 | -1 / -1 / -5 |
| C1 | `hold_lag` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394943 | -1 / -2 / -3 |
| C1 | `single_hold_lag` | 1058 / 1033 / 936 | 22 / 5 / 8 | 0.395203 | -1 / -1 / -5 |
| C1 | `independent_lag` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394926 | -1 / -2 / -3 |
| C1 | `single_independent_lag` | 1058 / 1033 / 936 | 22 / 5 / 8 | 0.395190 | -1 / -1 / -5 |
| C1 | `updated` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394926 | -1 / -2 / -3 |
| C1 | `instant` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394985 | 0 / -1 / -2 |
| C1 | `locked` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394967 | 0 / -1 / -2 |
| C1 | `rho_only` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394997 | -1 / -2 / -3 |
| C1 | `first_only` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394978 | 0 / -1 / -2 |
| C1 | `no_first` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394981 | -1 / -2 / -3 |
| C1 | `inverse` | 1059 / 1032 / 935 | 18 / 3 / 5 | 0.395064 | -2 / 0 / -3 |
| C1 | `mixed_start` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.394981 | -1 / -2 / -3 |
| C1 | `signed466` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394981 | 0 / -1 / -2 |
| C1 | `free466` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394974 | 0 / -1 / -2 |
| C1 | `trust466` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394971 | 0 / -1 / -2 |
| C1 | `unweighted` | 1058 / 1032 / 934 | 17 / 4 / 5 | 0.394943 | 0 / 0 / -2 |
| C1 | `current` | 1058 / 1032 / 934 | 17 / 4 / 5 | 0.394945 | 0 / 0 / -2 |
| C1 | `expected` | 1058 / 1032 / 934 | 17 / 4 / 5 | 0.394946 | 0 / 0 / -2 |
| C1 | `transfer` | 1058 / 1032 / 934 | 17 / 4 / 5 | 0.394946 | 0 / 0 / -2 |
| C1 | `orthogonal` | 1058 / 1032 / 934 | 17 / 4 / 5 | 0.394946 | 0 / 0 / -2 |
| C1 | `restricted` | 1058 / 1032 / 934 | 17 / 4 / 5 | 0.394946 | 0 / 0 / -2 |
| C1 | `robust` | 1058 / 1032 / 934 | 17 / 4 / 5 | 0.394946 | 0 / 0 / -2 |
| C1 | `parallel` | 1058 / 1032 / 934 | 17 / 4 / 5 | 0.394943 | 0 / 0 / -2 |
| C1 | `restore_b` | 1058 / 1032 / 934 | 17 / 4 / 5 | 0.394963 | 0 / 0 / -2 |
| C1 | `common_b` | 1058 / 1034 / 935 | 17 / 3 / 5 | 0.395010 | -1 / -2 / -3 |
| C1 | `triplet` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394967 | 0 / -1 / -2 |
| C1 | `early_state` | 1057 / 1032 / 934 | 18 / 4 / 5 | 0.395053 | 0 / 0 / -2 |
| C1 | `early_weight` | 1057 / 1033 / 934 | 18 / 4 / 5 | 0.394967 | 0 / -1 / -2 |
| C1 | `early_alone` | 1057 / 1032 / 934 | 18 / 4 / 5 | 0.395090 | 0 / 0 / -2 |
| C1 | `early_opposite` | 1059 / 1033 / 935 | 16 / 3 / 5 | 0.395151 | -1 / -1 / -3 |
| C1 | `early_swap` | 1055 / 1033 / 934 | 22 / 5 / 6 | 0.395160 | 2 / -1 / -2 |
| C1 | `early_project` | 1058 / 1033 / 936 | 25 / 6 / 9 | 0.395142 | -2 / -2 / -5 |
| C1 | `early_once` | 1056 / 1034 / 934 | 19 / 4 / 5 | 0.395047 | 1 / -2 / -2 |
| C1 | `early_exact` | 1057 / 1033 / 935 | 21 / 5 / 7 | 0.395244 | 0 / -1 / -4 |
| C1 | `early_exact_head` | 1058 / 1032 / 935 | 22 / 5 / 7 | 0.395258 | -1 / 0 / -4 |
| C1 | `always468` | 1058 / 1033 / 936 | 25 / 6 / 9 | 0.395140 | -2 / -2 / -5 |
| C1 | `recent468` | 1059 / 1033 / 935 | 20 / 4 / 6 | 0.395008 | -2 / -1 / -3 |
| C1 | `opposite468` | 1056 / 1031 / 932 | 19 / 6 / 5 | 0.395044 | 2 / 1 / 0 |
| C1 | `score468` | 1057 / 1031 / 934 | 21 / 5 / 6 | 0.395049 | -1 / 1 / -3 |
| C1 | `half468` | 1057 / 1032 / 934 | 18 / 4 / 5 | 0.395053 | 0 / 0 / -2 |
| C1 | `anti468` | 1057 / 1032 / 934 | 18 / 4 / 5 | 0.395053 | 0 / 0 / -2 |
| C1 | `early` | 1057 / 1032 / 934 | 18 / 4 / 5 | 0.395052 | 0 / 0 / -2 |
| C1 | `stage_full` | 1054 / 1025 / 925 | 23 / 12 / 4 | 0.396618 | 2 / 5 / 5 |
| C1 | `stage_first` | 1053 / 1028 / 927 | 21 / 10 / 4 | 0.396465 | 4 / 3 / 3 |
| C1 | `stage_drop` | 1054 / 1029 / 928 | 20 / 9 / 4 | 0.396370 | 3 / 2 / 2 |
| C1 | `stage_inverse` | 1051 / 1030 / 927 | 25 / 11 / 5 | 0.396741 | 6 / 0 / 2 |
| C1 | `stage_wire` | 1055 / 1028 / 928 | 27 / 12 / 7 | 0.396507 | 2 / 2 / 2 |
| C1 | `phase112` | 1058 / 1033 / 931 | 12 / 6 / 4 | 0.396405 | 0 / -2 / -1 |
| C1 | `phase_a469` | 1055 / 1027 / 928 | 26 / 12 / 7 | 0.396506 | 2 / 3 / 2 |
| C1 | `fold469` | 1055 / 1028 / 928 | 27 / 12 / 7 | 0.396513 | 2 / 2 / 2 |
| C1 | `fold_first469` | 1054 / 1028 / 927 | 20 / 10 / 4 | 0.396469 | 3 / 3 / 3 |
| C1 | `fold_drop469` | 1055 / 1029 / 928 | 19 / 9 / 4 | 0.396371 | 2 / 2 / 2 |
| C1 | `fold_inverse469` | 1052 / 1031 / 928 | 24 / 10 / 5 | 0.396738 | 5 / 0 / 2 |
| C1 | `answer_mean469` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396383 | 0 / 0 / 0 |
| C1 | `answer_odds469` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396404 | 0 / 0 / 0 |
| C1 | `static469` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396431 | 1 / 0 / 0 |
| C1 | `anti469` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396428 | 1 / 0 / 0 |
| C1 | `remove469` | 1058 / 1031 / 931 | 15 / 6 / 4 | 0.396386 | 0 / 0 / -1 |
| C1 | `reflect469` | 1059 / 1030 / 931 | 14 / 6 / 4 | 0.396478 | 0 / 0 / -1 |
| C1 | `adaptive_full469` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396458 | 1 / 0 / 0 |
| C1 | `stage` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396433 | 1 / 0 / 0 |
| C1 | `switch_drop` | 1058 / 1031 / 931 | 15 / 6 / 4 | 0.396396 | 0 / 0 / -1 |
| C1 | `switch_inverse` | 1058 / 1030 / 931 | 15 / 6 / 4 | 0.396482 | 0 / 0 / -1 |
| C1 | `switch_erase` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396468 | 1 / 0 / 0 |
| C1 | `switch_alternate` | 1058 / 1031 / 931 | 16 / 7 / 5 | 0.396389 | 0 / 0 / -1 |
| C1 | `persist_a470` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396444 | 1 / 0 / 0 |
| C1 | `full_a470` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396466 | 1 / 0 / 0 |
| C1 | `revisit_b470` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396426 | 0 / 0 / 0 |
| C1 | `reset_half470` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396465 | 1 / 0 / 0 |
| C1 | `remove_b470` | 1058 / 1031 / 931 | 15 / 6 / 4 | 0.396370 | 0 / 0 / -1 |
| C1 | `reflect_b470` | 1056 / 1029 / 930 | 17 / 7 / 4 | 0.396494 | 2 / 1 / 0 |
| C1 | `compact_b470` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396429 | 0 / 0 / 0 |
| C1 | `full_b470` | 1058 / 1029 / 930 | 18 / 7 / 4 | 0.396461 | 0 / 1 / 0 |
| C1 | `pooled_c470` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396462 | 0 / 0 / 0 |
| C1 | `reverse_c470` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396469 | 1 / 0 / 0 |
| C1 | `flat_c470` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396460 | 1 / 0 / 0 |
| C1 | `retain_c470` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396483 | 1 / 0 / 0 |
| C1 | `remove_c470` | 1058 / 1031 / 931 | 15 / 6 / 4 | 0.396410 | 0 / 0 / -1 |
| C1 | `reflect_c470` | 1057 / 1029 / 930 | 16 / 7 / 4 | 0.396511 | 1 / 1 / 0 |
| C1 | `ordered470` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396489 | 1 / 0 / 0 |
| C1 | `dense470` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396526 | 1 / 0 / 0 |
| C1 | `retain471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396455 | 1 / 0 / 0 |
| C1 | `remove471` | 1058 / 1031 / 931 | 15 / 6 / 4 | 0.396381 | 0 / 0 / -1 |
| C1 | `reflect471` | 1057 / 1029 / 930 | 16 / 7 / 4 | 0.396482 | 1 / 1 / 0 |
| C1 | `reverse471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396461 | 1 / 0 / 0 |
| C1 | `evidence471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396461 | 1 / 0 / 0 |
| C1 | `dense_a471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396497 | 1 / 0 / 0 |
| C1 | `flat_b471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396458 | 1 / 0 / 0 |
| C1 | `opposite_b471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396458 | 1 / 0 / 0 |
| C1 | `null_b471` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396479 | 0 / 0 / 0 |
| C1 | `null_flat471` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396479 | 0 / 0 / 0 |
| C1 | `mean_b471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396503 | 1 / 0 / 0 |
| C1 | `mean_flat471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396503 | 1 / 0 / 0 |
| C1 | `invert_b471` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396521 | 0 / 0 / 0 |
| C1 | `own_b471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396458 | 1 / 0 / 0 |
| C1 | `own_flat471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396457 | 1 / 0 / 0 |
| C1 | `own_null471` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396479 | 0 / 0 / 0 |
| C1 | `own_null_flat471` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396479 | 0 / 0 / 0 |
| C1 | `common_b471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396458 | 1 / 0 / 0 |
| C1 | `reverse_cell471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396464 | 1 / 0 / 0 |
| C1 | `all_cell471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396449 | 1 / 0 / 0 |
| C1 | `none_cell471` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396475 | 0 / 0 / 0 |
| C1 | `null_cell471` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396479 | 0 / 0 / 0 |
| C1 | `mean_cell471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396503 | 1 / 0 / 0 |
| C1 | `invert_cell471` | 1057 / 1029 / 929 | 19 / 8 / 4 | 0.396528 | 1 / 1 / 1 |
| C1 | `cells_c471` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396452 | 1 / 0 / 0 |
| C1 | `fixed472` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396472 | 1 / 0 / 0 |
| C1 | `reverse472` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396473 | 1 / 0 / 0 |
| C1 | `always472` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396443 | 1 / 0 / 0 |
| C1 | `ignore472` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396479 | 0 / 0 / 0 |
| C1 | `mean472` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396500 | 1 / 0 / 0 |
| C1 | `null472` | 1058 / 1030 / 930 | 18 / 7 / 4 | 0.396479 | 0 / 0 / 0 |
| C1 | `inverse472` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396509 | 1 / 0 / 0 |
| C1 | `carry472` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396460 | 1 / 0 / 0 |
| C1 | `output472` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396457 | 1 / 0 / 0 |
| C1 | `forecast_a472` | 1057 / 1031 / 930 | 17 / 7 / 4 | 0.396471 | 1 / 0 / 0 |
| C1 | `remember_b472` | 1058 / 1033 / 931 | 12 / 6 / 4 | 0.396461 | 0 / -2 / -1 |
| C1 | `walk_b472` | 1063 / 1034 / 937 | 7 / 1 / 5 | 0.394939 | -4 / -2 / -5 |
| C1 | `locked_b472` | 1062 / 1034 / 935 | 7 / 2 / 4 | 0.394999 | -3 / -1 / -2 |
| C1 | `equal_b472` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396196 | 0 / 0 / -1 |
| C1 | `opposite_b472` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396543 | 1 / -1 / -1 |
| C1 | `scrub_b472` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.395962 | 1 / -1 / -1 |
| C1 | `uniform_b472` | 1062 / 1034 / 935 | 7 / 2 / 4 | 0.394824 | -3 / -1 / -2 |
| C1 | `out_b472` | 1062 / 1034 / 935 | 7 / 2 / 4 | 0.395048 | -3 / -1 / -2 |
| C1 | `phase_b472` | 1062 / 1034 / 935 | 7 / 2 / 4 | 0.395187 | -3 / -1 / -2 |
| C1 | `fixed_c472` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396196 | 0 / 0 / -1 |
| C1 | `reverse_c472` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396200 | 0 / 0 / -1 |
| C1 | `remember_c472` | 1058 / 1033 / 931 | 12 / 6 / 4 | 0.396461 | 0 / -2 / -1 |
| C1 | `walk_c472` | 1063 / 1034 / 937 | 7 / 1 / 5 | 0.394939 | -4 / -2 / -5 |
| C1 | `scrub_c472` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396285 | 1 / -1 / -1 |
| C1 | `uniform_c472` | 1062 / 1035 / 937 | 6 / 0 / 4 | 0.395246 | -3 / -2 / -4 |
| C1 | `terminal_c472` | 1061 / 1034 / 933 | 10 / 3 / 3 | 0.393397 | -2 / -2 / -1 |
| C1 | `out_c472` | 1062 / 1034 / 935 | 7 / 2 / 4 | 0.395044 | -3 / -1 / -2 |
| C1 | `merge472` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396180 | 0 / 0 / -1 |
| C1 | `fixed_a473` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396194 | 0 / 0 / -1 |
| C1 | `reverse_a473` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396197 | 0 / 0 / -1 |
| C1 | `remember_a473` | 1058 / 1033 / 931 | 12 / 6 / 4 | 0.396461 | 0 / -2 / -1 |
| C1 | `walk_a473` | 1063 / 1034 / 937 | 7 / 1 / 5 | 0.394939 | -4 / -2 / -5 |
| C1 | `static_a473` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396285 | 1 / -1 / -1 |
| C1 | `terminal_a473` | 1061 / 1034 / 933 | 10 / 3 / 3 | 0.393395 | -2 / -2 / -1 |
| C1 | `output_a473` | 1062 / 1034 / 935 | 7 / 2 / 4 | 0.395044 | -3 / -1 / -2 |
| C1 | `conditional473` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `frozen_b473` | 1045 / 1022 / 921 | 59 / 27 / 15 | 0.407738 | 11 / 6 / 8 |
| C1 | `reverse_b473` | 1045 / 1022 / 920 | 60 / 28 / 15 | 0.411377 | 11 / 6 / 9 |
| C1 | `recent_b473` | 1045 / 1022 / 921 | 59 / 27 / 15 | 0.406842 | 11 / 6 / 8 |
| C1 | `permuted_b473` | 1045 / 1030 / 923 | 63 / 24 / 14 | 0.400282 | 7 / 1 / 6 |
| C1 | `static_b473` | 1048 / 1026 / 927 | 50 / 19 / 13 | 0.403332 | 9 / 3 / 3 |
| C1 | `output_b473` | 1045 / 1022 / 921 | 59 / 27 / 15 | 0.407163 | 11 / 6 / 8 |
| C1 | `edge473` | 1047 / 1024 / 924 | 56 / 24 / 15 | 0.405583 | 9 / 4 / 5 |
| C1 | `frozen_c473` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `negative_c473` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396199 | 0 / 0 / -1 |
| C1 | `last_c473` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396176 | 1 / -1 / -1 |
| C1 | `scramble_c473` | 1059 / 1034 / 934 | 5 / 1 / 2 | 0.396358 | 0 / -1 / -2 |
| C1 | `swap_c473` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396132 | 1 / -1 / -1 |
| C1 | `mean_c473` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396121 | 1 / -1 / -1 |
| C1 | `output_c473` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396167 | 1 / -1 / -1 |
| C1 | `shared_c473` | 1059 / 1034 / 934 | 5 / 1 / 2 | 0.396082 | 0 / -1 / -2 |
| C1 | `transfer473` | 1059 / 1034 / 934 | 5 / 1 / 2 | 0.396142 | 0 / -1 / -2 |
| C1 | `zero_a474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `reverse_a474` | 1056 / 1036 / 931 | 12 / 5 / 3 | 0.394897 | 2 / -3 / 0 |
| C1 | `no_check_a474` | 1054 / 1032 / 929 | 9 / 5 / 1 | 0.397014 | 3 / 0 / 1 |
| C1 | `erase_a474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `start_a474` | 1053 / 1031 / 928 | 11 / 6 / 1 | 0.394299 | 4 / 1 / 2 |
| C1 | `static_a474` | 1057 / 1033 / 932 | 6 / 2 / 1 | 0.395309 | 1 / -1 / -1 |
| C1 | `output_a474` | 1054 / 1032 / 929 | 9 / 5 / 1 | 0.396943 | 3 / 0 / 1 |
| C1 | `past474` | 1054 / 1032 / 929 | 9 / 5 / 1 | 0.397035 | 3 / 0 / 1 |
| C1 | `zero_b474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `reverse_b474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396125 | 0 / 0 / -1 |
| C1 | `no_check_b474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396214 | 0 / 0 / -1 |
| C1 | `erase_b474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `start_b474` | 1055 / 1031 / 929 | 10 / 5 / 1 | 0.396216 | 3 / 0 / 1 |
| C1 | `unlimited_b474` | 1051 / 1029 / 925 | 14 / 9 / 1 | 0.398107 | 6 / 2 / 5 |
| C1 | `output_b474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396204 | 0 / 0 / -1 |
| C1 | `record0_b474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396189 | 0 / 0 / -1 |
| C1 | `record1_b474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396136 | 0 / 0 / -1 |
| C1 | `record2_b474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396148 | 0 / 0 / -1 |
| C1 | `record3_b474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396146 | 0 / 0 / -1 |
| C1 | `single474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396203 | 0 / 0 / -1 |
| C1 | `still_c474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `inverse_c474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `erase_c474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `start_c474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `no_check_c474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `short_c474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `phase_c474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `output_c474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `initial_c474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `shared_c474` | 1060 / 1035 / 932 | 9 / 4 / 3 | 0.393411 | -3 / -3 / -2 |
| C1 | `speed474` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `zero_a475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `reverse_a475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `rotate_a475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396176 | 0 / 0 / -1 |
| C1 | `cut_a475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `output_a475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396155 | 0 / 0 / -1 |
| C1 | `refit_a475` | 1060 / 1033 / 934 | 4 / 1 / 2 | 0.396286 | -1 / 0 / -2 |
| C1 | `one475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `zero_b475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `reverse_b475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396459 | 0 / 0 / -1 |
| C1 | `rotate_b475` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396303 | 1 / -1 / -1 |
| C1 | `cut_b475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396095 | 0 / 0 / -1 |
| C1 | `output_b475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396008 | 0 / 0 / -1 |
| C1 | `refit_b475` | 1056 / 1033 / 931 | 4 / 2 / 0 | 0.396574 | 2 / -1 / 1 |
| C1 | `fixed_b475` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396204 | 1 / -1 / -1 |
| C1 | `locked_b475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396186 | 0 / 0 / -1 |
| C1 | `plane475` | 1059 / 1034 / 934 | 5 / 1 / 2 | 0.395944 | 0 / -1 / -2 |
| C1 | `zero_c475` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `reverse_c475` | 1060 / 1035 / 935 | 12 / 4 / 6 | 0.394586 | -2 / -2 / -4 |
| C1 | `rotate_c475` | 1058 / 1038 / 935 | 11 / 4 / 6 | 0.395995 | -1 / -5 / -4 |
| C1 | `cut_c475` | 1058 / 1032 / 932 | 4 / 2 / 1 | 0.396093 | 1 / 0 / 0 |
| C1 | `output_c475` | 1054 / 1030 / 928 | 10 / 6 / 1 | 0.401642 | 4 / 0 / 3 |
| C1 | `refit_c475` | 1058 / 1030 / 931 | 7 / 3 / 1 | 0.397665 | 0 / 1 / 0 |
| C1 | `plain_c475` | 1064 / 1034 / 937 | 8 / 2 / 6 | 0.394623 | -5 / -2 / -6 |
| C1 | `learn_c475` | 1055 / 1030 / 928 | 7 / 5 / 0 | 0.398857 | 3 / 2 / 3 |
| C1 | `euclid_c475` | 1054 / 1030 / 928 | 8 / 6 / 1 | 0.399975 | 3 / 1 / 2 |
| C1 | `local475` | 1054 / 1030 / 928 | 8 / 6 / 1 | 0.400117 | 3 / 1 / 2 |
| C1 | `skip_a475` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `n_a476` | 1055 / 1029 / 928 | 9 / 5 / 0 | 0.399218 | 2 / 3 / 3 |
| C1 | `h_a476` | 1056 / 1032 / 931 | 6 / 2 / 0 | 0.396143 | 2 / 0 / 1 |
| C1 | `uniform_a476` | 1056 / 1032 / 930 | 6 / 3 / 0 | 0.396643 | 2 / 0 / 1 |
| C1 | `nov_a476` | 1055 / 1032 / 930 | 7 / 3 / 0 | 0.396529 | 3 / 0 / 1 |
| C1 | `non_a476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396159 | 0 / 0 / -1 |
| C1 | `noh_a476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396194 | 0 / 0 / -1 |
| C1 | `reverse_a476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `cut_a476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396184 | 0 / 0 / -1 |
| C1 | `late_a476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396178 | 0 / 0 / -1 |
| C1 | `output_a476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396181 | 0 / 0 / -1 |
| C1 | `update_a476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `refit_a476` | 1059 / 1032 / 932 | 3 / 1 / 0 | 0.396160 | 0 / 0 / 0 |
| C1 | `fork476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `n_b476` | 1055 / 1029 / 928 | 9 / 5 / 0 | 0.399218 | 2 / 3 / 3 |
| C1 | `h_b476` | 1056 / 1032 / 931 | 6 / 2 / 0 | 0.396143 | 2 / 0 / 1 |
| C1 | `uniform_b476` | 1056 / 1032 / 930 | 6 / 3 / 0 | 0.396643 | 2 / 0 / 1 |
| C1 | `nov_b476` | 1055 / 1032 / 930 | 7 / 3 / 0 | 0.396522 | 3 / 0 / 1 |
| C1 | `non_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396158 | 0 / 0 / -1 |
| C1 | `noh_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396194 | 0 / 0 / -1 |
| C1 | `reverse_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396174 | 0 / 0 / -1 |
| C1 | `cut_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396184 | 0 / 0 / -1 |
| C1 | `late_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396179 | 0 / 0 / -1 |
| C1 | `output_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396181 | 0 / 0 / -1 |
| C1 | `update_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `refit_b476` | 1059 / 1032 / 932 | 3 / 1 / 0 | 0.396160 | 0 / 0 / 0 |
| C1 | `d_b476` | 1054 / 1031 / 929 | 10 / 5 / 1 | 0.398519 | 3 / 1 / 2 |
| C1 | `four_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396182 | 0 / 0 / -1 |
| C1 | `minus_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `additive_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `learn_b476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `quad476` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `n_c476` | 1055 / 1029 / 928 | 9 / 5 / 0 | 0.399218 | 2 / 3 / 3 |
| C1 | `h_c476` | 1056 / 1032 / 931 | 6 / 2 / 0 | 0.396143 | 2 / 0 / 1 |
| C1 | `swap_c476` | 1056 / 1033 / 931 | 6 / 3 / 1 | 0.397010 | 2 / 0 / 0 |
| C1 | `noverify_c476` | 1058 / 1032 / 932 | 4 / 1 / 0 | 0.396265 | 0 / 0 / 0 |
| C1 | `noobs_c476` | 1059 / 1032 / 933 | 5 / 2 / 2 | 0.395501 | -1 / 0 / -1 |
| C1 | `reverse_c476` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.397354 | 2 / 0 / 1 |
| C1 | `cut_c476` | 1058 / 1033 / 933 | 4 / 1 / 1 | 0.396220 | 0 / 0 / -1 |
| C1 | `held_c476` | 1059 / 1031 / 932 | 5 / 2 / 1 | 0.395595 | -1 / 1 / 0 |
| C1 | `raw_c476` | 1058 / 1031 / 932 | 8 / 3 / 2 | 0.396096 | -1 / 1 / 0 |
| C1 | `fitnoverify_c476` | 1058 / 1032 / 932 | 4 / 1 / 0 | 0.396277 | 0 / 0 / 0 |
| C1 | `fitnoobs_c476` | 1060 / 1034 / 935 | 6 / 1 / 3 | 0.395327 | -1 / -1 / -3 |
| C1 | `fitheld_c476` | 1058 / 1030 / 931 | 6 / 3 / 1 | 0.395806 | 0 / 2 / 1 |
| C1 | `fitraw_c476` | 1057 / 1031 / 933 | 13 / 5 / 5 | 0.396239 | 0 / 0 / -2 |
| C1 | `signed476` | 1058 / 1031 / 932 | 6 / 2 / 1 | 0.395653 | -1 / 1 / 0 |
| C1 | `held_a477` | 1059 / 1032 / 933 | 8 / 3 / 3 | 0.395615 | 0 / 0 / -1 |
| C1 | `omit_a477` | 1057 / 1032 / 932 | 7 / 2 / 1 | 0.395993 | 1 / 0 / 0 |
| C1 | `prior_a477` | 1054 / 1032 / 929 | 8 / 4 / 0 | 0.397145 | 4 / 0 / 2 |
| C1 | `only_a477` | 1058 / 1032 / 933 | 6 / 2 / 2 | 0.394735 | -1 / 0 / -1 |
| C1 | `roll_a477` | 1057 / 1031 / 931 | 9 / 3 / 1 | 0.395357 | 1 / 1 / 1 |
| C1 | `double_a477` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397866 | 1 / 0 / 0 |
| C1 | `reverse_a477` | 1059 / 1034 / 934 | 7 / 2 / 3 | 0.397753 | 0 / -1 / -2 |
| C1 | `cut_a477` | 1058 / 1033 / 933 | 4 / 1 / 1 | 0.396003 | 0 / 0 / -1 |
| C1 | `zero_a477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitheld_a477` | 1056 / 1033 / 930 | 8 / 4 / 1 | 0.396993 | 2 / -1 / 1 |
| C1 | `fitomit_a477` | 1057 / 1031 / 931 | 5 / 2 / 0 | 0.395954 | 1 / 1 / 1 |
| C1 | `fitprior_a477` | 1055 / 1032 / 930 | 7 / 3 / 0 | 0.396841 | 3 / 0 / 1 |
| C1 | `fitonly_a477` | 1057 / 1032 / 932 | 5 / 2 / 1 | 0.395284 | 0 / 0 / 0 |
| C1 | `source477` | 1058 / 1032 / 933 | 8 / 2 / 2 | 0.395239 | 0 / 0 / 0 |
| C1 | `held_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `free_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `prior_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fixed_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `roll_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `mass_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `reverse_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `cut_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `zero_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitheld_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396154 | 0 / 0 / -1 |
| C1 | `fitfree_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396164 | 0 / 0 / -1 |
| C1 | `fitprior_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitfixed_b477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `bind477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `held_c477` | 1060 / 1033 / 933 | 5 / 1 / 1 | 0.396303 | -1 / -1 / 0 |
| C1 | `shared_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396187 | 0 / 0 / -1 |
| C1 | `prior_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396121 | 0 / 0 / -1 |
| C1 | `noverify_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396376 | 0 / 0 / -1 |
| C1 | `both_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396186 | 0 / 0 / -1 |
| C1 | `roll_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396369 | 0 / 0 / -1 |
| C1 | `reverse_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396157 | 0 / 0 / -1 |
| C1 | `cut_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396187 | 0 / 0 / -1 |
| C1 | `zero_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitheld_c477` | 1060 / 1033 / 934 | 4 / 1 / 2 | 0.396142 | -1 / 0 / -1 |
| C1 | `fitshared_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396130 | 0 / 0 / -1 |
| C1 | `fitprior_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396084 | 0 / 0 / -1 |
| C1 | `fitnoverify_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396328 | 0 / 0 / -1 |
| C1 | `fitboth_c477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `latent477` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396263 | 0 / 0 / -1 |
| C1 | `held_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `open_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `shared_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `last_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `freeze_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `reverse_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `roll_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `noverify_a478` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `cut_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `zero_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitopen_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitlast_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitshared_a478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `coupled478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `held_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `open_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `shared_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `last_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `freeze_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `reverse_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `roll_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `noverify_b478` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403751 | 5 / -3 / 0 |
| C1 | `cut_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `zero_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitopen_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitlast_b478` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396178 | 1 / -1 / -1 |
| C1 | `fitshared_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `plain_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `scaled_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fixed_b478` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396162 | 1 / -1 / -1 |
| C1 | `fitplain_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitscaled_b478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `contrast478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `held_c478` | 1060 / 1031 / 933 | 8 / 1 / 1 | 0.396350 | -1 / 0 / -1 |
| C1 | `open_c478` | 1061 / 1032 / 934 | 7 / 1 / 2 | 0.396257 | -2 / 0 / -2 |
| C1 | `shared_c478` | 1055 / 1036 / 934 | 9 / 1 / 2 | 0.396278 | 3 / -3 / -2 |
| C1 | `last_c478` | 1058 / 1033 / 934 | 10 / 2 / 3 | 0.396418 | 1 / -1 / -2 |
| C1 | `freeze_c478` | 1055 / 1033 / 932 | 9 / 2 / 1 | 0.396525 | 4 / -1 / 0 |
| C1 | `reverse_c478` | 1055 / 1035 / 932 | 11 / 2 / 1 | 0.396343 | 2 / -3 / 0 |
| C1 | `roll_c478` | 1057 / 1038 / 937 | 11 / 1 / 5 | 0.395851 | 1 / -5 / -5 |
| C1 | `noverify_c478` | 1052 / 1032 / 930 | 30 / 10 / 7 | 0.404222 | 4 / -2 / -1 |
| C1 | `cut_c478` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396366 | 1 / -1 / -1 |
| C1 | `zero_c478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitopen_c478` | 1059 / 1032 / 933 | 7 / 1 / 1 | 0.396318 | 0 / 0 / -1 |
| C1 | `fitlast_c478` | 1057 / 1033 / 932 | 5 / 1 / 0 | 0.396262 | 1 / -1 / 0 |
| C1 | `fitshared_c478` | 1058 / 1036 / 935 | 7 / 1 / 3 | 0.396124 | 1 / -3 / -3 |
| C1 | `center_c478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396204 | 0 / 0 / -1 |
| C1 | `tied_c478` | 1058 / 1033 / 934 | 8 / 1 / 2 | 0.396282 | 1 / -1 / -2 |
| C1 | `swap_c478` | 1059 / 1035 / 935 | 12 / 1 / 3 | 0.395928 | 0 / -3 / -3 |
| C1 | `fitcenter_c478` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fittied_c478` | 1058 / 1033 / 934 | 8 / 1 / 2 | 0.396288 | 1 / -1 / -2 |
| C1 | `split478` | 1058 / 1033 / 934 | 8 / 1 / 2 | 0.396316 | 1 / -1 / -2 |
| C1 | `held_a479` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395903 | -1 / -1 / -2 |
| C1 | `open_a479` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395908 | -1 / -1 / -2 |
| C1 | `shared_a479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394993 | -1 / -1 / -1 |
| C1 | `last_a479` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.396171 | -2 / -1 / -2 |
| C1 | `freeze_a479` | 1060 / 1033 / 932 | 6 / 2 / 1 | 0.396768 | -1 / -1 / 0 |
| C1 | `reverse_a479` | 1058 / 1032 / 931 | 9 / 4 / 2 | 0.399326 | 0 / 0 / 1 |
| C1 | `roll_a479` | 1059 / 1032 / 932 | 5 / 2 / 1 | 0.396034 | -1 / 0 / -1 |
| C1 | `noverify_a479` | 1051 / 1033 / 928 | 26 / 10 / 5 | 0.403144 | 6 / -3 / 1 |
| C1 | `cut_a479` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396151 | 0 / 0 / -1 |
| C1 | `zero_a479` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_a479` | 1060 / 1033 / 933 | 5 / 2 / 2 | 0.395245 | -1 / 0 / -1 |
| C1 | `wide_a479` | 1061 / 1038 / 937 | 10 / 2 / 6 | 0.395928 | -2 / -5 / -4 |
| C1 | `trust_a479` | 1060 / 1033 / 933 | 5 / 2 / 2 | 0.395061 | -1 / 0 / -1 |
| C1 | `fitopen_a479` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.395918 | -2 / -1 / -2 |
| C1 | `fitlast_a479` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395959 | -1 / -1 / -2 |
| C1 | `fitshared_a479` | 1060 / 1033 / 933 | 5 / 2 / 2 | 0.395087 | -1 / 0 / -1 |
| C1 | `fitwide_a479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394616 | -1 / -1 / -1 |
| C1 | `fittrust_a479` | 1060 / 1033 / 933 | 5 / 2 / 2 | 0.395058 | -1 / 0 / -1 |
| C1 | `motion479` | 1060 / 1033 / 933 | 5 / 2 / 2 | 0.395049 | -1 / 0 / -1 |
| C1 | `held_b479` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.395733 | -2 / -1 / -2 |
| C1 | `open_b479` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.395743 | -2 / -1 / -2 |
| C1 | `shared_b479` | 1059 / 1034 / 932 | 7 / 3 / 2 | 0.394648 | -1 / -1 / -1 |
| C1 | `last_b479` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.396409 | -2 / -1 / -2 |
| C1 | `freeze_b479` | 1058 / 1036 / 933 | 9 / 2 / 2 | 0.396979 | 1 / -4 / -1 |
| C1 | `reverse_b479` | 1055 / 1027 / 928 | 16 / 8 / 3 | 0.401472 | 2 / 2 / 1 |
| C1 | `roll_b479` | 1060 / 1031 / 932 | 6 / 2 / 1 | 0.396250 | -2 / 1 / -1 |
| C1 | `noverify_b479` | 1052 / 1035 / 929 | 26 / 9 / 5 | 0.402885 | 5 / -4 / 1 |
| C1 | `cut_b479` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396153 | 0 / 0 / -1 |
| C1 | `zero_b479` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_b479` | 1059 / 1033 / 932 | 5 / 2 / 1 | 0.395102 | 0 / -1 / 0 |
| C1 | `wide_b479` | 1060 / 1038 / 936 | 15 / 4 / 7 | 0.398642 | -1 / -6 / -3 |
| C1 | `trust_b479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394863 | -1 / -1 / -1 |
| C1 | `fitopen_b479` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.395740 | -2 / -1 / -2 |
| C1 | `fitlast_b479` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395959 | -1 / -1 / -2 |
| C1 | `fitshared_b479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394681 | -1 / -1 / -1 |
| C1 | `fitwide_b479` | 1059 / 1035 / 933 | 7 / 2 / 2 | 0.394820 | 0 / -2 / -1 |
| C1 | `fittrust_b479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394864 | -1 / -1 / -1 |
| C1 | `bare_b479` | 1060 / 1033 / 933 | 5 / 2 / 2 | 0.394993 | -1 / 0 / -1 |
| C1 | `duration_b479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394862 | -1 / -1 / -1 |
| C1 | `fitbare_b479` | 1060 / 1033 / 933 | 5 / 2 / 2 | 0.394948 | -1 / 0 / -1 |
| C1 | `fitduration_b479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394862 | -1 / -1 / -1 |
| C1 | `compact479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394862 | -1 / -1 / -1 |
| C1 | `held_c479` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.395793 | -2 / -1 / -2 |
| C1 | `open_c479` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.395792 | -2 / -1 / -2 |
| C1 | `shared_c479` | 1059 / 1034 / 932 | 7 / 3 / 2 | 0.394630 | -1 / -1 / -1 |
| C1 | `last_c479` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.396371 | -2 / -1 / -2 |
| C1 | `freeze_c479` | 1058 / 1036 / 933 | 9 / 2 / 2 | 0.396254 | 1 / -4 / -1 |
| C1 | `reverse_c479` | 1055 / 1028 / 929 | 16 / 7 / 3 | 0.401306 | 1 / 1 / 0 |
| C1 | `roll_c479` | 1061 / 1033 / 933 | 8 / 2 / 2 | 0.396028 | -3 / -1 / -2 |
| C1 | `noverify_c479` | 1052 / 1035 / 929 | 26 / 9 / 5 | 0.402803 | 5 / -4 / 1 |
| C1 | `cut_c479` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396155 | 0 / 0 / -1 |
| C1 | `zero_c479` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_c479` | 1059 / 1033 / 932 | 5 / 2 / 1 | 0.395063 | 0 / -1 / 0 |
| C1 | `wide_c479` | 1059 / 1039 / 936 | 14 / 4 / 7 | 0.397978 | 0 / -6 / -3 |
| C1 | `trust_c479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394828 | -1 / -1 / -1 |
| C1 | `fitopen_c479` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.395788 | -2 / -1 / -2 |
| C1 | `fitlast_c479` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395935 | -1 / -1 / -2 |
| C1 | `fitshared_c479` | 1059 / 1034 / 932 | 7 / 3 / 2 | 0.394649 | -1 / -1 / -1 |
| C1 | `fitwide_c479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394685 | -1 / -1 / -1 |
| C1 | `fittrust_c479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394828 | -1 / -1 / -1 |
| C1 | `source_c479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394861 | -1 / -1 / -1 |
| C1 | `unlink_c479` | 1059 / 1034 / 932 | 7 / 3 / 2 | 0.394667 | -1 / -1 / -1 |
| C1 | `prior_c479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394834 | -1 / -1 / -1 |
| C1 | `fitunlink_c479` | 1059 / 1034 / 932 | 7 / 3 / 2 | 0.394666 | -1 / -1 / -1 |
| C1 | `fitprior_c479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394833 | -1 / -1 / -1 |
| C1 | `arrival479` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394821 | -1 / -1 / -1 |
| C1 | `held_a480` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395790 | -1 / -1 / -2 |
| C1 | `open_a480` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395810 | -1 / -1 / -2 |
| C1 | `half_a480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `swap_a480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394733 | -1 / -1 / -1 |
| C1 | `recent_a480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `own_a480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394857 | -1 / -1 / -1 |
| C1 | `shared_a480` | 1059 / 1034 / 932 | 7 / 3 / 2 | 0.394655 | -1 / -1 / -1 |
| C1 | `last_a480` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.396099 | -2 / -1 / -2 |
| C1 | `freeze_a480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.395866 | -1 / -1 / -1 |
| C1 | `reverse_a480` | 1057 / 1032 / 931 | 10 / 4 / 2 | 0.399966 | 1 / 0 / 1 |
| C1 | `roll_a480` | 1058 / 1033 / 932 | 4 / 2 / 1 | 0.396097 | 0 / 0 / -1 |
| C1 | `noverify_a480` | 1052 / 1035 / 929 | 26 / 9 / 5 | 0.402749 | 5 / -4 / 1 |
| C1 | `cut_a480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396149 | 0 / 0 / -1 |
| C1 | `zero_a480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_a480` | 1058 / 1033 / 931 | 6 / 3 / 1 | 0.395000 | 0 / -1 / 0 |
| C1 | `fitopen_a480` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395829 | -1 / -1 / -2 |
| C1 | `fithalf_a480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `fitswap_a480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394733 | -1 / -1 / -1 |
| C1 | `fitrecent_a480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `sharing480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394731 | -1 / -1 / -1 |
| C1 | `held_b480` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395790 | -1 / -1 / -2 |
| C1 | `open_b480` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395811 | -1 / -1 / -2 |
| C1 | `half_b480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `swap_b480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `recent_b480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `own_b480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394857 | -1 / -1 / -1 |
| C1 | `shared_b480` | 1059 / 1034 / 932 | 7 / 3 / 2 | 0.394655 | -1 / -1 / -1 |
| C1 | `last_b480` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.396098 | -2 / -1 / -2 |
| C1 | `freeze_b480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.395866 | -1 / -1 / -1 |
| C1 | `reverse_b480` | 1057 / 1032 / 931 | 10 / 4 / 2 | 0.399974 | 1 / 0 / 1 |
| C1 | `roll_b480` | 1058 / 1033 / 932 | 4 / 2 / 1 | 0.396097 | 0 / 0 / -1 |
| C1 | `noverify_b480` | 1052 / 1035 / 929 | 26 / 9 / 5 | 0.402750 | 5 / -4 / 1 |
| C1 | `cut_b480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396149 | 0 / 0 / -1 |
| C1 | `zero_b480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_b480` | 1058 / 1033 / 931 | 6 / 3 / 1 | 0.395000 | 0 / -1 / 0 |
| C1 | `fitopen_b480` | 1060 / 1034 / 934 | 4 / 1 / 2 | 0.395830 | -1 / -1 / -2 |
| C1 | `fithalf_b480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `fitswap_b480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `fitrecent_b480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `pool_b480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394731 | -1 / -1 / -1 |
| C1 | `rotate_b480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `separate480` | 1060 / 1034 / 933 | 6 / 2 / 2 | 0.394732 | -1 / -1 / -1 |
| C1 | `held_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `open_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `half_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396173 | 0 / 0 / -1 |
| C1 | `swap_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396173 | 0 / 0 / -1 |
| C1 | `recent_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396173 | 0 / 0 / -1 |
| C1 | `own_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396115 | 0 / 0 / -1 |
| C1 | `shared_c480` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396231 | 1 / -1 / -1 |
| C1 | `last_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396182 | 0 / 0 / -1 |
| C1 | `freeze_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396174 | 0 / 0 / -1 |
| C1 | `reverse_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396183 | 0 / 0 / -1 |
| C1 | `roll_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396174 | 0 / 0 / -1 |
| C1 | `noverify_c480` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403747 | 5 / -3 / 0 |
| C1 | `cut_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `zero_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396175 | 0 / 0 / -1 |
| C1 | `fitopen_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fithalf_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396173 | 0 / 0 / -1 |
| C1 | `fitswap_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396173 | 0 / 0 / -1 |
| C1 | `fitrecent_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396173 | 0 / 0 / -1 |
| C1 | `fitneutral_c480` | 1060 / 1033 / 933 | 5 / 2 / 2 | 0.395296 | -1 / 0 / -1 |
| C1 | `aligned_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396120 | 0 / 0 / -1 |
| C1 | `neutral_c480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396146 | 0 / 0 / -1 |
| C1 | `opposed480` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396173 | 0 / 0 / -1 |
| C1 | `held_a481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396452 | 0 / 0 / -1 |
| C1 | `open_a481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396444 | 0 / 0 / -1 |
| C1 | `static_a481` | 1051 / 1028 / 925 | 15 / 9 / 1 | 0.402578 | 5 / 1 / 4 |
| C1 | `blind_a481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398181 | 2 / 0 / 1 |
| C1 | `flip_a481` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.395153 | -2 / -1 / -2 |
| C1 | `reverse_a481` | 1061 / 1034 / 935 | 3 / 0 / 2 | 0.395173 | -2 / -1 / -2 |
| C1 | `roll_a481` | 1056 / 1031 / 931 | 12 / 6 / 4 | 0.399360 | 1 / -1 / -1 |
| C1 | `noverify_a481` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `cut_a481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396166 | 0 / 0 / -1 |
| C1 | `zero_a481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_a481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.397777 | 2 / 0 / 1 |
| C1 | `skipfirst_a481` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397774 | 1 / 0 / 0 |
| C1 | `pulse_a481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396437 | 0 / 0 / -1 |
| C1 | `fitopen_a481` | 1058 / 1033 / 932 | 4 / 2 / 1 | 0.396668 | 0 / 0 / -1 |
| C1 | `fitstatic_a481` | 1055 / 1034 / 929 | 7 / 4 / 0 | 0.398359 | 3 / -2 / 2 |
| C1 | `fitblind_a481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398043 | 2 / 0 / 1 |
| C1 | `provenance481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398113 | 2 / 0 / 1 |
| C1 | `held_b481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396392 | 0 / 0 / -1 |
| C1 | `open_b481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396383 | 0 / 0 / -1 |
| C1 | `static_b481` | 1051 / 1027 / 926 | 17 / 9 / 2 | 0.401680 | 5 / 2 / 3 |
| C1 | `blind_b481` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397567 | 1 / 0 / 0 |
| C1 | `flip_b481` | 1062 / 1033 / 935 | 2 / 0 / 2 | 0.395317 | -2 / 0 / -2 |
| C1 | `reverse_b481` | 1062 / 1033 / 935 | 2 / 0 / 2 | 0.395350 | -2 / 0 / -2 |
| C1 | `roll_b481` | 1056 / 1032 / 932 | 13 / 6 / 5 | 0.399046 | 1 / -2 / -2 |
| C1 | `noverify_b481` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `cut_b481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396182 | 0 / 0 / -1 |
| C1 | `zero_b481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_b481` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397417 | 1 / 0 / 0 |
| C1 | `skipfirst_b481` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397408 | 1 / 0 / 0 |
| C1 | `pulse_b481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396384 | 0 / 0 / -1 |
| C1 | `fitopen_b481` | 1058 / 1033 / 932 | 4 / 2 / 1 | 0.396589 | 0 / 0 / -1 |
| C1 | `fitstatic_b481` | 1054 / 1036 / 931 | 12 / 5 / 3 | 0.398409 | 3 / -4 / -1 |
| C1 | `fitblind_b481` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397672 | 1 / 0 / 0 |
| C1 | `detail481` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397676 | 1 / 0 / 0 |
| C1 | `held_c481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396516 | 0 / 0 / -1 |
| C1 | `open_c481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396484 | 0 / 0 / -1 |
| C1 | `static_c481` | 1053 / 1030 / 928 | 15 / 8 / 3 | 0.401755 | 3 / -1 / 1 |
| C1 | `blind_c481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398352 | 2 / 0 / 1 |
| C1 | `flip_c481` | 1062 / 1033 / 935 | 3 / 0 / 2 | 0.395178 | -2 / -1 / -2 |
| C1 | `reverse_c481` | 1063 / 1033 / 936 | 4 / 0 / 3 | 0.395147 | -3 / -1 / -3 |
| C1 | `roll_c481` | 1057 / 1030 / 930 | 11 / 6 / 3 | 0.399101 | 0 / 0 / 0 |
| C1 | `noverify_c481` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `cut_c481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396186 | 0 / 0 / -1 |
| C1 | `zero_c481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_c481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398252 | 2 / 0 / 1 |
| C1 | `skipfirst_c481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398235 | 2 / 0 / 1 |
| C1 | `pulse_c481` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396488 | 0 / 0 / -1 |
| C1 | `nodir_c481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398657 | 2 / 0 / 1 |
| C1 | `fitopen_c481` | 1058 / 1033 / 932 | 4 / 2 / 1 | 0.396594 | 0 / 0 / -1 |
| C1 | `fitstatic_c481` | 1054 / 1036 / 931 | 11 / 4 / 2 | 0.399240 | 4 / -4 / 0 |
| C1 | `fitblind_c481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398554 | 2 / 0 / 1 |
| C1 | `fitnodir_c481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398730 | 2 / 0 / 1 |
| C1 | `selective481` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398665 | 2 / 0 / 1 |
| C1 | `held_a482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396570 | 0 / 0 / -1 |
| C1 | `open_a482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396532 | 0 / 0 / -1 |
| C1 | `static_a482` | 1052 / 1027 / 926 | 18 / 10 / 3 | 0.404065 | 4 / 2 / 3 |
| C1 | `blind_a482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398697 | 2 / 0 / 1 |
| C1 | `flip_a482` | 1062 / 1032 / 935 | 6 / 1 / 3 | 0.395076 | -2 / 0 / -2 |
| C1 | `reverse_a482` | 1062 / 1032 / 935 | 6 / 1 / 3 | 0.395105 | -2 / 0 / -2 |
| C1 | `roll_a482` | 1055 / 1032 / 931 | 14 / 7 / 5 | 0.399432 | 2 / -2 / -1 |
| C1 | `noverify_a482` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `cut_a482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396186 | 0 / 0 / -1 |
| C1 | `zero_a482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_a482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398733 | 2 / 0 / 1 |
| C1 | `skipfirst_a482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398665 | 2 / 0 / 1 |
| C1 | `pulse_a482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396561 | 0 / 0 / -1 |
| C1 | `nodir_a482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.399225 | 2 / 0 / 1 |
| C1 | `plain_a482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.399216 | 2 / 0 / 1 |
| C1 | `common_a482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.399211 | 2 / 0 / 1 |
| C1 | `against_a482` | 1055 / 1031 / 929 | 7 / 5 / 1 | 0.399153 | 3 / 1 / 2 |
| C1 | `offset_a482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396203 | 0 / 0 / -1 |
| C1 | `fitopen_a482` | 1058 / 1033 / 932 | 4 / 2 / 1 | 0.396608 | 0 / 0 / -1 |
| C1 | `fitstatic_a482` | 1053 / 1037 / 931 | 12 / 4 / 2 | 0.398569 | 5 / -5 / 0 |
| C1 | `fitblind_a482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398938 | 2 / 0 / 1 |
| C1 | `fitnodir_a482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398964 | 2 / 0 / 1 |
| C1 | `fitcommon_a482` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397599 | 1 / 0 / 0 |
| C1 | `spread482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.399239 | 2 / 0 / 1 |
| C1 | `held_b482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396384 | 0 / 0 / -1 |
| C1 | `open_b482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396386 | 0 / 0 / -1 |
| C1 | `static_b482` | 1050 / 1026 / 924 | 18 / 11 / 2 | 0.403212 | 6 / 3 / 5 |
| C1 | `blind_b482` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397491 | 1 / 0 / 0 |
| C1 | `flip_b482` | 1062 / 1032 / 934 | 2 / 0 / 1 | 0.394997 | -2 / 0 / -1 |
| C1 | `reverse_b482` | 1062 / 1032 / 934 | 4 / 1 / 2 | 0.395491 | -2 / 0 / -1 |
| C1 | `roll_b482` | 1055 / 1029 / 930 | 14 / 7 / 4 | 0.399279 | 2 / 1 / 0 |
| C1 | `noverify_b482` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `cut_b482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396161 | 0 / 0 / -1 |
| C1 | `zero_b482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_b482` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397776 | 1 / 0 / 0 |
| C1 | `skipfirst_b482` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397723 | 1 / 0 / 0 |
| C1 | `pulse_b482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396449 | 0 / 0 / -1 |
| C1 | `nodir_b482` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.398169 | 1 / 0 / 0 |
| C1 | `plain_b482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398691 | 2 / 0 / 1 |
| C1 | `common_b482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398727 | 2 / 0 / 1 |
| C1 | `against_b482` | 1055 / 1031 / 929 | 7 / 5 / 1 | 0.398688 | 3 / 1 / 2 |
| C1 | `offset_b482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.395775 | 0 / 0 / -1 |
| C1 | `opposite_b482` | 1057 / 1031 / 930 | 7 / 4 / 1 | 0.398133 | 1 / 1 / 1 |
| C1 | `rawrank_b482` | 1058 / 1033 / 932 | 4 / 2 / 1 | 0.397141 | 0 / 0 / -1 |
| C1 | `fitopen_b482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396424 | 0 / 0 / -1 |
| C1 | `fitstatic_b482` | 1054 / 1036 / 931 | 11 / 4 / 2 | 0.398431 | 4 / -4 / 0 |
| C1 | `fitblind_b482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398938 | 2 / 0 / 1 |
| C1 | `fitnodir_b482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398964 | 2 / 0 / 1 |
| C1 | `fitcommon_b482` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397538 | 1 / 0 / 0 |
| C1 | `fitrawrank_b482` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397749 | 1 / 0 / 0 |
| C1 | `ranking482` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.398043 | 1 / 0 / 0 |
| C1 | `held_c482` | 1057 / 1034 / 932 | 7 / 2 / 1 | 0.396128 | 2 / -2 / 0 |
| C1 | `open_c482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.395969 | 0 / 0 / -1 |
| C1 | `static_c482` | 1054 / 1026 / 929 | 16 / 8 / 4 | 0.400455 | 2 / 3 / 0 |
| C1 | `blind_c482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.395955 | 0 / 0 / -1 |
| C1 | `flip_c482` | 1061 / 1034 / 935 | 8 / 2 / 4 | 0.394436 | -2 / -2 / -3 |
| C1 | `reverse_c482` | 1059 / 1034 / 934 | 14 / 2 / 3 | 0.398395 | -1 / -2 / -2 |
| C1 | `roll_c482` | 1060 / 1035 / 935 | 22 / 8 / 10 | 0.393303 | -3 / -5 / -5 |
| C1 | `noverify_c482` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `cut_c482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396365 | 0 / 0 / -1 |
| C1 | `zero_c482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_c482` | 1058 / 1034 / 933 | 8 / 2 / 2 | 0.395293 | 1 / -2 / -1 |
| C1 | `skipfirst_c482` | 1060 / 1034 / 934 | 5 / 1 / 2 | 0.394923 | -1 / -1 / -2 |
| C1 | `pulse_c482` | 1057 / 1033 / 932 | 6 / 2 / 1 | 0.396121 | 2 / -1 / 0 |
| C1 | `nodir_c482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396053 | 0 / 0 / -1 |
| C1 | `plain_c482` | 1056 / 1032 / 930 | 7 / 4 / 1 | 0.397377 | 2 / 0 / 1 |
| C1 | `common_c482` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397661 | 1 / 0 / 0 |
| C1 | `against_c482` | 1059 / 1035 / 934 | 18 / 4 / 5 | 0.399286 | 0 / -4 / -3 |
| C1 | `offset_c482` | 1058 / 1034 / 933 | 8 / 2 / 2 | 0.394953 | 1 / -2 / -1 |
| C1 | `opposite_c482` | 1060 / 1036 / 936 | 14 / 2 / 5 | 0.398098 | -1 / -4 / -4 |
| C1 | `rawrank_c482` | 1059 / 1035 / 934 | 8 / 2 / 3 | 0.394912 | 0 / -3 / -2 |
| C1 | `pooled_c482` | 1058 / 1034 / 933 | 8 / 2 / 2 | 0.395410 | 1 / -2 / -1 |
| C1 | `unit_c482` | 1060 / 1036 / 936 | 31 / 12 / 15 | 0.402615 | -5 / -7 / -8 |
| C1 | `centered_c482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.395760 | 0 / 0 / -1 |
| C1 | `fitopen_c482` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.395979 | 0 / 0 / -1 |
| C1 | `fitstatic_c482` | 1056 / 1038 / 934 | 14 / 4 / 5 | 0.398427 | 2 / -5 / -3 |
| C1 | `fitblind_c482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398938 | 2 / 0 / 1 |
| C1 | `fitnodir_c482` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.398964 | 2 / 0 / 1 |
| C1 | `fitcommon_c482` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.397537 | 1 / 0 / 0 |
| C1 | `fitrawrank_c482` | 1056 / 1034 / 931 | 10 / 4 / 2 | 0.397210 | 2 / -2 / 0 |
| C1 | `fitpooled_c482` | 1058 / 1034 / 933 | 8 / 2 / 2 | 0.395250 | 1 / -2 / -1 |
| C1 | `fitunit_c482` | 1059 / 1033 / 933 | 7 / 2 / 2 | 0.394485 | 0 / -1 / -1 |
| C1 | `absolute482` | 1058 / 1034 / 933 | 8 / 2 / 2 | 0.395428 | 1 / -2 / -1 |
| C1 | `held_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396204 | 0 / 0 / -1 |
| C1 | `open_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396205 | 0 / 0 / -1 |
| C1 | `static_a483` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396243 | 1 / -1 / -1 |
| C1 | `blind_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396171 | 0 / 0 / -1 |
| C1 | `flip_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396213 | 0 / 0 / -1 |
| C1 | `reverse_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396213 | 0 / 0 / -1 |
| C1 | `roll_a483` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396291 | 1 / -1 / -1 |
| C1 | `noverify_a483` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `cut_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396179 | 0 / 0 / -1 |
| C1 | `zero_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396114 | 0 / 0 / -1 |
| C1 | `skipfirst_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396134 | 0 / 0 / -1 |
| C1 | `pulse_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396186 | 0 / 0 / -1 |
| C1 | `nodir_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396172 | 0 / 0 / -1 |
| C1 | `plain_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396172 | 0 / 0 / -1 |
| C1 | `opposite_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396202 | 0 / 0 / -1 |
| C1 | `scoreonly_a483` | 1058 / 1034 / 933 | 8 / 2 / 2 | 0.395005 | 1 / -2 / -1 |
| C1 | `tagonly_a483` | 1060 / 1033 / 934 | 2 / 0 / 1 | 0.395591 | -1 / 0 / -1 |
| C1 | `tagcenter_a483` | 1060 / 1033 / 934 | 2 / 0 / 1 | 0.396094 | -1 / 0 / -1 |
| C1 | `scorecenter_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.395931 | 0 / 0 / -1 |
| C1 | `raw_a483` | 1060 / 1033 / 934 | 2 / 0 / 1 | 0.395887 | -1 / 0 / -1 |
| C1 | `independent_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `constant_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fitopen_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396206 | 0 / 0 / -1 |
| C1 | `fitscoreonly_a483` | 1059 / 1033 / 933 | 7 / 2 / 2 | 0.394788 | 0 / -1 / -1 |
| C1 | `fittagcenter_a483` | 1057 / 1033 / 931 | 5 / 3 / 1 | 0.396717 | 1 / 0 / 0 |
| C1 | `fitscorecenter_a483` | 1059 / 1033 / 933 | 4 / 1 / 1 | 0.395772 | 0 / -1 / -1 |
| C1 | `fitnodir_a483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `interaction483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396141 | 0 / 0 / -1 |
| C1 | `held_b483` | 1059 / 1033 / 932 | 1 / 1 / 0 | 0.396410 | 0 / 0 / 0 |
| C1 | `open_b483` | 1060 / 1032 / 932 | 1 / 1 / 0 | 0.396524 | 0 / 0 / 0 |
| C1 | `static_b483` | 1061 / 1034 / 935 | 5 / 1 / 3 | 0.396184 | -2 / -1 / -2 |
| C1 | `blind_b483` | 1060 / 1033 / 934 | 2 / 0 / 1 | 0.395938 | -1 / 0 / -1 |
| C1 | `flip_b483` | 1059 / 1033 / 933 | 5 / 2 / 2 | 0.396655 | -1 / 0 / -2 |
| C1 | `reverse_b483` | 1059 / 1033 / 933 | 5 / 2 / 2 | 0.396655 | -1 / 0 / -2 |
| C1 | `roll_b483` | 1059 / 1032 / 934 | 7 / 1 / 2 | 0.397603 | -1 / 0 / -2 |
| C1 | `noverify_b483` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `cut_b483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396155 | 0 / 0 / -1 |
| C1 | `zero_b483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_b483` | 1060 / 1033 / 934 | 2 / 0 / 1 | 0.395504 | -1 / 0 / -1 |
| C1 | `skipfirst_b483` | 1060 / 1032 / 932 | 1 / 1 / 0 | 0.395886 | 0 / 0 / 0 |
| C1 | `pulse_b483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396349 | 0 / 0 / -1 |
| C1 | `nodir_b483` | 1060 / 1033 / 934 | 2 / 0 / 1 | 0.395947 | -1 / 0 / -1 |
| C1 | `plain_b483` | 1060 / 1033 / 934 | 2 / 0 / 1 | 0.396056 | -1 / 0 / -1 |
| C1 | `opposite_b483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396049 | 0 / 0 / -1 |
| C1 | `scoreonly_b483` | 1054 / 1030 / 929 | 25 / 12 / 8 | 0.403397 | 1 / -1 / -1 |
| C1 | `tagonly_b483` | 1061 / 1032 / 934 | 14 / 6 / 7 | 0.398704 | -2 / 0 / -3 |
| C1 | `tagcenter_b483` | 1061 / 1034 / 935 | 2 / 0 / 2 | 0.394920 | -1 / -1 / -2 |
| C1 | `scorecenter_b483` | 1058 / 1033 / 933 | 12 / 4 / 4 | 0.395252 | 0 / -1 / -1 |
| C1 | `raw_b483` | 1061 / 1036 / 937 | 11 / 2 / 6 | 0.393610 | -2 / -4 / -5 |
| C1 | `independent_b483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `constant_b483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fixed_b483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396145 | 0 / 0 / -1 |
| C1 | `minority_b483` | 1055 / 1030 / 931 | 14 / 4 / 2 | 0.401101 | 2 / 0 / 1 |
| C1 | `fitopen_b483` | 1059 / 1034 / 933 | 2 / 1 / 1 | 0.396710 | 0 / -1 / -1 |
| C1 | `fitscoreonly_b483` | 1054 / 1029 / 928 | 23 / 12 / 7 | 0.404349 | 1 / 0 / 0 |
| C1 | `fittagcenter_b483` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.397075 | 2 / 0 / 1 |
| C1 | `fitscorecenter_b483` | 1059 / 1034 / 934 | 9 / 2 / 3 | 0.395124 | 0 / -2 / -2 |
| C1 | `fitnodir_b483` | 1060 / 1033 / 934 | 2 / 0 / 1 | 0.396028 | -1 / 0 / -1 |
| C1 | `normalized483` | 1060 / 1033 / 933 | 0 / 0 / 0 | 0.395690 | 0 / 0 / 0 |
| C1 | `held_c483` | 1059 / 1033 / 932 | 1 / 1 / 0 | 0.396468 | 0 / 0 / 0 |
| C1 | `open_c483` | 1059 / 1034 / 933 | 2 / 1 / 1 | 0.396576 | 0 / -1 / -1 |
| C1 | `static_c483` | 1060 / 1033 / 934 | 7 / 2 / 3 | 0.396801 | -1 / 0 / -1 |
| C1 | `blind_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396161 | 0 / 0 / -1 |
| C1 | `flip_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396346 | 0 / 0 / -1 |
| C1 | `reverse_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396346 | 0 / 0 / -1 |
| C1 | `roll_c483` | 1059 / 1033 / 934 | 7 / 2 / 3 | 0.397369 | -1 / -1 / -2 |
| C1 | `noverify_c483` | 1052 / 1033 / 929 | 27 / 10 / 6 | 0.403750 | 5 / -3 / 0 |
| C1 | `cut_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396130 | 0 / 0 / -1 |
| C1 | `zero_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `pastonly_c483` | 1060 / 1033 / 934 | 2 / 0 / 1 | 0.395735 | -1 / 0 / -1 |
| C1 | `skipfirst_c483` | 1059 / 1033 / 932 | 1 / 1 / 0 | 0.396209 | 0 / 0 / 0 |
| C1 | `pulse_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396384 | 0 / 0 / -1 |
| C1 | `nodir_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396163 | 0 / 0 / -1 |
| C1 | `plain_c483` | 1060 / 1033 / 934 | 2 / 0 / 1 | 0.396089 | -1 / 0 / -1 |
| C1 | `opposite_c483` | 1057 / 1032 / 931 | 5 / 3 / 1 | 0.396559 | 1 / 0 / 0 |
| C1 | `scoreonly_c483` | 1053 / 1029 / 927 | 22 / 12 / 6 | 0.403633 | 2 / 0 / 1 |
| C1 | `tagonly_c483` | 1061 / 1032 / 934 | 14 / 6 / 7 | 0.398517 | -2 / 0 / -3 |
| C1 | `tagcenter_c483` | 1060 / 1033 / 933 | 11 / 5 / 5 | 0.395929 | -2 / -1 / -2 |
| C1 | `scorecenter_c483` | 1058 / 1032 / 932 | 10 / 4 / 3 | 0.395461 | 1 / 0 / 0 |
| C1 | `raw_c483` | 1061 / 1036 / 937 | 19 / 6 / 10 | 0.394264 | -3 / -3 / -5 |
| C1 | `independent_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `constant_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396177 | 0 / 0 / -1 |
| C1 | `fixed_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396159 | 0 / 0 / -1 |
| C1 | `minority_c483` | 1055 / 1030 / 931 | 14 / 4 / 2 | 0.401101 | 2 / 0 / 1 |
| C1 | `always_c483` | 1059 / 1033 / 932 | 1 / 1 / 0 | 0.396107 | 0 / 0 / 0 |
| C1 | `invertgate_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396156 | 0 / 0 / -1 |
| C1 | `flatgate_c483` | 1060 / 1033 / 933 | 0 / 0 / 0 | 0.396078 | 0 / 0 / 0 |
| C1 | `nohistory_c483` | 1060 / 1033 / 933 | 0 / 0 / 0 | 0.396079 | 0 / 0 / 0 |
| C1 | `fitopen_c483` | 1059 / 1034 / 933 | 2 / 1 / 1 | 0.396588 | 0 / -1 / -1 |
| C1 | `fitscoreonly_c483` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396178 | 1 / -1 / -1 |
| C1 | `fittagcenter_c483` | 1056 / 1032 / 930 | 6 / 4 / 1 | 0.397945 | 2 / 0 / 1 |
| C1 | `fitscorecenter_c483` | 1058 / 1034 / 933 | 4 / 1 / 1 | 0.396186 | 1 / -1 / -1 |
| C1 | `fitnodir_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396108 | 0 / 0 / -1 |
| C1 | `fitflatgate_c483` | 1059 / 1033 / 933 | 3 / 1 / 1 | 0.396263 | 0 / 0 / -1 |
| C1 | `fitnohistory_c483` | 1058 / 1033 / 932 | 2 / 1 / 0 | 0.396266 | 1 / 0 / 0 |
| C1 | `switch_check` | 1060 / 1033 / 933 | 0 / 0 / 0 | 0.396080 | 0 / 0 / 0 |
| C1 | `repair_switch` | 1058 / 1036 / 934 | 15 / 3 / 4 | 0.392608 | -1 / -4 / -2 |
| C2 | `switch` | 1049 / 1040 / 924 | 0 / 0 / 0 | 0.409334 | 0 / 0 / 0 |
| C2 | `adjust` | 1044 / 1037 / 922 | 23 / 7 / 5 | 0.410438 | 3 / 1 / 1 |
| C2 | `single_gate` | 1043 / 1037 / 922 | 23 / 7 / 5 | 0.410489 | 4 / 1 / 1 |
| C2 | `adapter` | 1032 / 1014 / 894 | 84 / 48 / 18 | 0.430975 | 13 / 18 / 23 |
| C2 | `neutral` | 1042 / 1036 / 920 | 23 / 9 / 5 | 0.411202 | 5 / 1 / 2 |
| C2 | `output_gate` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411262 | 5 / 2 / 2 |
| C2 | `full_neutral` | 1044 / 1036 / 921 | 24 / 9 / 6 | 0.411121 | 3 / 1 / 1 |
| C2 | `full_gate` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411208 | 5 / 2 / 2 |
| C2 | `disabled` | 1042 / 1036 / 920 | 23 / 9 / 5 | 0.411198 | 5 / 1 / 2 |
| C2 | `split_gate` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411274 | 5 / 2 / 2 |
| C2 | `mixture_neutral` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411149 | 4 / 1 / 1 |
| C2 | `mixture_gate` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411240 | 5 / 2 / 2 |
| C2 | `product_neutral` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411154 | 4 / 1 / 1 |
| C2 | `from_product` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411244 | 5 / 2 / 2 |
| C2 | `moment` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.411129 | 4 / 0 / 1 |
| C2 | `once` | 1042 / 1036 / 920 | 23 / 9 / 5 | 0.411204 | 5 / 1 / 2 |
| C2 | `pre_trust` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411266 | 5 / 2 / 2 |
| C2 | `local` | 1045 / 1042 / 925 | 25 / 8 / 9 | 0.410961 | 2 / -5 / -3 |
| C2 | `common` | 1042 / 1036 / 920 | 23 / 9 / 5 | 0.411204 | 5 / 1 / 2 |
| C2 | `reverse_trust` | 1044 / 1038 / 922 | 24 / 9 / 7 | 0.411164 | 3 / 0 / 0 |
| C2 | `swap_trust` | 1044 / 1036 / 922 | 23 / 8 / 6 | 0.411205 | 3 / 1 / 1 |
| C2 | `single_given` | 1042 / 1035 / 921 | 23 / 8 / 5 | 0.410552 | 5 / 2 / 2 |
| C2 | `full_given` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411224 | 5 / 2 / 2 |
| C2 | `single_common` | 1043 / 1038 / 922 | 22 / 7 / 5 | 0.410451 | 4 / 1 / 1 |
| C2 | `split_common` | 1042 / 1036 / 920 | 23 / 9 / 5 | 0.411200 | 5 / 1 / 2 |
| C2 | `full_common` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.411136 | 4 / 0 / 1 |
| C2 | `gained` | 1043 / 1038 / 922 | 25 / 9 / 7 | 0.411049 | 4 / -1 / 0 |
| C2 | `online` | 1045 / 1040 / 924 | 27 / 9 / 9 | 0.410880 | 2 / -3 / -2 |
| C2 | `low_common` | 1045 / 1040 / 924 | 27 / 9 / 9 | 0.410912 | 2 / -3 / -2 |
| C2 | `centered` | 1045 / 1041 / 924 | 26 / 9 / 9 | 0.410911 | 2 / -4 / -2 |
| C2 | `ordered` | 1045 / 1041 / 924 | 26 / 9 / 9 | 0.410917 | 2 / -4 / -2 |
| C2 | `residual` | 1045 / 1040 / 924 | 27 / 9 / 9 | 0.410915 | 2 / -3 / -2 |
| C2 | `before_fixed` | 1041 / 1036 / 920 | 32 / 13 / 9 | 0.412294 | 4 / 1 / 0 |
| C2 | `before_soft` | 1042 / 1037 / 921 | 30 / 12 / 9 | 0.411330 | 3 / 0 / -1 |
| C2 | `before_choice` | 1042 / 1036 / 921 | 30 / 12 / 9 | 0.409910 | 3 / 1 / -1 |
| C2 | `past_median` | 1042 / 1036 / 920 | 34 / 14 / 10 | 0.412361 | 3 / 2 / 0 |
| C2 | `past_quantile` | 1040 / 1036 / 919 | 33 / 14 / 9 | 0.412360 | 5 / 1 / 1 |
| C2 | `past_choice` | 1041 / 1035 / 920 | 30 / 12 / 8 | 0.409913 | 4 / 2 / 0 |
| C2 | `output_d` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411259 | 5 / 2 / 2 |
| C2 | `constant` | 1044 / 1038 / 922 | 24 / 9 / 7 | 0.411219 | 3 / 0 / 0 |
| C2 | `single_constant` | 1043 / 1037 / 921 | 24 / 8 / 5 | 0.410511 | 4 / 1 / 2 |
| C2 | `scaled` | 1042 / 1036 / 920 | 23 / 9 / 5 | 0.411200 | 5 / 1 / 2 |
| C2 | `single_scaled` | 1043 / 1036 / 921 | 24 / 8 / 5 | 0.410441 | 4 / 2 / 2 |
| C2 | `shadow` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411277 | 5 / 2 / 2 |
| C2 | `single_shadow` | 1043 / 1037 / 922 | 23 / 7 / 5 | 0.410489 | 4 / 1 / 1 |
| C2 | `immediate` | 1043 / 1035 / 921 | 23 / 8 / 5 | 0.411214 | 4 / 2 / 2 |
| C2 | `single_immediate` | 1043 / 1037 / 922 | 23 / 7 / 5 | 0.410439 | 4 / 1 / 1 |
| C2 | `recent` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411284 | 5 / 2 / 2 |
| C2 | `priority` | 1043 / 1035 / 921 | 23 / 8 / 5 | 0.411214 | 4 / 2 / 2 |
| C2 | `single_priority` | 1043 / 1037 / 922 | 23 / 7 / 5 | 0.410439 | 4 / 1 / 1 |
| C2 | `older` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411304 | 5 / 2 / 2 |
| C2 | `single_older` | 1043 / 1037 / 922 | 23 / 7 / 5 | 0.410503 | 4 / 1 / 1 |
| C2 | `mean_lag` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411277 | 5 / 2 / 2 |
| C2 | `single_mean_lag` | 1043 / 1037 / 922 | 23 / 7 / 5 | 0.410489 | 4 / 1 / 1 |
| C2 | `hold_lag` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411262 | 5 / 2 / 2 |
| C2 | `single_hold_lag` | 1043 / 1037 / 922 | 23 / 7 / 5 | 0.410479 | 4 / 1 / 1 |
| C2 | `independent_lag` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411277 | 5 / 2 / 2 |
| C2 | `single_independent_lag` | 1043 / 1037 / 922 | 23 / 7 / 5 | 0.410489 | 4 / 1 / 1 |
| C2 | `updated` | 1042 / 1035 / 920 | 24 / 9 / 5 | 0.411277 | 5 / 2 / 2 |
| C2 | `instant` | 1044 / 1037 / 922 | 24 / 9 / 7 | 0.411192 | 3 / 0 / 0 |
| C2 | `locked` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.411129 | 4 / 0 / 1 |
| C2 | `rho_only` | 1042 / 1036 / 920 | 23 / 9 / 5 | 0.411202 | 5 / 1 / 2 |
| C2 | `first_only` | 1042 / 1036 / 920 | 23 / 9 / 5 | 0.411179 | 5 / 1 / 2 |
| C2 | `no_first` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411169 | 4 / 1 / 1 |
| C2 | `inverse` | 1044 / 1037 / 921 | 21 / 8 / 5 | 0.411271 | 3 / 1 / 1 |
| C2 | `mixed_start` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411163 | 4 / 1 / 1 |
| C2 | `signed466` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.411157 | 4 / 0 / 1 |
| C2 | `free466` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.411148 | 4 / 0 / 1 |
| C2 | `trust466` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.411149 | 4 / 0 / 1 |
| C2 | `unweighted` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411063 | 4 / 1 / 1 |
| C2 | `current` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411061 | 4 / 1 / 1 |
| C2 | `expected` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411058 | 4 / 1 / 1 |
| C2 | `transfer` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411060 | 4 / 1 / 1 |
| C2 | `orthogonal` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411060 | 4 / 1 / 1 |
| C2 | `restricted` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411060 | 4 / 1 / 1 |
| C2 | `robust` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411060 | 4 / 1 / 1 |
| C2 | `parallel` | 1043 / 1036 / 921 | 24 / 9 / 6 | 0.411063 | 4 / 1 / 1 |
| C2 | `restore_b` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.411133 | 4 / 0 / 1 |
| C2 | `common_b` | 1042 / 1036 / 920 | 23 / 9 / 5 | 0.411255 | 5 / 1 / 2 |
| C2 | `triplet` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.411129 | 4 / 0 / 1 |
| C2 | `early_state` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.410783 | 4 / 0 / 1 |
| C2 | `early_weight` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.411117 | 4 / 0 / 1 |
| C2 | `early_alone` | 1044 / 1037 / 921 | 23 / 9 / 6 | 0.410887 | 3 / 1 / 1 |
| C2 | `early_opposite` | 1044 / 1038 / 922 | 22 / 8 / 6 | 0.410985 | 3 / 0 / 0 |
| C2 | `early_swap` | 1045 / 1033 / 919 | 21 / 9 / 4 | 0.412052 | 2 / 4 / 3 |
| C2 | `early_project` | 1044 / 1036 / 922 | 20 / 7 / 5 | 0.410480 | 3 / 1 / 1 |
| C2 | `early_once` | 1042 / 1036 / 920 | 23 / 9 / 5 | 0.411057 | 5 / 1 / 2 |
| C2 | `early_exact` | 1044 / 1037 / 922 | 23 / 7 / 5 | 0.410438 | 3 / 1 / 1 |
| C2 | `early_exact_head` | 1043 / 1038 / 922 | 22 / 7 / 5 | 0.410422 | 4 / 1 / 1 |
| C2 | `always468` | 1044 / 1036 / 922 | 20 / 7 / 5 | 0.410476 | 3 / 1 / 1 |
| C2 | `recent468` | 1045 / 1040 / 923 | 24 / 8 / 7 | 0.410995 | 2 / -2 / -1 |
| C2 | `opposite468` | 1044 / 1036 / 922 | 20 / 7 / 5 | 0.410588 | 3 / 1 / 1 |
| C2 | `score468` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.411012 | 4 / 0 / 1 |
| C2 | `half468` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.410770 | 4 / 0 / 1 |
| C2 | `anti468` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.410770 | 4 / 0 / 1 |
| C2 | `early` | 1043 / 1037 / 921 | 23 / 9 / 6 | 0.410770 | 4 / 0 / 1 |
| C2 | `stage_full` | 1042 / 1043 / 923 | 29 / 10 / 9 | 0.408164 | 4 / -4 / 0 |
| C2 | `stage_first` | 1043 / 1040 / 922 | 29 / 11 / 9 | 0.408911 | 3 / -3 / 1 |
| C2 | `stage_drop` | 1044 / 1041 / 923 | 29 / 10 / 9 | 0.409005 | 3 / -3 / 0 |
| C2 | `stage_inverse` | 1042 / 1036 / 918 | 31 / 13 / 7 | 0.410069 | 5 / 1 / 4 |
| C2 | `stage_wire` | 1046 / 1043 / 926 | 28 / 9 / 11 | 0.408207 | 1 / -5 / -3 |
| C2 | `phase112` | 1046 / 1040 / 923 | 11 / 5 / 4 | 0.408668 | 1 / -1 / -1 |
| C2 | `phase_a469` | 1046 / 1043 / 926 | 28 / 9 / 11 | 0.408156 | 1 / -5 / -3 |
| C2 | `fold469` | 1046 / 1043 / 926 | 28 / 9 / 11 | 0.408215 | 1 / -5 / -3 |
| C2 | `fold_first469` | 1043 / 1040 / 922 | 29 / 11 / 9 | 0.408918 | 3 / -3 / 1 |
| C2 | `fold_drop469` | 1045 / 1040 / 923 | 29 / 10 / 9 | 0.409020 | 2 / -2 / 0 |
| C2 | `fold_inverse469` | 1042 / 1035 / 918 | 32 / 13 / 7 | 0.410056 | 5 / 2 / 4 |
| C2 | `answer_mean469` | 1048 / 1042 / 927 | 18 / 5 / 8 | 0.407950 | -1 / -3 / -4 |
| C2 | `answer_odds469` | 1048 / 1043 / 927 | 20 / 6 / 9 | 0.408016 | -1 / -4 / -4 |
| C2 | `static469` | 1048 / 1042 / 927 | 18 / 5 / 8 | 0.408169 | -1 / -3 / -4 |
| C2 | `anti469` | 1047 / 1042 / 926 | 17 / 5 / 7 | 0.408213 | 0 / -3 / -3 |
| C2 | `remove469` | 1047 / 1042 / 926 | 16 / 5 / 7 | 0.408401 | 0 / -3 / -3 |
| C2 | `reflect469` | 1046 / 1040 / 923 | 14 / 6 / 5 | 0.408693 | 1 / -1 / -1 |
| C2 | `adaptive_full469` | 1049 / 1043 / 928 | 20 / 5 / 9 | 0.408104 | -2 / -4 / -5 |
| C2 | `stage` | 1049 / 1043 / 928 | 20 / 5 / 9 | 0.408135 | -2 / -4 / -5 |
| C2 | `switch_drop` | 1047 / 1042 / 926 | 16 / 5 / 7 | 0.408429 | 0 / -3 / -3 |
| C2 | `switch_inverse` | 1045 / 1042 / 924 | 16 / 6 / 6 | 0.408817 | 2 / -3 / -1 |
| C2 | `switch_erase` | 1048 / 1043 / 927 | 19 / 5 / 8 | 0.408127 | -1 / -4 / -4 |
| C2 | `switch_alternate` | 1047 / 1044 / 927 | 18 / 5 / 8 | 0.408449 | 0 / -5 / -4 |
| C2 | `persist_a470` | 1048 / 1043 / 927 | 19 / 5 / 8 | 0.408082 | -1 / -4 / -4 |
| C2 | `full_a470` | 1048 / 1043 / 927 | 19 / 5 / 8 | 0.408042 | -1 / -4 / -4 |
| C2 | `revisit_b470` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408016 | 0 / -4 / -3 |
| C2 | `reset_half470` | 1047 / 1042 / 926 | 17 / 5 / 7 | 0.408222 | 0 / -3 / -3 |
| C2 | `remove_b470` | 1047 / 1041 / 925 | 17 / 6 / 7 | 0.408464 | 0 / -2 / -2 |
| C2 | `reflect_b470` | 1046 / 1040 / 923 | 17 / 7 / 6 | 0.408951 | 0 / -1 / -1 |
| C2 | `compact_b470` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408023 | 0 / -4 / -3 |
| C2 | `full_b470` | 1048 / 1043 / 927 | 20 / 6 / 9 | 0.407976 | -1 / -4 / -4 |
| C2 | `pooled_c470` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408048 | 0 / -4 / -3 |
| C2 | `reverse_c470` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408091 | 0 / -4 / -3 |
| C2 | `flat_c470` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408059 | 0 / -4 / -3 |
| C2 | `retain_c470` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408065 | 0 / -4 / -3 |
| C2 | `remove_c470` | 1047 / 1041 / 925 | 17 / 6 / 7 | 0.408504 | 0 / -2 / -2 |
| C2 | `reflect_c470` | 1046 / 1041 / 924 | 16 / 6 / 6 | 0.409009 | 1 / -2 / -1 |
| C2 | `ordered470` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408077 | 0 / -4 / -3 |
| C2 | `dense470` | 1048 / 1043 / 927 | 20 / 6 / 9 | 0.408013 | -1 / -4 / -4 |
| C2 | `retain471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408049 | 0 / -4 / -3 |
| C2 | `remove471` | 1047 / 1041 / 925 | 17 / 6 / 7 | 0.408464 | 0 / -2 / -2 |
| C2 | `reflect471` | 1046 / 1041 / 924 | 16 / 6 / 6 | 0.408948 | 1 / -2 / -1 |
| C2 | `reverse471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408059 | 0 / -4 / -3 |
| C2 | `evidence471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408060 | 0 / -4 / -3 |
| C2 | `dense_a471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.407994 | 0 / -4 / -3 |
| C2 | `flat_b471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408056 | 0 / -4 / -3 |
| C2 | `opposite_b471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408056 | 0 / -4 / -3 |
| C2 | `null_b471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.407870 | 0 / -4 / -3 |
| C2 | `null_flat471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.407870 | 0 / -4 / -3 |
| C2 | `mean_b471` | 1046 / 1043 / 925 | 18 / 6 / 7 | 0.408082 | 1 / -4 / -2 |
| C2 | `mean_flat471` | 1046 / 1043 / 925 | 18 / 6 / 7 | 0.408081 | 1 / -4 / -2 |
| C2 | `invert_b471` | 1046 / 1043 / 925 | 18 / 6 / 7 | 0.408123 | 1 / -4 / -2 |
| C2 | `own_b471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408058 | 0 / -4 / -3 |
| C2 | `own_flat471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408058 | 0 / -4 / -3 |
| C2 | `own_null471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.407869 | 0 / -4 / -3 |
| C2 | `own_null_flat471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.407870 | 0 / -4 / -3 |
| C2 | `common_b471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408057 | 0 / -4 / -3 |
| C2 | `reverse_cell471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408064 | 0 / -4 / -3 |
| C2 | `all_cell471` | 1046 / 1043 / 925 | 20 / 7 / 8 | 0.408269 | 1 / -4 / -2 |
| C2 | `none_cell471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.407881 | 0 / -4 / -3 |
| C2 | `null_cell471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.407870 | 0 / -4 / -3 |
| C2 | `mean_cell471` | 1046 / 1043 / 925 | 18 / 6 / 7 | 0.408081 | 1 / -4 / -2 |
| C2 | `invert_cell471` | 1046 / 1043 / 925 | 18 / 6 / 7 | 0.408131 | 1 / -4 / -2 |
| C2 | `cells_c471` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408049 | 0 / -4 / -3 |
| C2 | `fixed472` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408001 | 0 / -4 / -3 |
| C2 | `reverse472` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.407992 | 0 / -4 / -3 |
| C2 | `always472` | 1046 / 1043 / 925 | 20 / 7 / 8 | 0.408318 | 1 / -4 / -2 |
| C2 | `ignore472` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.407870 | 0 / -4 / -3 |
| C2 | `mean472` | 1046 / 1043 / 925 | 18 / 6 / 7 | 0.408062 | 1 / -4 / -2 |
| C2 | `null472` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.407870 | 0 / -4 / -3 |
| C2 | `inverse472` | 1046 / 1043 / 925 | 18 / 6 / 7 | 0.408091 | 1 / -4 / -2 |
| C2 | `carry472` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408049 | 0 / -4 / -3 |
| C2 | `output472` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408057 | 0 / -4 / -3 |
| C2 | `forecast_a472` | 1047 / 1043 / 926 | 19 / 6 / 8 | 0.408011 | 0 / -4 / -3 |
| C2 | `remember_b472` | 1046 / 1039 / 922 | 12 / 6 / 4 | 0.408754 | 2 / 0 / 0 |
| C2 | `walk_b472` | 1047 / 1037 / 922 | 5 / 3 / 1 | 0.410409 | 1 / 2 / 1 |
| C2 | `locked_b472` | 1047 / 1040 / 924 | 5 / 2 / 2 | 0.408943 | 1 / -1 / -1 |
| C2 | `equal_b472` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409321 | 0 / 1 / 0 |
| C2 | `opposite_b472` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409316 | 0 / 0 / 0 |
| C2 | `scrub_b472` | 1049 / 1040 / 925 | 2 / 0 / 1 | 0.409326 | 0 / -1 / -1 |
| C2 | `uniform_b472` | 1048 / 1040 / 925 | 4 / 1 / 2 | 0.408840 | 0 / -1 / -2 |
| C2 | `out_b472` | 1047 / 1040 / 924 | 5 / 2 / 2 | 0.408919 | 1 / -1 / -1 |
| C2 | `phase_b472` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409132 | 0 / 0 / -1 |
| C2 | `fixed_c472` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409321 | 0 / 1 / 0 |
| C2 | `reverse_c472` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409321 | 0 / 1 / 0 |
| C2 | `remember_c472` | 1046 / 1039 / 922 | 12 / 6 / 4 | 0.408754 | 2 / 0 / 0 |
| C2 | `walk_c472` | 1047 / 1037 / 922 | 5 / 3 / 1 | 0.410409 | 1 / 2 / 1 |
| C2 | `scrub_c472` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409290 | 0 / 0 / 0 |
| C2 | `uniform_c472` | 1048 / 1040 / 925 | 4 / 1 / 2 | 0.408876 | 0 / -1 / -2 |
| C2 | `terminal_c472` | 1048 / 1040 / 925 | 9 / 3 / 4 | 0.408491 | 0 / -1 / -2 |
| C2 | `out_c472` | 1047 / 1040 / 924 | 5 / 2 / 2 | 0.408871 | 1 / -1 / -1 |
| C2 | `merge472` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409334 | 0 / 1 / 0 |
| C2 | `fixed_a473` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409326 | 0 / 1 / 0 |
| C2 | `reverse_a473` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409326 | 0 / 1 / 0 |
| C2 | `remember_a473` | 1046 / 1039 / 922 | 12 / 6 / 4 | 0.408854 | 2 / 0 / 0 |
| C2 | `walk_a473` | 1047 / 1037 / 922 | 5 / 3 / 1 | 0.410409 | 1 / 2 / 1 |
| C2 | `static_a473` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409290 | 0 / 0 / 0 |
| C2 | `terminal_a473` | 1048 / 1040 / 925 | 9 / 3 / 4 | 0.408494 | 0 / -1 / -2 |
| C2 | `output_a473` | 1047 / 1040 / 924 | 5 / 2 / 2 | 0.408920 | 1 / -1 / -1 |
| C2 | `conditional473` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `frozen_b473` | 1055 / 1033 / 921 | 66 / 28 / 25 | 0.417795 | -10 / 2 / -1 |
| C2 | `reverse_b473` | 1054 / 1029 / 916 | 70 / 32 / 24 | 0.419961 | -9 / 4 / 2 |
| C2 | `recent_b473` | 1055 / 1034 / 922 | 65 / 27 / 25 | 0.416922 | -10 / 1 / -2 |
| C2 | `permuted_b473` | 1043 / 1013 / 906 | 60 / 32 / 14 | 0.425172 | 2 / 21 / 12 |
| C2 | `static_b473` | 1053 / 1038 / 921 | 67 / 29 / 26 | 0.417612 | -8 / -3 / -1 |
| C2 | `output_b473` | 1055 / 1034 / 922 | 65 / 27 / 25 | 0.417239 | -10 / 1 / -2 |
| C2 | `edge473` | 1056 / 1032 / 923 | 60 / 25 / 24 | 0.413751 | -10 / 3 / -3 |
| C2 | `frozen_c473` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `negative_c473` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409412 | 0 / 1 / 0 |
| C2 | `last_c473` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409335 | 0 / 1 / 0 |
| C2 | `scramble_c473` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409300 | 0 / 1 / 0 |
| C2 | `swap_c473` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.409274 | 1 / 1 / 1 |
| C2 | `mean_c473` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409365 | 0 / 1 / 0 |
| C2 | `output_c473` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409346 | 0 / 1 / 0 |
| C2 | `shared_c473` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.409579 | 1 / 1 / 1 |
| C2 | `transfer473` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409296 | 0 / 1 / 0 |
| C2 | `zero_a474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `reverse_a474` | 1045 / 1034 / 920 | 11 / 5 / 1 | 0.410538 | 1 / 2 / 1 |
| C2 | `no_check_a474` | 1037 / 1029 / 910 | 38 / 23 / 9 | 0.422754 | 7 / 7 / 9 |
| C2 | `erase_a474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `start_a474` | 1040 / 1028 / 911 | 38 / 21 / 8 | 0.419587 | 4 / 6 / 7 |
| C2 | `static_a474` | 1045 / 1036 / 919 | 23 / 11 / 6 | 0.413068 | 1 / 0 / 1 |
| C2 | `output_a474` | 1036 / 1027 / 907 | 40 / 25 / 8 | 0.423040 | 7 / 9 / 11 |
| C2 | `past474` | 1037 / 1029 / 910 | 38 / 23 / 9 | 0.422863 | 7 / 7 / 9 |
| C2 | `zero_b474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `reverse_b474` | 1047 / 1037 / 922 | 3 / 2 / 0 | 0.409180 | 1 / 2 / 1 |
| C2 | `no_check_b474` | 1045 / 1035 / 920 | 8 / 5 / 1 | 0.410237 | 2 / 3 / 2 |
| C2 | `erase_b474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `start_b474` | 1047 / 1039 / 922 | 9 / 4 / 2 | 0.408863 | 1 / 0 / 1 |
| C2 | `unlimited_b474` | 1048 / 1037 / 922 | 10 / 4 / 2 | 0.409640 | -1 / 1 / 0 |
| C2 | `output_b474` | 1044 / 1034 / 918 | 8 / 6 / 0 | 0.410172 | 3 / 4 / 4 |
| C2 | `record0_b474` | 1047 / 1037 / 922 | 6 / 3 / 1 | 0.409687 | 0 / 2 / 0 |
| C2 | `record1_b474` | 1045 / 1035 / 920 | 8 / 5 / 1 | 0.410112 | 2 / 3 / 2 |
| C2 | `record2_b474` | 1048 / 1038 / 923 | 5 / 2 / 1 | 0.409832 | 0 / 1 / 0 |
| C2 | `record3_b474` | 1046 / 1036 / 921 | 7 / 4 / 1 | 0.410043 | 1 / 1 / 1 |
| C2 | `single474` | 1045 / 1035 / 920 | 8 / 5 / 1 | 0.410236 | 2 / 3 / 2 |
| C2 | `still_c474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `inverse_c474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `erase_c474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `start_c474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `no_check_c474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `short_c474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `phase_c474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `output_c474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `initial_c474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `shared_c474` | 1045 / 1038 / 920 | 7 / 5 / 1 | 0.409904 | 3 / 1 / 3 |
| C2 | `speed474` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `zero_a475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `reverse_a475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `rotate_a475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `cut_a475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `output_a475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `refit_a475` | 1047 / 1037 / 921 | 5 / 3 / 0 | 0.409105 | 1 / 1 / 2 |
| C2 | `one475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `zero_b475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `reverse_b475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409656 | 0 / 1 / 0 |
| C2 | `rotate_b475` | 1049 / 1038 / 924 | 3 / 1 / 1 | 0.409253 | -1 / 1 / -1 |
| C2 | `cut_b475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409226 | 0 / 1 / 0 |
| C2 | `output_b475` | 1047 / 1037 / 922 | 3 / 2 / 0 | 0.409175 | 1 / 2 / 1 |
| C2 | `refit_b475` | 1048 / 1039 / 923 | 2 / 1 / 0 | 0.409312 | 0 / 0 / 0 |
| C2 | `fixed_b475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409274 | 0 / 1 / 0 |
| C2 | `locked_b475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409310 | 0 / 1 / 0 |
| C2 | `plane475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409103 | 0 / 1 / 0 |
| C2 | `zero_c475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `reverse_c475` | 1048 / 1038 / 923 | 6 / 3 / 2 | 0.410179 | 0 / 1 / 0 |
| C2 | `rotate_c475` | 1046 / 1036 / 921 | 4 / 3 / 0 | 0.409935 | 2 / 3 / 2 |
| C2 | `cut_c475` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409189 | 0 / 1 / 0 |
| C2 | `output_c475` | 1049 / 1040 / 925 | 4 / 1 / 2 | 0.408867 | -1 / -1 / -2 |
| C2 | `refit_c475` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409178 | 0 / 0 / -1 |
| C2 | `plain_c475` | 1046 / 1038 / 922 | 5 / 3 / 1 | 0.410718 | 2 / 1 / 1 |
| C2 | `learn_c475` | 1047 / 1038 / 923 | 3 / 1 / 0 | 0.409122 | 1 / 1 / 0 |
| C2 | `euclid_c475` | 1048 / 1039 / 924 | 4 / 1 / 1 | 0.408778 | 0 / 0 / -1 |
| C2 | `local475` | 1048 / 1038 / 923 | 5 / 2 / 1 | 0.409005 | 0 / 1 / 0 |
| C2 | `skip_a475` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `n_a476` | 1046 / 1035 / 918 | 7 / 6 / 0 | 0.412077 | 1 / 3 / 4 |
| C2 | `h_a476` | 1045 / 1034 / 920 | 7 / 5 / 1 | 0.411243 | 1 / 3 / 1 |
| C2 | `uniform_a476` | 1049 / 1037 / 923 | 3 / 1 / 0 | 0.410216 | -1 / 2 / 0 |
| C2 | `nov_a476` | 1046 / 1035 / 919 | 6 / 5 / 0 | 0.411066 | 1 / 4 / 3 |
| C2 | `non_a476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409366 | 0 / 1 / 0 |
| C2 | `noh_a476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409369 | 0 / 1 / 0 |
| C2 | `reverse_a476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409399 | 0 / 1 / 0 |
| C2 | `cut_a476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `late_a476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409399 | 0 / 1 / 0 |
| C2 | `output_a476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409413 | 0 / 1 / 0 |
| C2 | `update_a476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409396 | 0 / 1 / 0 |
| C2 | `refit_a476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409831 | 0 / 1 / 0 |
| C2 | `fork476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409393 | 0 / 1 / 0 |
| C2 | `n_b476` | 1046 / 1035 / 918 | 7 / 6 / 0 | 0.412077 | 1 / 3 / 4 |
| C2 | `h_b476` | 1045 / 1034 / 920 | 7 / 5 / 1 | 0.411243 | 1 / 3 / 1 |
| C2 | `uniform_b476` | 1049 / 1037 / 923 | 3 / 1 / 0 | 0.410216 | -1 / 2 / 0 |
| C2 | `nov_b476` | 1046 / 1035 / 919 | 6 / 5 / 0 | 0.411087 | 1 / 4 / 3 |
| C2 | `non_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409362 | 0 / 1 / 0 |
| C2 | `noh_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409365 | 0 / 1 / 0 |
| C2 | `reverse_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409386 | 0 / 1 / 0 |
| C2 | `cut_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `late_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409391 | 0 / 1 / 0 |
| C2 | `output_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409403 | 0 / 1 / 0 |
| C2 | `update_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409388 | 0 / 1 / 0 |
| C2 | `refit_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409553 | 0 / 1 / 0 |
| C2 | `d_b476` | 1043 / 1032 / 916 | 9 / 8 / 0 | 0.412722 | 3 / 5 / 5 |
| C2 | `four_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409404 | 0 / 1 / 0 |
| C2 | `minus_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409386 | 0 / 1 / 0 |
| C2 | `additive_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409386 | 0 / 1 / 0 |
| C2 | `learn_b476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409386 | 0 / 1 / 0 |
| C2 | `quad476` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409386 | 0 / 1 / 0 |
| C2 | `n_c476` | 1046 / 1035 / 918 | 7 / 6 / 0 | 0.412077 | 1 / 3 / 4 |
| C2 | `h_c476` | 1045 / 1034 / 920 | 7 / 5 / 1 | 0.411243 | 1 / 3 / 1 |
| C2 | `swap_c476` | 1045 / 1034 / 918 | 10 / 7 / 1 | 0.411142 | 2 / 5 / 4 |
| C2 | `noverify_c476` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.409417 | 0 / 1 / 0 |
| C2 | `noobs_c476` | 1047 / 1039 / 922 | 2 / 2 / 0 | 0.409829 | 0 / 0 / 0 |
| C2 | `reverse_c476` | 1044 / 1030 / 916 | 11 / 8 / 0 | 0.412119 | 2 / 7 / 5 |
| C2 | `cut_c476` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.410016 | 1 / 1 / 1 |
| C2 | `held_c476` | 1046 / 1038 / 921 | 8 / 5 / 2 | 0.410685 | 1 / 1 / 1 |
| C2 | `raw_c476` | 1046 / 1037 / 919 | 5 / 5 / 0 | 0.410571 | 1 / 2 / 3 |
| C2 | `fitnoverify_c476` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.409445 | 0 / 1 / 0 |
| C2 | `fitnoobs_c476` | 1047 / 1038 / 921 | 3 / 3 / 0 | 0.409890 | 0 / 1 / 1 |
| C2 | `fitheld_c476` | 1047 / 1038 / 922 | 5 / 3 / 1 | 0.409264 | 1 / 1 / 1 |
| C2 | `fitraw_c476` | 1046 / 1037 / 919 | 5 / 5 / 0 | 0.410411 | 1 / 2 / 3 |
| C2 | `signed476` | 1046 / 1038 / 921 | 4 / 3 / 0 | 0.410129 | 1 / 1 / 1 |
| C2 | `held_a477` | 1046 / 1037 / 921 | 9 / 5 / 2 | 0.412304 | 0 / 1 / 0 |
| C2 | `omit_a477` | 1046 / 1038 / 921 | 7 / 4 / 1 | 0.411337 | 0 / 1 / 0 |
| C2 | `prior_a477` | 1044 / 1037 / 919 | 6 / 5 / 0 | 0.411389 | 2 / 2 / 2 |
| C2 | `only_a477` | 1047 / 1037 / 921 | 4 / 3 / 0 | 0.411164 | 1 / 2 / 1 |
| C2 | `roll_a477` | 1046 / 1038 / 921 | 7 / 4 / 1 | 0.411600 | 0 / 1 / 0 |
| C2 | `double_a477` | 1047 / 1037 / 921 | 4 / 3 / 0 | 0.410295 | 1 / 2 / 1 |
| C2 | `reverse_a477` | 1045 / 1035 / 920 | 7 / 5 / 1 | 0.412297 | 1 / 2 / 1 |
| C2 | `cut_a477` | 1047 / 1037 / 921 | 5 / 3 / 0 | 0.410329 | 0 / 2 / 1 |
| C2 | `zero_a477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitheld_a477` | 1045 / 1038 / 922 | 7 / 4 / 2 | 0.410003 | 2 / 0 / 0 |
| C2 | `fitomit_a477` | 1046 / 1038 / 921 | 7 / 4 / 1 | 0.411518 | 0 / 1 / 0 |
| C2 | `fitprior_a477` | 1047 / 1039 / 922 | 6 / 4 / 2 | 0.410414 | -1 / 0 / -1 |
| C2 | `fitonly_a477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.408903 | 0 / 1 / 0 |
| C2 | `source477` | 1046 / 1038 / 921 | 7 / 4 / 1 | 0.411421 | 0 / 1 / 0 |
| C2 | `held_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409343 | 0 / 1 / 0 |
| C2 | `free_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409341 | 0 / 1 / 0 |
| C2 | `prior_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fixed_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409338 | 0 / 1 / 0 |
| C2 | `roll_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `mass_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `reverse_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409341 | 0 / 1 / 0 |
| C2 | `cut_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `zero_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitheld_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409327 | 0 / 1 / 0 |
| C2 | `fitfree_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitprior_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitfixed_b477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409338 | 0 / 1 / 0 |
| C2 | `bind477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409338 | 0 / 1 / 0 |
| C2 | `held_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409313 | 0 / 1 / 0 |
| C2 | `shared_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409389 | 0 / 1 / 0 |
| C2 | `prior_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409330 | 0 / 1 / 0 |
| C2 | `noverify_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409359 | 0 / 1 / 0 |
| C2 | `both_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409334 | 0 / 1 / 0 |
| C2 | `roll_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409432 | 0 / 1 / 0 |
| C2 | `reverse_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `cut_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409328 | 0 / 1 / 0 |
| C2 | `zero_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitheld_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409319 | 0 / 1 / 0 |
| C2 | `fitshared_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409404 | 0 / 1 / 0 |
| C2 | `fitprior_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitnoverify_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409357 | 0 / 1 / 0 |
| C2 | `fitboth_c477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `latent477` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409353 | 0 / 1 / 0 |
| C2 | `held_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `open_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `shared_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `last_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `freeze_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `reverse_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `roll_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `noverify_a478` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `zero_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitopen_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitlast_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitshared_a478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `coupled478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `held_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `open_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `shared_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `last_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `freeze_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `reverse_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `roll_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `noverify_b478` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `zero_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitopen_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitlast_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitshared_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `plain_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `scaled_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fixed_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409350 | 0 / 1 / 0 |
| C2 | `fitplain_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitscaled_b478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `contrast478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `held_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409311 | 0 / 1 / 0 |
| C2 | `open_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409314 | 0 / 1 / 0 |
| C2 | `shared_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409409 | 0 / 1 / 0 |
| C2 | `last_c478` | 1047 / 1037 / 922 | 3 / 2 / 0 | 0.409425 | 1 / 2 / 1 |
| C2 | `freeze_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409332 | 0 / 1 / 0 |
| C2 | `reverse_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409323 | 0 / 1 / 0 |
| C2 | `roll_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409452 | 0 / 1 / 0 |
| C2 | `noverify_c478` | 1047 / 1032 / 916 | 25 / 13 / 5 | 0.416450 | -1 / 3 / 5 |
| C2 | `cut_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409389 | 0 / 1 / 0 |
| C2 | `zero_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitopen_c478` | 1048 / 1038 / 924 | 4 / 1 / 1 | 0.409474 | 0 / 1 / -1 |
| C2 | `fitlast_c478` | 1047 / 1037 / 922 | 3 / 2 / 0 | 0.409455 | 1 / 2 / 1 |
| C2 | `fitshared_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409608 | 0 / 1 / 0 |
| C2 | `center_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409335 | 0 / 1 / 0 |
| C2 | `tied_c478` | 1047 / 1037 / 922 | 3 / 2 / 0 | 0.409433 | 1 / 2 / 1 |
| C2 | `swap_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409341 | 0 / 1 / 0 |
| C2 | `fitcenter_c478` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fittied_c478` | 1047 / 1037 / 922 | 3 / 2 / 0 | 0.409442 | 1 / 2 / 1 |
| C2 | `split478` | 1047 / 1037 / 922 | 3 / 2 / 0 | 0.409426 | 1 / 2 / 1 |
| C2 | `held_a479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409307 | 0 / 1 / 0 |
| C2 | `open_a479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409307 | 0 / 1 / 0 |
| C2 | `shared_a479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409258 | 0 / 1 / 0 |
| C2 | `last_a479` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409272 | 0 / 0 / -1 |
| C2 | `freeze_a479` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409243 | 0 / 0 / -1 |
| C2 | `reverse_a479` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.409422 | 1 / 1 / 1 |
| C2 | `roll_a479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409326 | 0 / 1 / 0 |
| C2 | `noverify_a479` | 1048 / 1035 / 918 | 25 / 12 / 6 | 0.416301 | -2 / 1 / 3 |
| C2 | `cut_a479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409345 | 0 / 1 / 0 |
| C2 | `zero_a479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_a479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409317 | 0 / 1 / 0 |
| C2 | `wide_a479` | 1048 / 1040 / 925 | 4 / 1 / 2 | 0.409227 | 0 / -1 / -2 |
| C2 | `trust_a479` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409286 | 0 / 0 / -1 |
| C2 | `fitopen_a479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409285 | 0 / 1 / 0 |
| C2 | `fitlast_a479` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409237 | 0 / 0 / -1 |
| C2 | `fitshared_a479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409321 | 0 / 1 / 0 |
| C2 | `fitwide_a479` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409373 | 0 / 0 / -1 |
| C2 | `fittrust_a479` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409278 | 0 / 0 / -1 |
| C2 | `motion479` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409283 | 0 / 0 / -1 |
| C2 | `held_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `open_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `shared_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `last_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `freeze_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `reverse_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `roll_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `noverify_b479` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `zero_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `wide_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `trust_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitopen_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409283 | 0 / 1 / 0 |
| C2 | `fitlast_b479` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409237 | 0 / 0 / -1 |
| C2 | `fitshared_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitwide_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fittrust_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `bare_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `duration_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitbare_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitduration_b479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `compact479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `held_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409338 | 0 / 1 / 0 |
| C2 | `open_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409338 | 0 / 1 / 0 |
| C2 | `shared_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409333 | 0 / 1 / 0 |
| C2 | `last_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409334 | 0 / 1 / 0 |
| C2 | `freeze_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409338 | 0 / 1 / 0 |
| C2 | `reverse_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409346 | 0 / 1 / 0 |
| C2 | `roll_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409337 | 0 / 1 / 0 |
| C2 | `noverify_c479` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416385 | -2 / 2 / 4 |
| C2 | `cut_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `zero_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409334 | 0 / 1 / 0 |
| C2 | `wide_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409312 | 0 / 1 / 0 |
| C2 | `trust_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409333 | 0 / 1 / 0 |
| C2 | `fitopen_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409263 | 0 / 1 / 0 |
| C2 | `fitlast_c479` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.409270 | 0 / 0 / -1 |
| C2 | `fitshared_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitwide_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409258 | 0 / 1 / 0 |
| C2 | `fittrust_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409316 | 0 / 1 / 0 |
| C2 | `source_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409333 | 0 / 1 / 0 |
| C2 | `unlink_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409332 | 0 / 1 / 0 |
| C2 | `prior_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409333 | 0 / 1 / 0 |
| C2 | `fitunlink_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitprior_c479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `arrival479` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409332 | 0 / 1 / 0 |
| C2 | `held_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `open_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `half_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `swap_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `recent_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `own_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `shared_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `last_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `freeze_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `reverse_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `roll_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `noverify_a480` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416393 | -2 / 2 / 4 |
| C2 | `cut_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `zero_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitopen_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409270 | 0 / 1 / 0 |
| C2 | `fithalf_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitswap_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitrecent_a480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `sharing480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `held_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `open_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `half_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `swap_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `recent_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `own_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `shared_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `last_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `freeze_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `reverse_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `roll_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `noverify_b480` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416393 | -2 / 2 / 4 |
| C2 | `cut_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `zero_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitopen_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409270 | 0 / 1 / 0 |
| C2 | `fithalf_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitswap_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `fitrecent_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `pool_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `rotate_b480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `separate480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `held_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `open_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `half_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `swap_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `recent_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `own_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `shared_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `last_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `freeze_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `reverse_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `roll_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `noverify_c480` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `zero_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitopen_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fithalf_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitswap_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitrecent_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitneutral_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `aligned_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `neutral_c480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `opposed480` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `held_a481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409154 | 0 / 1 / 0 |
| C2 | `open_a481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409154 | 0 / 1 / 0 |
| C2 | `static_a481` | 1047 / 1040 / 924 | 12 / 5 / 5 | 0.409522 | 0 / -1 / -2 |
| C2 | `blind_a481` | 1048 / 1039 / 924 | 6 / 2 / 2 | 0.409158 | -1 / 0 / -2 |
| C2 | `flip_a481` | 1046 / 1035 / 919 | 6 / 5 / 0 | 0.411975 | 1 / 3 / 2 |
| C2 | `reverse_a481` | 1045 / 1035 / 918 | 7 / 6 / 0 | 0.412203 | 2 / 3 / 3 |
| C2 | `roll_a481` | 1048 / 1039 / 922 | 15 / 7 / 5 | 0.410888 | -1 / -2 / -1 |
| C2 | `noverify_a481` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_a481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409271 | 0 / 1 / 0 |
| C2 | `zero_a481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_a481` | 1048 / 1039 / 924 | 6 / 2 / 2 | 0.409188 | -1 / 0 / -2 |
| C2 | `skipfirst_a481` | 1048 / 1039 / 924 | 6 / 2 / 2 | 0.409167 | -1 / 0 / -2 |
| C2 | `pulse_a481` | 1047 / 1038 / 923 | 3 / 1 / 0 | 0.409146 | 1 / 1 / 0 |
| C2 | `fitopen_a481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409170 | 0 / 1 / 0 |
| C2 | `fitstatic_a481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409290 | 0 / 1 / 0 |
| C2 | `fitblind_a481` | 1048 / 1039 / 924 | 8 / 3 / 3 | 0.409161 | -1 / 0 / -2 |
| C2 | `provenance481` | 1048 / 1039 / 924 | 8 / 3 / 3 | 0.409226 | -1 / 0 / -2 |
| C2 | `held_b481` | 1047 / 1038 / 923 | 3 / 1 / 0 | 0.409084 | 1 / 1 / 0 |
| C2 | `open_b481` | 1047 / 1038 / 923 | 3 / 1 / 0 | 0.409078 | 1 / 1 / 0 |
| C2 | `static_b481` | 1045 / 1041 / 922 | 11 / 6 / 4 | 0.409692 | 1 / -2 / -1 |
| C2 | `blind_b481` | 1047 / 1040 / 924 | 7 / 3 / 3 | 0.409071 | 0 / -1 / -2 |
| C2 | `flip_b481` | 1045 / 1035 / 918 | 7 / 6 / 0 | 0.412321 | 2 / 3 / 3 |
| C2 | `reverse_b481` | 1044 / 1034 / 917 | 8 / 7 / 0 | 0.412565 | 3 / 4 / 4 |
| C2 | `roll_b481` | 1048 / 1042 / 923 | 14 / 6 / 5 | 0.411638 | 0 / -4 / -1 |
| C2 | `noverify_b481` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_b481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409257 | 0 / 1 / 0 |
| C2 | `zero_b481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_b481` | 1046 / 1039 / 923 | 6 / 3 / 2 | 0.409149 | 1 / 0 / -1 |
| C2 | `skipfirst_b481` | 1046 / 1039 / 923 | 6 / 3 / 2 | 0.409125 | 1 / 0 / -1 |
| C2 | `pulse_b481` | 1047 / 1038 / 923 | 3 / 1 / 0 | 0.409070 | 1 / 1 / 0 |
| C2 | `fitopen_b481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409080 | 0 / 1 / 0 |
| C2 | `fitstatic_b481` | 1047 / 1040 / 924 | 5 / 2 / 2 | 0.409202 | 0 / -1 / -2 |
| C2 | `fitblind_b481` | 1047 / 1040 / 924 | 7 / 3 / 3 | 0.409094 | 0 / -1 / -2 |
| C2 | `detail481` | 1047 / 1040 / 924 | 7 / 3 / 3 | 0.409148 | 0 / -1 / -2 |
| C2 | `held_c481` | 1047 / 1038 / 923 | 3 / 1 / 0 | 0.409045 | 1 / 1 / 0 |
| C2 | `open_c481` | 1047 / 1038 / 923 | 3 / 1 / 0 | 0.409033 | 1 / 1 / 0 |
| C2 | `static_c481` | 1049 / 1041 / 925 | 5 / 2 / 3 | 0.407472 | -2 / -2 / -3 |
| C2 | `blind_c481` | 1046 / 1041 / 923 | 6 / 3 / 2 | 0.408758 | 1 / -2 / -1 |
| C2 | `flip_c481` | 1044 / 1034 / 917 | 8 / 7 / 0 | 0.413016 | 3 / 4 / 4 |
| C2 | `reverse_c481` | 1044 / 1034 / 917 | 8 / 7 / 0 | 0.413053 | 3 / 4 / 4 |
| C2 | `roll_c481` | 1044 / 1033 / 919 | 11 / 7 / 2 | 0.415358 | 2 / 4 / 2 |
| C2 | `noverify_c481` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_c481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409265 | 0 / 1 / 0 |
| C2 | `zero_c481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_c481` | 1045 / 1039 / 922 | 5 / 3 / 1 | 0.408886 | 2 / 0 / 0 |
| C2 | `skipfirst_c481` | 1045 / 1039 / 922 | 5 / 3 / 1 | 0.408864 | 2 / 0 / 0 |
| C2 | `pulse_c481` | 1047 / 1038 / 923 | 3 / 1 / 0 | 0.409033 | 1 / 1 / 0 |
| C2 | `nodir_c481` | 1047 / 1040 / 924 | 7 / 3 / 3 | 0.408877 | 0 / -1 / -2 |
| C2 | `fitopen_c481` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409091 | 0 / 1 / 0 |
| C2 | `fitstatic_c481` | 1047 / 1041 / 925 | 8 / 3 / 4 | 0.408474 | 0 / -2 / -3 |
| C2 | `fitblind_c481` | 1047 / 1040 / 924 | 7 / 3 / 3 | 0.408890 | 0 / -1 / -2 |
| C2 | `fitnodir_c481` | 1047 / 1040 / 924 | 7 / 3 / 3 | 0.408883 | 0 / -1 / -2 |
| C2 | `selective481` | 1047 / 1040 / 924 | 7 / 3 / 3 | 0.408869 | 0 / -1 / -2 |
| C2 | `held_a482` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409053 | 0 / 1 / 0 |
| C2 | `open_a482` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409034 | 0 / 1 / 0 |
| C2 | `static_a482` | 1050 / 1043 / 927 | 5 / 1 / 4 | 0.407197 | -2 / -4 / -4 |
| C2 | `blind_a482` | 1046 / 1039 / 923 | 5 / 2 / 1 | 0.408505 | 1 / 0 / -1 |
| C2 | `flip_a482` | 1044 / 1034 / 917 | 8 / 7 / 0 | 0.413101 | 3 / 4 / 4 |
| C2 | `reverse_a482` | 1044 / 1034 / 917 | 8 / 7 / 0 | 0.413112 | 3 / 4 / 4 |
| C2 | `roll_a482` | 1046 / 1036 / 922 | 11 / 5 / 3 | 0.414439 | 2 / 2 / 0 |
| C2 | `noverify_a482` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_a482` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409269 | 0 / 1 / 0 |
| C2 | `zero_a482` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_a482` | 1046 / 1040 / 923 | 4 / 2 / 1 | 0.408760 | 1 / -1 / -1 |
| C2 | `skipfirst_a482` | 1046 / 1040 / 923 | 4 / 2 / 1 | 0.408758 | 1 / -1 / -1 |
| C2 | `pulse_a482` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409016 | 0 / 1 / 0 |
| C2 | `nodir_a482` | 1046 / 1041 / 923 | 6 / 3 / 2 | 0.408822 | 1 / -2 / -1 |
| C2 | `plain_a482` | 1047 / 1039 / 923 | 8 / 4 / 3 | 0.409709 | 0 / -1 / -1 |
| C2 | `common_a482` | 1047 / 1039 / 923 | 8 / 4 / 3 | 0.409733 | 0 / -1 / -1 |
| C2 | `against_a482` | 1047 / 1039 / 923 | 8 / 4 / 3 | 0.409497 | 0 / -1 / -1 |
| C2 | `offset_a482` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.409095 | 0 / 1 / 0 |
| C2 | `fitopen_a482` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409060 | 0 / 1 / 0 |
| C2 | `fitstatic_a482` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.407754 | 0 / 0 / -1 |
| C2 | `fitblind_a482` | 1047 / 1041 / 924 | 5 / 2 / 2 | 0.408700 | 0 / -2 / -2 |
| C2 | `fitnodir_a482` | 1046 / 1041 / 923 | 6 / 3 / 2 | 0.408790 | 1 / -2 / -1 |
| C2 | `fitcommon_a482` | 1047 / 1039 / 923 | 8 / 4 / 3 | 0.409353 | 0 / -1 / -1 |
| C2 | `spread482` | 1047 / 1041 / 924 | 5 / 2 / 2 | 0.408737 | 0 / -2 / -2 |
| C2 | `held_b482` | 1048 / 1039 / 924 | 2 / 0 / 0 | 0.409028 | 0 / 0 / 0 |
| C2 | `open_b482` | 1048 / 1040 / 924 | 1 / 0 / 0 | 0.409066 | 0 / 0 / 0 |
| C2 | `static_b482` | 1049 / 1032 / 921 | 16 / 7 / 4 | 0.408332 | -1 / 4 / 1 |
| C2 | `blind_b482` | 1047 / 1039 / 923 | 4 / 2 / 1 | 0.408377 | 0 / 0 / -1 |
| C2 | `flip_b482` | 1045 / 1036 / 919 | 8 / 6 / 1 | 0.411609 | 2 / 2 / 2 |
| C2 | `reverse_b482` | 1047 / 1037 / 921 | 4 / 3 / 0 | 0.411825 | 1 / 2 / 1 |
| C2 | `roll_b482` | 1042 / 1037 / 919 | 21 / 10 / 5 | 0.414284 | 3 / 0 / 3 |
| C2 | `noverify_b482` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_b482` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409115 | 0 / 1 / 0 |
| C2 | `zero_b482` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_b482` | 1047 / 1040 / 923 | 3 / 2 / 1 | 0.408550 | 0 / -1 / -1 |
| C2 | `skipfirst_b482` | 1047 / 1041 / 924 | 3 / 1 / 1 | 0.408793 | 1 / -1 / -1 |
| C2 | `pulse_b482` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.408821 | 0 / 1 / 0 |
| C2 | `nodir_b482` | 1046 / 1039 / 923 | 5 / 2 / 1 | 0.408551 | 1 / 0 / -1 |
| C2 | `plain_b482` | 1047 / 1040 / 924 | 7 / 3 / 3 | 0.408940 | 0 / -1 / -2 |
| C2 | `common_b482` | 1047 / 1039 / 923 | 8 / 4 / 3 | 0.409305 | 0 / -1 / -1 |
| C2 | `against_b482` | 1046 / 1039 / 923 | 5 / 2 / 1 | 0.409155 | 1 / 0 / -1 |
| C2 | `offset_b482` | 1048 / 1041 / 925 | 4 / 1 / 2 | 0.408957 | 0 / -2 / -1 |
| C2 | `opposite_b482` | 1046 / 1040 / 923 | 4 / 2 / 1 | 0.409001 | 1 / -1 / -1 |
| C2 | `rawrank_b482` | 1047 / 1041 / 924 | 5 / 2 / 2 | 0.408396 | 0 / -2 / -2 |
| C2 | `fitopen_b482` | 1047 / 1039 / 923 | 2 / 1 / 0 | 0.409240 | 1 / 0 / 0 |
| C2 | `fitstatic_b482` | 1049 / 1034 / 922 | 12 / 5 / 3 | 0.408085 | -1 / 3 / 0 |
| C2 | `fitblind_b482` | 1047 / 1041 / 924 | 5 / 2 / 2 | 0.408700 | 0 / -2 / -2 |
| C2 | `fitnodir_b482` | 1046 / 1041 / 923 | 6 / 3 / 2 | 0.408790 | 1 / -2 / -1 |
| C2 | `fitcommon_b482` | 1047 / 1039 / 923 | 8 / 4 / 3 | 0.409299 | 0 / -1 / -1 |
| C2 | `fitrawrank_b482` | 1045 / 1040 / 923 | 7 / 3 / 2 | 0.408432 | 2 / -2 / 0 |
| C2 | `ranking482` | 1049 / 1041 / 926 | 6 / 1 / 3 | 0.408306 | -1 / -2 / -3 |
| C2 | `held_c482` | 1050 / 1043 / 928 | 10 / 1 / 5 | 0.409009 | -2 / -4 / -4 |
| C2 | `open_c482` | 1048 / 1043 / 926 | 11 / 3 / 5 | 0.409418 | 0 / -3 / -3 |
| C2 | `static_c482` | 1052 / 1038 / 926 | 20 / 6 / 8 | 0.410289 | -4 / -1 / -3 |
| C2 | `blind_c482` | 1048 / 1039 / 924 | 3 / 1 / 1 | 0.408518 | 0 / 0 / -1 |
| C2 | `flip_c482` | 1048 / 1040 / 923 | 19 / 8 / 7 | 0.411671 | 0 / -2 / -1 |
| C2 | `reverse_c482` | 1046 / 1038 / 921 | 6 / 4 / 1 | 0.412251 | 2 / 1 / 2 |
| C2 | `roll_c482` | 1041 / 1037 / 917 | 31 / 16 / 9 | 0.416778 | 3 / 0 / 4 |
| C2 | `noverify_c482` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_c482` | 1048 / 1040 / 925 | 4 / 1 / 2 | 0.409251 | 0 / -1 / -2 |
| C2 | `zero_c482` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_c482` | 1046 / 1039 / 922 | 4 / 3 / 1 | 0.408699 | 1 / 0 / 0 |
| C2 | `skipfirst_c482` | 1051 / 1043 / 927 | 10 / 2 / 5 | 0.408823 | -4 / -3 / -4 |
| C2 | `pulse_c482` | 1048 / 1040 / 925 | 4 / 1 / 2 | 0.409027 | 0 / -1 / -2 |
| C2 | `nodir_c482` | 1047 / 1039 / 923 | 8 / 4 / 3 | 0.409342 | 0 / -1 / -1 |
| C2 | `plain_c482` | 1045 / 1040 / 921 | 9 / 5 / 2 | 0.409153 | 2 / -1 / 1 |
| C2 | `common_c482` | 1047 / 1039 / 923 | 8 / 4 / 3 | 0.409339 | 0 / -1 / -1 |
| C2 | `against_c482` | 1046 / 1040 / 924 | 6 / 2 / 2 | 0.409445 | 1 / -1 / -2 |
| C2 | `offset_c482` | 1049 / 1042 / 927 | 12 / 3 / 6 | 0.408662 | -1 / -4 / -3 |
| C2 | `opposite_c482` | 1046 / 1040 / 924 | 6 / 2 / 2 | 0.409365 | 1 / -1 / -2 |
| C2 | `rawrank_c482` | 1048 / 1043 / 927 | 13 / 4 / 7 | 0.408444 | -1 / -4 / -4 |
| C2 | `pooled_c482` | 1050 / 1041 / 927 | 11 / 2 / 5 | 0.409173 | -2 / -3 / -4 |
| C2 | `unit_c482` | 1040 / 1031 / 914 | 53 / 25 / 15 | 0.418177 | 5 / 4 / 4 |
| C2 | `centered_c482` | 1047 / 1040 / 924 | 8 / 3 / 3 | 0.408588 | 0 / -2 / -1 |
| C2 | `fitopen_c482` | 1047 / 1041 / 923 | 8 / 3 / 2 | 0.409421 | 1 / -1 / 0 |
| C2 | `fitstatic_c482` | 1051 / 1038 / 926 | 20 / 6 / 8 | 0.409676 | -4 / -1 / -4 |
| C2 | `fitblind_c482` | 1047 / 1041 / 924 | 5 / 2 / 2 | 0.408700 | 0 / -2 / -2 |
| C2 | `fitnodir_c482` | 1046 / 1041 / 923 | 6 / 3 / 2 | 0.408790 | 1 / -2 / -1 |
| C2 | `fitcommon_c482` | 1047 / 1039 / 923 | 8 / 4 / 3 | 0.409299 | 0 / -1 / -1 |
| C2 | `fitrawrank_c482` | 1050 / 1042 / 929 | 14 / 3 / 8 | 0.408358 | -3 / -4 / -5 |
| C2 | `fitpooled_c482` | 1049 / 1043 / 927 | 12 / 3 / 6 | 0.409549 | -1 / -3 / -4 |
| C2 | `fitunit_c482` | 1040 / 1032 / 914 | 46 / 23 / 13 | 0.413717 | 4 / 3 / 4 |
| C2 | `absolute482` | 1051 / 1044 / 929 | 14 / 3 / 8 | 0.408498 | -4 / -5 / -5 |
| C2 | `held_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `open_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `static_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409336 | 0 / 1 / 0 |
| C2 | `blind_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `flip_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409341 | 0 / 1 / 0 |
| C2 | `reverse_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409341 | 0 / 1 / 0 |
| C2 | `roll_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409350 | 0 / 1 / 0 |
| C2 | `noverify_a483` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `zero_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409338 | 0 / 1 / 0 |
| C2 | `skipfirst_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pulse_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409338 | 0 / 1 / 0 |
| C2 | `nodir_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `plain_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `opposite_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `scoreonly_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409288 | 0 / 1 / 0 |
| C2 | `tagonly_a483` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.409989 | 1 / 1 / 1 |
| C2 | `tagcenter_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409340 | 0 / 1 / 0 |
| C2 | `scorecenter_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409336 | 0 / 1 / 0 |
| C2 | `raw_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409338 | 0 / 1 / 0 |
| C2 | `independent_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `constant_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fitopen_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409343 | 0 / 1 / 0 |
| C2 | `fitscoreonly_a483` | 1051 / 1040 / 927 | 11 / 2 / 5 | 0.411126 | -3 / -2 / -4 |
| C2 | `fittagcenter_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409041 | 0 / 1 / 0 |
| C2 | `fitscorecenter_a483` | 1047 / 1037 / 922 | 3 / 2 / 0 | 0.409274 | 1 / 2 / 1 |
| C2 | `fitnodir_a483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `interaction483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409338 | 0 / 1 / 0 |
| C2 | `held_b483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409506 | 0 / 0 / 0 |
| C2 | `open_b483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409442 | 0 / 0 / 0 |
| C2 | `static_b483` | 1048 / 1042 / 924 | 3 / 1 / 1 | 0.408707 | 0 / -2 / -1 |
| C2 | `blind_b483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409189 | 0 / 0 / 0 |
| C2 | `flip_b483` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.409332 | 1 / 1 / 1 |
| C2 | `reverse_b483` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.409332 | 1 / 1 / 1 |
| C2 | `roll_b483` | 1048 / 1040 / 923 | 1 / 1 / 0 | 0.408034 | 0 / 0 / 0 |
| C2 | `noverify_b483` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_b483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409460 | 0 / 1 / 0 |
| C2 | `zero_b483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_b483` | 1048 / 1040 / 924 | 2 / 1 / 1 | 0.409286 | 0 / -1 / -1 |
| C2 | `skipfirst_b483` | 1049 / 1040 / 924 | 0 / 0 / 0 | 0.409169 | 0 / 0 / 0 |
| C2 | `pulse_b483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409568 | 0 / 1 / 0 |
| C2 | `nodir_b483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409207 | 0 / 0 / 0 |
| C2 | `plain_b483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409334 | 0 / 1 / 0 |
| C2 | `opposite_b483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.408939 | 0 / 1 / 0 |
| C2 | `scoreonly_b483` | 1045 / 1036 / 921 | 31 / 14 / 11 | 0.411705 | 2 / 1 / 1 |
| C2 | `tagonly_b483` | 1035 / 1022 / 902 | 27 / 23 / 1 | 0.432801 | 9 / 13 / 16 |
| C2 | `tagcenter_b483` | 1046 / 1036 / 919 | 6 / 5 / 0 | 0.414442 | 1 / 2 / 2 |
| C2 | `scorecenter_b483` | 1048 / 1039 / 925 | 17 / 7 / 8 | 0.408989 | -1 / -1 / -3 |
| C2 | `raw_b483` | 1046 / 1034 / 920 | 23 / 12 / 8 | 0.413826 | 2 / 3 / 2 |
| C2 | `independent_b483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `constant_b483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fixed_b483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409335 | 0 / 1 / 0 |
| C2 | `minority_b483` | 1041 / 1034 / 915 | 15 / 11 / 2 | 0.415543 | 4 / 4 / 6 |
| C2 | `fitopen_b483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409593 | 0 / 0 / 0 |
| C2 | `fitscoreonly_b483` | 1051 / 1032 / 921 | 38 / 17 / 14 | 0.411788 | -5 / 4 / 0 |
| C2 | `fittagcenter_b483` | 1048 / 1038 / 922 | 9 / 5 / 3 | 0.410063 | -1 / 0 / -1 |
| C2 | `fitscorecenter_b483` | 1048 / 1038 / 924 | 23 / 10 / 10 | 0.409801 | -1 / -2 / -2 |
| C2 | `fitnodir_b483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409246 | 0 / 1 / 0 |
| C2 | `normalized483` | 1049 / 1040 / 924 | 0 / 0 / 0 | 0.409400 | 0 / 0 / 0 |
| C2 | `held_c483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409434 | 0 / 0 / 0 |
| C2 | `open_c483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409414 | 0 / 0 / 0 |
| C2 | `static_c483` | 1048 / 1040 / 924 | 3 / 1 / 1 | 0.408960 | 0 / -1 / -1 |
| C2 | `blind_c483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409128 | 0 / 0 / 0 |
| C2 | `flip_c483` | 1046 / 1038 / 922 | 4 / 2 / 0 | 0.409430 | 2 / 1 / 1 |
| C2 | `reverse_c483` | 1047 / 1038 / 922 | 3 / 2 / 0 | 0.409401 | 1 / 1 / 1 |
| C2 | `roll_c483` | 1047 / 1039 / 922 | 2 / 2 / 0 | 0.409065 | 1 / 0 / 1 |
| C2 | `noverify_c483` | 1048 / 1034 / 917 | 24 / 12 / 5 | 0.416392 | -2 / 2 / 4 |
| C2 | `cut_c483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409439 | 0 / 1 / 0 |
| C2 | `zero_c483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `pastonly_c483` | 1048 / 1039 / 923 | 1 / 1 / 0 | 0.409253 | 0 / 0 / 0 |
| C2 | `skipfirst_c483` | 1049 / 1040 / 924 | 0 / 0 / 0 | 0.409155 | 0 / 0 / 0 |
| C2 | `pulse_c483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409518 | 0 / 1 / 0 |
| C2 | `nodir_c483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409178 | 0 / 0 / 0 |
| C2 | `plain_c483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409330 | 0 / 1 / 0 |
| C2 | `opposite_c483` | 1048 / 1039 / 924 | 2 / 0 / 0 | 0.408972 | 0 / 0 / 0 |
| C2 | `scoreonly_c483` | 1048 / 1038 / 925 | 25 / 10 / 11 | 0.408666 | 0 / -1 / -2 |
| C2 | `tagonly_c483` | 1036 / 1024 / 904 | 23 / 20 / 0 | 0.428169 | 8 / 11 / 14 |
| C2 | `tagcenter_c483` | 1045 / 1035 / 918 | 7 / 6 / 0 | 0.415290 | 2 / 3 / 3 |
| C2 | `scorecenter_c483` | 1050 / 1043 / 929 | 18 / 5 / 10 | 0.409184 | -2 / -4 / -6 |
| C2 | `raw_c483` | 1042 / 1036 / 919 | 20 / 12 / 7 | 0.414901 | 6 / 2 / 3 |
| C2 | `independent_c483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `constant_c483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409339 | 0 / 1 / 0 |
| C2 | `fixed_c483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409332 | 0 / 1 / 0 |
| C2 | `minority_c483` | 1041 / 1034 / 915 | 15 / 11 / 2 | 0.415543 | 4 / 4 / 6 |
| C2 | `always_c483` | 1049 / 1041 / 925 | 1 / 0 / 1 | 0.409350 | 0 / -1 / -1 |
| C2 | `invertgate_c483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409333 | 0 / 0 / 0 |
| C2 | `flatgate_c483` | 1049 / 1040 / 924 | 0 / 0 / 0 | 0.409336 | 0 / 0 / 0 |
| C2 | `nohistory_c483` | 1049 / 1040 / 924 | 0 / 0 / 0 | 0.409332 | 0 / 0 / 0 |
| C2 | `fitopen_c483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409451 | 0 / 0 / 0 |
| C2 | `fitscoreonly_c483` | 1048 / 1037 / 923 | 25 / 10 / 9 | 0.410832 | -1 / 0 / -1 |
| C2 | `fittagcenter_c483` | 1047 / 1040 / 924 | 4 / 1 / 1 | 0.408509 | 1 / -1 / -1 |
| C2 | `fitscorecenter_c483` | 1049 / 1038 / 924 | 25 / 10 / 10 | 0.409943 | -2 / -3 / -3 |
| C2 | `fitnodir_c483` | 1048 / 1038 / 923 | 2 / 1 / 0 | 0.409274 | 0 / 1 / 0 |
| C2 | `fitflatgate_c483` | 1049 / 1039 / 924 | 1 / 0 / 0 | 0.409272 | 0 / 0 / 0 |
| C2 | `fitnohistory_c483` | 1049 / 1040 / 924 | 0 / 0 / 0 | 0.409423 | 0 / 0 / 0 |
| C2 | `switch_check` | 1049 / 1040 / 924 | 0 / 0 / 0 | 0.409334 | 0 / 0 / 0 |
| C2 | `repair_switch` | 1050 / 1043 / 927 | 15 / 2 / 5 | 0.407533 | -2 / -4 / -4 |

</details>

<details>
<summary>2. 확인 시점에 따른 동시 적중</summary>

T는 실제 확인 시점이다. N은 T부터 실제 확인의 정보만 제외한다. 아래 구간은 겹칠 수 있다.

| 평가 | 조건 | 판독 | P | V | N | 단계 전수 | 112칸 | 단일 직접 | 어댑터 | 정정 |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | T 전 | 672 | 451 | 451 | 451 | 455 | 451 | 454 | 453 | 455 |
| A1 | T | 64 | 49 | 49 | 43 | 47 | 49 | 48 | 46 | 47 |
| A1 | T 후 | 544 | 390 | 390 | 381 | 386 | 388 | 389 | 380 | 390 |
| A1 | T+2부터 | 480 | 342 | 342 | 334 | 339 | 340 | 342 | 332 | 342 |
| A1 | T+2부터 음수 | 174 | 117 | 117 | 115 | 117 | 117 | 118 | 115 | 117 |
| A1 | T+2부터 양수 | 306 | 225 | 225 | 219 | 222 | 223 | 224 | 217 | 225 |
| A1 | T까지 | 736 | 500 | 500 | 494 | 502 | 500 | 502 | 499 | 502 |
| A1 | T+1 | 64 | 48 | 48 | 47 | 47 | 48 | 47 | 48 | 48 |
| A1 | 연동 T+1부터 | 181 | 113 | 113 | 109 | 111 | 113 | 113 | 109 | 113 |
| A1 | 무관 T+1부터 | 363 | 277 | 277 | 272 | 275 | 275 | 276 | 271 | 277 |
| A1 | 손상 T+1부터 | 234 | 166 | 166 | 161 | 166 | 166 | 168 | 164 | 166 |
| A1 | 무손상 T+1부터 | 310 | 224 | 224 | 220 | 220 | 222 | 221 | 216 | 224 |
| A1 | 한 곳 손상 전체 | 320 | 230 | 230 | 228 | 232 | 229 | 233 | 233 | 230 |
| A1 | 전체 손상 전체 | 320 | 217 | 217 | 211 | 218 | 217 | 220 | 213 | 219 |
| A2 | T 전 | 770 | 512 | 512 | 512 | 511 | 512 | 510 | 510 | 513 |
| A2 | T | 64 | 37 | 37 | 37 | 39 | 37 | 39 | 36 | 39 |
| A2 | T 후 | 446 | 322 | 322 | 308 | 321 | 319 | 324 | 317 | 322 |
| A2 | T+2부터 | 382 | 278 | 278 | 266 | 278 | 275 | 281 | 274 | 278 |
| A2 | T+2부터 음수 | 175 | 130 | 130 | 124 | 132 | 129 | 134 | 127 | 132 |
| A2 | T+2부터 양수 | 207 | 148 | 148 | 142 | 146 | 146 | 147 | 147 | 146 |
| A2 | T까지 | 834 | 549 | 549 | 549 | 550 | 549 | 549 | 546 | 552 |
| A2 | T+1 | 64 | 44 | 44 | 42 | 43 | 44 | 43 | 43 | 44 |
| A2 | 연동 T+1부터 | 143 | 82 | 82 | 81 | 84 | 82 | 85 | 81 | 82 |
| A2 | 무관 T+1부터 | 303 | 240 | 240 | 227 | 237 | 237 | 239 | 236 | 240 |
| A2 | 손상 T+1부터 | 214 | 152 | 152 | 146 | 154 | 151 | 156 | 148 | 152 |
| A2 | 무손상 T+1부터 | 232 | 170 | 170 | 162 | 167 | 168 | 168 | 169 | 170 |
| A2 | 한 곳 손상 전체 | 320 | 218 | 218 | 215 | 219 | 218 | 221 | 213 | 219 |
| A2 | 전체 손상 전체 | 320 | 206 | 206 | 204 | 206 | 205 | 206 | 200 | 208 |
| B1 | T 전 | 686 | 475 | 475 | 475 | 476 | 476 | 476 | 475 | 480 |
| B1 | T | 64 | 45 | 45 | 40 | 45 | 45 | 45 | 43 | 47 |
| B1 | T 후 | 530 | 371 | 368 | 359 | 368 | 365 | 367 | 365 | 373 |
| B1 | T+2부터 | 466 | 329 | 326 | 316 | 325 | 323 | 324 | 321 | 329 |
| B1 | T+2부터 음수 | 164 | 115 | 111 | 107 | 113 | 111 | 112 | 115 | 115 |
| B1 | T+2부터 양수 | 302 | 214 | 215 | 209 | 212 | 212 | 212 | 206 | 214 |
| B1 | T까지 | 750 | 520 | 520 | 515 | 521 | 521 | 521 | 518 | 527 |
| B1 | T+1 | 64 | 42 | 42 | 43 | 43 | 42 | 43 | 44 | 44 |
| B1 | 연동 T+1부터 | 162 | 97 | 96 | 94 | 97 | 94 | 97 | 99 | 97 |
| B1 | 무관 T+1부터 | 368 | 274 | 272 | 265 | 271 | 271 | 270 | 266 | 276 |
| B1 | 손상 T+1부터 | 273 | 196 | 193 | 190 | 194 | 193 | 192 | 190 | 198 |
| B1 | 무손상 T+1부터 | 257 | 175 | 175 | 169 | 174 | 172 | 175 | 175 | 175 |
| B1 | 한 곳 손상 전체 | 320 | 212 | 210 | 203 | 211 | 207 | 210 | 214 | 218 |
| B1 | 전체 손상 전체 | 320 | 229 | 228 | 229 | 229 | 230 | 228 | 222 | 232 |
| B2 | T 전 | 712 | 466 | 466 | 466 | 465 | 466 | 462 | 457 | 468 |
| B2 | T | 64 | 39 | 39 | 40 | 40 | 39 | 40 | 41 | 40 |
| B2 | T 후 | 504 | 356 | 358 | 354 | 356 | 357 | 357 | 356 | 359 |
| B2 | T+2부터 | 440 | 304 | 306 | 303 | 305 | 305 | 306 | 304 | 307 |
| B2 | T+2부터 음수 | 163 | 115 | 116 | 115 | 115 | 115 | 114 | 116 | 117 |
| B2 | T+2부터 양수 | 277 | 189 | 190 | 188 | 190 | 190 | 192 | 188 | 190 |
| B2 | T까지 | 776 | 505 | 505 | 506 | 505 | 505 | 502 | 498 | 508 |
| B2 | T+1 | 64 | 52 | 52 | 51 | 51 | 52 | 51 | 52 | 52 |
| B2 | 연동 T+1부터 | 167 | 102 | 103 | 101 | 102 | 103 | 102 | 104 | 102 |
| B2 | 무관 T+1부터 | 337 | 254 | 255 | 253 | 254 | 254 | 255 | 252 | 257 |
| B2 | 손상 T+1부터 | 251 | 176 | 176 | 174 | 175 | 175 | 177 | 179 | 179 |
| B2 | 무손상 T+1부터 | 253 | 180 | 182 | 180 | 181 | 182 | 180 | 177 | 180 |
| B2 | 한 곳 손상 전체 | 320 | 198 | 198 | 198 | 198 | 198 | 197 | 198 | 204 |
| B2 | 전체 손상 전체 | 320 | 224 | 224 | 223 | 223 | 223 | 225 | 226 | 224 |
| C1 | T 전 | 719 | 503 | 503 | 503 | 500 | 504 | 502 | 497 | 502 |
| C1 | T | 64 | 50 | 50 | 49 | 48 | 48 | 50 | 50 | 50 |
| C1 | T 후 | 497 | 380 | 380 | 377 | 377 | 379 | 383 | 381 | 382 |
| C1 | T+2부터 | 433 | 337 | 337 | 334 | 334 | 336 | 339 | 338 | 338 |
| C1 | T+2부터 음수 | 136 | 101 | 101 | 98 | 97 | 100 | 101 | 101 | 101 |
| C1 | T+2부터 양수 | 297 | 236 | 236 | 236 | 237 | 236 | 238 | 237 | 237 |
| C1 | T까지 | 783 | 553 | 553 | 552 | 548 | 552 | 552 | 547 | 552 |
| C1 | T+1 | 64 | 43 | 43 | 43 | 43 | 43 | 44 | 43 | 44 |
| C1 | 연동 T+1부터 | 130 | 79 | 80 | 80 | 78 | 80 | 79 | 79 | 79 |
| C1 | 무관 T+1부터 | 367 | 301 | 300 | 297 | 299 | 299 | 304 | 302 | 303 |
| C1 | 손상 T+1부터 | 250 | 183 | 183 | 180 | 180 | 181 | 183 | 186 | 185 |
| C1 | 무손상 T+1부터 | 247 | 197 | 197 | 197 | 197 | 198 | 200 | 195 | 197 |
| C1 | 한 곳 손상 전체 | 320 | 228 | 228 | 224 | 226 | 226 | 228 | 228 | 228 |
| C1 | 전체 손상 전체 | 320 | 234 | 234 | 233 | 231 | 234 | 234 | 237 | 235 |
| C2 | T 전 | 720 | 516 | 516 | 516 | 516 | 516 | 516 | 500 | 519 |
| C2 | T | 64 | 46 | 46 | 44 | 44 | 45 | 45 | 41 | 47 |
| C2 | T 후 | 496 | 362 | 361 | 357 | 363 | 362 | 361 | 353 | 361 |
| C2 | T+2부터 | 432 | 316 | 315 | 311 | 317 | 316 | 315 | 307 | 314 |
| C2 | T+2부터 음수 | 140 | 101 | 101 | 96 | 104 | 101 | 104 | 93 | 101 |
| C2 | T+2부터 양수 | 292 | 215 | 214 | 215 | 213 | 215 | 211 | 214 | 213 |
| C2 | T까지 | 784 | 562 | 562 | 560 | 560 | 561 | 561 | 541 | 566 |
| C2 | T+1 | 64 | 46 | 46 | 46 | 46 | 46 | 46 | 46 | 47 |
| C2 | 연동 T+1부터 | 148 | 92 | 92 | 90 | 93 | 92 | 94 | 89 | 91 |
| C2 | 무관 T+1부터 | 348 | 270 | 269 | 267 | 270 | 270 | 267 | 264 | 270 |
| C2 | 손상 T+1부터 | 241 | 176 | 176 | 173 | 177 | 176 | 177 | 176 | 175 |
| C2 | 무손상 T+1부터 | 255 | 186 | 185 | 184 | 186 | 186 | 184 | 177 | 186 |
| C2 | 한 곳 손상 전체 | 320 | 223 | 223 | 218 | 224 | 224 | 223 | 217 | 228 |
| C2 | 전체 손상 전체 | 320 | 235 | 235 | 235 | 232 | 234 | 233 | 230 | 233 |

</details>

<details>
<summary>3. 상태 갱신 이후의 고침과 잃음</summary>

T+1부터 주 후보 P를 각 대조와 비교했다. Brier 이득은 대조에서 P의 평균 오차를 뺀 값이다. 확률 변경은 총변동거리 10⁻¹⁰ 초과다.

| 평가 | 대조 | 건수 | P 동시 | 대조 동시 | 고침 | 잃음 | 대조 Brier | P Brier | Brier 이득 | 확률 변경 | 평균 TV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | `conditional473` | 544 | 390 | 390 | 0 | 0 | 0.398277 | 0.398601 | -0.000323 | 390 | 0.00102 |
| A1 | `motion479` | 544 | 390 | 388 | 2 | 0 | 0.399921 | 0.398601 | 0.00132 | 533 | 0.00635 |
| A1 | `fitshared_b479` | 544 | 390 | 389 | 1 | 0 | 0.400002 | 0.398601 | 0.0014 | 533 | 0.0066 |
| A1 | `compact479` | 544 | 390 | 390 | 0 | 0 | 0.399757 | 0.398601 | 0.00116 | 533 | 0.00566 |
| A1 | `arrival479` | 544 | 390 | 390 | 0 | 0 | 0.399577 | 0.398601 | 0.000977 | 533 | 0.00481 |
| A1 | `sharing480` | 544 | 390 | 389 | 1 | 0 | 0.399900 | 0.398601 | 0.0013 | 533 | 0.00611 |
| A1 | `separate480` | 544 | 390 | 389 | 1 | 0 | 0.399900 | 0.398601 | 0.0013 | 533 | 0.00611 |
| A1 | `opposed480` | 544 | 390 | 390 | 0 | 0 | 0.398277 | 0.398601 | -0.000324 | 532 | 0.00102 |
| A1 | `provenance481` | 544 | 390 | 392 | 1 | 3 | 0.397905 | 0.398601 | -0.000695 | 424 | 0.0071 |
| A1 | `detail481` | 544 | 390 | 390 | 2 | 2 | 0.397764 | 0.398601 | -0.000836 | 390 | 0.00904 |
| A1 | `selective481` | 544 | 390 | 391 | 2 | 3 | 0.397943 | 0.398601 | -0.000658 | 390 | 0.0069 |
| A1 | `spread482` | 544 | 390 | 390 | 2 | 2 | 0.398813 | 0.398601 | 0.000213 | 390 | 0.0102 |
| A1 | `ranking482` | 544 | 390 | 390 | 2 | 2 | 0.398618 | 0.398601 | 1.7e-05 | 390 | 0.0103 |
| A1 | `absolute482` | 544 | 390 | 391 | 2 | 3 | 0.396251 | 0.398601 | -0.00235 | 541 | 0.0158 |
| A1 | `held_a483` | 544 | 390 | 390 | 0 | 0 | 0.398386 | 0.398601 | -0.000215 | 341 | 0.00076 |
| A1 | `open_a483` | 544 | 390 | 390 | 0 | 0 | 0.398382 | 0.398601 | -0.000219 | 341 | 0.00076 |
| A1 | `static_a483` | 544 | 390 | 390 | 1 | 1 | 0.398859 | 0.398601 | 0.000259 | 527 | 0.00264 |
| A1 | `blind_a483` | 544 | 390 | 390 | 0 | 0 | 0.398292 | 0.398601 | -0.000309 | 390 | 0.00101 |
| A1 | `flip_a483` | 544 | 390 | 390 | 0 | 0 | 0.397979 | 0.398601 | -0.000621 | 390 | 0.00204 |
| A1 | `reverse_a483` | 544 | 390 | 390 | 0 | 0 | 0.397979 | 0.398601 | -0.000621 | 390 | 0.00204 |
| A1 | `roll_a483` | 544 | 390 | 388 | 2 | 0 | 0.398731 | 0.398601 | 0.000131 | 481 | 0.00248 |
| A1 | `noverify_a483` | 544 | 390 | 381 | 13 | 4 | 0.409973 | 0.398601 | 0.0114 | 544 | 0.0435 |
| A1 | `cut_a483` | 544 | 390 | 390 | 0 | 0 | 0.398300 | 0.398601 | -0.0003 | 341 | 0.000955 |
| A1 | `zero_a483` | 544 | 390 | 390 | 0 | 0 | 0.398277 | 0.398601 | -0.000323 | 390 | 0.00102 |
| A1 | `pastonly_a483` | 544 | 390 | 390 | 0 | 0 | 0.398493 | 0.398601 | -0.000108 | 390 | 0.000522 |
| A1 | `skipfirst_a483` | 544 | 390 | 390 | 0 | 0 | 0.398535 | 0.398601 | -6.52e-05 | 390 | 0.000348 |
| A1 | `pulse_a483` | 544 | 390 | 390 | 0 | 0 | 0.398341 | 0.398601 | -0.00026 | 341 | 0.000861 |
| A1 | `nodir_a483` | 544 | 390 | 390 | 0 | 0 | 0.398292 | 0.398601 | -0.000309 | 390 | 0.00101 |
| A1 | `plain_a483` | 544 | 390 | 390 | 0 | 0 | 0.398334 | 0.398601 | -0.000266 | 390 | 0.000837 |
| A1 | `opposite_a483` | 544 | 390 | 390 | 0 | 0 | 0.397975 | 0.398601 | -0.000626 | 390 | 0.00204 |
| A1 | `scoreonly_a483` | 544 | 390 | 391 | 2 | 3 | 0.396032 | 0.398601 | -0.00257 | 541 | 0.0169 |
| A1 | `tagonly_a483` | 544 | 390 | 390 | 2 | 2 | 0.397851 | 0.398601 | -0.00075 | 390 | 0.00586 |
| A1 | `tagcenter_a483` | 544 | 390 | 390 | 0 | 0 | 0.398571 | 0.398601 | -2.98e-05 | 390 | 0.000199 |
| A1 | `scorecenter_a483` | 544 | 390 | 390 | 1 | 1 | 0.398166 | 0.398601 | -0.000435 | 541 | 0.00262 |
| A1 | `raw_a483` | 544 | 390 | 390 | 1 | 1 | 0.398147 | 0.398601 | -0.000454 | 541 | 0.00271 |
| A1 | `independent_a483` | 544 | 390 | 390 | 0 | 0 | 0.398277 | 0.398601 | -0.000323 | 390 | 0.00102 |
| A1 | `constant_a483` | 544 | 390 | 390 | 0 | 0 | 0.398277 | 0.398601 | -0.000323 | 390 | 0.00102 |
| A1 | `fitopen_a483` | 544 | 390 | 390 | 0 | 0 | 0.398294 | 0.398601 | -0.000306 | 390 | 0.000968 |
| A1 | `fitscoreonly_a483` | 544 | 390 | 390 | 3 | 3 | 0.396505 | 0.398601 | -0.0021 | 541 | 0.0215 |
| A1 | `fittagcenter_a483` | 544 | 390 | 390 | 0 | 0 | 0.398216 | 0.398601 | -0.000385 | 390 | 0.00308 |
| A1 | `fitscorecenter_a483` | 544 | 390 | 389 | 2 | 1 | 0.398290 | 0.398601 | -0.000311 | 541 | 0.00342 |
| A1 | `fitnodir_a483` | 544 | 390 | 390 | 0 | 0 | 0.398277 | 0.398601 | -0.000324 | 390 | 0.00103 |
| A1 | `adjust` | 544 | 390 | 389 | 4 | 3 | 0.393934 | 0.398601 | -0.00467 | 541 | 0.0304 |
| A1 | `phase112` | 544 | 390 | 388 | 4 | 2 | 0.404918 | 0.398601 | 0.00632 | 541 | 0.0226 |
| A1 | `stage_full` | 544 | 390 | 386 | 6 | 2 | 0.399814 | 0.398601 | 0.00121 | 541 | 0.0381 |
| A1 | `adapter` | 544 | 390 | 380 | 16 | 6 | 0.408259 | 0.398601 | 0.00966 | 544 | 0.063 |
| A2 | `conditional473` | 446 | 322 | 322 | 0 | 0 | 0.402639 | 0.402794 | -0.000155 | 271 | 0.000631 |
| A2 | `motion479` | 446 | 322 | 322 | 0 | 0 | 0.402641 | 0.402794 | -0.000153 | 438 | 0.000652 |
| A2 | `fitshared_b479` | 446 | 322 | 322 | 0 | 0 | 0.402484 | 0.402794 | -0.00031 | 440 | 0.00344 |
| A2 | `compact479` | 446 | 322 | 322 | 0 | 0 | 0.402640 | 0.402794 | -0.000155 | 437 | 0.000636 |
| A2 | `arrival479` | 446 | 322 | 322 | 0 | 0 | 0.402640 | 0.402794 | -0.000154 | 438 | 0.000642 |
| A2 | `sharing480` | 446 | 322 | 322 | 0 | 0 | 0.402639 | 0.402794 | -0.000156 | 437 | 0.00064 |
| A2 | `separate480` | 446 | 322 | 322 | 0 | 0 | 0.402639 | 0.402794 | -0.000156 | 437 | 0.00064 |
| A2 | `opposed480` | 446 | 322 | 322 | 0 | 0 | 0.402639 | 0.402794 | -0.000155 | 438 | 0.000632 |
| A2 | `provenance481` | 446 | 322 | 324 | 0 | 2 | 0.400968 | 0.402794 | -0.00183 | 315 | 0.00752 |
| A2 | `detail481` | 446 | 322 | 322 | 1 | 1 | 0.402080 | 0.402794 | -0.000714 | 271 | 0.00622 |
| A2 | `selective481` | 446 | 322 | 324 | 0 | 2 | 0.401612 | 0.402794 | -0.00118 | 271 | 0.00785 |
| A2 | `spread482` | 446 | 322 | 324 | 0 | 2 | 0.402120 | 0.402794 | -0.000675 | 271 | 0.00693 |
| A2 | `ranking482` | 446 | 322 | 323 | 1 | 2 | 0.402625 | 0.402794 | -0.00017 | 271 | 0.00543 |
| A2 | `absolute482` | 446 | 322 | 322 | 1 | 1 | 0.404369 | 0.402794 | 0.00157 | 444 | 0.0184 |
| A2 | `held_a483` | 446 | 322 | 322 | 0 | 0 | 0.402633 | 0.402794 | -0.000162 | 230 | 0.0004 |
| A2 | `open_a483` | 446 | 322 | 322 | 0 | 0 | 0.402636 | 0.402794 | -0.000159 | 230 | 0.000395 |
| A2 | `static_a483` | 446 | 322 | 322 | 0 | 0 | 0.402463 | 0.402794 | -0.000331 | 429 | 0.00326 |
| A2 | `blind_a483` | 446 | 322 | 322 | 0 | 0 | 0.402649 | 0.402794 | -0.000145 | 271 | 0.000604 |
| A2 | `flip_a483` | 446 | 322 | 322 | 0 | 0 | 0.402466 | 0.402794 | -0.000329 | 271 | 0.00129 |
| A2 | `reverse_a483` | 446 | 322 | 322 | 0 | 0 | 0.402466 | 0.402794 | -0.000329 | 271 | 0.00129 |
| A2 | `roll_a483` | 446 | 322 | 322 | 0 | 0 | 0.402101 | 0.402794 | -0.000693 | 396 | 0.00213 |
| A2 | `noverify_a483` | 446 | 322 | 308 | 15 | 1 | 0.434003 | 0.402794 | 0.0312 | 446 | 0.0695 |
| A2 | `cut_a483` | 446 | 322 | 322 | 0 | 0 | 0.402657 | 0.402794 | -0.000138 | 230 | 0.000562 |
| A2 | `zero_a483` | 446 | 322 | 322 | 0 | 0 | 0.402639 | 0.402794 | -0.000155 | 271 | 0.000631 |
| A2 | `pastonly_a483` | 446 | 322 | 322 | 0 | 0 | 0.402807 | 0.402794 | 1.3e-05 | 271 | 0.000362 |
| A2 | `skipfirst_a483` | 446 | 322 | 322 | 0 | 0 | 0.402726 | 0.402794 | -6.78e-05 | 271 | 0.000275 |
| A2 | `pulse_a483` | 446 | 322 | 322 | 0 | 0 | 0.402707 | 0.402794 | -8.77e-05 | 230 | 0.000516 |
| A2 | `nodir_a483` | 446 | 322 | 322 | 0 | 0 | 0.402647 | 0.402794 | -0.000147 | 271 | 0.00061 |
| A2 | `plain_a483` | 446 | 322 | 322 | 0 | 0 | 0.402659 | 0.402794 | -0.000136 | 271 | 0.000553 |
| A2 | `opposite_a483` | 446 | 322 | 322 | 0 | 0 | 0.402562 | 0.402794 | -0.000232 | 271 | 0.000966 |
| A2 | `scoreonly_a483` | 446 | 322 | 320 | 5 | 3 | 0.403633 | 0.402794 | 0.000839 | 444 | 0.0161 |
| A2 | `tagonly_a483` | 446 | 322 | 323 | 0 | 1 | 0.402383 | 0.402794 | -0.000411 | 271 | 0.00219 |
| A2 | `tagcenter_a483` | 446 | 322 | 321 | 1 | 0 | 0.403025 | 0.402794 | 0.00023 | 271 | 0.00146 |
| A2 | `scorecenter_a483` | 446 | 322 | 320 | 2 | 0 | 0.402749 | 0.402794 | -4.53e-05 | 444 | 0.00375 |
| A2 | `raw_a483` | 446 | 322 | 319 | 3 | 0 | 0.402973 | 0.402794 | 0.000179 | 444 | 0.00473 |
| A2 | `independent_a483` | 446 | 322 | 322 | 0 | 0 | 0.402639 | 0.402794 | -0.000155 | 271 | 0.000631 |
| A2 | `constant_a483` | 446 | 322 | 322 | 0 | 0 | 0.402639 | 0.402794 | -0.000155 | 271 | 0.000631 |
| A2 | `fitopen_a483` | 446 | 322 | 322 | 0 | 0 | 0.402629 | 0.402794 | -0.000165 | 271 | 0.00105 |
| A2 | `fitscoreonly_a483` | 446 | 322 | 320 | 2 | 0 | 0.405085 | 0.402794 | 0.00229 | 444 | 0.02 |
| A2 | `fittagcenter_a483` | 446 | 322 | 321 | 1 | 0 | 0.402751 | 0.402794 | -4.32e-05 | 271 | 0.000558 |
| A2 | `fitscorecenter_a483` | 446 | 322 | 322 | 0 | 0 | 0.402352 | 0.402794 | -0.000442 | 444 | 0.00623 |
| A2 | `fitnodir_a483` | 446 | 322 | 322 | 0 | 0 | 0.402641 | 0.402794 | -0.000153 | 271 | 0.000626 |
| A2 | `adjust` | 446 | 322 | 324 | 2 | 4 | 0.402218 | 0.402794 | -0.000577 | 444 | 0.0283 |
| A2 | `phase112` | 446 | 322 | 319 | 5 | 2 | 0.405971 | 0.402794 | 0.00318 | 444 | 0.0281 |
| A2 | `stage_full` | 446 | 322 | 321 | 6 | 5 | 0.405783 | 0.402794 | 0.00299 | 444 | 0.039 |
| A2 | `adapter` | 446 | 322 | 317 | 8 | 3 | 0.415911 | 0.402794 | 0.0131 | 446 | 0.0584 |
| B1 | `conditional473` | 530 | 371 | 368 | 6 | 3 | 0.409530 | 0.411163 | -0.00163 | 409 | 0.0198 |
| B1 | `motion479` | 530 | 371 | 368 | 6 | 3 | 0.409594 | 0.411163 | -0.00157 | 529 | 0.0204 |
| B1 | `fitshared_b479` | 530 | 371 | 367 | 7 | 3 | 0.409755 | 0.411163 | -0.00141 | 529 | 0.0223 |
| B1 | `compact479` | 530 | 371 | 368 | 6 | 3 | 0.409598 | 0.411163 | -0.00156 | 529 | 0.0203 |
| B1 | `arrival479` | 530 | 371 | 367 | 7 | 3 | 0.409883 | 0.411163 | -0.00128 | 529 | 0.0224 |
| B1 | `sharing480` | 530 | 371 | 368 | 6 | 3 | 0.409764 | 0.411163 | -0.0014 | 529 | 0.0217 |
| B1 | `separate480` | 530 | 371 | 368 | 6 | 3 | 0.409764 | 0.411163 | -0.0014 | 529 | 0.0217 |
| B1 | `opposed480` | 530 | 371 | 368 | 6 | 3 | 0.409521 | 0.411163 | -0.00164 | 528 | 0.0198 |
| B1 | `provenance481` | 530 | 371 | 372 | 4 | 5 | 0.407375 | 0.411163 | -0.00379 | 443 | 0.0303 |
| B1 | `detail481` | 530 | 371 | 374 | 3 | 6 | 0.407115 | 0.411163 | -0.00405 | 409 | 0.0287 |
| B1 | `selective481` | 530 | 371 | 374 | 3 | 6 | 0.407104 | 0.411163 | -0.00406 | 409 | 0.0285 |
| B1 | `spread482` | 530 | 371 | 372 | 5 | 6 | 0.407730 | 0.411163 | -0.00343 | 409 | 0.0206 |
| B1 | `ranking482` | 530 | 371 | 373 | 3 | 5 | 0.407086 | 0.411163 | -0.00408 | 409 | 0.022 |
| B1 | `absolute482` | 530 | 371 | 369 | 10 | 8 | 0.409253 | 0.411163 | -0.00191 | 530 | 0.0278 |
| B1 | `interaction483` | 530 | 371 | 369 | 5 | 3 | 0.409318 | 0.411163 | -0.00185 | 409 | 0.0183 |
| B1 | `held_b483` | 530 | 371 | 370 | 5 | 4 | 0.409061 | 0.411163 | -0.0021 | 360 | 0.0176 |
| B1 | `open_b483` | 530 | 371 | 371 | 4 | 4 | 0.407833 | 0.411163 | -0.00333 | 360 | 0.0175 |
| B1 | `static_b483` | 530 | 371 | 370 | 6 | 5 | 0.411320 | 0.411163 | 0.000157 | 514 | 0.0203 |
| B1 | `blind_b483` | 530 | 371 | 366 | 8 | 3 | 0.420497 | 0.411163 | 0.00933 | 409 | 0.0291 |
| B1 | `flip_b483` | 530 | 371 | 373 | 5 | 7 | 0.410097 | 0.411163 | -0.00107 | 409 | 0.0334 |
| B1 | `reverse_b483` | 530 | 371 | 373 | 5 | 7 | 0.410097 | 0.411163 | -0.00107 | 409 | 0.0334 |
| B1 | `roll_b483` | 530 | 371 | 367 | 6 | 2 | 0.412765 | 0.411163 | 0.0016 | 510 | 0.0302 |
| B1 | `noverify_b483` | 530 | 371 | 359 | 18 | 6 | 0.427560 | 0.411163 | 0.0164 | 530 | 0.0617 |
| B1 | `cut_b483` | 530 | 371 | 368 | 6 | 3 | 0.409037 | 0.411163 | -0.00213 | 360 | 0.0186 |
| B1 | `zero_b483` | 530 | 371 | 368 | 6 | 3 | 0.409530 | 0.411163 | -0.00163 | 409 | 0.0198 |
| B1 | `pastonly_b483` | 530 | 371 | 368 | 3 | 0 | 0.412419 | 0.411163 | 0.00126 | 409 | 0.00932 |
| B1 | `skipfirst_b483` | 530 | 371 | 362 | 10 | 1 | 0.416057 | 0.411163 | 0.00489 | 409 | 0.0153 |
| B1 | `pulse_b483` | 530 | 371 | 370 | 5 | 4 | 0.408098 | 0.411163 | -0.00307 | 360 | 0.0177 |
| B1 | `nodir_b483` | 530 | 371 | 366 | 8 | 3 | 0.422627 | 0.411163 | 0.0115 | 409 | 0.0302 |
| B1 | `plain_b483` | 530 | 371 | 372 | 2 | 3 | 0.410501 | 0.411163 | -0.000662 | 409 | 0.0135 |
| B1 | `opposite_b483` | 530 | 371 | 371 | 6 | 6 | 0.411625 | 0.411163 | 0.000462 | 409 | 0.0334 |
| B1 | `scoreonly_b483` | 530 | 371 | 366 | 16 | 11 | 0.420691 | 0.411163 | 0.00953 | 530 | 0.078 |
| B1 | `tagonly_b483` | 530 | 371 | 372 | 4 | 5 | 0.413007 | 0.411163 | 0.00184 | 409 | 0.0453 |
| B1 | `tagcenter_b483` | 530 | 371 | 364 | 8 | 1 | 0.414661 | 0.411163 | 0.0035 | 409 | 0.0122 |
| B1 | `scorecenter_b483` | 530 | 371 | 364 | 13 | 6 | 0.410595 | 0.411163 | -0.000568 | 530 | 0.0406 |
| B1 | `raw_b483` | 530 | 371 | 368 | 10 | 7 | 0.413059 | 0.411163 | 0.0019 | 530 | 0.0422 |
| B1 | `independent_b483` | 530 | 371 | 368 | 6 | 3 | 0.409530 | 0.411163 | -0.00163 | 409 | 0.0198 |
| B1 | `constant_b483` | 530 | 371 | 368 | 6 | 3 | 0.409530 | 0.411163 | -0.00163 | 409 | 0.0198 |
| B1 | `fixed_b483` | 530 | 371 | 369 | 5 | 3 | 0.409419 | 0.411163 | -0.00174 | 409 | 0.0182 |
| B1 | `minority_b483` | 530 | 371 | 371 | 6 | 6 | 0.413631 | 0.411163 | 0.00247 | 530 | 0.0555 |
| B1 | `fitopen_b483` | 530 | 371 | 368 | 6 | 3 | 0.411997 | 0.411163 | 0.000834 | 409 | 0.0238 |
| B1 | `fitscoreonly_b483` | 530 | 371 | 369 | 13 | 11 | 0.411088 | 0.411163 | -7.55e-05 | 530 | 0.0627 |
| B1 | `fittagcenter_b483` | 530 | 371 | 367 | 6 | 2 | 0.412147 | 0.411163 | 0.000984 | 409 | 0.00702 |
| B1 | `fitscorecenter_b483` | 530 | 371 | 367 | 11 | 7 | 0.411193 | 0.411163 | 3.01e-05 | 530 | 0.0413 |
| B1 | `fitnodir_b483` | 530 | 371 | 368 | 6 | 3 | 0.409515 | 0.411163 | -0.00165 | 409 | 0.0198 |
| B1 | `adjust` | 530 | 371 | 367 | 10 | 6 | 0.411129 | 0.411163 | -3.38e-05 | 530 | 0.0382 |
| B1 | `phase112` | 530 | 371 | 365 | 12 | 6 | 0.415798 | 0.411163 | 0.00464 | 530 | 0.0474 |
| B1 | `stage_full` | 530 | 371 | 368 | 11 | 8 | 0.415486 | 0.411163 | 0.00432 | 530 | 0.0544 |
| B1 | `adapter` | 530 | 371 | 365 | 18 | 12 | 0.419074 | 0.411163 | 0.00791 | 530 | 0.0624 |
| B2 | `conditional473` | 504 | 356 | 358 | 0 | 2 | 0.402428 | 0.404570 | -0.00214 | 314 | 0.017 |
| B2 | `motion479` | 504 | 356 | 358 | 1 | 3 | 0.401965 | 0.404570 | -0.0026 | 500 | 0.0239 |
| B2 | `fitshared_b479` | 504 | 356 | 358 | 1 | 3 | 0.402617 | 0.404570 | -0.00195 | 500 | 0.0224 |
| B2 | `compact479` | 504 | 356 | 360 | 1 | 5 | 0.402342 | 0.404570 | -0.00223 | 500 | 0.024 |
| B2 | `arrival479` | 504 | 356 | 359 | 0 | 3 | 0.402268 | 0.404570 | -0.0023 | 500 | 0.0212 |
| B2 | `sharing480` | 504 | 356 | 358 | 1 | 3 | 0.402458 | 0.404570 | -0.00211 | 500 | 0.0231 |
| B2 | `separate480` | 504 | 356 | 358 | 1 | 3 | 0.402456 | 0.404570 | -0.00211 | 500 | 0.0231 |
| B2 | `opposed480` | 504 | 356 | 361 | 0 | 5 | 0.401950 | 0.404570 | -0.00262 | 500 | 0.0212 |
| B2 | `provenance481` | 504 | 356 | 358 | 1 | 3 | 0.405440 | 0.404570 | 0.00087 | 367 | 0.0176 |
| B2 | `detail481` | 504 | 356 | 358 | 1 | 3 | 0.405776 | 0.404570 | 0.00121 | 314 | 0.0164 |
| B2 | `selective481` | 504 | 356 | 358 | 1 | 3 | 0.405775 | 0.404570 | 0.0012 | 314 | 0.0164 |
| B2 | `spread482` | 504 | 356 | 357 | 1 | 2 | 0.406440 | 0.404570 | 0.00187 | 314 | 0.0184 |
| B2 | `ranking482` | 504 | 356 | 357 | 1 | 2 | 0.405573 | 0.404570 | 0.001 | 314 | 0.0164 |
| B2 | `absolute482` | 504 | 356 | 357 | 6 | 7 | 0.403983 | 0.404570 | -0.000587 | 503 | 0.0302 |
| B2 | `interaction483` | 504 | 356 | 358 | 0 | 2 | 0.402487 | 0.404570 | -0.00208 | 314 | 0.0165 |
| B2 | `held_b483` | 504 | 356 | 357 | 0 | 1 | 0.402652 | 0.404570 | -0.00192 | 274 | 0.0127 |
| B2 | `open_b483` | 504 | 356 | 358 | 0 | 2 | 0.403500 | 0.404570 | -0.00107 | 274 | 0.0134 |
| B2 | `static_b483` | 504 | 356 | 358 | 2 | 4 | 0.410556 | 0.404570 | 0.00599 | 483 | 0.0271 |
| B2 | `blind_b483` | 504 | 356 | 357 | 1 | 2 | 0.402969 | 0.404570 | -0.0016 | 314 | 0.0127 |
| B2 | `flip_b483` | 504 | 356 | 355 | 3 | 2 | 0.412181 | 0.404570 | 0.00761 | 314 | 0.0366 |
| B2 | `reverse_b483` | 504 | 356 | 355 | 3 | 2 | 0.412181 | 0.404570 | 0.00761 | 314 | 0.0366 |
| B2 | `roll_b483` | 504 | 356 | 359 | 0 | 3 | 0.403283 | 0.404570 | -0.00129 | 426 | 0.0243 |
| B2 | `noverify_b483` | 504 | 356 | 354 | 9 | 7 | 0.411032 | 0.404570 | 0.00646 | 504 | 0.0699 |
| B2 | `cut_b483` | 504 | 356 | 358 | 0 | 2 | 0.402414 | 0.404570 | -0.00216 | 274 | 0.0162 |
| B2 | `zero_b483` | 504 | 356 | 358 | 0 | 2 | 0.402428 | 0.404570 | -0.00214 | 314 | 0.017 |
| B2 | `pastonly_b483` | 504 | 356 | 358 | 0 | 2 | 0.403329 | 0.404570 | -0.00124 | 314 | 0.00706 |
| B2 | `skipfirst_b483` | 504 | 356 | 355 | 1 | 0 | 0.406668 | 0.404570 | 0.0021 | 314 | 0.00787 |
| B2 | `pulse_b483` | 504 | 356 | 358 | 0 | 2 | 0.402185 | 0.404570 | -0.00238 | 274 | 0.0148 |
| B2 | `nodir_b483` | 504 | 356 | 356 | 1 | 1 | 0.402920 | 0.404570 | -0.00165 | 314 | 0.0129 |
| B2 | `plain_b483` | 504 | 356 | 358 | 0 | 2 | 0.402357 | 0.404570 | -0.00221 | 314 | 0.0153 |
| B2 | `opposite_b483` | 504 | 356 | 358 | 0 | 2 | 0.402042 | 0.404570 | -0.00253 | 314 | 0.0135 |
| B2 | `scoreonly_b483` | 504 | 356 | 349 | 17 | 10 | 0.420219 | 0.404570 | 0.0156 | 503 | 0.0729 |
| B2 | `tagonly_b483` | 504 | 356 | 354 | 4 | 2 | 0.418379 | 0.404570 | 0.0138 | 314 | 0.0309 |
| B2 | `tagcenter_b483` | 504 | 356 | 360 | 2 | 6 | 0.401002 | 0.404570 | -0.00357 | 314 | 0.0331 |
| B2 | `scorecenter_b483` | 504 | 356 | 353 | 9 | 6 | 0.410884 | 0.404570 | 0.00631 | 503 | 0.0432 |
| B2 | `raw_b483` | 504 | 356 | 356 | 11 | 11 | 0.405156 | 0.404570 | 0.000586 | 503 | 0.074 |
| B2 | `independent_b483` | 504 | 356 | 358 | 0 | 2 | 0.402428 | 0.404570 | -0.00214 | 314 | 0.017 |
| B2 | `constant_b483` | 504 | 356 | 358 | 0 | 2 | 0.402428 | 0.404570 | -0.00214 | 314 | 0.017 |
| B2 | `fixed_b483` | 504 | 356 | 358 | 0 | 2 | 0.402524 | 0.404570 | -0.00205 | 314 | 0.015 |
| B2 | `minority_b483` | 504 | 356 | 361 | 1 | 6 | 0.405693 | 0.404570 | 0.00112 | 503 | 0.0484 |
| B2 | `fitopen_b483` | 504 | 356 | 359 | 0 | 3 | 0.403129 | 0.404570 | -0.00144 | 314 | 0.0144 |
| B2 | `fitscoreonly_b483` | 504 | 356 | 353 | 13 | 10 | 0.424680 | 0.404570 | 0.0201 | 503 | 0.0843 |
| B2 | `fittagcenter_b483` | 504 | 356 | 354 | 4 | 2 | 0.418054 | 0.404570 | 0.0135 | 314 | 0.0305 |
| B2 | `fitscorecenter_b483` | 504 | 356 | 356 | 10 | 10 | 0.408565 | 0.404570 | 0.00399 | 503 | 0.0561 |
| B2 | `fitnodir_b483` | 504 | 356 | 357 | 1 | 2 | 0.405095 | 0.404570 | 0.000525 | 314 | 0.0202 |
| B2 | `adjust` | 504 | 356 | 357 | 2 | 3 | 0.401935 | 0.404570 | -0.00263 | 503 | 0.0386 |
| B2 | `phase112` | 504 | 356 | 357 | 3 | 4 | 0.409405 | 0.404570 | 0.00483 | 503 | 0.0348 |
| B2 | `stage_full` | 504 | 356 | 356 | 4 | 4 | 0.408546 | 0.404570 | 0.00398 | 503 | 0.0425 |
| B2 | `adapter` | 504 | 356 | 356 | 10 | 10 | 0.409156 | 0.404570 | 0.00459 | 504 | 0.065 |
| C1 | `conditional473` | 497 | 380 | 380 | 1 | 1 | 0.335905 | 0.335656 | 0.00025 | 283 | 0.00755 |
| C1 | `motion479` | 497 | 380 | 380 | 2 | 2 | 0.333001 | 0.335656 | -0.00266 | 489 | 0.0193 |
| C1 | `fitshared_b479` | 497 | 380 | 380 | 2 | 2 | 0.332051 | 0.335656 | -0.00361 | 489 | 0.0192 |
| C1 | `compact479` | 497 | 380 | 380 | 2 | 2 | 0.332518 | 0.335656 | -0.00314 | 489 | 0.0249 |
| C1 | `arrival479` | 497 | 380 | 380 | 2 | 2 | 0.332412 | 0.335656 | -0.00324 | 489 | 0.024 |
| C1 | `sharing480` | 497 | 380 | 380 | 2 | 2 | 0.332181 | 0.335656 | -0.00347 | 489 | 0.022 |
| C1 | `separate480` | 497 | 380 | 380 | 2 | 2 | 0.332182 | 0.335656 | -0.00347 | 489 | 0.022 |
| C1 | `opposed480` | 497 | 380 | 380 | 1 | 1 | 0.335894 | 0.335656 | 0.000238 | 489 | 0.0076 |
| C1 | `provenance481` | 497 | 380 | 377 | 4 | 1 | 0.340892 | 0.335656 | 0.00524 | 327 | 0.0116 |
| C1 | `detail481` | 497 | 380 | 378 | 3 | 1 | 0.339766 | 0.335656 | 0.00411 | 283 | 0.00986 |
| C1 | `selective481` | 497 | 380 | 377 | 4 | 1 | 0.342311 | 0.335656 | 0.00666 | 283 | 0.0121 |
| C1 | `spread482` | 497 | 380 | 377 | 4 | 1 | 0.343789 | 0.335656 | 0.00813 | 283 | 0.0142 |
| C1 | `ranking482` | 497 | 380 | 378 | 3 | 1 | 0.340709 | 0.335656 | 0.00505 | 283 | 0.0122 |
| C1 | `absolute482` | 497 | 380 | 380 | 2 | 2 | 0.333976 | 0.335656 | -0.00168 | 494 | 0.0191 |
| C1 | `interaction483` | 497 | 380 | 380 | 1 | 1 | 0.335812 | 0.335656 | 0.000156 | 283 | 0.00709 |
| C1 | `normalized483` | 497 | 380 | 380 | 0 | 0 | 0.334651 | 0.335656 | -0.001 | 283 | 0.00343 |
| C1 | `held_c483` | 497 | 380 | 379 | 1 | 0 | 0.336654 | 0.335656 | 0.000998 | 244 | 0.00504 |
| C1 | `open_c483` | 497 | 380 | 380 | 1 | 1 | 0.336931 | 0.335656 | 0.00128 | 244 | 0.0056 |
| C1 | `static_c483` | 497 | 380 | 381 | 2 | 3 | 0.337511 | 0.335656 | 0.00185 | 494 | 0.0157 |
| C1 | `blind_c483` | 497 | 380 | 380 | 1 | 1 | 0.335864 | 0.335656 | 0.000209 | 283 | 0.00759 |
| C1 | `flip_c483` | 497 | 380 | 380 | 1 | 1 | 0.336339 | 0.335656 | 0.000683 | 283 | 0.014 |
| C1 | `reverse_c483` | 497 | 380 | 380 | 1 | 1 | 0.336339 | 0.335656 | 0.000683 | 283 | 0.014 |
| C1 | `roll_c483` | 497 | 380 | 381 | 2 | 3 | 0.338974 | 0.335656 | 0.00332 | 416 | 0.0167 |
| C1 | `noverify_c483` | 497 | 380 | 377 | 6 | 3 | 0.353348 | 0.335656 | 0.0177 | 497 | 0.0516 |
| C1 | `cut_c483` | 497 | 380 | 380 | 1 | 1 | 0.335783 | 0.335656 | 0.000127 | 244 | 0.00674 |
| C1 | `zero_c483` | 497 | 380 | 380 | 1 | 1 | 0.335905 | 0.335656 | 0.00025 | 283 | 0.00755 |
| C1 | `pastonly_c483` | 497 | 380 | 381 | 0 | 1 | 0.334767 | 0.335656 | -0.000889 | 283 | 0.00458 |
| C1 | `skipfirst_c483` | 497 | 380 | 379 | 1 | 0 | 0.335987 | 0.335656 | 0.000331 | 283 | 0.00343 |
| C1 | `pulse_c483` | 497 | 380 | 380 | 1 | 1 | 0.336438 | 0.335656 | 0.000783 | 244 | 0.00646 |
| C1 | `nodir_c483` | 497 | 380 | 380 | 1 | 1 | 0.335868 | 0.335656 | 0.000212 | 283 | 0.00758 |
| C1 | `plain_c483` | 497 | 380 | 381 | 0 | 1 | 0.335679 | 0.335656 | 2.33e-05 | 283 | 0.00651 |
| C1 | `opposite_c483` | 497 | 380 | 378 | 3 | 1 | 0.336889 | 0.335656 | 0.00123 | 283 | 0.013 |
| C1 | `scoreonly_c483` | 497 | 380 | 374 | 12 | 6 | 0.355106 | 0.335656 | 0.0195 | 494 | 0.0634 |
| C1 | `tagonly_c483` | 497 | 380 | 381 | 6 | 7 | 0.341931 | 0.335656 | 0.00628 | 283 | 0.0398 |
| C1 | `tagcenter_c483` | 497 | 380 | 380 | 5 | 5 | 0.335267 | 0.335656 | -0.000389 | 283 | 0.0257 |
| C1 | `scorecenter_c483` | 497 | 380 | 379 | 4 | 3 | 0.334060 | 0.335656 | -0.0016 | 494 | 0.0285 |
| C1 | `raw_c483` | 497 | 380 | 384 | 6 | 10 | 0.330976 | 0.335656 | -0.00468 | 494 | 0.0513 |
| C1 | `independent_c483` | 497 | 380 | 380 | 1 | 1 | 0.335905 | 0.335656 | 0.00025 | 283 | 0.00755 |
| C1 | `constant_c483` | 497 | 380 | 380 | 1 | 1 | 0.335905 | 0.335656 | 0.00025 | 283 | 0.00755 |
| C1 | `fixed_c483` | 497 | 380 | 380 | 1 | 1 | 0.335858 | 0.335656 | 0.000203 | 283 | 0.00709 |
| C1 | `minority_c483` | 497 | 380 | 378 | 4 | 2 | 0.348587 | 0.335656 | 0.0129 | 494 | 0.0488 |
| C1 | `always_c483` | 497 | 380 | 379 | 1 | 0 | 0.335724 | 0.335656 | 6.78e-05 | 283 | 0.00064 |
| C1 | `invertgate_c483` | 497 | 380 | 380 | 1 | 1 | 0.335850 | 0.335656 | 0.000194 | 283 | 0.00698 |
| C1 | `flatgate_c483` | 497 | 380 | 380 | 0 | 0 | 0.335649 | 0.335656 | -6.49e-06 | 283 | 0.00019 |
| C1 | `nohistory_c483` | 497 | 380 | 380 | 0 | 0 | 0.335651 | 0.335656 | -4.63e-06 | 282 | 1.29e-05 |
| C1 | `fitopen_c483` | 497 | 380 | 380 | 1 | 1 | 0.336962 | 0.335656 | 0.00131 | 283 | 0.00622 |
| C1 | `fitscoreonly_c483` | 497 | 380 | 380 | 1 | 1 | 0.335907 | 0.335656 | 0.000251 | 494 | 0.00756 |
| C1 | `fittagcenter_c483` | 497 | 380 | 377 | 4 | 1 | 0.340457 | 0.335656 | 0.0048 | 283 | 0.00939 |
| C1 | `fitscorecenter_c483` | 497 | 380 | 380 | 1 | 1 | 0.335926 | 0.335656 | 0.000271 | 494 | 0.00762 |
| C1 | `fitnodir_c483` | 497 | 380 | 380 | 1 | 1 | 0.335727 | 0.335656 | 7.11e-05 | 283 | 0.00786 |
| C1 | `fitflatgate_c483` | 497 | 380 | 380 | 1 | 1 | 0.336127 | 0.335656 | 0.000471 | 283 | 0.00254 |
| C1 | `fitnohistory_c483` | 497 | 380 | 379 | 1 | 0 | 0.336134 | 0.335656 | 0.000479 | 283 | 0.00234 |
| C1 | `adjust` | 497 | 380 | 383 | 3 | 6 | 0.334354 | 0.335656 | -0.0013 | 494 | 0.0289 |
| C1 | `phase112` | 497 | 380 | 379 | 4 | 3 | 0.337008 | 0.335656 | 0.00135 | 494 | 0.026 |
| C1 | `stage_full` | 497 | 380 | 377 | 6 | 3 | 0.337616 | 0.335656 | 0.00196 | 494 | 0.0308 |
| C1 | `adapter` | 497 | 380 | 381 | 9 | 10 | 0.336346 | 0.335656 | 0.00069 | 496 | 0.0577 |
| C2 | `conditional473` | 496 | 362 | 361 | 1 | 0 | 0.378093 | 0.378080 | 1.28e-05 | 285 | 0.00568 |
| C2 | `motion479` | 496 | 362 | 362 | 1 | 1 | 0.377948 | 0.378080 | -0.000133 | 488 | 0.00638 |
| C2 | `fitshared_b479` | 496 | 362 | 361 | 1 | 0 | 0.378094 | 0.378080 | 1.37e-05 | 482 | 0.00568 |
| C2 | `compact479` | 496 | 362 | 361 | 1 | 0 | 0.378093 | 0.378080 | 1.29e-05 | 488 | 0.00568 |
| C2 | `arrival479` | 496 | 362 | 361 | 1 | 0 | 0.378075 | 0.378080 | -5.08e-06 | 488 | 0.00575 |
| C2 | `sharing480` | 496 | 362 | 361 | 1 | 0 | 0.378094 | 0.378080 | 1.36e-05 | 488 | 0.00568 |
| C2 | `separate480` | 496 | 362 | 361 | 1 | 0 | 0.378094 | 0.378080 | 1.36e-05 | 488 | 0.00568 |
| C2 | `opposed480` | 496 | 362 | 361 | 1 | 0 | 0.378093 | 0.378080 | 1.28e-05 | 487 | 0.00568 |
| C2 | `provenance481` | 496 | 362 | 362 | 3 | 3 | 0.377800 | 0.378080 | -0.000281 | 333 | 0.0143 |
| C2 | `detail481` | 496 | 362 | 362 | 3 | 3 | 0.377598 | 0.378080 | -0.000482 | 285 | 0.0139 |
| C2 | `selective481` | 496 | 362 | 362 | 3 | 3 | 0.376880 | 0.378080 | -0.0012 | 285 | 0.0136 |
| C2 | `spread482` | 496 | 362 | 362 | 2 | 2 | 0.376538 | 0.378080 | -0.00154 | 285 | 0.0128 |
| C2 | `ranking482` | 496 | 362 | 364 | 1 | 3 | 0.375426 | 0.378080 | -0.00265 | 285 | 0.0103 |
| C2 | `absolute482` | 496 | 362 | 367 | 3 | 8 | 0.375922 | 0.378080 | -0.00216 | 493 | 0.0244 |
| C2 | `interaction483` | 496 | 362 | 361 | 1 | 0 | 0.378089 | 0.378080 | 8.71e-06 | 285 | 0.00567 |
| C2 | `normalized483` | 496 | 362 | 362 | 0 | 0 | 0.378249 | 0.378080 | 0.000169 | 285 | 0.00128 |
| C2 | `held_c483` | 496 | 362 | 362 | 0 | 0 | 0.378338 | 0.378080 | 0.000258 | 246 | 0.00447 |
| C2 | `open_c483` | 496 | 362 | 362 | 0 | 0 | 0.378285 | 0.378080 | 0.000204 | 246 | 0.00453 |
| C2 | `static_c483` | 496 | 362 | 362 | 1 | 1 | 0.377114 | 0.378080 | -0.000966 | 473 | 0.00897 |
| C2 | `blind_c483` | 496 | 362 | 362 | 0 | 0 | 0.377547 | 0.378080 | -0.000533 | 285 | 0.00541 |
| C2 | `flip_c483` | 496 | 362 | 360 | 2 | 0 | 0.378328 | 0.378080 | 0.000248 | 285 | 0.0103 |
| C2 | `reverse_c483` | 496 | 362 | 360 | 2 | 0 | 0.378252 | 0.378080 | 0.000171 | 285 | 0.0106 |
| C2 | `roll_c483` | 496 | 362 | 360 | 2 | 0 | 0.377384 | 0.378080 | -0.000696 | 461 | 0.014 |
| C2 | `noverify_c483` | 496 | 362 | 357 | 8 | 3 | 0.390178 | 0.378080 | 0.0121 | 496 | 0.0495 |
| C2 | `cut_c483` | 496 | 362 | 361 | 1 | 0 | 0.378349 | 0.378080 | 0.000269 | 246 | 0.00524 |
| C2 | `zero_c483` | 496 | 362 | 361 | 1 | 0 | 0.378093 | 0.378080 | 1.28e-05 | 285 | 0.00568 |
| C2 | `pastonly_c483` | 496 | 362 | 361 | 1 | 0 | 0.377870 | 0.378080 | -0.00021 | 285 | 0.00253 |
| C2 | `skipfirst_c483` | 496 | 362 | 362 | 0 | 0 | 0.377618 | 0.378080 | -0.000463 | 285 | 0.00178 |
| C2 | `pulse_c483` | 496 | 362 | 361 | 1 | 0 | 0.378553 | 0.378080 | 0.000473 | 246 | 0.00467 |
| C2 | `nodir_c483` | 496 | 362 | 362 | 0 | 0 | 0.377677 | 0.378080 | -0.000404 | 285 | 0.00437 |
| C2 | `plain_c483` | 496 | 362 | 361 | 1 | 0 | 0.378070 | 0.378080 | -1.05e-05 | 285 | 0.00488 |
| C2 | `opposite_c483` | 496 | 362 | 362 | 0 | 0 | 0.377145 | 0.378080 | -0.000935 | 285 | 0.0074 |
| C2 | `scoreonly_c483` | 496 | 362 | 363 | 10 | 11 | 0.376357 | 0.378080 | -0.00172 | 493 | 0.0457 |
| C2 | `tagonly_c483` | 496 | 362 | 342 | 20 | 0 | 0.426687 | 0.378080 | 0.0486 | 285 | 0.0524 |
| C2 | `tagcenter_c483` | 496 | 362 | 356 | 6 | 0 | 0.393450 | 0.378080 | 0.0154 | 285 | 0.0243 |
| C2 | `scorecenter_c483` | 496 | 362 | 367 | 5 | 10 | 0.377692 | 0.378080 | -0.000388 | 493 | 0.021 |
| C2 | `raw_c483` | 496 | 362 | 357 | 12 | 7 | 0.392445 | 0.378080 | 0.0144 | 493 | 0.0425 |
| C2 | `independent_c483` | 496 | 362 | 361 | 1 | 0 | 0.378093 | 0.378080 | 1.28e-05 | 285 | 0.00568 |
| C2 | `constant_c483` | 496 | 362 | 361 | 1 | 0 | 0.378093 | 0.378080 | 1.28e-05 | 285 | 0.00568 |
| C2 | `fixed_c483` | 496 | 362 | 361 | 1 | 0 | 0.378074 | 0.378080 | -6.6e-06 | 285 | 0.00526 |
| C2 | `minority_c483` | 496 | 362 | 353 | 11 | 2 | 0.394103 | 0.378080 | 0.016 | 493 | 0.0601 |
| C2 | `always_c483` | 496 | 362 | 363 | 0 | 1 | 0.378121 | 0.378080 | 4.04e-05 | 285 | 0.00208 |
| C2 | `invertgate_c483` | 496 | 362 | 362 | 0 | 0 | 0.378076 | 0.378080 | -4.65e-06 | 285 | 0.00384 |
| C2 | `flatgate_c483` | 496 | 362 | 362 | 0 | 0 | 0.378084 | 0.378080 | 3.97e-06 | 285 | 0.000313 |
| C2 | `nohistory_c483` | 496 | 362 | 362 | 0 | 0 | 0.378074 | 0.378080 | -6.76e-06 | 285 | 0.00033 |
| C2 | `fitopen_c483` | 496 | 362 | 362 | 0 | 0 | 0.378381 | 0.378080 | 0.000301 | 285 | 0.00564 |
| C2 | `fitscoreonly_c483` | 496 | 362 | 361 | 10 | 9 | 0.381944 | 0.378080 | 0.00386 | 493 | 0.023 |
| C2 | `fittagcenter_c483` | 496 | 362 | 362 | 1 | 1 | 0.375951 | 0.378080 | -0.00213 | 285 | 0.00969 |
| C2 | `fitscorecenter_c483` | 496 | 362 | 362 | 10 | 10 | 0.379652 | 0.378080 | 0.00157 | 493 | 0.0262 |
| C2 | `fitnodir_c483` | 496 | 362 | 361 | 1 | 0 | 0.377925 | 0.378080 | -0.000156 | 285 | 0.00415 |
| C2 | `fitflatgate_c483` | 496 | 362 | 362 | 0 | 0 | 0.377920 | 0.378080 | -0.000161 | 285 | 0.00145 |
| C2 | `fitnohistory_c483` | 496 | 362 | 362 | 0 | 0 | 0.378309 | 0.378080 | 0.000228 | 285 | 0.00112 |
| C2 | `adjust` | 496 | 362 | 361 | 4 | 3 | 0.380783 | 0.378080 | 0.0027 | 493 | 0.0326 |
| C2 | `phase112` | 496 | 362 | 362 | 3 | 3 | 0.376618 | 0.378080 | -0.00146 | 493 | 0.0232 |
| C2 | `stage_full` | 496 | 362 | 363 | 5 | 6 | 0.376937 | 0.378080 | -0.00114 | 493 | 0.036 |
| C2 | `adapter` | 496 | 362 | 353 | 20 | 11 | 0.402213 | 0.378080 | 0.0241 | 494 | 0.074 |

T+2부터 누적 경로와 출력 대조의 동시 적중을 비교한다. 같은 점수 출력과 V 누적 출력은 T+1에서 같은 계수로 P와 일치한다.

| 평가 | 대조 | 판독 | P 동시 | 대조 동시 | 고침 | 잃음 | P Brier | 대조 Brier | Brier 이득 |
|---|---|---|---|---|---|---|---|---|---|
| A1 | `conditional473` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402000 | -0.000341 |
| A1 | `motion479` | 480 | 342 | 340 | 2 | 0 | 0.402340 | 0.404006 | 0.00167 |
| A1 | `fitshared_b479` | 480 | 342 | 341 | 1 | 0 | 0.402340 | 0.404025 | 0.00168 |
| A1 | `compact479` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.403792 | 0.00145 |
| A1 | `arrival479` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.403569 | 0.00123 |
| A1 | `sharing480` | 480 | 342 | 341 | 1 | 0 | 0.402340 | 0.403940 | 0.0016 |
| A1 | `separate480` | 480 | 342 | 341 | 1 | 0 | 0.402340 | 0.403940 | 0.0016 |
| A1 | `opposed480` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.401999 | -0.000341 |
| A1 | `provenance481` | 480 | 342 | 344 | 1 | 3 | 0.402340 | 0.401628 | -0.000713 |
| A1 | `detail481` | 480 | 342 | 342 | 2 | 2 | 0.402340 | 0.401501 | -0.000839 |
| A1 | `selective481` | 480 | 342 | 343 | 2 | 3 | 0.402340 | 0.401693 | -0.000647 |
| A1 | `spread482` | 480 | 342 | 342 | 2 | 2 | 0.402340 | 0.402745 | 0.000405 |
| A1 | `ranking482` | 480 | 342 | 342 | 2 | 2 | 0.402340 | 0.402464 | 0.000124 |
| A1 | `absolute482` | 480 | 342 | 343 | 2 | 3 | 0.402340 | 0.399786 | -0.00255 |
| A1 | `held_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402097 | -0.000243 |
| A1 | `open_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402092 | -0.000248 |
| A1 | `static_a483` | 480 | 342 | 342 | 1 | 1 | 0.402340 | 0.402674 | 0.000333 |
| A1 | `blind_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402015 | -0.000325 |
| A1 | `flip_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.401688 | -0.000653 |
| A1 | `reverse_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.401688 | -0.000653 |
| A1 | `roll_a483` | 480 | 342 | 340 | 2 | 0 | 0.402340 | 0.402476 | 0.000135 |
| A1 | `noverify_a483` | 480 | 342 | 334 | 12 | 4 | 0.402340 | 0.413373 | 0.011 |
| A1 | `cut_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402000 | -0.000341 |
| A1 | `zero_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402000 | -0.000341 |
| A1 | `pastonly_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402244 | -9.65e-05 |
| A1 | `skipfirst_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402292 | -4.81e-05 |
| A1 | `pulse_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402046 | -0.000295 |
| A1 | `nodir_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402016 | -0.000325 |
| A1 | `plain_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402060 | -0.00028 |
| A1 | `opposite_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.401683 | -0.000658 |
| A1 | `scoreonly_a483` | 480 | 342 | 343 | 2 | 3 | 0.402340 | 0.399027 | -0.00331 |
| A1 | `tagonly_a483` | 480 | 342 | 342 | 2 | 2 | 0.402340 | 0.401568 | -0.000772 |
| A1 | `tagcenter_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402309 | -3.17e-05 |
| A1 | `scorecenter_a483` | 480 | 342 | 342 | 1 | 1 | 0.402340 | 0.401842 | -0.000498 |
| A1 | `raw_a483` | 480 | 342 | 342 | 1 | 1 | 0.402340 | 0.401823 | -0.000517 |
| A1 | `independent_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402000 | -0.000341 |
| A1 | `constant_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402000 | -0.000341 |
| A1 | `fitopen_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.402016 | -0.000324 |
| A1 | `fitscoreonly_a483` | 480 | 342 | 342 | 3 | 3 | 0.402340 | 0.399498 | -0.00284 |
| A1 | `fittagcenter_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.401942 | -0.000398 |
| A1 | `fitscorecenter_a483` | 480 | 342 | 341 | 2 | 1 | 0.402340 | 0.401984 | -0.000357 |
| A1 | `fitnodir_a483` | 480 | 342 | 342 | 0 | 0 | 0.402340 | 0.401999 | -0.000341 |
| A1 | `adjust` | 480 | 342 | 342 | 3 | 3 | 0.402340 | 0.397303 | -0.00504 |
| A1 | `phase112` | 480 | 342 | 340 | 4 | 2 | 0.402340 | 0.409894 | 0.00755 |
| A1 | `stage_full` | 480 | 342 | 339 | 5 | 2 | 0.402340 | 0.405006 | 0.00267 |
| A1 | `adapter` | 480 | 342 | 332 | 15 | 5 | 0.402340 | 0.413302 | 0.011 |
| A2 | `conditional473` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402423 | -0.000161 |
| A2 | `motion479` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402424 | -0.000159 |
| A2 | `fitshared_b479` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402232 | -0.000351 |
| A2 | `compact479` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402423 | -0.000161 |
| A2 | `arrival479` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402423 | -0.00016 |
| A2 | `sharing480` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402422 | -0.000162 |
| A2 | `separate480` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402422 | -0.000162 |
| A2 | `opposed480` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402422 | -0.000161 |
| A2 | `provenance481` | 382 | 278 | 280 | 0 | 2 | 0.402584 | 0.400511 | -0.00207 |
| A2 | `detail481` | 382 | 278 | 278 | 1 | 1 | 0.402584 | 0.401765 | -0.000819 |
| A2 | `selective481` | 382 | 278 | 280 | 0 | 2 | 0.402584 | 0.401260 | -0.00132 |
| A2 | `spread482` | 382 | 278 | 280 | 0 | 2 | 0.402584 | 0.401871 | -0.000712 |
| A2 | `ranking482` | 382 | 278 | 279 | 1 | 2 | 0.402584 | 0.402221 | -0.000363 |
| A2 | `absolute482` | 382 | 278 | 278 | 1 | 1 | 0.402584 | 0.403539 | 0.000956 |
| A2 | `held_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402395 | -0.000189 |
| A2 | `open_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402398 | -0.000185 |
| A2 | `static_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402161 | -0.000422 |
| A2 | `blind_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402434 | -0.000149 |
| A2 | `flip_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402239 | -0.000344 |
| A2 | `reverse_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402239 | -0.000344 |
| A2 | `roll_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.401798 | -0.000786 |
| A2 | `noverify_a483` | 382 | 278 | 266 | 13 | 1 | 0.402584 | 0.433424 | 0.0308 |
| A2 | `cut_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402423 | -0.000161 |
| A2 | `zero_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402423 | -0.000161 |
| A2 | `pastonly_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402619 | 3.52e-05 |
| A2 | `skipfirst_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402524 | -5.92e-05 |
| A2 | `pulse_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402481 | -0.000102 |
| A2 | `nodir_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402432 | -0.000152 |
| A2 | `plain_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402442 | -0.000141 |
| A2 | `opposite_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402357 | -0.000226 |
| A2 | `scoreonly_a483` | 382 | 278 | 276 | 5 | 3 | 0.402584 | 0.403827 | 0.00124 |
| A2 | `tagonly_a483` | 382 | 278 | 279 | 0 | 1 | 0.402584 | 0.402144 | -0.00044 |
| A2 | `tagcenter_a483` | 382 | 278 | 277 | 1 | 0 | 0.402584 | 0.402845 | 0.000262 |
| A2 | `scorecenter_a483` | 382 | 278 | 276 | 2 | 0 | 0.402584 | 0.402676 | 9.22e-05 |
| A2 | `raw_a483` | 382 | 278 | 275 | 3 | 0 | 0.402584 | 0.402931 | 0.000347 |
| A2 | `independent_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402423 | -0.000161 |
| A2 | `constant_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402423 | -0.000161 |
| A2 | `fitopen_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402445 | -0.000138 |
| A2 | `fitscoreonly_a483` | 382 | 278 | 276 | 2 | 0 | 0.402584 | 0.404644 | 0.00206 |
| A2 | `fittagcenter_a483` | 382 | 278 | 277 | 1 | 0 | 0.402584 | 0.402539 | -4.43e-05 |
| A2 | `fitscorecenter_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.401905 | -0.000678 |
| A2 | `fitnodir_a483` | 382 | 278 | 278 | 0 | 0 | 0.402584 | 0.402425 | -0.000159 |
| A2 | `adjust` | 382 | 278 | 281 | 1 | 4 | 0.402584 | 0.399829 | -0.00275 |
| A2 | `phase112` | 382 | 278 | 275 | 5 | 2 | 0.402584 | 0.406701 | 0.00412 |
| A2 | `stage_full` | 382 | 278 | 278 | 5 | 5 | 0.402584 | 0.405257 | 0.00267 |
| A2 | `adapter` | 382 | 278 | 274 | 7 | 3 | 0.402584 | 0.411312 | 0.00873 |
| B1 | `conditional473` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402067 | -0.00242 |
| B1 | `motion479` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402136 | -0.00235 |
| B1 | `fitshared_b479` | 466 | 329 | 325 | 7 | 3 | 0.404484 | 0.402308 | -0.00218 |
| B1 | `compact479` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402141 | -0.00234 |
| B1 | `arrival479` | 466 | 329 | 325 | 7 | 3 | 0.404484 | 0.402451 | -0.00203 |
| B1 | `sharing480` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402320 | -0.00216 |
| B1 | `separate480` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402320 | -0.00216 |
| B1 | `opposed480` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402057 | -0.00243 |
| B1 | `provenance481` | 466 | 329 | 330 | 4 | 5 | 0.404484 | 0.399797 | -0.00469 |
| B1 | `detail481` | 466 | 329 | 331 | 3 | 5 | 0.404484 | 0.399615 | -0.00487 |
| B1 | `selective481` | 466 | 329 | 331 | 3 | 5 | 0.404484 | 0.399597 | -0.00489 |
| B1 | `spread482` | 466 | 329 | 329 | 5 | 5 | 0.404484 | 0.400013 | -0.00447 |
| B1 | `ranking482` | 466 | 329 | 330 | 3 | 4 | 0.404484 | 0.399275 | -0.00521 |
| B1 | `absolute482` | 466 | 329 | 325 | 10 | 6 | 0.404484 | 0.402021 | -0.00246 |
| B1 | `interaction483` | 466 | 329 | 327 | 5 | 3 | 0.404484 | 0.401886 | -0.0026 |
| B1 | `held_b483` | 466 | 329 | 328 | 5 | 4 | 0.404484 | 0.402094 | -0.00239 |
| B1 | `open_b483` | 466 | 329 | 329 | 4 | 4 | 0.404484 | 0.400697 | -0.00379 |
| B1 | `static_b483` | 466 | 329 | 328 | 6 | 5 | 0.404484 | 0.404467 | -1.72e-05 |
| B1 | `blind_b483` | 466 | 329 | 324 | 8 | 3 | 0.404484 | 0.414467 | 0.00998 |
| B1 | `flip_b483` | 466 | 329 | 330 | 5 | 6 | 0.404484 | 0.402025 | -0.00246 |
| B1 | `reverse_b483` | 466 | 329 | 330 | 5 | 6 | 0.404484 | 0.402025 | -0.00246 |
| B1 | `roll_b483` | 466 | 329 | 325 | 6 | 2 | 0.404484 | 0.405635 | 0.00115 |
| B1 | `noverify_b483` | 466 | 329 | 316 | 17 | 4 | 0.404484 | 0.421043 | 0.0166 |
| B1 | `cut_b483` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402067 | -0.00242 |
| B1 | `zero_b483` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402067 | -0.00242 |
| B1 | `pastonly_b483` | 466 | 329 | 326 | 3 | 0 | 0.404484 | 0.405352 | 0.000868 |
| B1 | `skipfirst_b483` | 466 | 329 | 320 | 10 | 1 | 0.404484 | 0.409491 | 0.00501 |
| B1 | `pulse_b483` | 466 | 329 | 328 | 5 | 4 | 0.404484 | 0.400998 | -0.00349 |
| B1 | `nodir_b483` | 466 | 329 | 324 | 8 | 3 | 0.404484 | 0.416874 | 0.0124 |
| B1 | `plain_b483` | 466 | 329 | 330 | 2 | 3 | 0.404484 | 0.403549 | -0.000935 |
| B1 | `opposite_b483` | 466 | 329 | 328 | 6 | 5 | 0.404484 | 0.403768 | -0.000716 |
| B1 | `scoreonly_b483` | 466 | 329 | 322 | 14 | 7 | 0.404484 | 0.417275 | 0.0128 |
| B1 | `tagonly_b483` | 466 | 329 | 329 | 4 | 4 | 0.404484 | 0.406641 | 0.00216 |
| B1 | `tagcenter_b483` | 466 | 329 | 322 | 8 | 1 | 0.404484 | 0.408200 | 0.00372 |
| B1 | `scorecenter_b483` | 466 | 329 | 320 | 13 | 4 | 0.404484 | 0.404588 | 0.000104 |
| B1 | `raw_b483` | 466 | 329 | 324 | 10 | 5 | 0.404484 | 0.407108 | 0.00262 |
| B1 | `independent_b483` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402067 | -0.00242 |
| B1 | `constant_b483` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402067 | -0.00242 |
| B1 | `fixed_b483` | 466 | 329 | 327 | 5 | 3 | 0.404484 | 0.402003 | -0.00248 |
| B1 | `minority_b483` | 466 | 329 | 328 | 6 | 5 | 0.404484 | 0.406712 | 0.00223 |
| B1 | `fitopen_b483` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.404253 | -0.000231 |
| B1 | `fitscoreonly_b483` | 466 | 329 | 324 | 12 | 7 | 0.404484 | 0.405774 | 0.00129 |
| B1 | `fittagcenter_b483` | 466 | 329 | 325 | 6 | 2 | 0.404484 | 0.405353 | 0.000869 |
| B1 | `fitscorecenter_b483` | 466 | 329 | 323 | 11 | 5 | 0.404484 | 0.404821 | 0.000337 |
| B1 | `fitnodir_b483` | 466 | 329 | 326 | 6 | 3 | 0.404484 | 0.402050 | -0.00243 |
| B1 | `adjust` | 466 | 329 | 324 | 9 | 4 | 0.404484 | 0.404377 | -0.000107 |
| B1 | `phase112` | 466 | 329 | 323 | 12 | 6 | 0.404484 | 0.409102 | 0.00462 |
| B1 | `stage_full` | 466 | 329 | 325 | 10 | 6 | 0.404484 | 0.409087 | 0.0046 |
| B1 | `adapter` | 466 | 329 | 321 | 16 | 8 | 0.404484 | 0.414006 | 0.00952 |
| B2 | `conditional473` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.415026 | -0.00247 |
| B2 | `motion479` | 440 | 304 | 307 | 0 | 3 | 0.417495 | 0.414163 | -0.00333 |
| B2 | `fitshared_b479` | 440 | 304 | 307 | 0 | 3 | 0.417495 | 0.414818 | -0.00268 |
| B2 | `compact479` | 440 | 304 | 309 | 0 | 5 | 0.417495 | 0.414640 | -0.00286 |
| B2 | `arrival479` | 440 | 304 | 307 | 0 | 3 | 0.417495 | 0.414691 | -0.0028 |
| B2 | `sharing480` | 440 | 304 | 307 | 0 | 3 | 0.417495 | 0.414712 | -0.00278 |
| B2 | `separate480` | 440 | 304 | 307 | 0 | 3 | 0.417495 | 0.414712 | -0.00278 |
| B2 | `opposed480` | 440 | 304 | 309 | 0 | 5 | 0.417495 | 0.414410 | -0.00309 |
| B2 | `provenance481` | 440 | 304 | 306 | 1 | 3 | 0.417495 | 0.418095 | 0.0006 |
| B2 | `detail481` | 440 | 304 | 306 | 1 | 3 | 0.417495 | 0.418497 | 0.001 |
| B2 | `selective481` | 440 | 304 | 306 | 1 | 3 | 0.417495 | 0.418495 | 0.001 |
| B2 | `spread482` | 440 | 304 | 305 | 1 | 2 | 0.417495 | 0.419442 | 0.00195 |
| B2 | `ranking482` | 440 | 304 | 305 | 1 | 2 | 0.417495 | 0.418398 | 0.000903 |
| B2 | `absolute482` | 440 | 304 | 307 | 4 | 7 | 0.417495 | 0.415699 | -0.0018 |
| B2 | `interaction483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.415099 | -0.0024 |
| B2 | `held_b483` | 440 | 304 | 305 | 0 | 1 | 0.417495 | 0.415299 | -0.0022 |
| B2 | `open_b483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.416270 | -0.00123 |
| B2 | `static_b483` | 440 | 304 | 307 | 1 | 4 | 0.417495 | 0.424435 | 0.00694 |
| B2 | `blind_b483` | 440 | 304 | 305 | 1 | 2 | 0.417495 | 0.415507 | -0.00199 |
| B2 | `flip_b483` | 440 | 304 | 303 | 3 | 2 | 0.417495 | 0.426135 | 0.00864 |
| B2 | `reverse_b483` | 440 | 304 | 303 | 3 | 2 | 0.417495 | 0.426135 | 0.00864 |
| B2 | `roll_b483` | 440 | 304 | 307 | 0 | 3 | 0.417495 | 0.415683 | -0.00181 |
| B2 | `noverify_b483` | 440 | 304 | 303 | 8 | 7 | 0.417495 | 0.426350 | 0.00886 |
| B2 | `cut_b483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.415026 | -0.00247 |
| B2 | `zero_b483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.415026 | -0.00247 |
| B2 | `pastonly_b483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.416058 | -0.00144 |
| B2 | `skipfirst_b483` | 440 | 304 | 303 | 1 | 0 | 0.417495 | 0.419883 | 0.00239 |
| B2 | `pulse_b483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.414763 | -0.00273 |
| B2 | `nodir_b483` | 440 | 304 | 304 | 1 | 1 | 0.417495 | 0.415439 | -0.00206 |
| B2 | `plain_b483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.414938 | -0.00256 |
| B2 | `opposite_b483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.414020 | -0.00348 |
| B2 | `scoreonly_b483` | 440 | 304 | 299 | 14 | 9 | 0.417495 | 0.432651 | 0.0152 |
| B2 | `tagonly_b483` | 440 | 304 | 302 | 4 | 2 | 0.417495 | 0.431996 | 0.0145 |
| B2 | `tagcenter_b483` | 440 | 304 | 308 | 2 | 6 | 0.417495 | 0.414256 | -0.00324 |
| B2 | `scorecenter_b483` | 440 | 304 | 304 | 6 | 6 | 0.417495 | 0.422043 | 0.00455 |
| B2 | `raw_b483` | 440 | 304 | 307 | 8 | 11 | 0.417495 | 0.416253 | -0.00124 |
| B2 | `independent_b483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.415026 | -0.00247 |
| B2 | `constant_b483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.415026 | -0.00247 |
| B2 | `fixed_b483` | 440 | 304 | 306 | 0 | 2 | 0.417495 | 0.415113 | -0.00238 |
| B2 | `minority_b483` | 440 | 304 | 309 | 1 | 6 | 0.417495 | 0.418298 | 0.000802 |
| B2 | `fitopen_b483` | 440 | 304 | 307 | 0 | 3 | 0.417495 | 0.415860 | -0.00163 |
| B2 | `fitscoreonly_b483` | 440 | 304 | 303 | 10 | 9 | 0.417495 | 0.436201 | 0.0187 |
| B2 | `fittagcenter_b483` | 440 | 304 | 302 | 4 | 2 | 0.417495 | 0.431677 | 0.0142 |
| B2 | `fitscorecenter_b483` | 440 | 304 | 307 | 7 | 10 | 0.417495 | 0.418948 | 0.00145 |
| B2 | `fitnodir_b483` | 440 | 304 | 305 | 1 | 2 | 0.417495 | 0.417832 | 0.000336 |
| B2 | `adjust` | 440 | 304 | 306 | 1 | 3 | 0.417495 | 0.413326 | -0.00417 |
| B2 | `phase112` | 440 | 304 | 305 | 3 | 4 | 0.417495 | 0.423384 | 0.00589 |
| B2 | `stage_full` | 440 | 304 | 305 | 3 | 4 | 0.417495 | 0.421195 | 0.0037 |
| B2 | `adapter` | 440 | 304 | 304 | 9 | 9 | 0.417495 | 0.421024 | 0.00353 |
| C1 | `conditional473` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321202 | 0.000146 |
| C1 | `motion479` | 433 | 337 | 337 | 2 | 2 | 0.321056 | 0.317946 | -0.00311 |
| C1 | `fitshared_b479` | 433 | 337 | 337 | 2 | 2 | 0.321056 | 0.316873 | -0.00418 |
| C1 | `compact479` | 433 | 337 | 337 | 2 | 2 | 0.321056 | 0.317384 | -0.00367 |
| C1 | `arrival479` | 433 | 337 | 337 | 2 | 2 | 0.321056 | 0.317258 | -0.0038 |
| C1 | `sharing480` | 433 | 337 | 337 | 2 | 2 | 0.321056 | 0.317012 | -0.00404 |
| C1 | `separate480` | 433 | 337 | 337 | 2 | 2 | 0.321056 | 0.317014 | -0.00404 |
| C1 | `opposed480` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321189 | 0.000133 |
| C1 | `provenance481` | 433 | 337 | 334 | 4 | 1 | 0.321056 | 0.326959 | 0.0059 |
| C1 | `detail481` | 433 | 337 | 335 | 3 | 1 | 0.321056 | 0.325619 | 0.00456 |
| C1 | `selective481` | 433 | 337 | 334 | 4 | 1 | 0.321056 | 0.328530 | 0.00747 |
| C1 | `spread482` | 433 | 337 | 334 | 4 | 1 | 0.321056 | 0.330225 | 0.00917 |
| C1 | `ranking482` | 433 | 337 | 335 | 3 | 1 | 0.321056 | 0.326763 | 0.00571 |
| C1 | `absolute482` | 433 | 337 | 337 | 2 | 2 | 0.321056 | 0.318433 | -0.00262 |
| C1 | `interaction483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321090 | 3.42e-05 |
| C1 | `normalized483` | 433 | 337 | 337 | 0 | 0 | 0.321056 | 0.319828 | -0.00123 |
| C1 | `held_c483` | 433 | 337 | 336 | 1 | 0 | 0.321056 | 0.322201 | 0.00115 |
| C1 | `open_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.322520 | 0.00146 |
| C1 | `static_c483` | 433 | 337 | 338 | 2 | 3 | 0.321056 | 0.323012 | 0.00196 |
| C1 | `blind_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321156 | 9.98e-05 |
| C1 | `flip_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321487 | 0.000431 |
| C1 | `reverse_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321487 | 0.000431 |
| C1 | `roll_c483` | 433 | 337 | 338 | 2 | 3 | 0.321056 | 0.324252 | 0.0032 |
| C1 | `noverify_c483` | 433 | 337 | 334 | 5 | 2 | 0.321056 | 0.337232 | 0.0162 |
| C1 | `cut_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321202 | 0.000146 |
| C1 | `zero_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321202 | 0.000146 |
| C1 | `pastonly_c483` | 433 | 337 | 338 | 0 | 1 | 0.321056 | 0.319895 | -0.00116 |
| C1 | `skipfirst_c483` | 433 | 337 | 336 | 1 | 0 | 0.321056 | 0.321295 | 0.000239 |
| C1 | `pulse_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321954 | 0.000898 |
| C1 | `nodir_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321160 | 0.000104 |
| C1 | `plain_c483` | 433 | 337 | 338 | 0 | 1 | 0.321056 | 0.320951 | -0.000105 |
| C1 | `opposite_c483` | 433 | 337 | 335 | 3 | 1 | 0.321056 | 0.322396 | 0.00134 |
| C1 | `scoreonly_c483` | 433 | 337 | 331 | 12 | 6 | 0.321056 | 0.341758 | 0.0207 |
| C1 | `tagonly_c483` | 433 | 337 | 339 | 5 | 7 | 0.321056 | 0.327562 | 0.00651 |
| C1 | `tagcenter_c483` | 433 | 337 | 338 | 4 | 5 | 0.321056 | 0.320462 | -0.000594 |
| C1 | `scorecenter_c483` | 433 | 337 | 336 | 4 | 3 | 0.321056 | 0.318282 | -0.00277 |
| C1 | `raw_c483` | 433 | 337 | 341 | 6 | 10 | 0.321056 | 0.314702 | -0.00635 |
| C1 | `independent_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321202 | 0.000146 |
| C1 | `constant_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321202 | 0.000146 |
| C1 | `fixed_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321153 | 9.72e-05 |
| C1 | `minority_c483` | 433 | 337 | 335 | 4 | 2 | 0.321056 | 0.335214 | 0.0142 |
| C1 | `always_c483` | 433 | 337 | 336 | 1 | 0 | 0.321056 | 0.321143 | 8.69e-05 |
| C1 | `invertgate_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321154 | 9.78e-05 |
| C1 | `flatgate_c483` | 433 | 337 | 337 | 0 | 0 | 0.321056 | 0.321046 | -9.68e-06 |
| C1 | `nohistory_c483` | 433 | 337 | 337 | 0 | 0 | 0.321056 | 0.321051 | -5.13e-06 |
| C1 | `fitopen_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.322661 | 0.0016 |
| C1 | `fitscoreonly_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321204 | 0.000148 |
| C1 | `fittagcenter_c483` | 433 | 337 | 334 | 4 | 1 | 0.321056 | 0.326437 | 0.00538 |
| C1 | `fitscorecenter_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321228 | 0.000172 |
| C1 | `fitnodir_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321001 | -5.5e-05 |
| C1 | `fitflatgate_c483` | 433 | 337 | 337 | 1 | 1 | 0.321056 | 0.321565 | 0.000509 |
| C1 | `fitnohistory_c483` | 433 | 337 | 336 | 1 | 0 | 0.321056 | 0.321582 | 0.000526 |
| C1 | `adjust` | 433 | 337 | 339 | 3 | 5 | 0.321056 | 0.319441 | -0.00161 |
| C1 | `phase112` | 433 | 337 | 336 | 4 | 3 | 0.321056 | 0.322607 | 0.00155 |
| C1 | `stage_full` | 433 | 337 | 334 | 6 | 3 | 0.321056 | 0.322945 | 0.00189 |
| C1 | `adapter` | 433 | 337 | 338 | 9 | 10 | 0.321056 | 0.320818 | -0.000238 |
| C2 | `conditional473` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376550 | 0.000309 |
| C2 | `motion479` | 432 | 316 | 316 | 1 | 1 | 0.376241 | 0.376365 | 0.000124 |
| C2 | `fitshared_b479` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376551 | 0.00031 |
| C2 | `compact479` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376550 | 0.000309 |
| C2 | `arrival479` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376529 | 0.000288 |
| C2 | `sharing480` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376551 | 0.00031 |
| C2 | `separate480` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376551 | 0.00031 |
| C2 | `opposed480` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376550 | 0.000309 |
| C2 | `provenance481` | 432 | 316 | 316 | 3 | 3 | 0.376241 | 0.376415 | 0.000174 |
| C2 | `detail481` | 432 | 316 | 316 | 3 | 3 | 0.376241 | 0.376226 | -1.53e-05 |
| C2 | `selective481` | 432 | 316 | 316 | 3 | 3 | 0.376241 | 0.375377 | -0.000864 |
| C2 | `spread482` | 432 | 316 | 316 | 2 | 2 | 0.376241 | 0.374972 | -0.00127 |
| C2 | `ranking482` | 432 | 316 | 318 | 1 | 3 | 0.376241 | 0.374151 | -0.00209 |
| C2 | `absolute482` | 432 | 316 | 319 | 3 | 6 | 0.376241 | 0.374320 | -0.00192 |
| C2 | `interaction483` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376547 | 0.000305 |
| C2 | `normalized483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376372 | 0.000131 |
| C2 | `held_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376537 | 0.000296 |
| C2 | `open_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376476 | 0.000234 |
| C2 | `static_c483` | 432 | 316 | 316 | 1 | 1 | 0.376241 | 0.375284 | -0.000957 |
| C2 | `blind_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.375974 | -0.000268 |
| C2 | `flip_c483` | 432 | 316 | 314 | 2 | 0 | 0.376241 | 0.377084 | 0.000843 |
| C2 | `reverse_c483` | 432 | 316 | 314 | 2 | 0 | 0.376241 | 0.377003 | 0.000762 |
| C2 | `roll_c483` | 432 | 316 | 314 | 2 | 0 | 0.376241 | 0.375697 | -0.000544 |
| C2 | `noverify_c483` | 432 | 316 | 311 | 7 | 2 | 0.376241 | 0.387719 | 0.0115 |
| C2 | `cut_c483` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376550 | 0.000309 |
| C2 | `zero_c483` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376550 | 0.000309 |
| C2 | `pastonly_c483` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376294 | 5.3e-05 |
| C2 | `skipfirst_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376004 | -0.000237 |
| C2 | `pulse_c483` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376784 | 0.000543 |
| C2 | `nodir_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376118 | -0.000124 |
| C2 | `plain_c483` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376502 | 0.00026 |
| C2 | `opposite_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.375576 | -0.000665 |
| C2 | `scoreonly_c483` | 432 | 316 | 315 | 9 | 8 | 0.376241 | 0.374253 | -0.00199 |
| C2 | `tagonly_c483` | 432 | 316 | 296 | 20 | 0 | 0.376241 | 0.432169 | 0.0559 |
| C2 | `tagcenter_c483` | 432 | 316 | 310 | 6 | 0 | 0.376241 | 0.393870 | 0.0176 |
| C2 | `scorecenter_c483` | 432 | 316 | 319 | 4 | 7 | 0.376241 | 0.375842 | -0.000399 |
| C2 | `raw_c483` | 432 | 316 | 309 | 11 | 4 | 0.376241 | 0.392809 | 0.0166 |
| C2 | `independent_c483` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376550 | 0.000309 |
| C2 | `constant_c483` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376550 | 0.000309 |
| C2 | `fixed_c483` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376515 | 0.000274 |
| C2 | `minority_c483` | 432 | 316 | 307 | 11 | 2 | 0.376241 | 0.394913 | 0.0187 |
| C2 | `always_c483` | 432 | 316 | 317 | 0 | 1 | 0.376241 | 0.376168 | -7.34e-05 |
| C2 | `invertgate_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376418 | 0.000177 |
| C2 | `flatgate_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376248 | 6.61e-06 |
| C2 | `nohistory_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376237 | -4.63e-06 |
| C2 | `fitopen_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376663 | 0.000422 |
| C2 | `fitscoreonly_c483` | 432 | 316 | 312 | 10 | 6 | 0.376241 | 0.381574 | 0.00533 |
| C2 | `fittagcenter_c483` | 432 | 316 | 316 | 1 | 1 | 0.376241 | 0.374319 | -0.00192 |
| C2 | `fitscorecenter_c483` | 432 | 316 | 314 | 9 | 7 | 0.376241 | 0.378098 | 0.00186 |
| C2 | `fitnodir_c483` | 432 | 316 | 315 | 1 | 0 | 0.376241 | 0.376376 | 0.000135 |
| C2 | `fitflatgate_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376185 | -5.6e-05 |
| C2 | `fitnohistory_c483` | 432 | 316 | 316 | 0 | 0 | 0.376241 | 0.376517 | 0.000276 |
| C2 | `adjust` | 432 | 316 | 315 | 4 | 3 | 0.376241 | 0.378566 | 0.00232 |
| C2 | `phase112` | 432 | 316 | 316 | 3 | 3 | 0.376241 | 0.374694 | -0.00155 |
| C2 | `stage_full` | 432 | 316 | 317 | 5 | 6 | 0.376241 | 0.374061 | -0.00218 |
| C2 | `adapter` | 432 | 316 | 307 | 19 | 10 | 0.376241 | 0.400583 | 0.0243 |

</details>

<details>
<summary>4. 이미 전달한 상태의 효과</summary>

T+2부터 현재 점수 적용 여부를 달리한 네 가지 조건을 비교했다. H는 직전 V에서 P의 점수만 적용하며 J는 직전 P에서 현재 점수만 제거한다. 상호작용은 네 답에서 P−H−J+V의 절댓값 합의 절반이다.

| 평가 | 판독 | V | H | J | P | P와 J만 정답 | V와 H만 정답 | P와 H의 TV > 10⁻⁶ | J와 V의 TV > 10⁻⁶ | 평균 상호작용 | 최대 상호작용 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 480 | 342 | 342 | 342 | 342 | 0 | 0 | 341 | 341 | 1.17e-05 | 0.000308 |
| A2 | 382 | 278 | 278 | 278 | 278 | 0 | 0 | 229 | 229 | 1.22e-05 | 0.00067 |
| B1 | 466 | 326 | 328 | 326 | 329 | 3 | 3 | 360 | 360 | 0.00436 | 0.0704 |
| B2 | 440 | 306 | 305 | 306 | 304 | 0 | 0 | 274 | 274 | 0.00256 | 0.0706 |
| C1 | 433 | 337 | 336 | 338 | 337 | 1 | 0 | 244 | 244 | 0.000747 | 0.0347 |
| C2 | 432 | 315 | 316 | 315 | 316 | 0 | 0 | 246 | 246 | 0.000556 | 0.00738 |

T+1에서 P와 첫 쓰기를 생략한 경로의 최빈 답이 같았던 모든 이력만 따로 비교한다. 고침과 잃음은 판독 단위다. 이력별 이득은 T+2부터 두 경로의 적중 차이와 Brier 감소를 각각 이력 안에서 평균한 뒤 이력 간 평균을 낸 값이다. 분모가 0인 경우에는 계산하지 않는다.

| 평가 | 같은 이력 | 후속 판독 | 고침 | 잃음 | 이력별 적중 이득 | 이력별 Brier 이득 | Brier 개선 이력 | Brier 악화 이력 |
|---|---|---|---|---|---|---|---|---|
| A1 | 64 | 480 | 0 | 0 | 0 | -3.31e-05 | 23 | 26 |
| A2 | 64 | 382 | 0 | 0 | 0 | -5.27e-05 | 18 | 23 |
| B1 | 64 | 466 | 10 | 1 | 0.0123 | 0.00176 | 29 | 20 |
| B2 | 64 | 440 | 1 | 0 | 0.0012 | 0.0012 | 24 | 16 |
| C1 | 64 | 433 | 1 | 0 | 0.00781 | 0.00248 | 21 | 18 |
| C2 | 64 | 432 | 0 | 0 | 0 | -0.000424 | 13 | 26 |

</details>

<details>
<summary>5. 현재 쓰기와 상태별 대응</summary>

T+1부터 현재 쓰기만 뺀 J가 틀린 판독을 분석했다. 정답을 알 때 허용 범위의 점수를 임의로 고를 수 있다고 가정한다. 자유는 [−1,1] 전체, 실제는 해당 판독의 점수 최솟값과 최댓값 사이, 묶음은 동일한 입력에 같은 점수를 요구하는 경우다. 세 값은 가능·불가·미결 순이다. 두 상태는 양의 질량을 가진 상태가 둘 이하이고 각각 한 답만 내는 경우다.

| 평가 | J 오답 | 자유 | 실제 | 묶음 | 고침 | 잃음 | 최빈 답 변경 | 확률 변경 > 10⁻⁶ | 평균 TV | 두 상태 | 해당 오답 | 해당 가능 | 해당 변경 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 154 | 1 / 153 / 0 | 1 / 153 / 0 | 1 / 153 / 0 | 0 | 0 | 0 | 390 | 0.000522 | 0 | 0 | 0 | 0 |
| A2 | 124 | 0 / 124 / 0 | 0 / 124 / 0 | 0 / 124 / 0 | 0 | 0 | 0 | 267 | 0.000362 | 0 | 0 | 0 | 0 |
| B1 | 162 | 10 / 152 / 0 | 10 / 152 / 0 | 10 / 152 / 0 | 3 | 0 | 4 | 409 | 0.00932 | 0 | 0 | 0 | 0 |
| B2 | 146 | 5 / 141 / 0 | 4 / 142 / 0 | 5 / 141 / 0 | 0 | 2 | 5 | 314 | 0.00706 | 0 | 0 | 0 | 0 |
| C1 | 116 | 5 / 111 / 0 | 4 / 112 / 0 | 5 / 111 / 0 | 0 | 1 | 2 | 283 | 0.00458 | 0 | 0 | 0 | 0 |
| C2 | 135 | 10 / 125 / 0 | 3 / 132 / 0 | 10 / 125 / 0 | 1 | 0 | 1 | 284 | 0.00253 | 0 | 0 | 0 | 0 |

같은 배율과 질량 보존 외의 제약을 푼 상한과 비교했다. 배율만 가능은 그 상한에서 가능하고 표지와 실제 적용 강도를 유지한 자유 점수에서는 불가한 경우다. 구간 손실은 자유에서는 가능하고 실제 구간에서는 불가, 배정 손실은 실제 구간으로 가능하지만 P가 고치지 못한 경우다. 상한에서도 미결은 불가에 포함하지 않았다.

| 평가 | J 오답 | 상한 가능 | 상한 불가 | 상한 미결 | 배율만 가능 | 구간 손실 | 배정 손실 | L > 0.05 | 평균 1/L |
|---|---|---|---|---|---|---|---|---|---|
| B1 | 162 | 24 | 138 | 0 | 14 | 0 | 7 | 330 | 12.846312 |
| B2 | 146 | 22 | 124 | 0 | 17 | 1 | 4 | 214 | 15.035782 |
| C1 | 116 | 24 | 92 | 0 | 19 | 1 | 4 | 112 | 17.705707 |
| C2 | 135 | 26 | 109 | 0 | 16 | 7 | 2 | 89 | 18.755601 |

C에서 학습한 강도와 표지 평균·분산을 뺀 대조의 차이를 측정했다. 증가와 감소는 차이가 10⁻⁶을 넘긴 경우다. 강도 손실은 강도를 1로 고정할 때 가능한 J 오답 중 실제 강도에서 불가한 수다.

| 평가 | 판독 | 최소 | 평균 | 최대 | 0.1 미만 | 0.9 초과 | 증가 | 감소 | 평균 절대차 | 강도 1 가능 | 강도 손실 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | 497 | 0.911577 | 0.926792 | 0.940784 | 0 | 497 | 150 | 347 | 0.00116 | 6 | 1 |
| C2 | 496 | 0.670405 | 0.770325 | 0.860943 | 0 | 0 | 437 | 59 | 0.0568 | 10 | 0 |

직전 상태를 P와 같게 두고 이번 대응만 바꿨다. 고침과 잃음은 각 대조에서 P로 바꿀 때 센다. 고침 재현은 P가 J의 오답을 고친 사건 중 해당 대조도 고친 수다. Brier 이득은 대조에서 P의 평균 오차를 뺀 값이다.

| 평가 | 대조 | 판독 | 고침 | 잃음 | 고침 재현 | 평균 Brier 이득 | 평균 TV |
|---|---|---|---|---|---|---|---|
| A1 | `independent` | 544 | 0 | 0 | 0 | -0.000108 | 0.000522 |
| A1 | `half` | 544 | 0 | 0 | 0 | -1.02e-05 | 0.000262 |
| A1 | `quarter` | 544 | 0 | 0 | 0 | -2.74e-05 | 0.000245 |
| A1 | `tagonly` | 544 | 1 | 0 | 0 | -0.000288 | 0.00135 |
| A1 | `scoreonly` | 544 | 0 | 0 | 0 | -0.000512 | 0.0141 |
| A1 | `tagcenter` | 544 | 0 | 0 | 0 | -1.25e-05 | 6.21e-05 |
| A1 | `scorecenter` | 544 | 0 | 0 | 0 | -8.11e-05 | 0.0023 |
| A1 | `raw` | 544 | 0 | 0 | 0 | -9.33e-05 | 0.00233 |
| A2 | `independent` | 446 | 0 | 0 | 0 | 1.3e-05 | 0.000362 |
| A2 | `half` | 446 | 0 | 0 | 0 | 8.68e-05 | 0.000226 |
| A2 | `quarter` | 446 | 0 | 0 | 0 | 4.67e-05 | 0.0002 |
| A2 | `tagonly` | 446 | 0 | 0 | 0 | -6.53e-05 | 0.000558 |
| A2 | `scoreonly` | 446 | 5 | 4 | 0 | -0.00023 | 0.0122 |
| A2 | `tagcenter` | 446 | 0 | 0 | 0 | 2.18e-05 | 0.000312 |
| A2 | `scorecenter` | 446 | 0 | 0 | 0 | -0.000307 | 0.00281 |
| A2 | `raw` | 446 | 1 | 0 | 0 | -0.000285 | 0.00294 |
| B1 | `independent` | 530 | 3 | 0 | 0 | 0.00126 | 0.00932 |
| B1 | `half` | 530 | 2 | 0 | 1 | 0.000371 | 0.00418 |
| B1 | `quarter` | 530 | 3 | 0 | 0 | 0.000529 | 0.00424 |
| B1 | `tagonly` | 530 | 1 | 3 | 3 | -0.00251 | 0.0131 |
| B1 | `scoreonly` | 530 | 28 | 18 | 3 | 0.00698 | 0.0674 |
| B1 | `tagcenter` | 530 | 2 | 0 | 2 | 0.000311 | 0.00217 |
| B1 | `scorecenter` | 530 | 11 | 10 | 3 | -0.000286 | 0.0335 |
| B1 | `raw` | 530 | 12 | 10 | 3 | 0.00024 | 0.0356 |
| B1 | `fixed` | 530 | 3 | 0 | 0 | 0.00106 | 0.00836 |
| B1 | `minority` | 530 | 3 | 4 | 2 | 0.002 | 0.0198 |
| B2 | `independent` | 504 | 0 | 2 | 0 | -0.00124 | 0.00706 |
| B2 | `half` | 504 | 0 | 2 | 0 | 0.000494 | 0.00339 |
| B2 | `quarter` | 504 | 0 | 1 | 0 | 0.000218 | 0.00399 |
| B2 | `tagonly` | 504 | 1 | 1 | 0 | 0.00289 | 0.0111 |
| B2 | `scoreonly` | 504 | 11 | 13 | 0 | 0.000228 | 0.0411 |
| B2 | `tagcenter` | 504 | 0 | 1 | 0 | -0.00163 | 0.00804 |
| B2 | `scorecenter` | 504 | 8 | 6 | 0 | 0.000698 | 0.0259 |
| B2 | `raw` | 504 | 8 | 7 | 0 | -0.00106 | 0.0328 |
| B2 | `fixed` | 504 | 0 | 2 | 0 | -0.00116 | 0.00647 |
| B2 | `minority` | 504 | 0 | 4 | 0 | -0.00229 | 0.0183 |
| C1 | `independent` | 497 | 0 | 1 | 0 | -0.000889 | 0.00458 |
| C1 | `half` | 497 | 0 | 1 | 0 | 0.000277 | 0.0021 |
| C1 | `quarter` | 497 | 0 | 1 | 0 | -9.38e-05 | 0.00218 |
| C1 | `tagonly` | 497 | 3 | 5 | 0 | -0.00263 | 0.013 |
| C1 | `scoreonly` | 497 | 0 | 1 | 0 | -0.000194 | 0.0398 |
| C1 | `tagcenter` | 497 | 2 | 2 | 0 | -0.00175 | 0.0054 |
| C1 | `scorecenter` | 497 | 0 | 1 | 0 | -0.00101 | 0.0203 |
| C1 | `raw` | 497 | 0 | 2 | 0 | -0.00255 | 0.0233 |
| C1 | `fixed` | 497 | 0 | 1 | 0 | -0.000838 | 0.00424 |
| C1 | `minority` | 497 | 1 | 1 | 0 | 0.00216 | 0.0162 |
| C1 | `always` | 497 | 0 | 0 | 0 | 9.12e-05 | 0.000387 |
| C1 | `invertgate` | 497 | 0 | 1 | 0 | -0.000832 | 0.00419 |
| C1 | `flatgate` | 497 | 0 | 0 | 0 | -2.99e-05 | 0.000116 |
| C1 | `nohistory` | 497 | 0 | 0 | 0 | -3.34e-06 | 7.19e-06 |
| C2 | `independent` | 496 | 1 | 0 | 0 | -0.00021 | 0.00253 |
| C2 | `half` | 496 | 0 | 0 | 1 | -0.000121 | 0.00136 |
| C2 | `quarter` | 496 | 0 | 0 | 1 | 0.000111 | 0.00136 |
| C2 | `tagonly` | 496 | 3 | 0 | 0 | 0.00215 | 0.00875 |
| C2 | `scoreonly` | 496 | 11 | 13 | 1 | 0.003 | 0.0276 |
| C2 | `tagcenter` | 496 | 0 | 0 | 1 | 0.000614 | 0.00476 |
| C2 | `scorecenter` | 496 | 5 | 7 | 1 | -3.21e-05 | 0.0122 |
| C2 | `raw` | 496 | 6 | 7 | 1 | 0.000507 | 0.015 |
| C2 | `fixed` | 496 | 0 | 0 | 1 | -0.000208 | 0.00233 |
| C2 | `minority` | 496 | 3 | 1 | 1 | 0.00207 | 0.0191 |
| C2 | `always` | 496 | 0 | 0 | 1 | 0.000107 | 0.000862 |
| C2 | `invertgate` | 496 | 0 | 0 | 1 | -0.000133 | 0.00167 |
| C2 | `flatgate` | 496 | 0 | 0 | 1 | 7.75e-07 | 0.000126 |
| C2 | `nohistory` | 496 | 0 | 0 | 1 | -2.45e-06 | 0.000124 |

B와 C의 회전에서 원래의 크기 조절을 유지해도 배율 범위를 지키는 판독만 별도로 비교했다. 제외 수는 배율 범위를 벗어나는 판독 수다.

| 평가 | 대조 | 포함 | 제외 | 고침 | 잃음 | 평균 Brier 이득 |
|---|---|---|---|---|---|---|
| B1 | `half` | 515 | 15 | 2 | 0 | 0.000558 |
| B1 | `quarter` | 514 | 16 | 2 | 0 | 0.000431 |
| B2 | `half` | 476 | 28 | 0 | 0 | 0.000423 |
| B2 | `quarter` | 476 | 28 | 0 | 0 | 0.00018 |
| C1 | `half` | 489 | 8 | 0 | 1 | 0.000146 |
| C1 | `quarter` | 487 | 10 | 0 | 1 | 3.67e-06 |
| C2 | `half` | 490 | 6 | 0 | 0 | -8.45e-05 |
| C2 | `quarter` | 488 | 8 | 0 | 0 | 5.09e-05 |

자유 점수에서 불가 판정을 받지 않은 사건이다. 격차는 정답 확률에서 다른 답 중 가장 큰 확률을 뺀 값이다.

| 평가 | 배선 | 이력 | 판독 | 정답 | J | P | J 격차 | P 격차 | 자유 | 실제 | 묶음 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 3 | 5 | 20 | 0 | 2 | 2 | -0.00602 | -0.00607 | possible | possible | possible |
| B1 | 1 | 1 | 18 | 3 | 0 | 0 | -0.0342 | -0.0265 | possible | possible | possible |
| B1 | 1 | 1 | 20 | 3 | 0 | 3 | -0.00412 | 0.00438 | possible | possible | possible |
| B1 | 2 | 1 | 17 | 3 | 0 | 3 | -0.0186 | 0.0312 | possible | possible | possible |
| B1 | 2 | 5 | 17 | 3 | 0 | 0 | -0.00157 | -0.00671 | possible | possible | possible |
| B1 | 3 | 5 | 15 | 3 | 2 | 2 | -0.0285 | -0.0249 | possible | possible | possible |
| B1 | 4 | 1 | 18 | 0 | 2 | 0 | -0.0023 | 0.00143 | possible | possible | possible |
| B1 | 5 | 7 | 17 | 3 | 0 | 0 | -0.0422 | -0.0426 | possible | possible | possible |
| B1 | 6 | 3 | 14 | 2 | 3 | 3 | -0.0183 | -0.0368 | possible | possible | possible |
| B1 | 7 | 5 | 20 | 0 | 1 | 1 | -0.00925 | -0.0258 | possible | possible | possible |
| B1 | 7 | 8 | 13 | 1 | 0 | 0 | -0.116 | -0.106 | possible | possible | possible |
| B2 | 1 | 5 | 18 | 0 | 1 | 1 | -0.00811 | -0.0138 | possible | possible | possible |
| B2 | 2 | 3 | 12 | 2 | 3 | 3 | -0.0164 | -0.0426 | possible | possible | possible |
| B2 | 6 | 1 | 20 | 0 | 2 | 2 | -0.0157 | -0.0284 | possible | possible | possible |
| B2 | 6 | 7 | 7 | 2 | 1 | 1 | -0.153 | -0.151 | possible | excluded | possible |
| B2 | 7 | 5 | 18 | 2 | 0 | 3 | -0.0662 | -0.0829 | possible | possible | possible |
| C1 | 3 | 5 | 20 | 1 | 3 | 3 | -0.0598 | -0.0628 | possible | excluded | possible |
| C1 | 3 | 7 | 10 | 3 | 1 | 1 | -0.131 | -0.125 | possible | possible | possible |
| C1 | 5 | 4 | 12 | 3 | 0 | 0 | -0.0462 | -0.0391 | possible | possible | possible |
| C1 | 7 | 5 | 19 | 3 | 1 | 1 | -0.0131 | -0.0166 | possible | possible | possible |
| C1 | 7 | 7 | 8 | 2 | 1 | 3 | -0.0353 | -0.0178 | possible | possible | possible |
| C2 | 2 | 1 | 20 | 3 | 2 | 2 | -0.0845 | -0.075 | possible | excluded | possible |
| C2 | 2 | 7 | 4 | 0 | 1 | 1 | -0.0379 | -0.0338 | possible | possible | possible |
| C2 | 3 | 4 | 19 | 0 | 3 | 0 | -0.00133 | 0.0326 | possible | possible | possible |
| C2 | 4 | 7 | 10 | 1 | 2 | 2 | -0.105 | -0.121 | possible | excluded | possible |
| C2 | 5 | 5 | 18 | 3 | 1 | 1 | -0.0553 | -0.0528 | possible | excluded | possible |
| C2 | 5 | 5 | 19 | 3 | 2 | 2 | -0.0484 | -0.0474 | possible | excluded | possible |
| C2 | 6 | 5 | 19 | 3 | 1 | 1 | -0.0276 | -0.03 | possible | excluded | possible |
| C2 | 7 | 5 | 14 | 2 | 0 | 0 | -0.0552 | -0.0594 | possible | possible | possible |
| C2 | 7 | 5 | 19 | 0 | 2 | 2 | -0.104 | -0.115 | possible | excluded | possible |
| C2 | 8 | 5 | 19 | 0 | 2 | 2 | -0.0636 | -0.0513 | possible | excluded | possible |

이번 쓰기가 최빈 답을 바꾼 사건을 같은 직전 상태에서 다시 비교했다. 증폭 생략과 빈도 대조는 B부터, 끝 네 대조는 C에만 적용했다.

| 평가 | 배선 | 이력 | 판독 | 정답 | J | P | independent | half | quarter | tagonly | scoreonly | tagcenter | scorecenter | raw | fixed | minority | always | invertgate | flatgate | nohistory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 1 | 1 | 20 | 3 | 0 | 3 | 0 | 0 | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | — | — | — | — |
| B1 | 2 | 1 | 17 | 3 | 0 | 3 | 0 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 0 | — | — | — | — |
| B1 | 4 | 1 | 18 | 0 | 2 | 0 | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | — | — | — | — |
| B1 | 8 | 4 | 13 | 3 | 1 | 2 | 1 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 1 | 1 | — | — | — | — |
| B2 | 1 | 4 | 19 | 1 | 1 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 | 1 | — | — | — | — |
| B2 | 2 | 3 | 18 | 3 | 0 | 1 | 0 | 1 | 1 | 0 | 1 | 0 | 1 | 1 | 0 | 0 | — | — | — | — |
| B2 | 7 | 5 | 16 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 3 | 2 | 3 | 3 | 2 | 2 | — | — | — | — |
| B2 | 7 | 5 | 18 | 2 | 0 | 3 | 0 | 0 | 0 | 0 | 3 | 0 | 3 | 3 | 0 | 0 | — | — | — | — |
| B2 | 7 | 8 | 12 | 1 | 0 | 2 | 0 | 2 | 2 | 2 | 2 | 0 | 2 | 2 | 0 | 0 | — | — | — | — |
| C1 | 2 | 5 | 18 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 0 | 0 | 2 | 0 | 0 |
| C1 | 7 | 7 | 8 | 2 | 1 | 3 | 1 | 3 | 3 | 2 | 1 | 3 | 3 | 3 | 1 | 1 | 3 | 1 | 3 | 3 |
| C2 | 3 | 4 | 19 | 0 | 3 | 0 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

</details>

<details>
<summary>6. 배선별 성과 분포</summary>

8개 배선에서 주 경로와 각 대조의 전체 동시 적중 수 차이다. 한 배선당 160회이며 한 이력에서 나온 20회를 독립 표본으로 세지 않는다.

| 평가 | 배선 | 단일 직접 | 112칸 | 단계 전수 | 472 C | 어댑터 |
|---|---|---|---|---|---|---|
| A1 | 1 | -2 | 1 | 1 | 0 | 1 |
| A1 | 2 | -1 | 0 | -2 | 0 | -3 |
| A1 | 3 | 2 | -1 | 1 | 0 | 2 |
| A1 | 4 | -1 | 0 | -1 | 0 | 1 |
| A1 | 5 | -1 | -1 | -3 | 0 | 2 |
| A1 | 6 | 0 | 1 | 1 | 0 | 1 |
| A1 | 7 | -1 | 0 | -1 | 0 | 0 |
| A1 | 8 | 3 | 2 | 6 | 0 | 7 |
| A2 | 1 | -1 | 1 | 1 | 0 | 3 |
| A2 | 2 | 1 | 0 | 1 | 0 | 5 |
| A2 | 3 | 1 | 2 | 1 | 0 | 0 |
| A2 | 4 | -1 | -1 | -2 | 0 | 3 |
| A2 | 5 | 0 | -1 | -1 | 0 | -1 |
| A2 | 6 | 1 | 1 | 1 | 0 | -3 |
| A2 | 7 | -3 | -1 | -3 | 0 | 2 |
| A2 | 8 | 0 | 2 | 2 | 0 | -1 |
| B1 | 1 | 3 | 4 | 2 | 1 | 2 |
| B1 | 2 | 1 | -1 | -3 | 2 | 0 |
| B1 | 3 | 0 | 3 | 3 | 1 | -3 |
| B1 | 4 | -1 | 1 | -2 | 1 | 4 |
| B1 | 5 | -1 | 1 | 1 | 0 | -3 |
| B1 | 6 | 0 | -1 | -1 | 0 | 1 |
| B1 | 7 | 0 | -2 | 0 | -2 | 4 |
| B1 | 8 | 1 | 0 | 2 | 0 | 3 |
| B2 | 1 | -1 | -1 | -2 | -1 | 0 |
| B2 | 2 | 1 | -1 | -1 | 0 | 1 |
| B2 | 3 | 0 | 0 | 0 | 0 | 2 |
| B2 | 4 | 1 | 1 | 2 | 0 | -1 |
| B2 | 5 | -1 | -1 | -2 | 0 | -1 |
| B2 | 6 | 0 | 1 | 1 | -1 | 5 |
| B2 | 7 | 1 | -1 | 0 | -1 | 1 |
| B2 | 8 | 1 | 1 | 2 | 0 | 0 |
| C1 | 1 | -1 | 1 | 3 | 1 | 2 |
| C1 | 2 | 0 | -2 | 0 | -1 | 3 |
| C1 | 3 | -1 | 0 | 1 | 0 | -1 |
| C1 | 4 | 0 | 0 | 0 | 0 | 1 |
| C1 | 5 | 1 | 0 | 1 | 0 | 0 |
| C1 | 6 | -2 | 3 | 3 | 0 | 0 |
| C1 | 7 | -1 | 0 | -1 | 0 | -3 |
| C1 | 8 | 2 | 0 | 1 | 0 | 3 |
| C2 | 1 | 1 | 1 | 1 | 0 | 1 |
| C2 | 2 | 1 | -1 | 0 | 0 | 5 |
| C2 | 3 | 0 | 1 | 0 | 1 | 4 |
| C2 | 4 | 0 | 0 | 0 | 0 | 2 |
| C2 | 5 | 1 | -2 | -1 | 0 | 7 |
| C2 | 6 | -1 | 2 | 0 | 0 | -1 |
| C2 | 7 | 1 | 0 | 1 | 0 | 7 |
| C2 | 8 | -1 | 0 | 0 | 0 | 5 |

추가 분석에서는 같은 회차의 후속 평가에 포함된 앞선 후보도 확인했다. 각 후보를 그 평가의 훈련 배선에서 처음부터 다시 학습했다. 차이는 해당 후보가 기준보다 더 맞힌 수다. H와 별도 출력, 첫 쓰기 생략과 점수 단독도 해당 후보와 같은 실험의 대조다. 생략 최소는 H와 별도 출력 각각을 대상으로 배선을 하나씩 뺐을 때 동시 적중 차이의 최솟값이다.

| 평가 | 후보 | 적중 | V 대비 | H 대비 | 별도 출력 대비 | 첫 쓰기 생략 대비 | 점수 단독 적합 대비 | 편차 1배 대비 | 482 C 대비 | 단일 직접 대비 | 112칸 대비 | 단계 전수 대비 | 어댑터 대비 | H 생략 최소 | 별도 출력 생략 최소 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | A | 890 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | -1 | 2 | 2 | 11 | 0 | 0 |
| A2 | A | 871 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | -2 | 3 | 0 | 8 | 0 | 0 |
| B1 | A | 889 | 1 | 1 | 1 | 0 | -2 | 1 | 0 | 1 | 3 | 0 | 6 | 0 | 0 |
| B1 | B | 891 | 3 | 1 | 3 | 9 | 2 | -1 | 2 | 3 | 5 | 2 | 8 | -1 | 1 |
| B2 | A | 863 | 0 | 0 | 0 | 0 | -1 | 0 | 1 | 4 | 1 | 2 | 9 | 0 | 0 |
| B2 | B | 861 | -2 | -1 | -3 | 1 | 3 | -2 | -1 | 2 | -1 | 0 | 7 | -1 | -3 |
| C1 | A | 933 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | -2 | 2 | 8 | 5 | 0 | 0 |
| C1 | B | 933 | 0 | 1 | 0 | 1 | 5 | -1 | 0 | -2 | 2 | 8 | 5 | 0 | -1 |
| C1 | C | 933 | 0 | 1 | 0 | 1 | 0 | -1 | 0 | -2 | 2 | 8 | 5 | 0 | -1 |
| C2 | A | 923 | 0 | 0 | 0 | 0 | -4 | 0 | -6 | 1 | 0 | 0 | 29 | 0 | 0 |
| C2 | B | 924 | 1 | 0 | 0 | 0 | 3 | 1 | -5 | 2 | 1 | 1 | 30 | 0 | 0 |
| C2 | C | 924 | 1 | 0 | 0 | 0 | 1 | 1 | -5 | 2 | 1 | 1 | 30 | 0 | 0 |

</details>

<details>
<summary>7. 확인이 이후 관측과 어긋날 때</summary>

T+2부터 확인 사용 V와 확인 생략 N의 누적 관측 로그 우도비로 나눈다. 양수이면 V가 실제 후속 관측을 더 잘 예측했고 음수이면 N이 더 잘 예측했다. 동률은 절댓값이 10⁻¹⁰ 이하인 경우다. N에서 V로 바꿨을 때 고침과 잃음, Brier 이득을 표시한다.

| 평가 | 조건 | 판독 | 고침 | 잃음 | 순고침 | 평균 Brier 이득 |
|---|---|---|---|---|---|---|
| A1 | 양수 | 306 | 7 | 1 | 6 | 0.0108 |
| A1 | 음수 | 174 | 5 | 3 | 2 | 0.0124 |
| A1 | 전체 | 480 | 12 | 4 | 8 | 0.0114 |
| A2 | 양수 | 207 | 6 | 0 | 6 | 0.0283 |
| A2 | 음수 | 175 | 7 | 1 | 6 | 0.0342 |
| A2 | 전체 | 382 | 13 | 1 | 12 | 0.031 |
| B1 | 양수 | 302 | 8 | 2 | 6 | 0.00779 |
| B1 | 음수 | 164 | 5 | 1 | 4 | 0.0396 |
| B1 | 전체 | 466 | 13 | 3 | 10 | 0.019 |
| B2 | 양수 | 277 | 3 | 1 | 2 | 0.00786 |
| B2 | 음수 | 163 | 5 | 4 | 1 | 0.0172 |
| B2 | 전체 | 440 | 8 | 5 | 3 | 0.0113 |
| C1 | 양수 | 297 | 2 | 2 | 0 | 0.00852 |
| C1 | 음수 | 136 | 3 | 0 | 3 | 0.0324 |
| C1 | 전체 | 433 | 5 | 2 | 3 | 0.016 |
| C2 | 양수 | 292 | 1 | 2 | -1 | 0.00961 |
| C2 | 음수 | 140 | 5 | 0 | 5 | 0.0144 |
| C2 | 전체 | 432 | 6 | 2 | 4 | 0.0112 |

</details>

<details>
<summary>8. 대조 중 한 곳 이상과 답이 달랐던 사례</summary>

배선·이력·T·판독은 1부터 센다. 손상은 틀린 과거 근거 수이고, 답 0~3은 두 항목을 순서대로 두 자리 이진수로 읽은 값이다. N은 확인 우도를 제외한다. 세 출력 대조는 주 경로 점수, V에서 누적, V에서 누적해 별도 적합 순이다.

| 평가 | 배선 | 이력 | T | 판독 | 손상 | 정답 | P | V | N | 출력 1 | 출력 2 | 출력 3 | J | 점수 단독 적합 | 순위 특징 제거 적합 | 단일 직접 | 어댑터 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 1 | 1 | 7 | 12 | 4 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 1 | 1 | 7 | 13 | 4 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 1 | 1 | 7 | 14 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 1 | 3 |
| A1 | 1 | 1 | 7 | 17 | 4 | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 1 | 1 | 7 | 20 | 4 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 1 | 2 | 16 | 16 | 1 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A1 | 1 | 3 | 17 | 5 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| A1 | 1 | 4 | 4 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A1 | 1 | 4 | 4 | 12 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 1 | 5 | 14 | 5 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 1 | 5 | 14 | 10 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 3 |
| A1 | 1 | 5 | 14 | 14 | 1 | 1 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 1 | 5 | 14 | 17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| A1 | 1 | 7 | 6 | 6 | 0 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 1 | 8 | 11 | 12 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| A1 | 2 | 1 | 7 | 9 | 0 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 2 |
| A1 | 2 | 1 | 7 | 12 | 0 | 2 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 2 | 1 | 7 | 20 | 0 | 2 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 2 | 3 | 4 | 11 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A1 | 2 | 4 | 7 | 1 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A1 | 2 | 4 | 7 | 3 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A1 | 2 | 4 | 7 | 17 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| A1 | 2 | 5 | 14 | 2 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 2 | 5 | 14 | 4 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 2 | 5 | 14 | 16 | 0 | 1 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 2 | 5 | 14 | 17 | 0 | 1 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 2 | 8 | 10 | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 3 | 1 | 13 | 16 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 3 | 1 | 13 | 18 | 0 | 2 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| A1 | 3 | 1 | 13 | 20 | 0 | 1 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 3 | 3 | 17 | 4 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A1 | 3 | 4 | 6 | 15 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 3 | 5 | 12 | 6 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 3 | 5 | 12 | 18 | 0 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 3 |
| A1 | 3 | 5 | 12 | 20 | 0 | 0 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 0 | 2 | 2 | 2 |
| A1 | 3 | 7 | 16 | 7 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 2 |
| A1 | 3 | 7 | 16 | 8 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A1 | 3 | 8 | 7 | 10 | 1 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 3 | 8 | 7 | 17 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 4 | 1 | 11 | 2 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| A1 | 4 | 1 | 11 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| A1 | 4 | 1 | 11 | 7 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 3 |
| A1 | 4 | 1 | 11 | 11 | 0 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 4 | 1 | 11 | 17 | 0 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 4 | 1 | 11 | 20 | 0 | 2 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 4 | 3 | 11 | 2 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 4 | 4 | 4 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 4 | 5 | 8 | 2 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| A1 | 4 | 5 | 8 | 3 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 4 | 5 | 8 | 8 | 4 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 4 | 5 | 8 | 18 | 4 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 3 |
| A1 | 4 | 8 | 7 | 1 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 4 | 8 | 7 | 2 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A1 | 4 | 8 | 7 | 10 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 2 |
| A1 | 5 | 1 | 16 | 7 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 3 |
| A1 | 5 | 1 | 16 | 16 | 1 | 3 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 3 |
| A1 | 5 | 1 | 16 | 19 | 1 | 2 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| A1 | 5 | 3 | 5 | 5 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A1 | 5 | 4 | 11 | 1 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 5 | 4 | 11 | 2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A1 | 5 | 5 | 17 | 19 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| A1 | 5 | 5 | 17 | 20 | 1 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| A1 | 5 | 8 | 7 | 5 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 5 | 8 | 7 | 10 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| A1 | 6 | 1 | 17 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 6 | 1 | 17 | 3 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| A1 | 6 | 1 | 17 | 5 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| A1 | 6 | 1 | 17 | 9 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| A1 | 6 | 1 | 17 | 11 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 |
| A1 | 6 | 3 | 4 | 6 | 0 | 3 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A1 | 6 | 4 | 3 | 1 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 6 | 4 | 3 | 6 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 6 | 4 | 3 | 17 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 | 2 | 2 |
| A1 | 6 | 5 | 10 | 1 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 7 | 1 | 17 | 5 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 2 |
| A1 | 7 | 1 | 17 | 17 | 1 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 7 | 3 | 7 | 6 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A1 | 7 | 3 | 7 | 13 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 7 | 5 | 17 | 20 | 4 | 2 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 3 |
| A1 | 7 | 7 | 12 | 12 | 1 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 7 | 8 | 3 | 4 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 7 | 8 | 3 | 7 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A1 | 7 | 8 | 3 | 8 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A1 | 8 | 1 | 14 | 9 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 8 | 1 | 14 | 14 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| A1 | 8 | 1 | 14 | 16 | 4 | 0 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 8 | 1 | 14 | 18 | 4 | 0 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| A1 | 8 | 3 | 7 | 13 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 8 | 3 | 7 | 16 | 0 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 8 | 4 | 5 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A1 | 8 | 4 | 5 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 8 | 5 | 15 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| A1 | 8 | 5 | 15 | 15 | 0 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 1 |
| A1 | 8 | 5 | 15 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 |
| A1 | 8 | 5 | 15 | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| A1 | 8 | 6 | 17 | 17 | 4 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| A1 | 8 | 7 | 17 | 4 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A1 | 8 | 8 | 4 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A1 | 8 | 8 | 4 | 8 | 0 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 8 | 8 | 4 | 11 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| A2 | 1 | 1 | 14 | 2 | 1 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 1 | 1 | 14 | 14 | 1 | 1 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 1 | 1 | 14 | 19 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| A2 | 1 | 2 | 17 | 17 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| A2 | 1 | 2 | 17 | 18 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| A2 | 1 | 3 | 17 | 3 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 1 | 3 | 17 | 17 | 0 | 3 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 1 | 4 | 5 | 12 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 1 | 4 | 5 | 14 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 1 | 7 | 13 | 2 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 2 | 1 | 16 | 6 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 2 | 1 | 16 | 14 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 2 | 1 | 16 | 17 | 0 | 3 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 2 | 3 | 5 | 1 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 2 | 5 | 17 | 3 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 2 | 5 | 17 | 10 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| A2 | 2 | 5 | 17 | 12 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| A2 | 2 | 5 | 17 | 13 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A2 | 2 | 5 | 17 | 20 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| A2 | 2 | 8 | 16 | 8 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| A2 | 2 | 8 | 16 | 15 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A2 | 2 | 8 | 16 | 16 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A2 | 3 | 1 | 14 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 1 |
| A2 | 3 | 1 | 14 | 8 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| A2 | 3 | 1 | 14 | 14 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 3 | 3 | 17 | 20 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 3 | 5 | 17 | 9 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A2 | 3 | 5 | 17 | 14 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 1 |
| A2 | 3 | 6 | 17 | 17 | 0 | 0 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 0 |
| A2 | 3 | 7 | 17 | 20 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| A2 | 3 | 8 | 5 | 5 | 0 | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 3 | 8 | 5 | 7 | 0 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 3 | 8 | 5 | 10 | 0 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 4 | 1 | 11 | 6 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A2 | 4 | 3 | 17 | 1 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 4 | 3 | 17 | 7 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| A2 | 4 | 3 | 17 | 8 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 4 | 3 | 17 | 11 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A2 | 4 | 4 | 14 | 7 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A2 | 4 | 4 | 14 | 16 | 4 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A2 | 4 | 6 | 16 | 16 | 0 | 2 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| A2 | 4 | 7 | 17 | 1 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 4 | 7 | 17 | 9 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A2 | 4 | 7 | 17 | 12 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| A2 | 4 | 8 | 7 | 9 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 5 | 1 | 11 | 3 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| A2 | 5 | 1 | 11 | 6 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| A2 | 5 | 1 | 11 | 7 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| A2 | 5 | 4 | 9 | 11 | 1 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 5 | 4 | 9 | 12 | 1 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 5 | 4 | 9 | 20 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 5 | 5 | 17 | 9 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 5 | 5 | 17 | 10 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 1 |
| A2 | 5 | 7 | 12 | 2 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 5 | 7 | 12 | 15 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 6 | 1 | 17 | 6 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 6 | 1 | 17 | 7 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| A2 | 6 | 1 | 17 | 18 | 0 | 3 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A2 | 6 | 3 | 5 | 5 | 1 | 1 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 6 | 3 | 5 | 13 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 2 | 2 | 2 |
| A2 | 6 | 3 | 5 | 18 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A2 | 6 | 4 | 8 | 12 | 0 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 |
| A2 | 6 | 5 | 11 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 6 | 5 | 11 | 11 | 0 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 6 | 5 | 11 | 12 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| A2 | 6 | 5 | 11 | 16 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A2 | 6 | 7 | 12 | 2 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A2 | 6 | 7 | 12 | 3 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A2 | 6 | 7 | 12 | 4 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A2 | 6 | 7 | 12 | 5 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 6 | 7 | 12 | 8 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A2 | 6 | 8 | 10 | 6 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 7 | 1 | 16 | 16 | 4 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| A2 | 7 | 1 | 16 | 18 | 4 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A2 | 7 | 1 | 16 | 19 | 4 | 0 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 7 | 3 | 10 | 1 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 7 | 4 | 11 | 15 | 0 | 3 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 7 | 5 | 12 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 7 | 5 | 12 | 17 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| A2 | 7 | 5 | 12 | 18 | 1 | 3 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 |
| A2 | 7 | 5 | 12 | 20 | 1 | 3 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 1 |
| A2 | 7 | 7 | 17 | 8 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 7 | 7 | 17 | 13 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 8 | 1 | 13 | 9 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1 |
| A2 | 8 | 3 | 6 | 8 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 8 | 4 | 16 | 2 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A2 | 8 | 4 | 16 | 8 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| A2 | 8 | 5 | 17 | 3 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 |
| A2 | 8 | 5 | 17 | 5 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A2 | 8 | 5 | 17 | 10 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A2 | 8 | 5 | 17 | 11 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 8 | 5 | 17 | 14 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 8 | 5 | 17 | 15 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 1 |
| A2 | 8 | 5 | 17 | 17 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 8 | 5 | 17 | 19 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 8 | 6 | 17 | 17 | 4 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 8 | 7 | 5 | 6 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 8 | 7 | 5 | 12 | 0 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| A2 | 8 | 8 | 9 | 3 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| A2 | 8 | 8 | 9 | 8 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 8 | 8 | 9 | 17 | 4 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B1 | 1 | 1 | 11 | 8 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 0 |
| B1 | 1 | 1 | 11 | 11 | 1 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 1 | 1 | 11 | 13 | 1 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 3 | 2 | 2 | 3 |
| B1 | 1 | 1 | 11 | 18 | 1 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 1 | 1 | 11 | 20 | 1 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 0 | 3 | 3 | 0 | 3 |
| B1 | 1 | 3 | 11 | 12 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| B1 | 1 | 4 | 10 | 7 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| B1 | 1 | 4 | 10 | 10 | 0 | 0 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 1 | 4 | 10 | 12 | 0 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| B1 | 1 | 4 | 10 | 14 | 0 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 1 | 4 | 10 | 15 | 0 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 1 | 5 | 13 | 16 | 1 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 3 | 0 | 3 | 3 |
| B1 | 1 | 5 | 13 | 17 | 1 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 0 | 3 | 3 | 3 |
| B1 | 1 | 5 | 13 | 20 | 1 | 3 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 3 | 2 | 2 | 3 |
| B1 | 1 | 7 | 4 | 9 | 1 | 0 | 3 | 2 | 3 | 2 | 2 | 2 | 3 | 3 | 2 | 3 | 3 |
| B1 | 1 | 7 | 4 | 10 | 1 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| B1 | 1 | 7 | 4 | 12 | 1 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 1 | 7 | 4 | 14 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 0 | 1 | 0 | 0 |
| B1 | 1 | 7 | 4 | 17 | 1 | 0 | 0 | 0 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
| B1 | 1 | 8 | 4 | 2 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 1 | 8 | 4 | 4 | 4 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| B1 | 1 | 8 | 4 | 9 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| B1 | 2 | 1 | 12 | 17 | 4 | 3 | 3 | 0 | 0 | 3 | 3 | 0 | 0 | 3 | 0 | 3 | 3 |
| B1 | 2 | 2 | 15 | 15 | 1 | 2 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 2 | 3 | 10 | 5 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| B1 | 2 | 3 | 10 | 20 | 0 | 2 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 2 | 4 | 4 | 8 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 2 | 5 | 16 | 6 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| B1 | 2 | 5 | 16 | 17 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 3 | 3 |
| B1 | 2 | 7 | 7 | 3 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 2 | 7 | 7 | 10 | 4 | 3 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 3 | 2 | 2 | 2 |
| B1 | 2 | 7 | 7 | 18 | 4 | 1 | 1 | 0 | 2 | 0 | 1 | 0 | 1 | 1 | 0 | 0 | 0 |
| B1 | 2 | 8 | 5 | 6 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 2 | 8 | 5 | 14 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 2 | 8 | 5 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 3 | 1 | 16 | 9 | 1 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 3 | 1 | 16 | 20 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B1 | 3 | 4 | 3 | 3 | 0 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 3 | 5 | 10 | 1 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 3 | 5 | 10 | 2 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 3 | 5 | 10 | 10 | 0 | 0 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 3 | 5 | 10 | 15 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 2 | 2 | 3 |
| B1 | 3 | 5 | 10 | 16 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 2 | 2 | 2 |
| B1 | 3 | 5 | 10 | 19 | 0 | 0 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 3 |
| B1 | 3 | 8 | 8 | 9 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 0 |
| B1 | 3 | 8 | 8 | 11 | 1 | 2 | 2 | 0 | 2 | 0 | 0 | 2 | 2 | 0 | 0 | 0 | 0 |
| B1 | 4 | 1 | 16 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 4 | 1 | 16 | 18 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 | 0 | 3 |
| B1 | 4 | 3 | 17 | 1 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 4 | 3 | 17 | 7 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| B1 | 4 | 3 | 17 | 20 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| B1 | 4 | 5 | 12 | 2 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 4 | 5 | 12 | 4 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 3 |
| B1 | 4 | 5 | 12 | 12 | 1 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 4 | 5 | 12 | 14 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 | 2 | 2 |
| B1 | 4 | 5 | 12 | 15 | 1 | 1 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 0 | 3 | 3 | 3 |
| B1 | 4 | 5 | 12 | 19 | 1 | 3 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 0 |
| B1 | 4 | 6 | 15 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 4 | 6 | 15 | 16 | 0 | 3 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 3 | 2 | 3 | 3 |
| B1 | 4 | 7 | 8 | 2 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 4 | 7 | 8 | 11 | 0 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 2 | 1 | 2 | 2 |
| B1 | 4 | 7 | 8 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B1 | 4 | 8 | 9 | 2 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| B1 | 4 | 8 | 9 | 16 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 5 | 1 | 16 | 1 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 5 | 1 | 16 | 3 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B1 | 5 | 1 | 16 | 6 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 3 |
| B1 | 5 | 1 | 16 | 10 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 3 |
| B1 | 5 | 3 | 8 | 8 | 1 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 5 | 4 | 4 | 7 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 2 |
| B1 | 5 | 4 | 4 | 18 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 2 | 2 | 2 |
| B1 | 5 | 5 | 16 | 3 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 5 | 5 | 16 | 7 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 5 | 5 | 16 | 9 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B1 | 5 | 7 | 16 | 17 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 3 |
| B1 | 5 | 7 | 16 | 20 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| B1 | 5 | 8 | 4 | 3 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B1 | 6 | 1 | 16 | 1 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B1 | 6 | 1 | 16 | 16 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| B1 | 6 | 3 | 6 | 8 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 2 |
| B1 | 6 | 3 | 6 | 10 | 0 | 1 | 3 | 3 | 2 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 6 | 3 | 6 | 12 | 0 | 3 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 6 | 4 | 5 | 1 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 6 | 4 | 5 | 18 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 6 | 5 | 16 | 12 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 6 | 7 | 14 | 10 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 6 | 8 | 9 | 8 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 7 | 1 | 16 | 3 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 3 |
| B1 | 7 | 1 | 16 | 4 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 7 | 1 | 16 | 16 | 4 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 7 | 3 | 7 | 8 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 7 | 3 | 7 | 11 | 0 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 7 | 3 | 7 | 15 | 0 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| B1 | 7 | 3 | 7 | 16 | 0 | 2 | 0 | 1 | 1 | 2 | 1 | 1 | 0 | 2 | 1 | 1 | 2 |
| B1 | 7 | 4 | 6 | 3 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| B1 | 7 | 4 | 6 | 8 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| B1 | 7 | 4 | 6 | 12 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 7 | 4 | 6 | 13 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 7 | 5 | 16 | 2 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 3 |
| B1 | 7 | 5 | 16 | 3 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 7 | 5 | 16 | 6 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 3 |
| B1 | 7 | 5 | 16 | 18 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 3 | 2 | 3 |
| B1 | 7 | 5 | 16 | 20 | 4 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 2 | 0 |
| B1 | 7 | 7 | 17 | 14 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B1 | 7 | 7 | 17 | 17 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 7 | 8 | 6 | 13 | 0 | 1 | 0 | 1 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 0 |
| B1 | 7 | 8 | 6 | 18 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 2 | 0 | 0 | 0 |
| B1 | 7 | 8 | 6 | 20 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 3 | 3 | 3 |
| B1 | 8 | 1 | 13 | 1 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B1 | 8 | 1 | 13 | 13 | 0 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 8 | 1 | 13 | 14 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 | 0 | 0 |
| B1 | 8 | 1 | 13 | 16 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 2 |
| B1 | 8 | 3 | 12 | 3 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 8 | 3 | 12 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 8 | 4 | 7 | 13 | 0 | 3 | 2 | 1 | 1 | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 8 | 5 | 16 | 5 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 8 | 6 | 16 | 16 | 0 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 8 | 7 | 12 | 12 | 1 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 8 | 8 | 5 | 5 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 8 | 8 | 5 | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| B2 | 1 | 1 | 16 | 18 | 1 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| B2 | 1 | 1 | 16 | 19 | 1 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 1 | 3 | 3 | 3 |
| B2 | 1 | 2 | 17 | 17 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B2 | 1 | 3 | 17 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B2 | 1 | 3 | 17 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 1 | 3 | 17 | 13 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B2 | 1 | 4 | 4 | 11 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 2 | 2 | 2 |
| B2 | 1 | 4 | 4 | 12 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 1 | 4 | 4 | 19 | 0 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 2 | 0 | 0 |
| B2 | 1 | 5 | 11 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 1 | 5 | 11 | 3 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 1 | 5 | 11 | 6 | 1 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| B2 | 1 | 5 | 11 | 7 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B2 | 1 | 5 | 11 | 11 | 1 | 1 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 1 | 5 | 11 | 14 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 | 3 | 3 |
| B2 | 1 | 5 | 11 | 18 | 1 | 0 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 0 | 1 | 2 | 1 |
| B2 | 1 | 6 | 15 | 15 | 0 | 0 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| B2 | 1 | 7 | 14 | 2 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 1 | 7 | 14 | 14 | 4 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 1 | 8 | 6 | 6 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 2 | 1 | 17 | 20 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 | 0 | 3 |
| B2 | 2 | 3 | 9 | 12 | 0 | 2 | 3 | 1 | 3 | 3 | 3 | 2 | 3 | 1 | 3 | 1 | 1 |
| B2 | 2 | 3 | 9 | 18 | 0 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| B2 | 2 | 3 | 9 | 19 | 0 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 1 | 2 | 2 |
| B2 | 2 | 3 | 9 | 20 | 0 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 1 | 0 | 3 | 3 |
| B2 | 2 | 4 | 17 | 1 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B2 | 2 | 7 | 7 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 0 |
| B2 | 2 | 7 | 7 | 11 | 0 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 2 | 7 | 7 | 14 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| B2 | 2 | 8 | 9 | 8 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| B2 | 2 | 8 | 9 | 14 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| B2 | 3 | 1 | 10 | 13 | 1 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 2 |
| B2 | 3 | 3 | 17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 3 | 3 | 17 | 18 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| B2 | 3 | 4 | 6 | 7 | 0 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 0 | 3 | 3 | 0 |
| B2 | 3 | 4 | 6 | 13 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| B2 | 3 | 5 | 16 | 17 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 2 |
| B2 | 3 | 6 | 14 | 14 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| B2 | 3 | 7 | 9 | 20 | 0 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 3 | 8 | 12 | 3 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B2 | 4 | 1 | 11 | 1 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 4 | 1 | 11 | 2 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 4 | 1 | 11 | 9 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 4 | 2 | 15 | 15 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| B2 | 4 | 3 | 5 | 2 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| B2 | 4 | 3 | 5 | 10 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 |
| B2 | 4 | 3 | 5 | 12 | 1 | 1 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 1 |
| B2 | 4 | 3 | 5 | 19 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 1 |
| B2 | 4 | 3 | 5 | 20 | 1 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 4 | 4 | 11 | 13 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 2 |
| B2 | 4 | 5 | 17 | 17 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B2 | 4 | 5 | 17 | 18 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 1 | 2 |
| B2 | 4 | 5 | 17 | 20 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 | 3 | 3 |
| B2 | 4 | 7 | 13 | 13 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 4 | 7 | 13 | 17 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 |
| B2 | 4 | 8 | 8 | 16 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 4 | 8 | 8 | 19 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 5 | 1 | 17 | 7 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| B2 | 5 | 3 | 17 | 3 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B2 | 5 | 4 | 12 | 4 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 1 |
| B2 | 5 | 4 | 12 | 13 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 5 | 4 | 12 | 18 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 5 | 5 | 17 | 17 | 0 | 2 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B2 | 5 | 7 | 6 | 4 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B2 | 5 | 7 | 6 | 6 | 1 | 0 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 5 | 7 | 6 | 12 | 1 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| B2 | 5 | 7 | 6 | 15 | 1 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 5 | 7 | 6 | 17 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 |
| B2 | 5 | 8 | 5 | 5 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B2 | 5 | 8 | 5 | 9 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| B2 | 6 | 1 | 17 | 20 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 | 1 | 2 |
| B2 | 6 | 3 | 11 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| B2 | 6 | 3 | 11 | 11 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| B2 | 6 | 4 | 9 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 6 | 4 | 9 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 6 | 5 | 16 | 12 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 6 | 5 | 16 | 18 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 |
| B2 | 6 | 7 | 4 | 4 | 0 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 6 | 7 | 4 | 5 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B2 | 6 | 7 | 4 | 6 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 6 | 7 | 4 | 7 | 0 | 2 | 1 | 1 | 0 | 1 | 2 | 1 | 1 | 2 | 1 | 1 | 1 |
| B2 | 6 | 7 | 4 | 12 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 2 | 0 | 0 |
| B2 | 6 | 7 | 4 | 14 | 0 | 3 | 1 | 0 | 1 | 0 | 2 | 2 | 1 | 2 | 3 | 0 | 1 |
| B2 | 6 | 7 | 4 | 17 | 0 | 2 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| B2 | 6 | 8 | 5 | 5 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 6 | 8 | 5 | 8 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 6 | 8 | 5 | 10 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 6 | 8 | 5 | 16 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| B2 | 7 | 1 | 15 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B2 | 7 | 1 | 15 | 15 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 7 | 1 | 15 | 19 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1 |
| B2 | 7 | 1 | 15 | 20 | 0 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 0 | 2 | 2 | 2 |
| B2 | 7 | 3 | 17 | 3 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| B2 | 7 | 3 | 17 | 5 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 7 | 3 | 17 | 8 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 1 |
| B2 | 7 | 4 | 4 | 1 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 7 | 4 | 4 | 6 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 7 | 4 | 4 | 17 | 1 | 3 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 0 | 2 | 2 |
| B2 | 7 | 5 | 14 | 6 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B2 | 7 | 5 | 14 | 16 | 0 | 2 | 3 | 2 | 2 | 3 | 3 | 2 | 2 | 3 | 3 | 2 | 2 |
| B2 | 7 | 5 | 14 | 18 | 0 | 2 | 3 | 3 | 0 | 3 | 3 | 0 | 0 | 0 | 3 | 3 | 3 |
| B2 | 7 | 7 | 11 | 1 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 7 | 8 | 6 | 11 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 |
| B2 | 7 | 8 | 6 | 12 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 0 | 0 |
| B2 | 7 | 8 | 6 | 14 | 0 | 1 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 2 |
| B2 | 7 | 8 | 6 | 19 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 7 | 8 | 6 | 20 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 2 |
| B2 | 8 | 1 | 13 | 7 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 8 | 1 | 13 | 13 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| B2 | 8 | 3 | 4 | 9 | 1 | 1 | 0 | 3 | 0 | 3 | 3 | 3 | 0 | 0 | 3 | 3 | 3 |
| B2 | 8 | 4 | 4 | 3 | 4 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| B2 | 8 | 4 | 4 | 9 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 8 | 4 | 4 | 20 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 3 |
| B2 | 8 | 5 | 14 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 8 | 5 | 14 | 6 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B2 | 8 | 5 | 14 | 7 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 8 | 5 | 14 | 8 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 8 | 5 | 14 | 12 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B2 | 8 | 5 | 14 | 16 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| B2 | 8 | 7 | 7 | 7 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 8 | 7 | 7 | 10 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 2 |
| B2 | 8 | 8 | 17 | 3 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C1 | 1 | 1 | 17 | 7 | 1 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 3 |
| C1 | 1 | 1 | 17 | 13 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 1 |
| C1 | 1 | 3 | 6 | 17 | 0 | 2 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| C1 | 1 | 4 | 7 | 7 | 1 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 1 | 4 | 7 | 11 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C1 | 1 | 5 | 17 | 9 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 1 | 6 | 16 | 16 | 1 | 1 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 1 | 7 | 17 | 4 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C1 | 1 | 7 | 17 | 19 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 0 | 2 | 2 | 0 | 1 |
| C1 | 1 | 8 | 5 | 16 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 1 | 8 | 5 | 18 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 |
| C1 | 2 | 1 | 17 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C1 | 2 | 1 | 17 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C1 | 2 | 3 | 6 | 3 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| C1 | 2 | 3 | 6 | 18 | 0 | 3 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 2 | 4 | 12 | 8 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| C1 | 2 | 5 | 11 | 11 | 0 | 2 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 2 | 5 | 11 | 17 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C1 | 2 | 5 | 11 | 18 | 0 | 2 | 0 | 2 | 3 | 0 | 0 | 0 | 2 | 2 | 2 | 3 | 3 |
| C1 | 3 | 1 | 15 | 6 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 3 |
| C1 | 3 | 1 | 15 | 15 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 3 | 3 | 17 | 1 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| C1 | 3 | 3 | 17 | 11 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| C1 | 3 | 5 | 16 | 3 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| C1 | 3 | 5 | 16 | 20 | 1 | 1 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 3 | 7 | 8 | 9 | 1 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 3 | 7 | 8 | 10 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 3 |
| C1 | 3 | 7 | 8 | 12 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| C1 | 3 | 7 | 8 | 17 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 3 | 7 | 8 | 18 | 1 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 3 | 8 | 5 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C1 | 3 | 8 | 5 | 7 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| C1 | 3 | 8 | 5 | 9 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| C1 | 3 | 8 | 5 | 10 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| C1 | 3 | 8 | 5 | 12 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| C1 | 3 | 8 | 5 | 17 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C1 | 4 | 3 | 8 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C1 | 4 | 3 | 8 | 8 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 4 | 4 | 14 | 1 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 4 | 5 | 17 | 18 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| C1 | 4 | 8 | 4 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| C1 | 5 | 1 | 17 | 19 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| C1 | 5 | 2 | 16 | 16 | 4 | 1 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 5 | 3 | 9 | 2 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C1 | 5 | 3 | 9 | 4 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| C1 | 5 | 4 | 10 | 3 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 5 | 8 | 9 | 3 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| C1 | 5 | 8 | 9 | 17 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 6 | 1 | 16 | 17 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C1 | 6 | 1 | 16 | 18 | 0 | 0 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 2 |
| C1 | 6 | 2 | 16 | 16 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 6 | 3 | 14 | 15 | 1 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 6 | 3 | 14 | 18 | 1 | 1 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 6 | 3 | 14 | 19 | 1 | 3 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 6 | 4 | 6 | 5 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 6 | 5 | 14 | 10 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| C1 | 6 | 5 | 14 | 15 | 0 | 2 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 3 |
| C1 | 6 | 7 | 16 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C1 | 6 | 7 | 16 | 16 | 0 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| C1 | 6 | 8 | 5 | 5 | 4 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 6 | 8 | 5 | 10 | 4 | 1 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| C1 | 6 | 8 | 5 | 18 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 7 | 1 | 17 | 3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C1 | 7 | 1 | 17 | 20 | 4 | 3 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 3 |
| C1 | 7 | 3 | 6 | 5 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C1 | 7 | 3 | 6 | 6 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 7 | 4 | 6 | 17 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C1 | 7 | 5 | 17 | 19 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 |
| C1 | 7 | 7 | 4 | 8 | 4 | 2 | 3 | 1 | 1 | 3 | 2 | 2 | 1 | 1 | 1 | 1 | 2 |
| C1 | 7 | 7 | 4 | 10 | 4 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 7 | 8 | 6 | 1 | 4 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| C1 | 8 | 1 | 17 | 2 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C1 | 8 | 1 | 17 | 20 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| C1 | 8 | 4 | 5 | 2 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C1 | 8 | 4 | 5 | 10 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| C1 | 8 | 5 | 11 | 12 | 4 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 | 3 | 3 |
| C1 | 8 | 5 | 11 | 17 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| C1 | 8 | 5 | 11 | 19 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| C1 | 8 | 7 | 10 | 9 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 8 | 8 | 10 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C1 | 8 | 8 | 10 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| C2 | 1 | 3 | 5 | 2 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C2 | 1 | 3 | 5 | 5 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C2 | 1 | 3 | 5 | 6 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 0 |
| C2 | 1 | 3 | 5 | 19 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C2 | 1 | 5 | 17 | 6 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C2 | 1 | 8 | 9 | 5 | 1 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 1 | 8 | 9 | 9 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C2 | 1 | 8 | 9 | 15 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 2 | 1 | 17 | 9 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 2 | 1 | 17 | 19 | 0 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C2 | 2 | 1 | 17 | 20 | 0 | 3 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 0 | 2 | 2 | 2 |
| C2 | 2 | 2 | 16 | 16 | 0 | 2 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C2 | 2 | 3 | 15 | 16 | 4 | 1 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 2 | 4 | 7 | 20 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 2 | 5 | 9 | 18 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 | 3 | 0 |
| C2 | 2 | 7 | 3 | 3 | 1 | 2 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 2 | 7 | 3 | 4 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1 |
| C2 | 2 | 7 | 3 | 15 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 2 | 8 | 4 | 3 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 3 | 1 | 15 | 11 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| C2 | 3 | 1 | 15 | 19 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1 |
| C2 | 3 | 3 | 6 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 3 | 3 | 6 | 6 | 1 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 3 | 3 | 6 | 16 | 1 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| C2 | 3 | 4 | 12 | 19 | 0 | 0 | 0 | 3 | 3 | 0 | 0 | 0 | 3 | 0 | 3 | 3 | 0 |
| C2 | 3 | 5 | 16 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C2 | 3 | 7 | 17 | 1 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C2 | 3 | 7 | 17 | 7 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C2 | 3 | 7 | 17 | 11 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C2 | 3 | 8 | 10 | 5 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 4 | 1 | 17 | 14 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 0 |
| C2 | 4 | 2 | 16 | 16 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 2 |
| C2 | 4 | 3 | 17 | 5 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 4 | 4 | 8 | 5 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C2 | 4 | 4 | 8 | 13 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C2 | 4 | 4 | 8 | 14 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 3 |
| C2 | 4 | 4 | 8 | 18 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C2 | 4 | 4 | 8 | 20 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C2 | 4 | 5 | 16 | 19 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 2 | 1 |
| C2 | 4 | 7 | 8 | 10 | 0 | 1 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 4 | 8 | 8 | 7 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| C2 | 4 | 8 | 8 | 9 | 0 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 4 | 8 | 8 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 5 | 1 | 13 | 13 | 1 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 5 | 1 | 13 | 14 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 | 3 | 3 |
| C2 | 5 | 1 | 13 | 16 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 | 3 | 1 |
| C2 | 5 | 3 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C2 | 5 | 3 | 3 | 8 | 1 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 5 | 3 | 3 | 14 | 1 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 3 | 3 | 3 |
| C2 | 5 | 3 | 3 | 20 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| C2 | 5 | 4 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C2 | 5 | 4 | 4 | 19 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| C2 | 5 | 5 | 16 | 13 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C2 | 5 | 5 | 16 | 16 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| C2 | 5 | 5 | 16 | 18 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 |
| C2 | 5 | 7 | 8 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 5 | 7 | 8 | 20 | 0 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 5 | 8 | 7 | 2 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 5 | 8 | 7 | 11 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 5 | 8 | 7 | 19 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| C2 | 6 | 1 | 17 | 11 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| C2 | 6 | 1 | 17 | 12 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 6 | 3 | 8 | 2 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 6 | 3 | 8 | 4 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 6 | 3 | 8 | 8 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 6 | 4 | 6 | 6 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 6 | 4 | 6 | 16 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 6 | 5 | 16 | 3 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 0 |
| C2 | 6 | 5 | 16 | 15 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C2 | 6 | 5 | 16 | 17 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 |
| C2 | 6 | 5 | 16 | 18 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 0 |
| C2 | 6 | 5 | 16 | 19 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 1 | 3 | 0 |
| C2 | 6 | 7 | 14 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 6 | 8 | 7 | 2 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| C2 | 6 | 8 | 7 | 9 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 2 | 1 |
| C2 | 6 | 8 | 7 | 13 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 6 | 8 | 7 | 15 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C2 | 7 | 1 | 11 | 7 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 1 |
| C2 | 7 | 1 | 11 | 8 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| C2 | 7 | 1 | 11 | 16 | 4 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 7 | 3 | 11 | 14 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 7 | 4 | 13 | 1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 7 | 4 | 13 | 2 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C2 | 7 | 4 | 13 | 7 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C2 | 7 | 4 | 13 | 9 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 7 | 4 | 13 | 16 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 7 | 4 | 13 | 20 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| C2 | 7 | 5 | 7 | 9 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| C2 | 7 | 5 | 7 | 14 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 3 | 0 |
| C2 | 7 | 5 | 7 | 19 | 4 | 0 | 2 | 3 | 2 | 3 | 3 | 3 | 2 | 0 | 3 | 3 | 3 |
| C2 | 7 | 7 | 14 | 13 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C2 | 7 | 7 | 14 | 16 | 1 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 0 | 2 | 2 | 0 |
| C2 | 7 | 8 | 7 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C2 | 7 | 8 | 7 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 7 | 8 | 7 | 12 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C2 | 7 | 8 | 7 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 8 | 1 | 15 | 2 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 8 | 1 | 15 | 3 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 8 | 1 | 15 | 15 | 4 | 3 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 8 | 1 | 15 | 18 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 |
| C2 | 8 | 1 | 15 | 20 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 3 | 2 | 3 |
| C2 | 8 | 3 | 17 | 3 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C2 | 8 | 4 | 17 | 13 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 8 | 4 | 17 | 17 | 4 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 8 | 4 | 17 | 18 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| C2 | 8 | 5 | 16 | 3 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C2 | 8 | 5 | 16 | 16 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 3 |
| C2 | 8 | 5 | 16 | 18 | 1 | 3 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 3 | 1 | 3 | 1 |
| C2 | 8 | 5 | 16 | 19 | 1 | 0 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 0 | 2 | 0 | 0 |
| C2 | 8 | 5 | 16 | 20 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 8 | 6 | 17 | 17 | 4 | 3 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| C2 | 8 | 7 | 12 | 12 | 4 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 8 | 8 | 6 | 6 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C2 | 8 | 8 | 6 | 15 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 8 | 8 | 6 | 17 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 8 | 8 | 6 | 18 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |

</details>
