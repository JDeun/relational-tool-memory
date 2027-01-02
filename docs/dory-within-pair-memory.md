# 현재 답을 보존하는 관계 기억과 후속 예측

**도구의 추가 응답을 활용하자 2,918건에서 정답이 23건 늘었다.** 그 근거를 기억에 한 번 더 써서 다음 판단을 개선하려는 세 방법은 일관된 이득을 보이지 못했다. 가장 좁은 방법은 첫 쓰기로 이후 확률이 바뀌어도 정답 개수는 여섯 평가에서 한 번도 늘지 않았다.

맥에서 날짜와 시간대를 계산하는 합성 도구를 시험했다. 개별 성공·실패 기록 네 개와 그 결과를 설명할 수 있는 여섯 가지 해석을 함께 보관했다. 이력마다 한 번 더 도구를 호출했다. 그 시점을 T라 하고, 각 상태가 추가 응답으로 얼마나 지지되거나 약화됐는지를 나타내는 값을 표지라 한다.

[직전 시험](dory-centered-interaction.md)에서는 첫 쓰기 직후 가장 유력한 답이 그대로여도 네 답의 확률은 달라질 수 있었다. 이번에는 **T+1에서 네 답의 확률까지 그대로 두고 내부 상태만 바꿨다.** 첫 쓰기 한 번만 뺀 대조 S와 비교하면 T+2부터 생기는 차이를 첫 쓰기의 영향으로 볼 수 있다. 이후에는 두 경로가 각자의 상태에서 다시 계산한다.

## 1,280건 중 두 항목을 모두 맞힌 수

| 평가 | 주 후보 P | 새 쓰기 제거 V | 이번 배율만 H | 별도 출력 적합 | 단일 직접 | 112칸 직접 | 단계 전수 | 소형 어댑터 |
|---|---|---|---|---|---|---|---|---|
| A1 | 880 | 882 | 881 | 881 | 869 | 877 | 872 | 872 |
| A2 | 901 | 901 | 901 | 902 | 900 | 897 | 898 | 892 |
| B1 | 891 | 890 | 891 | 891 | 888 | 891 | 889 | 882 |
| B2 | 868 | 868 | 865 | 867 | 874 | 873 | 879 | 860 |
| C1 | 860 | 861 | 860 | 862 | 863 | 859 | 859 | 856 |
| C2 | 870 | 871 | 870 | 873 | 875 | 871 | 877 | 873 |

1은 최초 평가, 2는 새 배선에서 다시 학습한 독립 반복이다. V는 확인 응답을 쓰면서 이번 추가 갱신을 전부 끈다. H는 V의 상태에 P의 현재 갱신 배율만 빌려서 그때의 답을 읽는다. 별도 출력 적합은 현재 답만 보정하도록 따로 학습한다. 서로 다른 후보의 평가는 배선이 다르므로 같은 행 안에서 비교한다.

**A는 같은 배선에서 두 상태 사이의 확률만 옮겼다.** 첫 쓰기가 128개 이력 중 43개에서 내부 상태를 바꿨다. 다음 판단에서 보정 전 확률은 42개, 상태를 그대로 두고 전달 표지만 바꿨을 때 보정 후 확률은 33개에서 달라졌다. 하지만 보정 전 오답 41건은 허용한 만큼 어느 방향으로 옮겨도 고칠 수 없었다. 첫 쓰기를 할 때와 생략할 때 이후 822건의 정답 여부도 같았다.

**B는 현재 같은 답을 내는 배선 사이의 이동도 허용했다.** 두 평가에서 다음 단계 보정 전 오답 44건 중 5건은 허용 범위 안에서 고칠 여지가 있었다. 실제로 고친 건수는 0이었다. 3건은 이동량이 부족했고 나머지 2건은 같은 한도 안에서 방향을 다르게 배정하면 고칠 수 있었다. 이후 전체 819건에서 첫 쓰기를 생략한 경로보다 1건 더 맞혔다.

**C는 확인한 근거를 따를지 거꾸로 쓸지 집단별로 학습했다.** 첫 평가에서는 208개 중 201개 집단에서 강화했고, 반복에서는 227개 중 226개 집단에서 반전했다. 다음 단계 오답 38건 중 이 방향의 강도와 부호를 마음대로 골라도 1건만 고칠 수 있었다. 실제로는 그 1건도 놓쳤다. 단일 직접 계산보다 각각 3건과 5건 덜 맞혔다.

## 확인한 정보가 주는 이득과 내부에 다시 쓰는 효과

여섯 평가에서 확인 직후부터 2,918번 판단했다. 같은 요청에서 확인 응답의 정보만 뺀 경로를 V로 바꾸면 44건을 고치고 21건을 잃었다. **약 0.79%p의 순이득**이다. T+2부터 후속 관측이 확인을 빼고 계산한 경로에 더 잘 맞았던 997건에서도 V는 21건을 고치고 10건을 잃었다. 이후 관측과 어긋났다는 이유만으로 과거의 확인을 모두 버리면 정답을 잃을 수 있다.

반면 이미 확인을 반영한 상태에 첫 쓰기를 한 번 더 하는 효과는 아래와 같다. 각 열은 그 평가에 포함된 훈련 배선에서 새로 학습한 후보의 **첫 쓰기 유지와 생략 사이의 동시 적중 수 차이**다. 빈칸은 당시 그 후보가 아직 없었다는 뜻이다.

| 배선 집합 | A | B | C |
|---|---|---|---|
| A1 | 0 | | |
| A2 | 0 | | |
| B1 | 0 | 0 | |
| B2 | 0 | +1 | |
| C1 | 0 | −1 | 0 |
| C2 | 0 | −1 | −1 |

한 이력에서 여러 번 판단하므로 각 판독이 독립 표본인 것은 아니다. 주 후보가 자신의 두 평가 모두에서 단일 직접 계산보다 정답이 많았던 경우는 A뿐이다. A도 두 번 다 예측 확률의 평균 오차가 더 컸다. 전체와 한 배선씩 제외한 비교에서 첫째·둘째·동시 적중이 모두 앞서고 전체 평균 Brier도 낮아야 하는 [채택 기준](dory-experiment.md#현재-답을-보존하는-관계-기억과-후속-예측)을 통과한 후보는 없었다.

**맥의 합성 개발 시험이다.** 같은 규칙을 외부에서 계산해도 결과가 수치 허용 오차 안에서 같았다. 내부 배치만의 이득, Dory2.0 4B 성능, 실제 어댑터 대비 우위, 총시간·전체 피크 및 추가 피크 메모리 감소나 다른 도구로의 일반화는 입증되지 않았다. 다음 시험에서는 현재 상태의 확률을 다시 배분하는 대신 다음 단계의 두 사건이 함께 일어날 확률을 기억으로 조절한다.

## 원본과 재현

| 실행 | 사전 등록 | 구현 | 결과 고정 | 파일 |
|---|---|---|---|---|
| heathridgefinch | [e3f421c33](https://github.com/JDeun/relational-tool-memory/commit/e3f421c33ef665a8d875342e2cc36f81d2abffd7) | [4d405653a](https://github.com/JDeun/relational-tool-memory/commit/4d405653ab79bf8840f372d13802c909415e59ff) | [d404b9ded](https://github.com/JDeun/relational-tool-memory/commit/d404b9ded2f30ce9d7979ec01c970319ef1e7c81) | [코드](../research/evaluations/rtm_repair_memodaydory_heathridgefinch.py) · [검사](../tests/test_repair_memodaydory_heathridgefinch.py) · [결과](../research/results/rtm-dory2-heathridgefinch-e3f421c33/heathridgefinch.json.xz) |
| sandstonechat | [e3f421c33](https://github.com/JDeun/relational-tool-memory/commit/e3f421c33ef665a8d875342e2cc36f81d2abffd7) | [4d405653a](https://github.com/JDeun/relational-tool-memory/commit/4d405653ab79bf8840f372d13802c909415e59ff) | [0e4f87db8](https://github.com/JDeun/relational-tool-memory/commit/0e4f87db88d6f12bcbd93bddc86f5ee065856e68) | [코드](../research/evaluations/rtm_repair_memodaydory_sandstonechat.py) · [검사](../tests/test_repair_memodaydory_sandstonechat.py) · [결과](../research/results/rtm-dory2-sandstonechat-e3f421c33/sandstonechat.json.xz) |
| orchardhillkite | [8b77af1ed](https://github.com/JDeun/relational-tool-memory/commit/8b77af1ed46ccbdc6d24693a0fb9b5f0de972597) | [a3a8c094b](https://github.com/JDeun/relational-tool-memory/commit/a3a8c094bb445802714ac223ae8837ca48d94a7c) | [1233d3425](https://github.com/JDeun/relational-tool-memory/commit/1233d342562a70b905944c7bd36f955f30ba536e) | [코드](../research/evaluations/rtm_repair_memodaydory_orchardhillkite.py) · [검사](../tests/test_repair_memodaydory_orchardhillkite.py) · [결과](../research/results/rtm-dory2-orchardhillkite-8b77af1ed/orchardhillkite.json.xz) |
| sablecoasttern | [8b77af1ed](https://github.com/JDeun/relational-tool-memory/commit/8b77af1ed46ccbdc6d24693a0fb9b5f0de972597) | [a3a8c094b](https://github.com/JDeun/relational-tool-memory/commit/a3a8c094bb445802714ac223ae8837ca48d94a7c) | [612be4337](https://github.com/JDeun/relational-tool-memory/commit/612be4337aef59082d6929a297bf1ee463795493) | [코드](../research/evaluations/rtm_repair_memodaydory_sablecoasttern.py) · [검사](../tests/test_repair_memodaydory_sablecoasttern.py) · [결과](../research/results/rtm-dory2-sablecoasttern-8b77af1ed/sablecoasttern.json.xz) |
| dappledgroveauk | [a96b6a869](https://github.com/JDeun/relational-tool-memory/commit/a96b6a869d0d7ff57f2a544d698cc505b4b06257) | [a1e165217](https://github.com/JDeun/relational-tool-memory/commit/a1e165217afbb1b8af41910c6a0eb5bcd1590688) | [16384ea5b](https://github.com/JDeun/relational-tool-memory/commit/16384ea5b383ab72807b7ba95466248e53dede1a) | [코드](../research/evaluations/rtm_repair_memodaydory_dappledgroveauk.py) · [검사](../tests/test_repair_memodaydory_dappledgroveauk.py) · [결과](../research/results/rtm-dory2-dappledgroveauk-a96b6a869/dappledgroveauk.json.xz) |
| honeybrooklark | [a96b6a869](https://github.com/JDeun/relational-tool-memory/commit/a96b6a869d0d7ff57f2a544d698cc505b4b06257) | [a1e165217](https://github.com/JDeun/relational-tool-memory/commit/a1e165217afbb1b8af41910c6a0eb5bcd1590688) | [6bfdaaf7f](https://github.com/JDeun/relational-tool-memory/commit/6bfdaaf7f1d1d6209b244b0163d97a6661a96119) | [코드](../research/evaluations/rtm_repair_memodaydory_honeybrooklark.py) · [검사](../tests/test_repair_memodaydory_honeybrooklark.py) · [결과](../research/results/rtm-dory2-honeybrooklark-a96b6a869/honeybrooklark.json.xz) |

<details>
<summary>맥에서 단위 검사 9개와 6개 결과를 재현하는 명령</summary>

```sh
set -eu
export PYTHONPATH=research/evaluations:tests PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -m unittest test_repair_memodaydory_heathridgefinch test_repair_memodaydory_sandstonechat test_repair_memodaydory_orchardhillkite test_repair_memodaydory_sablecoasttern test_repair_memodaydory_dappledgroveauk test_repair_memodaydory_honeybrooklark
tmp=$(mktemp -d)
python3 research/evaluations/rtm_repair_memodaydory_heathridgefinch.py > "$tmp/heathridgefinch.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-heathridgefinch-e3f421c33/heathridgefinch.json.xz | cmp "$tmp/heathridgefinch.json" -
python3 research/evaluations/rtm_repair_memodaydory_sandstonechat.py > "$tmp/sandstonechat.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-sandstonechat-e3f421c33/sandstonechat.json.xz | cmp "$tmp/sandstonechat.json" -
python3 research/evaluations/rtm_repair_memodaydory_orchardhillkite.py > "$tmp/orchardhillkite.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-orchardhillkite-8b77af1ed/orchardhillkite.json.xz | cmp "$tmp/orchardhillkite.json" -
python3 research/evaluations/rtm_repair_memodaydory_sablecoasttern.py > "$tmp/sablecoasttern.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-sablecoasttern-8b77af1ed/sablecoasttern.json.xz | cmp "$tmp/sablecoasttern.json" -
python3 research/evaluations/rtm_repair_memodaydory_dappledgroveauk.py > "$tmp/dappledgroveauk.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-dappledgroveauk-a96b6a869/dappledgroveauk.json.xz | cmp "$tmp/dappledgroveauk.json" -
python3 research/evaluations/rtm_repair_memodaydory_honeybrooklark.py > "$tmp/honeybrooklark.json"
python3 -S -c "import lzma,sys;sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" research/results/rtm-dory2-honeybrooklark-a96b6a869/honeybrooklark.json.xz | cmp "$tmp/honeybrooklark.json" -
```

</details>

## 전체 비교표

1은 최초 평가, 2는 독립 반복이다. 적중은 첫 항목, 둘째 항목, 동시 적중 순이다. 변경·고침·잃음은 비교 대상에서 주 경로로 바꿀 때 최빈 답이 바뀐 수, 오답이 정답이 된 수, 정답이 오답이 된 수다. 배선 제외 최소 차이는 주 경로에서 비교 대상을 뺀 적중 차이의 열별 최솟값이다. Brier는 네 답의 예측 확률과 정답 표시의 제곱차를 합해 판독 수로 나눈 값이다. 반올림 전에 비교한다.

같은 이름의 대조는 접미사로 구분한다. 예를 들어 held_a484는 이번 A에 쓰인 대조이고 held_c483은 직전 C에 쓰인 대조다. 이번 후보의 대조부터 과거 비교 경로 순으로 정리했다.

| 원본 키 | 해석 |
|---|---|
| `switch` | P. 해당 평가의 주 후보 |
| `switch_check` | 같은 규칙의 외부 결합표 검산 |
| `within484 / classes484` | 이번 A와 B를 후속 평가 배선에서 재학습한 경로 |
| `skipfirst / skipread` | 첫 쓰기 생략 S / S에서 이번 쓰기 직전 답 |
| `firstflip / alternate` | 첫 쓰기만 반전 / 첫 쓰기를 지정한 쌍 또는 집단에서만 반전 |
| `between / fitbetween` | 쌍 또는 집단 사이 성분만 사용 / 별도 적합 |
| `firstscore / fitfirstscore` | 첫 쓰기에서 상태 점수만 사용 / 별도 적합 |
| `firsttag / fitfirsttag` | 첫 쓰기에서 표지만 사용 / 별도 적합 |
| `firstplain` | A·B는 L=1, C는 쌍별 표지 차이를 2로 나눠 사용 |
| `flat / fitflat` | C의 집단 계수를 하나로 통일 / 별도 적합 |
| `nomoments / fitnomoments` | C의 집단 계수에서 표지 평균과 분산 제외 / 별도 적합 |
| `regular` | C의 첫 쓰기를 B의 같은 계수 계산으로 교체 |
| `global` | 첫 쓰기에도 같은 계수로 483 B 적용 |
| `pairwise / fitpairwise` | 같은 배선과 유효 비트 안에서만 이동 / 별도 적합 |
| `wire / bit` | 같은 판독행 중 배선이 같은 경우 / 유효 비트가 같은 경우 |
| `interaction483 / normalized483 / gated483` | 483 A·B·C를 같은 배선에서 다시 학습 |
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

첫 행은 후보, 다음 행은 사전 등록한 채택 대조다. 외부 수식 검산과 오류 위치를 알려 준 정정은 채택 비교에서 제외했다. 경로 뒤의 a484·b484·c484는 이번 세 후보를, a483·b483·c483은 직전 세 후보를 뜻한다. 각 평가의 배선 8개를 하나씩 제외하고 남은 7개에서 적중 차이의 최솟값을 기록했다.

| 평가 | 경로 | 첫째 / 둘째 / 동시 | 변경 / 고침 / 잃음 | Brier | 한 배선 제외 최소 차이 |
|---|---|---|---|---|---|
| A1 | `switch` | 1013 / 990 / 880 | 0 / 0 / 0 | 0.440891 | 0 / 0 / 0 |
| A1 | `adjust` | 998 / 983 / 869 | 48 / 23 / 12 | 0.438009 | 9 / 2 / 5 |
| A1 | `single_gate` | 998 / 983 / 869 | 48 / 23 / 12 | 0.437927 | 9 / 2 / 5 |
| A1 | `adapter` | 1008 / 990 / 872 | 81 / 36 / 28 | 0.441271 | 2 / -3 / 3 |
| A1 | `neutral` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438713 | 4 / 1 / 3 |
| A1 | `output_gate` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438646 | 4 / 1 / 3 |
| A1 | `full_neutral` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438712 | 4 / 1 / 3 |
| A1 | `full_gate` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438638 | 4 / 1 / 3 |
| A1 | `disabled` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438713 | 4 / 1 / 3 |
| A1 | `split_gate` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438632 | 4 / 1 / 3 |
| A1 | `mixture_neutral` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438717 | 4 / 1 / 3 |
| A1 | `mixture_gate` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438643 | 4 / 1 / 3 |
| A1 | `product_neutral` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438717 | 4 / 1 / 3 |
| A1 | `from_product` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438643 | 4 / 1 / 3 |
| A1 | `moment` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438708 | 4 / 1 / 3 |
| A1 | `once` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438719 | 4 / 1 / 3 |
| A1 | `pre_trust` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438632 | 4 / 1 / 3 |
| A1 | `local` | 1005 / 986 / 874 | 48 / 21 / 15 | 0.438864 | 4 / 1 / 3 |
| A1 | `common` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438719 | 4 / 1 / 3 |
| A1 | `reverse_trust` | 1004 / 984 / 872 | 48 / 22 / 14 | 0.438785 | 4 / 2 / 4 |
| A1 | `swap_trust` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438768 | 4 / 1 / 3 |
| A1 | `single_given` | 998 / 983 / 869 | 48 / 23 / 12 | 0.437932 | 9 / 2 / 5 |
| A1 | `full_given` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438639 | 4 / 1 / 3 |
| A1 | `single_common` | 998 / 983 / 869 | 48 / 23 / 12 | 0.438017 | 9 / 2 / 5 |
| A1 | `split_common` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438719 | 4 / 1 / 3 |
| A1 | `full_common` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438723 | 4 / 1 / 3 |
| A1 | `gained` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438734 | 4 / 1 / 3 |
| A1 | `online` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438756 | 4 / 1 / 3 |
| A1 | `low_common` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438768 | 4 / 1 / 3 |
| A1 | `centered` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438769 | 4 / 1 / 3 |
| A1 | `ordered` | 1004 / 984 / 872 | 48 / 22 / 14 | 0.438767 | 4 / 2 / 4 |
| A1 | `residual` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438769 | 4 / 1 / 3 |
| A1 | `before_fixed` | 1007 / 985 / 874 | 49 / 21 / 15 | 0.440156 | 1 / 2 / 2 |
| A1 | `before_soft` | 1006 / 985 / 873 | 50 / 22 / 15 | 0.439493 | 2 / 2 / 3 |
| A1 | `before_choice` | 1005 / 986 / 873 | 47 / 21 / 14 | 0.438785 | 4 / 2 / 4 |
| A1 | `past_median` | 1007 / 985 / 874 | 49 / 21 / 15 | 0.440227 | 1 / 2 / 2 |
| A1 | `past_quantile` | 1007 / 985 / 874 | 49 / 21 / 15 | 0.440210 | 1 / 2 / 2 |
| A1 | `past_choice` | 1005 / 987 / 874 | 48 / 21 / 15 | 0.438717 | 4 / 1 / 3 |
| A1 | `output_d` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438645 | 4 / 1 / 3 |
| A1 | `constant` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438729 | 4 / 1 / 3 |
| A1 | `single_constant` | 998 / 983 / 869 | 48 / 23 / 12 | 0.438014 | 9 / 2 / 5 |
| A1 | `scaled` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438713 | 4 / 1 / 3 |
| A1 | `single_scaled` | 998 / 983 / 869 | 48 / 23 / 12 | 0.438010 | 9 / 2 / 5 |
| A1 | `shadow` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438631 | 4 / 1 / 3 |
| A1 | `single_shadow` | 998 / 983 / 869 | 48 / 23 / 12 | 0.437926 | 9 / 2 / 5 |
| A1 | `immediate` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438626 | 4 / 1 / 3 |
| A1 | `single_immediate` | 998 / 983 / 869 | 48 / 23 / 12 | 0.437923 | 9 / 2 / 5 |
| A1 | `recent` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438630 | 4 / 1 / 3 |
| A1 | `priority` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438626 | 4 / 1 / 3 |
| A1 | `single_priority` | 998 / 983 / 869 | 48 / 23 / 12 | 0.437923 | 9 / 2 / 5 |
| A1 | `older` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438641 | 4 / 1 / 3 |
| A1 | `single_older` | 998 / 983 / 869 | 48 / 23 / 12 | 0.437934 | 9 / 2 / 5 |
| A1 | `mean_lag` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438632 | 4 / 1 / 3 |
| A1 | `single_mean_lag` | 998 / 983 / 869 | 48 / 23 / 12 | 0.437927 | 9 / 2 / 5 |
| A1 | `hold_lag` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438638 | 4 / 1 / 3 |
| A1 | `single_hold_lag` | 998 / 983 / 869 | 48 / 23 / 12 | 0.437940 | 9 / 2 / 5 |
| A1 | `independent_lag` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438632 | 4 / 1 / 3 |
| A1 | `single_independent_lag` | 998 / 983 / 869 | 48 / 23 / 12 | 0.437927 | 9 / 2 / 5 |
| A1 | `updated` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438632 | 4 / 1 / 3 |
| A1 | `instant` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438753 | 4 / 1 / 3 |
| A1 | `locked` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438719 | 4 / 1 / 3 |
| A1 | `rho_only` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438713 | 4 / 1 / 3 |
| A1 | `first_only` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438746 | 4 / 1 / 3 |
| A1 | `no_first` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438720 | 4 / 1 / 3 |
| A1 | `inverse` | 1004 / 984 / 872 | 48 / 22 / 14 | 0.438689 | 4 / 2 / 4 |
| A1 | `mixed_start` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438720 | 4 / 1 / 3 |
| A1 | `signed466` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438750 | 4 / 1 / 3 |
| A1 | `free466` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438730 | 4 / 1 / 3 |
| A1 | `trust466` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438747 | 4 / 1 / 3 |
| A1 | `unweighted` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438749 | 4 / 1 / 3 |
| A1 | `current` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438750 | 4 / 1 / 3 |
| A1 | `expected` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438749 | 4 / 1 / 3 |
| A1 | `transfer` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438749 | 4 / 1 / 3 |
| A1 | `orthogonal` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438749 | 4 / 1 / 3 |
| A1 | `restricted` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438749 | 4 / 1 / 3 |
| A1 | `robust` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438749 | 4 / 1 / 3 |
| A1 | `parallel` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438749 | 4 / 1 / 3 |
| A1 | `restore_b` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438721 | 4 / 1 / 3 |
| A1 | `common_b` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438709 | 4 / 1 / 3 |
| A1 | `triplet` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438719 | 4 / 1 / 3 |
| A1 | `early_state` | 1000 / 983 / 871 | 50 / 24 / 15 | 0.438661 | 7 / 2 / 4 |
| A1 | `early_weight` | 1004 / 985 / 873 | 49 / 22 / 15 | 0.438719 | 4 / 1 / 3 |
| A1 | `early_alone` | 1000 / 983 / 871 | 50 / 24 / 15 | 0.438628 | 7 / 2 / 4 |
| A1 | `early_opposite` | 1000 / 982 / 870 | 49 / 24 / 14 | 0.438613 | 7 / 3 / 5 |
| A1 | `early_swap` | 1002 / 987 / 871 | 47 / 23 / 14 | 0.438841 | 6 / 0 / 5 |
| A1 | `early_project` | 998 / 983 / 868 | 49 / 24 / 12 | 0.438405 | 9 / 2 / 6 |
| A1 | `early_once` | 1003 / 984 / 872 | 48 / 22 / 14 | 0.438722 | 5 / 2 / 4 |
| A1 | `early_exact` | 998 / 983 / 869 | 48 / 23 / 12 | 0.438009 | 9 / 2 / 5 |
| A1 | `early_exact_head` | 998 / 983 / 869 | 48 / 23 / 12 | 0.438041 | 9 / 2 / 5 |
| A1 | `always468` | 998 / 983 / 868 | 49 / 24 / 12 | 0.438404 | 9 / 2 / 6 |
| A1 | `recent468` | 998 / 984 / 869 | 49 / 24 / 13 | 0.438624 | 9 / 1 / 5 |
| A1 | `opposite468` | 1003 / 984 / 872 | 49 / 23 / 15 | 0.439012 | 5 / 2 / 4 |
| A1 | `score468` | 1000 / 984 / 871 | 49 / 23 / 14 | 0.438310 | 8 / 1 / 4 |
| A1 | `half468` | 1000 / 983 / 871 | 50 / 24 / 15 | 0.438664 | 7 / 2 / 4 |
| A1 | `anti468` | 1000 / 983 / 871 | 50 / 24 / 15 | 0.438667 | 7 / 2 / 4 |
| A1 | `early` | 1000 / 983 / 871 | 50 / 24 / 15 | 0.438661 | 7 / 2 / 4 |
| A1 | `stage_full` | 1005 / 985 / 872 | 40 / 18 / 10 | 0.440115 | 5 / 1 / 4 |
| A1 | `stage_first` | 1009 / 988 / 876 | 40 / 16 / 12 | 0.440872 | 0 / -2 / 0 |
| A1 | `stage_drop` | 1010 / 986 / 875 | 38 / 16 / 11 | 0.440874 | 0 / -1 / 0 |
| A1 | `stage_inverse` | 1009 / 987 / 874 | 39 / 17 / 11 | 0.441051 | 1 / -2 / 1 |
| A1 | `stage_wire` | 1006 / 986 / 872 | 39 / 17 / 9 | 0.440507 | 4 / 0 / 3 |
| A1 | `phase112` | 1012 / 987 / 877 | 16 / 8 / 5 | 0.442520 | -1 / 0 / 0 |
| A1 | `phase_a469` | 1007 / 985 / 872 | 40 / 17 / 9 | 0.440530 | 3 / 1 / 3 |
| A1 | `fold469` | 1006 / 987 / 873 | 40 / 17 / 10 | 0.440533 | 4 / 0 / 3 |
| A1 | `fold_first469` | 1009 / 988 / 876 | 40 / 16 / 12 | 0.440894 | 0 / -2 / 0 |
| A1 | `fold_drop469` | 1010 / 986 / 875 | 38 / 16 / 11 | 0.440897 | 0 / -1 / 0 |
| A1 | `fold_inverse469` | 1009 / 987 / 874 | 39 / 17 / 11 | 0.441040 | 1 / -2 / 1 |
| A1 | `answer_mean469` | 1006 / 984 / 873 | 34 / 15 / 8 | 0.441300 | 4 / 2 / 3 |
| A1 | `answer_odds469` | 1006 / 984 / 873 | 34 / 15 / 8 | 0.441188 | 4 / 2 / 3 |
| A1 | `static469` | 1010 / 986 / 877 | 32 / 12 / 9 | 0.441597 | 0 / 0 / -1 |
| A1 | `anti469` | 1010 / 987 / 878 | 31 / 11 / 9 | 0.441606 | 0 / -1 / -2 |
| A1 | `remove469` | 1013 / 987 / 878 | 31 / 12 / 10 | 0.441656 | -3 / 0 / -1 |
| A1 | `reflect469` | 1014 / 989 / 880 | 31 / 11 / 11 | 0.441650 | -3 / -2 / -3 |
| A1 | `adaptive_full469` | 1010 / 987 / 878 | 31 / 11 / 9 | 0.441527 | 0 / -1 / -2 |
| A1 | `stage` | 1010 / 986 / 877 | 32 / 12 / 9 | 0.441591 | 0 / 0 / -1 |
| A1 | `switch_drop` | 1013 / 987 / 878 | 31 / 12 / 10 | 0.441616 | -3 / 0 / -1 |
| A1 | `switch_inverse` | 1015 / 990 / 881 | 30 / 10 / 11 | 0.441615 | -4 / -3 / -4 |
| A1 | `switch_erase` | 1010 / 987 / 878 | 31 / 11 / 9 | 0.441537 | 0 / -1 / -2 |
| A1 | `switch_alternate` | 1011 / 985 / 876 | 29 / 12 / 8 | 0.441920 | 0 / 1 / 0 |
| A1 | `persist_a470` | 1009 / 986 / 877 | 32 / 12 / 9 | 0.441498 | 1 / 0 / -1 |
| A1 | `full_a470` | 1009 / 985 / 876 | 33 / 13 / 9 | 0.441372 | 1 / 1 / 0 |
| A1 | `revisit_b470` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441310 | 3 / 1 / 1 |
| A1 | `reset_half470` | 1011 / 985 / 876 | 30 / 12 / 8 | 0.441686 | -1 / 2 / 1 |
| A1 | `remove_b470` | 1012 / 986 / 877 | 32 / 13 / 10 | 0.441507 | -2 / 0 / -1 |
| A1 | `reflect_b470` | 1013 / 991 / 880 | 30 / 11 / 11 | 0.441506 | -3 / -5 / -4 |
| A1 | `compact_b470` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441313 | 3 / 1 / 1 |
| A1 | `full_b470` | 1007 / 984 / 874 | 33 / 14 / 8 | 0.441116 | 3 / 2 / 2 |
| A1 | `pooled_c470` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441506 | 3 / 1 / 1 |
| A1 | `reverse_c470` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441502 | 3 / 1 / 1 |
| A1 | `flat_c470` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441504 | 3 / 1 / 1 |
| A1 | `retain_c470` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441499 | 3 / 1 / 1 |
| A1 | `remove_c470` | 1012 / 987 / 877 | 31 / 13 / 10 | 0.441733 | -2 / -1 / -1 |
| A1 | `reflect_c470` | 1013 / 991 / 880 | 30 / 11 / 11 | 0.441759 | -3 / -5 / -4 |
| A1 | `ordered470` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441510 | 3 / 1 / 1 |
| A1 | `dense470` | 1007 / 984 / 874 | 33 / 14 / 8 | 0.441320 | 3 / 2 / 2 |
| A1 | `retain471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441494 | 3 / 1 / 1 |
| A1 | `remove471` | 1012 / 987 / 877 | 31 / 13 / 10 | 0.441729 | -2 / -1 / -1 |
| A1 | `reflect471` | 1013 / 991 / 880 | 30 / 11 / 11 | 0.441756 | -3 / -5 / -4 |
| A1 | `reverse471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441504 | 3 / 1 / 1 |
| A1 | `evidence471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441504 | 3 / 1 / 1 |
| A1 | `dense_a471` | 1007 / 984 / 874 | 33 / 14 / 8 | 0.441315 | 3 / 2 / 2 |
| A1 | `flat_b471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441499 | 3 / 1 / 1 |
| A1 | `opposite_b471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441499 | 3 / 1 / 1 |
| A1 | `null_b471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441611 | 3 / 1 / 1 |
| A1 | `null_flat471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441611 | 3 / 1 / 1 |
| A1 | `mean_b471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441600 | 3 / 1 / 1 |
| A1 | `mean_flat471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441600 | 3 / 1 / 1 |
| A1 | `invert_b471` | 1007 / 986 / 875 | 31 / 13 / 8 | 0.441708 | 3 / 0 / 1 |
| A1 | `own_b471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441499 | 3 / 1 / 1 |
| A1 | `own_flat471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441499 | 3 / 1 / 1 |
| A1 | `own_null471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441611 | 3 / 1 / 1 |
| A1 | `own_null_flat471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441611 | 3 / 1 / 1 |
| A1 | `common_b471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441499 | 3 / 1 / 1 |
| A1 | `reverse_cell471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441519 | 3 / 1 / 1 |
| A1 | `all_cell471` | 1007 / 985 / 875 | 34 / 14 / 9 | 0.441433 | 3 / 1 / 1 |
| A1 | `none_cell471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441595 | 3 / 1 / 1 |
| A1 | `null_cell471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441611 | 3 / 1 / 1 |
| A1 | `mean_cell471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441600 | 3 / 1 / 1 |
| A1 | `invert_cell471` | 1007 / 986 / 875 | 31 / 13 / 8 | 0.441732 | 3 / 0 / 1 |
| A1 | `cells_c471` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441480 | 3 / 1 / 1 |
| A1 | `fixed472` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441546 | 3 / 1 / 1 |
| A1 | `reverse472` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441550 | 3 / 1 / 1 |
| A1 | `always472` | 1007 / 985 / 875 | 34 / 14 / 9 | 0.441416 | 3 / 1 / 1 |
| A1 | `ignore472` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441611 | 3 / 1 / 1 |
| A1 | `mean472` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441609 | 3 / 1 / 1 |
| A1 | `null472` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441611 | 3 / 1 / 1 |
| A1 | `inverse472` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441680 | 3 / 1 / 1 |
| A1 | `carry472` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441518 | 3 / 1 / 1 |
| A1 | `output472` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441495 | 3 / 1 / 1 |
| A1 | `forecast_a472` | 1007 / 985 / 875 | 32 / 13 / 8 | 0.441544 | 3 / 1 / 1 |
| A1 | `remember_b472` | 1013 / 986 / 877 | 15 / 8 / 5 | 0.442091 | -2 / 1 / 0 |
| A1 | `walk_b472` | 1000 / 983 / 870 | 23 / 15 / 5 | 0.440197 | 7 / 3 / 5 |
| A1 | `locked_b472` | 1008 / 987 / 876 | 13 / 7 / 3 | 0.440494 | 3 / 1 / 2 |
| A1 | `equal_b472` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440722 | -1 / -1 / -2 |
| A1 | `opposite_b472` | 1014 / 989 / 880 | 2 / 1 / 1 | 0.441020 | -1 / 0 / -1 |
| A1 | `scrub_b472` | 1013 / 990 / 881 | 3 / 1 / 2 | 0.440792 | -1 / 0 / -1 |
| A1 | `uniform_b472` | 1010 / 988 / 878 | 11 / 5 / 3 | 0.440083 | 2 / 0 / 1 |
| A1 | `out_b472` | 1008 / 987 / 876 | 13 / 7 / 3 | 0.440366 | 3 / 1 / 2 |
| A1 | `phase_b472` | 1011 / 988 / 879 | 10 / 4 / 3 | 0.440121 | 1 / 0 / 0 |
| A1 | `fixed_c472` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440722 | -1 / -1 / -2 |
| A1 | `reverse_c472` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440695 | -1 / -1 / -2 |
| A1 | `remember_c472` | 1013 / 986 / 877 | 15 / 8 / 5 | 0.442091 | -2 / 1 / 0 |
| A1 | `walk_c472` | 1000 / 983 / 870 | 23 / 15 / 5 | 0.440197 | 7 / 3 / 5 |
| A1 | `scrub_c472` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441022 | -1 / -1 / -2 |
| A1 | `uniform_c472` | 1009 / 987 / 876 | 11 / 6 / 2 | 0.440552 | 2 / 1 / 1 |
| A1 | `terminal_c472` | 1001 / 985 / 871 | 21 / 13 / 4 | 0.439529 | 8 / 2 / 5 |
| A1 | `out_c472` | 1009 / 987 / 877 | 12 / 6 / 3 | 0.440285 | 2 / 1 / 1 |
| A1 | `merge472` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440747 | -1 / -1 / -2 |
| A1 | `fixed_a473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440723 | -1 / -1 / -2 |
| A1 | `reverse_a473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440696 | -1 / -1 / -2 |
| A1 | `remember_a473` | 1013 / 986 / 877 | 15 / 8 / 5 | 0.442101 | -2 / 1 / 0 |
| A1 | `walk_a473` | 1000 / 983 / 870 | 23 / 15 / 5 | 0.440197 | 7 / 3 / 5 |
| A1 | `static_a473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441022 | -1 / -1 / -2 |
| A1 | `terminal_a473` | 1001 / 985 / 871 | 21 / 13 / 4 | 0.439530 | 8 / 2 / 5 |
| A1 | `output_a473` | 1009 / 987 / 877 | 12 / 6 / 3 | 0.440291 | 2 / 1 / 1 |
| A1 | `conditional473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `frozen_b473` | 1005 / 987 / 873 | 60 / 23 / 16 | 0.442269 | 5 / 0 / 3 |
| A1 | `reverse_b473` | 1005 / 989 / 874 | 62 / 23 / 17 | 0.443610 | 5 / -1 / 2 |
| A1 | `recent_b473` | 1005 / 987 / 873 | 60 / 23 / 16 | 0.441882 | 5 / 0 / 3 |
| A1 | `permuted_b473` | 996 / 978 / 864 | 68 / 30 / 14 | 0.446720 | 11 / 6 / 10 |
| A1 | `static_b473` | 1004 / 988 / 873 | 61 / 23 / 16 | 0.442901 | 6 / -1 / 3 |
| A1 | `output_b473` | 1005 / 987 / 873 | 60 / 23 / 16 | 0.441865 | 5 / 0 / 3 |
| A1 | `edge473` | 1006 / 988 / 874 | 59 / 22 / 16 | 0.441413 | 4 / -1 / 2 |
| A1 | `frozen_c473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `negative_c473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440709 | -1 / -1 / -2 |
| A1 | `last_c473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440866 | -1 / -1 / -2 |
| A1 | `scramble_c473` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.441077 | -2 / -1 / -3 |
| A1 | `swap_c473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440707 | -1 / -1 / -2 |
| A1 | `mean_c473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440771 | -1 / -1 / -2 |
| A1 | `output_c473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440771 | -1 / -1 / -2 |
| A1 | `shared_c473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440946 | -1 / -1 / -2 |
| A1 | `transfer473` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440774 | -1 / -1 / -2 |
| A1 | `zero_a474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `reverse_a474` | 1008 / 982 / 873 | 19 / 12 / 5 | 0.443988 | 1 / 3 / 1 |
| A1 | `no_check_a474` | 1015 / 993 / 884 | 7 / 1 / 5 | 0.440980 | -3 / -3 / -4 |
| A1 | `erase_a474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `start_a474` | 1015 / 993 / 884 | 7 / 1 / 5 | 0.441008 | -3 / -3 / -4 |
| A1 | `static_a474` | 1014 / 993 / 883 | 9 / 2 / 5 | 0.441179 | -2 / -4 / -4 |
| A1 | `output_a474` | 1015 / 993 / 884 | 7 / 1 / 5 | 0.440820 | -3 / -3 / -4 |
| A1 | `past474` | 1015 / 993 / 884 | 7 / 1 / 5 | 0.440919 | -3 / -3 / -4 |
| A1 | `zero_b474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `reverse_b474` | 1015 / 993 / 884 | 4 / 0 / 4 | 0.441239 | -2 / -3 / -4 |
| A1 | `no_check_b474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441162 | -1 / -1 / -2 |
| A1 | `erase_b474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `start_b474` | 1016 / 991 / 883 | 11 / 3 / 6 | 0.441250 | -4 / -3 / -4 |
| A1 | `unlimited_b474` | 1015 / 992 / 884 | 9 / 2 / 6 | 0.440909 | -3 / -3 / -5 |
| A1 | `output_b474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441148 | -1 / -1 / -2 |
| A1 | `record0_b474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440674 | -1 / -1 / -2 |
| A1 | `record1_b474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441022 | -1 / -1 / -2 |
| A1 | `record2_b474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441056 | -1 / -1 / -2 |
| A1 | `record3_b474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441022 | -1 / -1 / -2 |
| A1 | `single474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441158 | -1 / -1 / -2 |
| A1 | `still_c474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `inverse_c474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440734 | -1 / -1 / -2 |
| A1 | `erase_c474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `start_c474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440749 | -1 / -1 / -2 |
| A1 | `no_check_c474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440762 | -1 / -1 / -2 |
| A1 | `short_c474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440752 | -1 / -1 / -2 |
| A1 | `phase_c474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440758 | -1 / -1 / -2 |
| A1 | `output_c474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440749 | -1 / -1 / -2 |
| A1 | `initial_c474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `shared_c474` | 1008 / 988 / 877 | 16 / 8 / 5 | 0.439075 | 0 / 0 / 0 |
| A1 | `speed474` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440763 | -1 / -1 / -2 |
| A1 | `zero_a475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `reverse_a475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440749 | -1 / -1 / -2 |
| A1 | `rotate_a475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440749 | -1 / -1 / -2 |
| A1 | `cut_a475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `output_a475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `refit_a475` | 1016 / 989 / 882 | 5 / 1 / 3 | 0.440602 | -3 / 0 / -3 |
| A1 | `one475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440747 | -1 / -1 / -2 |
| A1 | `zero_b475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `reverse_b475` | 1013 / 990 / 881 | 5 / 1 / 2 | 0.440750 | -1 / 0 / -2 |
| A1 | `rotate_b475` | 1014 / 990 / 882 | 3 / 0 / 2 | 0.440807 | -1 / 0 / -2 |
| A1 | `cut_b475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440739 | -1 / -1 / -2 |
| A1 | `output_b475` | 1013 / 991 / 881 | 3 / 1 / 2 | 0.440802 | -1 / -1 / -2 |
| A1 | `refit_b475` | 1015 / 990 / 882 | 4 / 0 / 2 | 0.440605 | -2 / 0 / -2 |
| A1 | `fixed_b475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440702 | -1 / -1 / -2 |
| A1 | `locked_b475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440730 | -1 / -1 / -2 |
| A1 | `plane475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440785 | -1 / -1 / -2 |
| A1 | `zero_c475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `reverse_c475` | 1010 / 990 / 879 | 8 / 4 / 3 | 0.441480 | 1 / -1 / -1 |
| A1 | `rotate_c475` | 1016 / 989 / 882 | 7 / 2 / 4 | 0.439400 | -3 / 0 / -3 |
| A1 | `cut_c475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440713 | -1 / -1 / -2 |
| A1 | `output_c475` | 1009 / 991 / 880 | 11 / 3 / 3 | 0.440859 | 2 / -2 / -2 |
| A1 | `refit_c475` | 1011 / 991 / 882 | 10 / 2 / 4 | 0.440642 | 1 / -2 / -2 |
| A1 | `plain_c475` | 1013 / 990 / 881 | 5 / 1 / 2 | 0.440771 | -1 / 0 / -1 |
| A1 | `learn_c475` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440773 | -1 / -1 / -2 |
| A1 | `euclid_c475` | 1013 / 988 / 880 | 7 / 2 / 2 | 0.440940 | -1 / 0 / -1 |
| A1 | `local475` | 1013 / 990 / 881 | 5 / 1 / 2 | 0.440773 | -1 / 0 / -1 |
| A1 | `skip_a475` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `n_a476` | 1010 / 985 / 876 | 9 / 5 / 1 | 0.442517 | 1 / 3 / 2 |
| A1 | `h_a476` | 1013 / 988 / 879 | 6 / 3 / 2 | 0.440025 | -1 / 1 / 0 |
| A1 | `uniform_a476` | 1014 / 990 / 882 | 5 / 1 / 3 | 0.440433 | -1 / 0 / -2 |
| A1 | `nov_a476` | 1014 / 989 / 880 | 5 / 2 / 2 | 0.440138 | -1 / 0 / -1 |
| A1 | `non_a476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440667 | -1 / -1 / -2 |
| A1 | `noh_a476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440753 | -1 / -1 / -2 |
| A1 | `reverse_a476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440673 | -1 / -1 / -2 |
| A1 | `cut_a476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440728 | -1 / -1 / -2 |
| A1 | `late_a476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440684 | -1 / -1 / -2 |
| A1 | `output_a476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440705 | -1 / -1 / -2 |
| A1 | `update_a476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440672 | -1 / -1 / -2 |
| A1 | `refit_a476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440709 | -1 / -1 / -2 |
| A1 | `fork476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440672 | -1 / -1 / -2 |
| A1 | `n_b476` | 1010 / 985 / 876 | 9 / 5 / 1 | 0.442517 | 1 / 3 / 2 |
| A1 | `h_b476` | 1013 / 988 / 879 | 6 / 3 / 2 | 0.440025 | -1 / 1 / 0 |
| A1 | `uniform_b476` | 1014 / 990 / 882 | 5 / 1 / 3 | 0.440433 | -1 / 0 / -2 |
| A1 | `nov_b476` | 1014 / 989 / 880 | 5 / 2 / 2 | 0.440113 | -1 / 0 / -1 |
| A1 | `non_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440658 | -1 / -1 / -2 |
| A1 | `noh_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440753 | -1 / -1 / -2 |
| A1 | `reverse_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440663 | -1 / -1 / -2 |
| A1 | `cut_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440727 | -1 / -1 / -2 |
| A1 | `late_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440676 | -1 / -1 / -2 |
| A1 | `output_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440699 | -1 / -1 / -2 |
| A1 | `update_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440664 | -1 / -1 / -2 |
| A1 | `refit_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440703 | -1 / -1 / -2 |
| A1 | `d_b476` | 1009 / 988 / 877 | 11 / 6 / 3 | 0.440809 | 2 / 1 / 1 |
| A1 | `four_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440699 | -1 / -1 / -2 |
| A1 | `minus_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440663 | -1 / -1 / -2 |
| A1 | `additive_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440663 | -1 / -1 / -2 |
| A1 | `learn_b476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440667 | -1 / -1 / -2 |
| A1 | `quad476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440663 | -1 / -1 / -2 |
| A1 | `n_c476` | 1010 / 985 / 876 | 9 / 5 / 1 | 0.442517 | 1 / 3 / 2 |
| A1 | `h_c476` | 1013 / 988 / 879 | 6 / 3 / 2 | 0.440025 | -1 / 1 / 0 |
| A1 | `swap_c476` | 1008 / 989 / 877 | 9 / 5 / 2 | 0.442407 | 3 / 0 / 1 |
| A1 | `noverify_c476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441407 | -1 / -1 / -2 |
| A1 | `noobs_c476` | 1010 / 990 / 878 | 7 / 4 / 2 | 0.441452 | 1 / -1 / 0 |
| A1 | `reverse_c476` | 1011 / 987 / 877 | 12 / 6 / 3 | 0.441090 | 1 / 0 / 0 |
| A1 | `cut_c476` | 1012 / 991 / 880 | 4 / 2 / 2 | 0.441276 | 0 / -1 / -1 |
| A1 | `held_c476` | 1009 / 988 / 877 | 10 / 5 / 2 | 0.442248 | 1 / 1 / 0 |
| A1 | `raw_c476` | 1003 / 980 / 868 | 29 / 19 / 7 | 0.445189 | 6 / 7 / 7 |
| A1 | `fitnoverify_c476` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441347 | -1 / -1 / -2 |
| A1 | `fitnoobs_c476` | 1010 / 990 / 878 | 7 / 4 / 2 | 0.441471 | 1 / -1 / 0 |
| A1 | `fitheld_c476` | 1008 / 988 / 876 | 11 / 6 / 2 | 0.442519 | 2 / 1 / 1 |
| A1 | `fitraw_c476` | 1003 / 980 / 868 | 29 / 19 / 7 | 0.445097 | 6 / 7 / 7 |
| A1 | `signed476` | 1009 / 989 / 878 | 8 / 4 / 2 | 0.442215 | 2 / 0 / 0 |
| A1 | `held_a477` | 1007 / 987 / 873 | 14 / 9 / 2 | 0.445362 | 2 / 1 / 3 |
| A1 | `omit_a477` | 1008 / 988 / 876 | 7 / 5 / 1 | 0.443615 | 2 / 1 / 1 |
| A1 | `prior_a477` | 1007 / 988 / 875 | 8 / 6 / 1 | 0.443493 | 3 / 1 / 2 |
| A1 | `only_a477` | 1011 / 987 / 876 | 6 / 5 / 1 | 0.442495 | 1 / 1 / 2 |
| A1 | `roll_a477` | 1009 / 988 / 877 | 6 / 4 / 1 | 0.441821 | 2 / 1 / 1 |
| A1 | `double_a477` | 1013 / 991 / 881 | 1 / 0 / 1 | 0.440820 | 0 / -1 / -1 |
| A1 | `reverse_a477` | 1008 / 984 / 872 | 16 / 10 / 2 | 0.446275 | 2 / 3 / 4 |
| A1 | `cut_a477` | 1011 / 989 / 878 | 4 / 3 / 1 | 0.442251 | 1 / -1 / 0 |
| A1 | `zero_a477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitheld_a477` | 1010 / 991 / 877 | 12 / 7 / 4 | 0.445729 | 0 / -2 / 0 |
| A1 | `fitomit_a477` | 1009 / 988 / 877 | 9 / 5 / 2 | 0.442912 | 1 / 0 / 0 |
| A1 | `fitprior_a477` | 1009 / 989 / 877 | 8 / 5 / 2 | 0.442116 | 2 / 0 / 1 |
| A1 | `fitonly_a477` | 1011 / 989 / 878 | 4 / 3 / 1 | 0.441171 | 1 / 0 / 1 |
| A1 | `source477` | 1007 / 988 / 874 | 9 / 7 / 1 | 0.443832 | 3 / 0 / 3 |
| A1 | `held_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `free_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `prior_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fixed_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `roll_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `mass_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `reverse_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `cut_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `zero_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitheld_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440758 | -1 / -1 / -2 |
| A1 | `fitfree_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440765 | -1 / -1 / -2 |
| A1 | `fitprior_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitfixed_b477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `bind477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `held_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440746 | -1 / -1 / -2 |
| A1 | `shared_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440744 | -1 / -1 / -2 |
| A1 | `prior_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440766 | -1 / -1 / -2 |
| A1 | `noverify_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440725 | -1 / -1 / -2 |
| A1 | `both_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440739 | -1 / -1 / -2 |
| A1 | `roll_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440714 | -1 / -1 / -2 |
| A1 | `reverse_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440774 | -1 / -1 / -2 |
| A1 | `cut_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440746 | -1 / -1 / -2 |
| A1 | `zero_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitheld_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440709 | -1 / -1 / -2 |
| A1 | `fitshared_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440750 | -1 / -1 / -2 |
| A1 | `fitprior_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitnoverify_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440726 | -1 / -1 / -2 |
| A1 | `fitboth_c477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440766 | -1 / -1 / -2 |
| A1 | `latent477` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440733 | -1 / -1 / -2 |
| A1 | `held_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `open_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `shared_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `last_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `freeze_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `reverse_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `roll_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `noverify_a478` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `zero_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitopen_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitlast_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitshared_a478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `coupled478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `held_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `open_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `shared_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `last_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `freeze_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `reverse_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `roll_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `noverify_b478` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `zero_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitopen_b478` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440768 | -2 / -1 / -3 |
| A1 | `fitlast_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitshared_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `plain_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `scaled_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fixed_b478` | 1015 / 990 / 883 | 4 / 0 / 3 | 0.440823 | -2 / 0 / -3 |
| A1 | `fitplain_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitscaled_b478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `contrast478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `held_c478` | 1014 / 992 / 882 | 3 / 0 / 2 | 0.440800 | -1 / -2 / -2 |
| A1 | `open_c478` | 1014 / 992 / 882 | 3 / 0 / 2 | 0.440778 | -1 / -2 / -2 |
| A1 | `shared_c478` | 1014 / 990 / 882 | 3 / 0 / 2 | 0.440805 | -1 / 0 / -2 |
| A1 | `last_c478` | 1014 / 991 / 882 | 5 / 0 / 2 | 0.440679 | -2 / -1 / -2 |
| A1 | `freeze_c478` | 1016 / 988 / 882 | 6 / 1 / 3 | 0.440705 | -4 / 1 / -3 |
| A1 | `reverse_c478` | 1012 / 990 / 881 | 7 / 2 / 3 | 0.441050 | 0 / -1 / -2 |
| A1 | `roll_c478` | 1015 / 990 / 883 | 4 / 0 / 3 | 0.440823 | -2 / 0 / -3 |
| A1 | `noverify_c478` | 1010 / 986 / 875 | 23 / 10 / 5 | 0.446914 | 1 / 1 / 2 |
| A1 | `cut_c478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440839 | -1 / -1 / -2 |
| A1 | `zero_c478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitopen_c478` | 1014 / 992 / 882 | 3 / 0 / 2 | 0.440781 | -1 / -2 / -2 |
| A1 | `fitlast_c478` | 1014 / 991 / 882 | 5 / 0 / 2 | 0.440687 | -2 / -1 / -2 |
| A1 | `fitshared_c478` | 1014 / 991 / 883 | 5 / 0 / 3 | 0.440714 | -2 / -1 / -3 |
| A1 | `center_c478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440726 | -1 / -1 / -2 |
| A1 | `tied_c478` | 1016 / 991 / 883 | 5 / 0 / 3 | 0.440658 | -3 / -1 / -3 |
| A1 | `swap_c478` | 1015 / 991 / 883 | 5 / 0 / 3 | 0.440785 | -2 / -1 / -3 |
| A1 | `fitcenter_c478` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fittied_c478` | 1016 / 992 / 884 | 6 / 0 / 4 | 0.440662 | -3 / -2 / -4 |
| A1 | `split478` | 1016 / 992 / 884 | 5 / 0 / 4 | 0.440621 | -3 / -2 / -4 |
| A1 | `held_a479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440556 | -1 / -1 / -2 |
| A1 | `open_a479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440555 | -1 / -1 / -2 |
| A1 | `shared_a479` | 1013 / 990 / 881 | 3 / 1 / 2 | 0.440355 | -1 / -1 / -2 |
| A1 | `last_a479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440364 | -2 / -1 / -3 |
| A1 | `freeze_a479` | 1015 / 987 / 880 | 6 / 2 / 2 | 0.440547 | -3 / 2 / -1 |
| A1 | `reverse_a479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441456 | -1 / -1 / -2 |
| A1 | `roll_a479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.441061 | -2 / -1 / -3 |
| A1 | `noverify_a479` | 1005 / 983 / 871 | 23 / 12 / 3 | 0.446842 | 6 / 5 / 6 |
| A1 | `cut_a479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440678 | -1 / -1 / -2 |
| A1 | `zero_a479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_a479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440560 | -2 / -1 / -3 |
| A1 | `wide_a479` | 1012 / 986 / 878 | 7 / 4 / 2 | 0.440091 | 0 / 3 / 1 |
| A1 | `trust_a479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440387 | -2 / -1 / -3 |
| A1 | `fitopen_a479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440535 | -2 / -1 / -3 |
| A1 | `fitlast_a479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440411 | -2 / -1 / -3 |
| A1 | `fitshared_a479` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440167 | -2 / 0 / -2 |
| A1 | `fitwide_a479` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440274 | -2 / 0 / -2 |
| A1 | `fittrust_a479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440388 | -2 / -1 / -3 |
| A1 | `motion479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440379 | -2 / -1 / -3 |
| A1 | `held_b479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440522 | -1 / -1 / -2 |
| A1 | `open_b479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440519 | -1 / -1 / -2 |
| A1 | `shared_b479` | 1013 / 990 / 881 | 3 / 1 / 2 | 0.440331 | -1 / -1 / -2 |
| A1 | `last_b479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440321 | -2 / -1 / -3 |
| A1 | `freeze_b479` | 1015 / 987 / 880 | 6 / 2 / 2 | 0.440581 | -3 / 2 / -1 |
| A1 | `reverse_b479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441646 | -1 / -1 / -2 |
| A1 | `roll_b479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.441027 | -2 / -1 / -3 |
| A1 | `noverify_b479` | 1005 / 983 / 871 | 23 / 12 / 3 | 0.446882 | 6 / 5 / 6 |
| A1 | `cut_b479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440668 | -1 / -1 / -2 |
| A1 | `zero_b479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_b479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440565 | -2 / -1 / -3 |
| A1 | `wide_b479` | 1012 / 986 / 878 | 7 / 4 / 2 | 0.440246 | 0 / 3 / 1 |
| A1 | `trust_b479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440361 | -2 / -1 / -3 |
| A1 | `fitopen_b479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440421 | -2 / -1 / -3 |
| A1 | `fitlast_b479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440411 | -2 / -1 / -3 |
| A1 | `fitshared_b479` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440265 | -2 / 0 / -2 |
| A1 | `fitwide_b479` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440273 | -2 / 0 / -2 |
| A1 | `fittrust_b479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440363 | -2 / -1 / -3 |
| A1 | `bare_b479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440534 | -2 / -1 / -3 |
| A1 | `duration_b479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440358 | -2 / -1 / -3 |
| A1 | `fitbare_b479` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440287 | -2 / 0 / -2 |
| A1 | `fitduration_b479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440357 | -2 / -1 / -3 |
| A1 | `compact479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440358 | -2 / -1 / -3 |
| A1 | `held_c479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440564 | -1 / -1 / -2 |
| A1 | `open_c479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440563 | -1 / -1 / -2 |
| A1 | `shared_c479` | 1013 / 990 / 881 | 3 / 1 / 2 | 0.440437 | -1 / -1 / -2 |
| A1 | `last_c479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440375 | -2 / -1 / -3 |
| A1 | `freeze_c479` | 1015 / 989 / 882 | 5 / 1 / 3 | 0.440472 | -3 / 0 / -3 |
| A1 | `reverse_c479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441326 | -1 / -1 / -2 |
| A1 | `roll_c479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440770 | -2 / -1 / -3 |
| A1 | `noverify_c479` | 1005 / 983 / 871 | 23 / 12 / 3 | 0.446873 | 6 / 5 / 6 |
| A1 | `cut_c479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440682 | -1 / -1 / -2 |
| A1 | `zero_c479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_c479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440588 | -2 / -1 / -3 |
| A1 | `wide_c479` | 1014 / 988 / 880 | 5 / 2 / 2 | 0.440064 | -2 / 1 / -1 |
| A1 | `trust_c479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440412 | -2 / -1 / -3 |
| A1 | `fitopen_c479` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440467 | -1 / -1 / -2 |
| A1 | `fitlast_c479` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440396 | -2 / -1 / -3 |
| A1 | `fitshared_c479` | 1013 / 990 / 881 | 3 / 1 / 2 | 0.440393 | -1 / -1 / -2 |
| A1 | `fitwide_c479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440319 | -2 / -1 / -3 |
| A1 | `fittrust_c479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440415 | -2 / -1 / -3 |
| A1 | `source_c479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440437 | -2 / -1 / -3 |
| A1 | `unlink_c479` | 1013 / 990 / 881 | 3 / 1 / 2 | 0.440424 | -1 / -1 / -2 |
| A1 | `prior_c479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440421 | -2 / -1 / -3 |
| A1 | `fitunlink_c479` | 1013 / 990 / 881 | 3 / 1 / 2 | 0.440455 | -1 / -1 / -2 |
| A1 | `fitprior_c479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440377 | -2 / -1 / -3 |
| A1 | `arrival479` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440412 | -2 / -1 / -3 |
| A1 | `held_a480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440528 | -1 / -1 / -2 |
| A1 | `open_a480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440527 | -1 / -1 / -2 |
| A1 | `half_a480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `swap_a480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `recent_a480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440307 | -2 / 0 / -2 |
| A1 | `own_a480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440329 | -2 / 0 / -2 |
| A1 | `shared_a480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440291 | -2 / 0 / -2 |
| A1 | `last_a480` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440262 | -2 / -1 / -3 |
| A1 | `freeze_a480` | 1015 / 987 / 880 | 6 / 2 / 2 | 0.440469 | -3 / 2 / -1 |
| A1 | `reverse_a480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441705 | -1 / -1 / -2 |
| A1 | `roll_a480` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.441056 | -2 / -1 / -3 |
| A1 | `noverify_a480` | 1005 / 983 / 871 | 23 / 12 / 3 | 0.446779 | 6 / 5 / 6 |
| A1 | `cut_a480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440682 | -1 / -1 / -2 |
| A1 | `zero_a480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_a480` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440513 | -2 / -1 / -3 |
| A1 | `fitopen_a480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440531 | -1 / -1 / -2 |
| A1 | `fithalf_a480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `fitswap_a480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440305 | -2 / 0 / -2 |
| A1 | `fitrecent_a480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `sharing480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440307 | -2 / 0 / -2 |
| A1 | `held_b480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440527 | -1 / -1 / -2 |
| A1 | `open_b480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440526 | -1 / -1 / -2 |
| A1 | `half_b480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `swap_b480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `recent_b480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `own_b480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440328 | -2 / 0 / -2 |
| A1 | `shared_b480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440290 | -2 / 0 / -2 |
| A1 | `last_b480` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440261 | -2 / -1 / -3 |
| A1 | `freeze_b480` | 1015 / 987 / 880 | 6 / 2 / 2 | 0.440469 | -3 / 2 / -1 |
| A1 | `reverse_b480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.441709 | -1 / -1 / -2 |
| A1 | `roll_b480` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.441057 | -2 / -1 / -3 |
| A1 | `noverify_b480` | 1005 / 983 / 871 | 23 / 12 / 3 | 0.446778 | 6 / 5 / 6 |
| A1 | `cut_b480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440682 | -1 / -1 / -2 |
| A1 | `zero_b480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_b480` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440512 | -2 / -1 / -3 |
| A1 | `fitopen_b480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440528 | -1 / -1 / -2 |
| A1 | `fithalf_b480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `fitswap_b480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `fitrecent_b480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440305 | -2 / 0 / -2 |
| A1 | `pool_b480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `rotate_b480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440305 | -2 / 0 / -2 |
| A1 | `separate480` | 1014 / 989 / 881 | 4 / 1 / 2 | 0.440306 | -2 / 0 / -2 |
| A1 | `held_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `open_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `half_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `swap_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `recent_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `own_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440741 | -1 / -1 / -2 |
| A1 | `shared_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440755 | -1 / -1 / -2 |
| A1 | `last_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `freeze_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440749 | -1 / -1 / -2 |
| A1 | `reverse_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `roll_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `noverify_c480` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447097 | 3 / 4 / 4 |
| A1 | `cut_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `zero_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitopen_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fithalf_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitswap_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitrecent_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitneutral_c480` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440466 | -2 / -1 / -3 |
| A1 | `aligned_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440741 | -1 / -1 / -2 |
| A1 | `neutral_c480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440745 | -1 / -1 / -2 |
| A1 | `opposed480` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `held_a481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440785 | -1 / -1 / -2 |
| A1 | `open_a481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440785 | -1 / -1 / -2 |
| A1 | `static_a481` | 1010 / 988 / 876 | 8 / 6 / 2 | 0.443245 | 1 / 1 / 2 |
| A1 | `blind_a481` | 1012 / 990 / 880 | 4 / 2 / 2 | 0.441231 | -1 / -1 / -2 |
| A1 | `flip_a481` | 1011 / 990 / 880 | 3 / 1 / 1 | 0.440561 | 1 / 0 / 0 |
| A1 | `reverse_a481` | 1011 / 990 / 880 | 5 / 2 / 2 | 0.440508 | 1 / -1 / -1 |
| A1 | `roll_a481` | 1012 / 988 / 880 | 5 / 2 / 2 | 0.441591 | 0 / 1 / -1 |
| A1 | `noverify_a481` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_a481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440754 | -1 / -1 / -2 |
| A1 | `zero_a481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_a481` | 1012 / 989 / 879 | 3 / 2 / 1 | 0.441393 | -1 / 0 / -1 |
| A1 | `skipfirst_a481` | 1012 / 989 / 879 | 3 / 2 / 1 | 0.441378 | -1 / 0 / -1 |
| A1 | `pulse_a481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440791 | -1 / -1 / -2 |
| A1 | `fitopen_a481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitstatic_a481` | 1012 / 990 / 880 | 4 / 2 / 2 | 0.441711 | -1 / -1 / -2 |
| A1 | `fitblind_a481` | 1012 / 989 / 879 | 3 / 2 / 1 | 0.441389 | -1 / 0 / -1 |
| A1 | `provenance481` | 1012 / 989 / 879 | 3 / 2 / 1 | 0.441482 | -1 / 0 / -1 |
| A1 | `held_b481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440795 | -1 / -1 / -2 |
| A1 | `open_b481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440798 | -1 / -1 / -2 |
| A1 | `static_b481` | 1009 / 989 / 876 | 6 / 5 / 1 | 0.443488 | 2 / 0 / 2 |
| A1 | `blind_b481` | 1013 / 990 / 881 | 5 / 2 / 3 | 0.441277 | -2 / -1 / -3 |
| A1 | `flip_b481` | 1011 / 990 / 880 | 3 / 1 / 1 | 0.440553 | 1 / 0 / 0 |
| A1 | `reverse_b481` | 1012 / 991 / 881 | 4 / 1 / 2 | 0.440457 | 0 / -1 / -1 |
| A1 | `roll_b481` | 1011 / 989 / 880 | 6 / 2 / 2 | 0.441474 | 1 / 0 / -1 |
| A1 | `noverify_b481` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_b481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440760 | -1 / -1 / -2 |
| A1 | `zero_b481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_b481` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441402 | -2 / 0 / -2 |
| A1 | `skipfirst_b481` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441386 | -2 / 0 / -2 |
| A1 | `pulse_b481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440806 | -1 / -1 / -2 |
| A1 | `fitopen_b481` | 1013 / 991 / 881 | 3 / 1 / 2 | 0.440819 | -1 / -1 / -2 |
| A1 | `fitstatic_b481` | 1010 / 989 / 880 | 8 / 3 / 3 | 0.440160 | 2 / 0 / -1 |
| A1 | `fitblind_b481` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441431 | -2 / 0 / -2 |
| A1 | `detail481` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441501 | -2 / 0 / -2 |
| A1 | `held_c481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440796 | -1 / -1 / -2 |
| A1 | `open_c481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440797 | -1 / -1 / -2 |
| A1 | `static_c481` | 1010 / 988 / 876 | 6 / 5 / 1 | 0.443070 | 1 / 1 / 2 |
| A1 | `blind_c481` | 1013 / 990 / 881 | 5 / 2 / 3 | 0.441239 | -2 / -1 / -3 |
| A1 | `flip_c481` | 1012 / 991 / 881 | 4 / 1 / 2 | 0.440526 | 0 / -1 / -1 |
| A1 | `reverse_c481` | 1012 / 991 / 881 | 4 / 1 / 2 | 0.440477 | 0 / -1 / -1 |
| A1 | `roll_c481` | 1011 / 989 / 880 | 6 / 2 / 2 | 0.441585 | 1 / 0 / -1 |
| A1 | `noverify_c481` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_c481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440759 | -1 / -1 / -2 |
| A1 | `zero_c481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_c481` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441446 | -2 / 0 / -2 |
| A1 | `skipfirst_c481` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441436 | -2 / 0 / -2 |
| A1 | `pulse_c481` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440799 | -1 / -1 / -2 |
| A1 | `nodir_c481` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441551 | -2 / 0 / -2 |
| A1 | `fitopen_c481` | 1013 / 991 / 881 | 3 / 1 / 2 | 0.440811 | -1 / -1 / -2 |
| A1 | `fitstatic_c481` | 1009 / 985 / 875 | 12 / 8 / 3 | 0.441659 | 1 / 3 / 2 |
| A1 | `fitblind_c481` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441552 | -1 / 0 / -1 |
| A1 | `fitnodir_c481` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441550 | -2 / 0 / -2 |
| A1 | `selective481` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441551 | -2 / 0 / -2 |
| A1 | `held_a482` | 1014 / 991 / 882 | 4 / 1 / 3 | 0.440860 | -2 / -1 / -3 |
| A1 | `open_a482` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440828 | -2 / -1 / -3 |
| A1 | `static_a482` | 1010 / 988 / 876 | 7 / 5 / 1 | 0.441674 | 1 / 1 / 2 |
| A1 | `blind_a482` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.440919 | -2 / 0 / -2 |
| A1 | `flip_a482` | 1012 / 991 / 881 | 4 / 1 / 2 | 0.440538 | 0 / -1 / -1 |
| A1 | `reverse_a482` | 1013 / 990 / 881 | 5 / 1 / 2 | 0.440649 | -1 / 0 / -1 |
| A1 | `roll_a482` | 1012 / 987 / 879 | 8 / 3 / 2 | 0.442295 | 0 / 1 / 0 |
| A1 | `noverify_a482` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_a482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440768 | -1 / -1 / -2 |
| A1 | `zero_a482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_a482` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441293 | -2 / 0 / -2 |
| A1 | `skipfirst_a482` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441498 | -2 / 0 / -2 |
| A1 | `pulse_a482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440707 | -1 / -1 / -2 |
| A1 | `nodir_a482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441459 | -1 / 0 / -1 |
| A1 | `plain_a482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441776 | -1 / 0 / -1 |
| A1 | `common_a482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441858 | -1 / 0 / -1 |
| A1 | `against_a482` | 1012 / 990 / 880 | 6 / 3 / 3 | 0.441863 | -1 / -1 / -2 |
| A1 | `offset_a482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440648 | -1 / -1 / -2 |
| A1 | `fitopen_a482` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440683 | -2 / -1 / -3 |
| A1 | `fitstatic_a482` | 1008 / 984 / 874 | 12 / 8 / 2 | 0.441005 | 2 / 4 / 3 |
| A1 | `fitblind_a482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441559 | -1 / 0 / -1 |
| A1 | `fitnodir_a482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441637 | -1 / 0 / -1 |
| A1 | `fitcommon_a482` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441505 | -2 / 0 / -2 |
| A1 | `spread482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441464 | -1 / 0 / -1 |
| A1 | `held_b482` | 1013 / 990 / 880 | 2 / 1 / 1 | 0.441096 | -1 / 0 / -1 |
| A1 | `open_b482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440822 | -1 / -1 / -2 |
| A1 | `static_b482` | 1012 / 986 / 876 | 8 / 5 / 1 | 0.443655 | -1 / 3 / 2 |
| A1 | `blind_b482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441221 | -1 / 0 / -1 |
| A1 | `flip_b482` | 1012 / 990 / 880 | 2 / 1 / 1 | 0.440669 | 0 / 0 / 0 |
| A1 | `reverse_b482` | 1012 / 989 / 879 | 5 / 2 / 1 | 0.440765 | 0 / 0 / 0 |
| A1 | `roll_b482` | 1014 / 988 / 880 | 9 / 3 / 3 | 0.442771 | -2 / 1 / -1 |
| A1 | `noverify_b482` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_b482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440811 | -1 / -1 / -2 |
| A1 | `zero_b482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_b482` | 1011 / 989 / 878 | 4 / 3 / 1 | 0.441635 | 0 / 0 / 0 |
| A1 | `skipfirst_b482` | 1012 / 989 / 879 | 3 / 2 / 1 | 0.441912 | -1 / 0 / -1 |
| A1 | `pulse_b482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440755 | -1 / -1 / -2 |
| A1 | `nodir_b482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441760 | -1 / 0 / -1 |
| A1 | `plain_b482` | 1012 / 988 / 878 | 6 / 4 / 2 | 0.442307 | -1 / 1 / 0 |
| A1 | `common_b482` | 1012 / 988 / 878 | 6 / 4 / 2 | 0.442430 | -1 / 1 / 0 |
| A1 | `against_b482` | 1014 / 988 / 879 | 9 / 5 / 4 | 0.441636 | -3 / 1 / -1 |
| A1 | `offset_b482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440798 | -1 / -1 / -2 |
| A1 | `opposite_b482` | 1014 / 989 / 880 | 8 / 4 / 4 | 0.441243 | -3 / 0 / -2 |
| A1 | `rawrank_b482` | 1011 / 988 / 877 | 5 / 4 / 1 | 0.442215 | 0 / 1 / 1 |
| A1 | `fitopen_b482` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440636 | -2 / -1 / -3 |
| A1 | `fitstatic_b482` | 1008 / 984 / 873 | 12 / 8 / 1 | 0.442539 | 2 / 4 / 4 |
| A1 | `fitblind_b482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441559 | -1 / 0 / -1 |
| A1 | `fitnodir_b482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441637 | -1 / 0 / -1 |
| A1 | `fitcommon_b482` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441508 | -2 / 0 / -2 |
| A1 | `fitrawrank_b482` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441468 | -2 / 0 / -2 |
| A1 | `ranking482` | 1011 / 989 / 878 | 4 / 3 / 1 | 0.442053 | 0 / 0 / 0 |
| A1 | `held_c482` | 1013 / 990 / 880 | 2 / 1 / 1 | 0.441154 | -1 / 0 / -1 |
| A1 | `open_c482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440780 | -1 / -1 / -2 |
| A1 | `static_c482` | 1010 / 986 / 874 | 12 / 7 / 1 | 0.444496 | 1 / 2 / 4 |
| A1 | `blind_c482` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441038 | -2 / 0 / -2 |
| A1 | `flip_c482` | 1012 / 990 / 880 | 2 / 1 / 1 | 0.440207 | 0 / 0 / 0 |
| A1 | `reverse_c482` | 1012 / 986 / 879 | 14 / 5 / 4 | 0.440923 | -1 / 2 / -2 |
| A1 | `roll_c482` | 1016 / 988 / 882 | 10 / 3 / 5 | 0.442634 | -4 / 1 / -3 |
| A1 | `noverify_c482` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_c482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440804 | -1 / -1 / -2 |
| A1 | `zero_c482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_c482` | 1012 / 989 / 879 | 3 / 2 / 1 | 0.441574 | -1 / 0 / -1 |
| A1 | `skipfirst_c482` | 1012 / 989 / 879 | 3 / 2 / 1 | 0.442077 | -1 / 0 / -1 |
| A1 | `pulse_c482` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440698 | -2 / -1 / -3 |
| A1 | `nodir_c482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441613 | -1 / 0 / -1 |
| A1 | `plain_c482` | 1011 / 989 / 878 | 4 / 3 / 1 | 0.441824 | 0 / 0 / 0 |
| A1 | `common_c482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441846 | -1 / 0 / -1 |
| A1 | `against_c482` | 1014 / 984 / 878 | 18 / 8 / 6 | 0.442207 | -3 / 3 / -2 |
| A1 | `offset_c482` | 1014 / 990 / 881 | 3 / 1 / 2 | 0.440735 | -1 / -1 / -2 |
| A1 | `opposite_c482` | 1014 / 984 / 878 | 18 / 8 / 6 | 0.441967 | -3 / 3 / -2 |
| A1 | `rawrank_c482` | 1011 / 988 / 877 | 5 / 4 / 1 | 0.442388 | 0 / 1 / 1 |
| A1 | `pooled_c482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440705 | -1 / -1 / -2 |
| A1 | `unit_c482` | 1009 / 979 / 868 | 22 / 16 / 4 | 0.458490 | 2 / 8 / 8 |
| A1 | `centered_c482` | 1012 / 989 / 879 | 3 / 2 / 1 | 0.441835 | -1 / 0 / -1 |
| A1 | `fitopen_c482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440598 | -1 / -1 / -2 |
| A1 | `fitstatic_c482` | 1008 / 987 / 875 | 8 / 6 / 1 | 0.442406 | 2 / 1 / 2 |
| A1 | `fitblind_c482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441559 | -1 / 0 / -1 |
| A1 | `fitnodir_c482` | 1012 / 989 / 879 | 5 / 3 / 2 | 0.441637 | -1 / 0 / -1 |
| A1 | `fitcommon_c482` | 1013 / 989 / 880 | 4 / 2 / 2 | 0.441508 | -2 / 0 / -2 |
| A1 | `fitrawrank_c482` | 1012 / 989 / 879 | 3 / 2 / 1 | 0.441942 | -1 / 0 / -1 |
| A1 | `fitpooled_c482` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440140 | -1 / -1 / -2 |
| A1 | `fitunit_c482` | 1016 / 991 / 883 | 4 / 0 / 3 | 0.440881 | -3 / -1 / -3 |
| A1 | `absolute482` | 1012 / 989 / 879 | 3 / 2 / 1 | 0.442073 | -1 / 0 / -1 |
| A1 | `held_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440731 | -1 / -1 / -2 |
| A1 | `open_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440731 | -1 / -1 / -2 |
| A1 | `static_a483` | 1015 / 990 / 883 | 4 / 0 / 3 | 0.440930 | -2 / 0 / -3 |
| A1 | `blind_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440834 | -1 / -1 / -2 |
| A1 | `flip_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440688 | -1 / -1 / -2 |
| A1 | `reverse_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440688 | -1 / -1 / -2 |
| A1 | `roll_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440803 | -1 / -1 / -2 |
| A1 | `noverify_a483` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440750 | -1 / -1 / -2 |
| A1 | `zero_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440839 | -1 / -1 / -2 |
| A1 | `skipfirst_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440828 | -1 / -1 / -2 |
| A1 | `pulse_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440741 | -1 / -1 / -2 |
| A1 | `nodir_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440835 | -1 / -1 / -2 |
| A1 | `plain_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440767 | -1 / -1 / -2 |
| A1 | `opposite_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440830 | -1 / -1 / -2 |
| A1 | `scoreonly_a483` | 1009 / 983 / 875 | 17 / 9 / 4 | 0.441388 | 1 / 4 / 1 |
| A1 | `tagonly_a483` | 1012 / 990 / 881 | 4 / 1 / 2 | 0.440564 | 0 / 0 / -1 |
| A1 | `tagcenter_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440813 | -1 / -1 / -2 |
| A1 | `scorecenter_a483` | 1015 / 991 / 883 | 5 / 1 / 4 | 0.440797 | -3 / -2 / -4 |
| A1 | `raw_a483` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440787 | -2 / -1 / -3 |
| A1 | `independent_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `constant_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fitopen_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440741 | -1 / -1 / -2 |
| A1 | `fitscoreonly_a483` | 1013 / 992 / 882 | 5 / 1 / 3 | 0.440067 | -1 / -3 / -3 |
| A1 | `fittagcenter_a483` | 1013 / 990 / 881 | 5 / 2 / 3 | 0.441029 | -2 / -1 / -3 |
| A1 | `fitscorecenter_a483` | 1014 / 990 / 882 | 4 / 1 / 3 | 0.440679 | -2 / -1 / -3 |
| A1 | `fitnodir_a483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440820 | -1 / -1 / -2 |
| A1 | `interaction483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440824 | -1 / -1 / -2 |
| A1 | `held_b483` | 1013 / 991 / 881 | 1 / 0 / 1 | 0.440476 | 0 / -1 / -1 |
| A1 | `open_b483` | 1013 / 991 / 881 | 1 / 0 / 1 | 0.440647 | 0 / -1 / -1 |
| A1 | `static_b483` | 1006 / 986 / 874 | 11 / 7 / 1 | 0.441606 | 5 / 2 / 4 |
| A1 | `blind_b483` | 1013 / 991 / 881 | 3 / 1 / 2 | 0.441213 | -1 / -1 / -2 |
| A1 | `flip_b483` | 1012 / 991 / 880 | 2 / 1 / 1 | 0.440870 | 0 / -1 / -1 |
| A1 | `reverse_b483` | 1012 / 991 / 880 | 2 / 1 / 1 | 0.440870 | 0 / -1 / -1 |
| A1 | `roll_b483` | 1011 / 991 / 880 | 3 / 1 / 1 | 0.441326 | 1 / -2 / -1 |
| A1 | `noverify_b483` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_b483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440738 | -1 / -1 / -2 |
| A1 | `zero_b483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_b483` | 1015 / 991 / 882 | 4 / 0 / 2 | 0.440937 | -2 / -1 / -2 |
| A1 | `skipfirst_b483` | 1013 / 990 / 880 | 2 / 1 / 1 | 0.440999 | -1 / 0 / -1 |
| A1 | `pulse_b483` | 1015 / 992 / 883 | 3 / 0 / 3 | 0.440687 | -2 / -2 / -3 |
| A1 | `nodir_b483` | 1013 / 991 / 881 | 3 / 1 / 2 | 0.441208 | -1 / -1 / -2 |
| A1 | `plain_b483` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440900 | -2 / -1 / -3 |
| A1 | `opposite_b483` | 1011 / 991 / 879 | 3 / 2 / 1 | 0.441288 | 1 / -1 / 0 |
| A1 | `scoreonly_b483` | 1012 / 978 / 872 | 28 / 14 / 6 | 0.445365 | 0 / 7 / 4 |
| A1 | `tagonly_b483` | 1013 / 992 / 879 | 16 / 7 / 6 | 0.445558 | -3 / -3 / -2 |
| A1 | `tagcenter_b483` | 1014 / 992 / 882 | 4 / 1 / 3 | 0.440828 | -2 / -2 / -3 |
| A1 | `scorecenter_b483` | 1012 / 981 / 875 | 19 / 9 / 4 | 0.442882 | -2 / 6 / 2 |
| A1 | `raw_b483` | 1011 / 982 / 875 | 22 / 10 / 5 | 0.443081 | -1 / 5 / 2 |
| A1 | `independent_b483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `constant_b483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fixed_b483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440763 | -1 / -1 / -2 |
| A1 | `minority_b483` | 1007 / 986 / 874 | 13 / 8 / 2 | 0.446103 | 5 / 2 / 5 |
| A1 | `fitopen_b483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440658 | -1 / -1 / -2 |
| A1 | `fitscoreonly_b483` | 1012 / 988 / 879 | 14 / 6 / 5 | 0.440721 | -1 / 1 / -1 |
| A1 | `fittagcenter_b483` | 1014 / 991 / 882 | 6 / 2 / 4 | 0.440921 | -3 / -2 / -4 |
| A1 | `fitscorecenter_b483` | 1008 / 987 / 876 | 16 / 8 / 4 | 0.443495 | 2 / 1 / 1 |
| A1 | `fitnodir_b483` | 1013 / 991 / 881 | 3 / 1 / 2 | 0.441330 | -1 / -1 / -2 |
| A1 | `normalized483` | 1015 / 991 / 882 | 2 / 0 / 2 | 0.440701 | -2 / -1 / -2 |
| A1 | `held_c483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440485 | -1 / -1 / -2 |
| A1 | `open_c483` | 1015 / 990 / 882 | 3 / 0 / 2 | 0.440599 | -2 / -1 / -2 |
| A1 | `static_c483` | 1011 / 987 / 878 | 10 / 4 / 2 | 0.441029 | 1 / 1 / 0 |
| A1 | `blind_c483` | 1014 / 992 / 882 | 4 / 1 / 3 | 0.441443 | -2 / -2 / -3 |
| A1 | `flip_c483` | 1012 / 991 / 880 | 2 / 1 / 1 | 0.441002 | 0 / -1 / -1 |
| A1 | `reverse_c483` | 1012 / 991 / 880 | 2 / 1 / 1 | 0.441000 | 0 / -1 / -1 |
| A1 | `roll_c483` | 1013 / 991 / 881 | 5 / 1 / 2 | 0.441181 | -1 / -2 / -2 |
| A1 | `noverify_c483` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_c483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440715 | -1 / -1 / -2 |
| A1 | `zero_c483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_c483` | 1015 / 992 / 883 | 5 / 0 / 3 | 0.440962 | -2 / -2 / -3 |
| A1 | `skipfirst_c483` | 1014 / 990 / 881 | 3 / 1 / 2 | 0.441030 | -2 / 0 / -2 |
| A1 | `pulse_c483` | 1015 / 992 / 883 | 3 / 0 / 3 | 0.440534 | -2 / -2 / -3 |
| A1 | `nodir_c483` | 1014 / 992 / 882 | 4 / 1 / 3 | 0.441620 | -2 / -2 / -3 |
| A1 | `plain_c483` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440884 | -2 / -1 / -3 |
| A1 | `opposite_c483` | 1012 / 990 / 880 | 4 / 2 / 2 | 0.441154 | -1 / -1 / -2 |
| A1 | `scoreonly_c483` | 1010 / 977 / 871 | 32 / 15 / 6 | 0.446209 | 1 / 9 / 6 |
| A1 | `tagonly_c483` | 1013 / 992 / 879 | 16 / 7 / 6 | 0.445173 | -3 / -3 / -2 |
| A1 | `tagcenter_c483` | 1012 / 991 / 880 | 5 / 1 / 1 | 0.440835 | 0 / -2 / -1 |
| A1 | `scorecenter_c483` | 1013 / 981 / 877 | 19 / 8 / 5 | 0.442561 | -2 / 6 / 1 |
| A1 | `raw_c483` | 1011 / 983 / 877 | 22 / 9 / 6 | 0.442417 | 0 / 4 / 1 |
| A1 | `independent_c483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `constant_c483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `fixed_c483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440770 | -1 / -1 / -2 |
| A1 | `minority_c483` | 1007 / 986 / 874 | 13 / 8 / 2 | 0.446103 | 5 / 2 / 5 |
| A1 | `always_c483` | 1015 / 993 / 884 | 5 / 0 / 4 | 0.440700 | -3 / -3 / -4 |
| A1 | `invertgate_c483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440764 | -1 / -1 / -2 |
| A1 | `flatgate_c483` | 1015 / 993 / 884 | 5 / 0 / 4 | 0.440706 | -3 / -3 / -4 |
| A1 | `nohistory_c483` | 1015 / 993 / 884 | 5 / 0 / 4 | 0.440708 | -3 / -3 / -4 |
| A1 | `fitopen_c483` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440648 | -1 / -1 / -2 |
| A1 | `fitscoreonly_c483` | 1015 / 991 / 883 | 3 / 0 / 3 | 0.440754 | -2 / -1 / -3 |
| A1 | `fittagcenter_c483` | 1013 / 990 / 880 | 6 / 3 / 3 | 0.442183 | -2 / -1 / -2 |
| A1 | `fitscorecenter_c483` | 1016 / 984 / 879 | 16 / 6 / 5 | 0.440893 | -5 / 4 / -2 |
| A1 | `fitnodir_c483` | 1013 / 991 / 881 | 3 / 1 / 2 | 0.441266 | -1 / -1 / -2 |
| A1 | `fitflatgate_c483` | 1015 / 991 / 882 | 2 / 0 / 2 | 0.440643 | -2 / -1 / -2 |
| A1 | `fitnohistory_c483` | 1015 / 993 / 884 | 5 / 0 / 4 | 0.440647 | -3 / -3 / -4 |
| A1 | `gated483` | 1015 / 993 / 884 | 5 / 0 / 4 | 0.440696 | -3 / -3 / -4 |
| A1 | `held_a484` | 1013 / 991 / 881 | 1 / 0 / 1 | 0.440569 | 0 / -1 / -1 |
| A1 | `open_a484` | 1014 / 990 / 881 | 2 / 0 / 1 | 0.440681 | -1 / -1 / -1 |
| A1 | `static_a484` | 1009 / 986 / 875 | 8 / 6 / 1 | 0.442825 | 3 / 2 / 3 |
| A1 | `blind_a484` | 1013 / 992 / 882 | 5 / 1 / 3 | 0.441991 | -1 / -2 / -3 |
| A1 | `flip_a484` | 1012 / 992 / 881 | 3 / 1 / 2 | 0.441008 | 0 / -2 / -2 |
| A1 | `reverse_a484` | 1012 / 992 / 881 | 3 / 1 / 2 | 0.441008 | 0 / -2 / -2 |
| A1 | `roll_a484` | 1013 / 992 / 882 | 5 / 1 / 3 | 0.441389 | -1 / -3 / -3 |
| A1 | `noverify_a484` | 1008 / 983 / 873 | 22 / 10 / 3 | 0.447096 | 3 / 4 / 4 |
| A1 | `cut_a484` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `zero_a484` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440748 | -1 / -1 / -2 |
| A1 | `pastonly_a484` | 1015 / 989 / 881 | 2 / 0 / 1 | 0.441064 | -2 / 0 / -1 |
| A1 | `skipfirst_a484` | 1013 / 990 / 880 | 0 / 0 / 0 | 0.440895 | 0 / 0 / 0 |
| A1 | `pulse_a484` | 1014 / 991 / 882 | 2 / 0 / 2 | 0.440743 | -1 / -1 / -2 |
| A1 | `nodir_a484` | 1013 / 992 / 882 | 5 / 1 / 3 | 0.441793 | -1 / -2 / -3 |
| A1 | `plain_a484` | 1013 / 989 / 879 | 2 / 1 / 0 | 0.441064 | -1 / 0 / 0 |
| A1 | `opposite_a484` | 1013 / 992 / 882 | 2 / 0 / 2 | 0.441327 | 0 / -2 / -2 |
| A1 | `firstflip_a484` | 1013 / 990 / 880 | 0 / 0 / 0 | 0.440901 | 0 / 0 / 0 |
| A1 | `alternate_a484` | 1013 / 990 / 880 | 0 / 0 / 0 | 0.440896 | 0 / 0 / 0 |
| A1 | `between_a484` | 1012 / 991 / 880 | 3 / 1 / 1 | 0.440507 | 0 / -2 / -1 |
| A1 | `global_a484` | 1012 / 991 / 880 | 3 / 1 / 1 | 0.440497 | 0 / -2 / -1 |
| A1 | `firstscore_a484` | 1013 / 990 / 880 | 0 / 0 / 0 | 0.440878 | 0 / 0 / 0 |
| A1 | `firsttag_a484` | 1013 / 990 / 880 | 0 / 0 / 0 | 0.440884 | 0 / 0 / 0 |
| A1 | `firstplain_a484` | 1013 / 990 / 880 | 0 / 0 / 0 | 0.440894 | 0 / 0 / 0 |
| A1 | `skipread_a484` | 1015 / 989 / 881 | 2 / 0 / 1 | 0.441068 | -2 / 0 / -1 |
| A1 | `fitopen_a484` | 1013 / 991 / 881 | 1 / 0 / 1 | 0.440641 | 0 / -1 / -1 |
| A1 | `fitbetween_a484` | 1015 / 992 / 883 | 3 / 0 / 3 | 0.440635 | -2 / -2 / -3 |
| A1 | `fitfirstscore_a484` | 1013 / 990 / 880 | 0 / 0 / 0 | 0.440875 | 0 / 0 / 0 |
| A1 | `fitfirsttag_a484` | 1013 / 990 / 880 | 0 / 0 / 0 | 0.440880 | 0 / 0 / 0 |
| A1 | `fitnodir_a484` | 1013 / 991 / 881 | 3 / 1 / 2 | 0.441307 | -1 / -1 / -2 |
| A1 | `switch_check` | 1013 / 990 / 880 | 0 / 0 / 0 | 0.440891 | 0 / 0 / 0 |
| A1 | `repair_switch` | 1010 / 991 / 879 | 13 / 4 / 3 | 0.441263 | 2 / -4 / -2 |
| A2 | `switch` | 1031 / 1026 / 901 | 0 / 0 / 0 | 0.419327 | 0 / 0 / 0 |
| A2 | `adjust` | 1033 / 1027 / 900 | 26 / 9 / 8 | 0.416904 | -4 / -4 / -4 |
| A2 | `single_gate` | 1031 / 1027 / 899 | 26 / 9 / 7 | 0.416803 | -3 / -3 / -3 |
| A2 | `adapter` | 1030 / 1016 / 892 | 88 / 37 / 28 | 0.427475 | -4 / 2 / 0 |
| A2 | `neutral` | 1034 / 1027 / 901 | 29 / 10 / 10 | 0.417371 | -4 / -3 / -3 |
| A2 | `output_gate` | 1033 / 1026 / 900 | 30 / 11 / 10 | 0.417283 | -3 / -2 / -2 |
| A2 | `full_neutral` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417204 | -3 / -3 / -3 |
| A2 | `full_gate` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417089 | -3 / -3 / -3 |
| A2 | `disabled` | 1034 / 1027 / 901 | 29 / 10 / 10 | 0.417370 | -4 / -3 / -3 |
| A2 | `split_gate` | 1032 / 1026 / 899 | 29 / 11 / 9 | 0.417286 | -2 / -2 / -2 |
| A2 | `mixture_neutral` | 1034 / 1027 / 900 | 28 / 10 / 9 | 0.417340 | -4 / -3 / -3 |
| A2 | `mixture_gate` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417229 | -3 / -3 / -3 |
| A2 | `product_neutral` | 1034 / 1027 / 900 | 28 / 10 / 9 | 0.417340 | -4 / -3 / -3 |
| A2 | `from_product` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417229 | -3 / -3 / -3 |
| A2 | `moment` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417193 | -3 / -3 / -3 |
| A2 | `once` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417383 | -3 / -3 / -3 |
| A2 | `pre_trust` | 1032 / 1026 / 899 | 29 / 11 / 9 | 0.417286 | -2 / -2 / -2 |
| A2 | `local` | 1032 / 1024 / 897 | 28 / 11 / 7 | 0.417713 | -2 / -1 / 0 |
| A2 | `common` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417383 | -3 / -3 / -3 |
| A2 | `reverse_trust` | 1035 / 1027 / 901 | 31 / 11 / 11 | 0.417455 | -5 / -3 / -3 |
| A2 | `swap_trust` | 1035 / 1028 / 902 | 28 / 9 / 10 | 0.417322 | -5 / -4 / -4 |
| A2 | `single_given` | 1031 / 1027 / 899 | 26 / 9 / 7 | 0.416839 | -3 / -3 / -3 |
| A2 | `full_given` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417106 | -3 / -3 / -3 |
| A2 | `single_common` | 1033 / 1027 / 900 | 26 / 9 / 8 | 0.416950 | -4 / -4 / -4 |
| A2 | `split_common` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417382 | -3 / -3 / -3 |
| A2 | `full_common` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417218 | -3 / -3 / -3 |
| A2 | `gained` | 1033 / 1026 / 900 | 28 / 10 / 9 | 0.417795 | -3 / -2 / -2 |
| A2 | `online` | 1032 / 1025 / 898 | 29 / 11 / 8 | 0.418467 | -2 / -2 / -1 |
| A2 | `low_common` | 1032 / 1025 / 898 | 29 / 11 / 8 | 0.418425 | -2 / -2 / -1 |
| A2 | `centered` | 1032 / 1025 / 898 | 29 / 11 / 8 | 0.418418 | -2 / -2 / -1 |
| A2 | `ordered` | 1031 / 1025 / 897 | 28 / 11 / 7 | 0.418407 | -1 / -2 / -1 |
| A2 | `residual` | 1032 / 1025 / 898 | 29 / 11 / 8 | 0.418425 | -2 / -2 / -1 |
| A2 | `before_fixed` | 1027 / 1020 / 889 | 34 / 18 / 6 | 0.423922 | 1 / 3 / 6 |
| A2 | `before_soft` | 1029 / 1021 / 891 | 32 / 16 / 6 | 0.421332 | 0 / 2 / 4 |
| A2 | `before_choice` | 1031 / 1022 / 894 | 30 / 14 / 7 | 0.422576 | -2 / 1 / 2 |
| A2 | `past_median` | 1027 / 1019 / 888 | 35 / 19 / 6 | 0.423912 | 1 / 3 / 7 |
| A2 | `past_quantile` | 1027 / 1019 / 888 | 35 / 19 / 6 | 0.423946 | 1 / 3 / 7 |
| A2 | `past_choice` | 1031 / 1022 / 894 | 30 / 14 / 7 | 0.422495 | -2 / 1 / 2 |
| A2 | `output_d` | 1033 / 1026 / 900 | 30 / 11 / 10 | 0.417272 | -3 / -2 / -2 |
| A2 | `constant` | 1032 / 1025 / 898 | 29 / 11 / 8 | 0.417419 | -3 / -1 / -1 |
| A2 | `single_constant` | 1033 / 1028 / 900 | 28 / 9 / 8 | 0.417050 | -5 / -4 / -4 |
| A2 | `scaled` | 1034 / 1027 / 901 | 29 / 10 / 10 | 0.417359 | -4 / -3 / -3 |
| A2 | `single_scaled` | 1033 / 1027 / 900 | 26 / 9 / 8 | 0.416895 | -4 / -4 / -4 |
| A2 | `shadow` | 1032 / 1026 / 899 | 29 / 11 / 9 | 0.417265 | -2 / -2 / -2 |
| A2 | `single_shadow` | 1031 / 1027 / 899 | 26 / 9 / 7 | 0.416781 | -3 / -3 / -3 |
| A2 | `immediate` | 1033 / 1026 / 899 | 29 / 11 / 9 | 0.417350 | -3 / -2 / -2 |
| A2 | `single_immediate` | 1031 / 1028 / 900 | 28 / 9 / 8 | 0.416881 | -3 / -4 / -4 |
| A2 | `recent` | 1032 / 1026 / 899 | 29 / 11 / 9 | 0.417290 | -2 / -2 / -2 |
| A2 | `priority` | 1033 / 1026 / 899 | 29 / 11 / 9 | 0.417350 | -3 / -2 / -2 |
| A2 | `single_priority` | 1031 / 1028 / 900 | 28 / 9 / 8 | 0.416881 | -3 / -4 / -4 |
| A2 | `older` | 1032 / 1026 / 899 | 29 / 11 / 9 | 0.417338 | -2 / -2 / -2 |
| A2 | `single_older` | 1031 / 1027 / 899 | 26 / 9 / 7 | 0.416855 | -3 / -3 / -3 |
| A2 | `mean_lag` | 1032 / 1026 / 899 | 29 / 11 / 9 | 0.417313 | -2 / -2 / -2 |
| A2 | `single_mean_lag` | 1031 / 1027 / 899 | 26 / 9 / 7 | 0.416827 | -3 / -3 / -3 |
| A2 | `hold_lag` | 1032 / 1026 / 899 | 29 / 11 / 9 | 0.417315 | -2 / -2 / -2 |
| A2 | `single_hold_lag` | 1031 / 1028 / 900 | 28 / 9 / 8 | 0.416834 | -3 / -4 / -4 |
| A2 | `independent_lag` | 1032 / 1026 / 899 | 29 / 11 / 9 | 0.417313 | -2 / -2 / -2 |
| A2 | `single_independent_lag` | 1031 / 1027 / 899 | 26 / 9 / 7 | 0.416827 | -3 / -3 / -3 |
| A2 | `updated` | 1032 / 1026 / 899 | 29 / 11 / 9 | 0.417286 | -2 / -2 / -2 |
| A2 | `instant` | 1034 / 1027 / 901 | 29 / 10 / 10 | 0.417230 | -4 / -3 / -3 |
| A2 | `locked` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417189 | -3 / -3 / -3 |
| A2 | `rho_only` | 1034 / 1027 / 901 | 29 / 10 / 10 | 0.417371 | -4 / -3 / -3 |
| A2 | `first_only` | 1034 / 1027 / 901 | 29 / 10 / 10 | 0.417253 | -4 / -3 / -3 |
| A2 | `no_first` | 1034 / 1027 / 900 | 28 / 10 / 9 | 0.417332 | -4 / -3 / -3 |
| A2 | `inverse` | 1034 / 1026 / 900 | 30 / 11 / 10 | 0.417470 | -4 / -2 / -2 |
| A2 | `mixed_start` | 1034 / 1027 / 900 | 28 / 10 / 9 | 0.417331 | -4 / -3 / -3 |
| A2 | `signed466` | 1034 / 1027 / 901 | 29 / 10 / 10 | 0.417278 | -4 / -3 / -3 |
| A2 | `free466` | 1034 / 1027 / 901 | 29 / 10 / 10 | 0.417240 | -4 / -3 / -3 |
| A2 | `trust466` | 1034 / 1027 / 901 | 29 / 10 / 10 | 0.417240 | -4 / -3 / -3 |
| A2 | `unweighted` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417229 | -3 / -3 / -3 |
| A2 | `current` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417238 | -3 / -3 / -3 |
| A2 | `expected` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417235 | -3 / -3 / -3 |
| A2 | `transfer` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417233 | -3 / -3 / -3 |
| A2 | `orthogonal` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417236 | -3 / -3 / -3 |
| A2 | `restricted` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417235 | -3 / -3 / -3 |
| A2 | `robust` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417238 | -3 / -3 / -3 |
| A2 | `parallel` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417229 | -3 / -3 / -3 |
| A2 | `restore_b` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417153 | -3 / -3 / -3 |
| A2 | `common_b` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417360 | -3 / -3 / -3 |
| A2 | `triplet` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417189 | -3 / -3 / -3 |
| A2 | `early_state` | 1032 / 1026 / 899 | 27 / 10 / 8 | 0.417338 | -3 / -3 / -3 |
| A2 | `early_weight` | 1033 / 1027 / 900 | 28 / 10 / 9 | 0.417187 | -3 / -3 / -3 |
| A2 | `early_alone` | 1033 / 1026 / 899 | 29 / 11 / 9 | 0.417520 | -4 / -3 / -3 |
| A2 | `early_opposite` | 1034 / 1025 / 899 | 29 / 11 / 9 | 0.417618 | -4 / -2 / -2 |
| A2 | `early_swap` | 1035 / 1023 / 900 | 29 / 10 / 9 | 0.417146 | -6 / 1 / -1 |
| A2 | `early_project` | 1031 / 1025 / 898 | 26 / 10 / 7 | 0.417337 | -2 / -2 / -2 |
| A2 | `early_once` | 1032 / 1026 / 899 | 27 / 10 / 8 | 0.417260 | -2 / -2 / -2 |
| A2 | `early_exact` | 1033 / 1027 / 900 | 26 / 9 / 8 | 0.416904 | -4 / -4 / -4 |
| A2 | `early_exact_head` | 1033 / 1027 / 900 | 26 / 9 / 8 | 0.417014 | -4 / -4 / -4 |
| A2 | `always468` | 1031 / 1025 / 898 | 26 / 10 / 7 | 0.417338 | -2 / -2 / -2 |
| A2 | `recent468` | 1031 / 1025 / 898 | 26 / 10 / 7 | 0.417392 | -2 / -2 / -2 |
| A2 | `opposite468` | 1030 / 1024 / 897 | 28 / 11 / 7 | 0.416976 | -1 / 0 / 0 |
| A2 | `score468` | 1032 / 1027 / 900 | 26 / 9 / 8 | 0.417544 | -3 / -4 / -4 |
| A2 | `half468` | 1032 / 1026 / 899 | 27 / 10 / 8 | 0.417337 | -3 / -3 / -3 |
| A2 | `anti468` | 1032 / 1026 / 899 | 27 / 10 / 8 | 0.417335 | -3 / -3 / -3 |
| A2 | `early` | 1032 / 1026 / 899 | 27 / 10 / 8 | 0.417337 | -3 / -3 / -3 |
| A2 | `stage_full` | 1032 / 1025 / 898 | 26 / 9 / 6 | 0.423691 | -4 / -3 / 0 |
| A2 | `stage_first` | 1031 / 1023 / 896 | 24 / 10 / 5 | 0.424454 | -2 / -1 / 2 |
| A2 | `stage_drop` | 1031 / 1024 / 897 | 24 / 9 / 5 | 0.424410 | -2 / -2 / 1 |
| A2 | `stage_inverse` | 1037 / 1024 / 900 | 30 / 10 / 9 | 0.424329 | -7 / -3 / -1 |
| A2 | `stage_wire` | 1032 / 1024 / 897 | 25 / 9 / 5 | 0.424392 | -3 / -3 / 1 |
| A2 | `phase112` | 1029 / 1023 / 897 | 13 / 6 / 2 | 0.423304 | 0 / 1 / 2 |
| A2 | `phase_a469` | 1034 / 1024 / 898 | 25 / 9 / 6 | 0.424397 | -4 / -3 / 0 |
| A2 | `fold469` | 1032 / 1024 / 897 | 25 / 9 / 5 | 0.424385 | -3 / -3 / 1 |
| A2 | `fold_first469` | 1031 / 1023 / 896 | 24 / 10 / 5 | 0.424451 | -2 / -1 / 2 |
| A2 | `fold_drop469` | 1032 / 1024 / 897 | 24 / 9 / 5 | 0.424400 | -3 / -2 / 1 |
| A2 | `fold_inverse469` | 1038 / 1023 / 900 | 28 / 9 / 8 | 0.424331 | -8 / -2 / -1 |
| A2 | `answer_mean469` | 1031 / 1023 / 897 | 15 / 6 / 2 | 0.423395 | -2 / 0 / 1 |
| A2 | `answer_odds469` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423401 | -2 / 1 / 1 |
| A2 | `static469` | 1031 / 1023 / 898 | 13 / 5 / 2 | 0.423181 | -2 / 0 / 1 |
| A2 | `anti469` | 1031 / 1023 / 898 | 13 / 5 / 2 | 0.423263 | -2 / 0 / 1 |
| A2 | `remove469` | 1029 / 1024 / 897 | 16 / 7 / 3 | 0.423148 | 0 / -1 / 1 |
| A2 | `reflect469` | 1030 / 1023 / 897 | 16 / 7 / 3 | 0.423129 | -1 / 0 / 2 |
| A2 | `adaptive_full469` | 1031 / 1027 / 900 | 15 / 5 / 4 | 0.422872 | -2 / -4 / -1 |
| A2 | `stage` | 1031 / 1027 / 900 | 15 / 5 / 4 | 0.423100 | -2 / -4 / -1 |
| A2 | `switch_drop` | 1029 / 1021 / 895 | 15 / 7 / 1 | 0.423239 | 0 / 2 / 3 |
| A2 | `switch_inverse` | 1031 / 1022 / 897 | 17 / 7 / 3 | 0.423203 | -2 / 1 / 2 |
| A2 | `switch_erase` | 1031 / 1023 / 898 | 13 / 5 / 2 | 0.423179 | -2 / 0 / 1 |
| A2 | `switch_alternate` | 1029 / 1022 / 897 | 14 / 6 / 2 | 0.423319 | 0 / 1 / 2 |
| A2 | `persist_a470` | 1032 / 1024 / 899 | 14 / 5 / 3 | 0.423200 | -3 / -1 / 0 |
| A2 | `full_a470` | 1032 / 1025 / 900 | 15 / 5 / 4 | 0.422984 | -3 / -2 / -1 |
| A2 | `revisit_b470` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423330 | -2 / 1 / 1 |
| A2 | `reset_half470` | 1031 / 1025 / 899 | 13 / 5 / 3 | 0.423105 | -2 / -2 / 0 |
| A2 | `remove_b470` | 1028 / 1022 / 895 | 14 / 7 / 1 | 0.423398 | 1 / 1 / 3 |
| A2 | `reflect_b470` | 1032 / 1022 / 898 | 18 / 7 / 4 | 0.423336 | -3 / 1 / 1 |
| A2 | `compact_b470` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423330 | -2 / 1 / 1 |
| A2 | `full_b470` | 1032 / 1025 / 900 | 15 / 5 / 4 | 0.423031 | -3 / -2 / -1 |
| A2 | `pooled_c470` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423387 | -2 / 1 / 1 |
| A2 | `reverse_c470` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423386 | -2 / 1 / 1 |
| A2 | `flat_c470` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423391 | -2 / 1 / 1 |
| A2 | `retain_c470` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423383 | -2 / 1 / 1 |
| A2 | `remove_c470` | 1029 / 1023 / 896 | 15 / 7 / 2 | 0.423428 | 0 / 0 / 2 |
| A2 | `reflect_c470` | 1033 / 1023 / 899 | 19 / 7 / 5 | 0.423359 | -4 / 0 / 0 |
| A2 | `ordered470` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423391 | -2 / 1 / 1 |
| A2 | `dense470` | 1032 / 1025 / 900 | 15 / 5 / 4 | 0.423181 | -3 / -2 / -1 |
| A2 | `retain471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423384 | -2 / 1 / 1 |
| A2 | `remove471` | 1029 / 1023 / 896 | 15 / 7 / 2 | 0.423431 | 0 / 0 / 2 |
| A2 | `reflect471` | 1033 / 1023 / 899 | 19 / 7 / 5 | 0.423372 | -4 / 0 / 0 |
| A2 | `reverse471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423392 | -2 / 1 / 1 |
| A2 | `evidence471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423391 | -2 / 1 / 1 |
| A2 | `dense_a471` | 1032 / 1025 / 900 | 15 / 5 / 4 | 0.423183 | -3 / -2 / -1 |
| A2 | `flat_b471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423374 | -2 / 1 / 1 |
| A2 | `opposite_b471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423374 | -2 / 1 / 1 |
| A2 | `null_b471` | 1032 / 1022 / 898 | 15 / 6 / 3 | 0.423518 | -2 / 1 / 1 |
| A2 | `null_flat471` | 1032 / 1022 / 898 | 15 / 6 / 3 | 0.423518 | -2 / 1 / 1 |
| A2 | `mean_b471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423560 | -2 / 1 / 1 |
| A2 | `mean_flat471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423560 | -2 / 1 / 1 |
| A2 | `invert_b471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423616 | -2 / 1 / 1 |
| A2 | `own_b471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423372 | -2 / 1 / 1 |
| A2 | `own_flat471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423373 | -2 / 1 / 1 |
| A2 | `own_null471` | 1032 / 1022 / 898 | 15 / 6 / 3 | 0.423518 | -2 / 1 / 1 |
| A2 | `own_null_flat471` | 1032 / 1022 / 898 | 15 / 6 / 3 | 0.423518 | -2 / 1 / 1 |
| A2 | `common_b471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423374 | -2 / 1 / 1 |
| A2 | `reverse_cell471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423398 | -2 / 1 / 1 |
| A2 | `all_cell471` | 1031 / 1024 / 899 | 16 / 6 / 4 | 0.423334 | -2 / -1 / -1 |
| A2 | `none_cell471` | 1032 / 1022 / 898 | 15 / 6 / 3 | 0.423460 | -2 / 1 / 1 |
| A2 | `null_cell471` | 1032 / 1022 / 898 | 15 / 6 / 3 | 0.423518 | -2 / 1 / 1 |
| A2 | `mean_cell471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423560 | -2 / 1 / 1 |
| A2 | `invert_cell471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423641 | -2 / 1 / 1 |
| A2 | `cells_c471` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423350 | -2 / 1 / 1 |
| A2 | `fixed472` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423448 | -2 / 1 / 1 |
| A2 | `reverse472` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423443 | -2 / 1 / 1 |
| A2 | `always472` | 1031 / 1024 / 899 | 16 / 6 / 4 | 0.423262 | -2 / -1 / -1 |
| A2 | `ignore472` | 1032 / 1022 / 898 | 15 / 6 / 3 | 0.423518 | -2 / 1 / 1 |
| A2 | `mean472` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423557 | -2 / 1 / 1 |
| A2 | `null472` | 1032 / 1022 / 898 | 15 / 6 / 3 | 0.423518 | -2 / 1 / 1 |
| A2 | `inverse472` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423607 | -2 / 1 / 1 |
| A2 | `carry472` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423393 | -2 / 1 / 1 |
| A2 | `output472` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423361 | -2 / 1 / 1 |
| A2 | `forecast_a472` | 1031 / 1022 / 897 | 14 / 6 / 2 | 0.423446 | -2 / 1 / 1 |
| A2 | `remember_b472` | 1029 / 1023 / 897 | 13 / 6 / 2 | 0.423285 | 0 / 1 / 2 |
| A2 | `walk_b472` | 1030 / 1027 / 901 | 10 / 4 / 4 | 0.416135 | 0 / -3 / -2 |
| A2 | `locked_b472` | 1029 / 1026 / 900 | 6 / 2 / 1 | 0.417756 | 0 / -1 / 0 |
| A2 | `equal_b472` | 1030 / 1026 / 900 | 3 / 1 / 0 | 0.417007 | 0 / -1 / 0 |
| A2 | `opposite_b472` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.416863 | -2 / -1 / 0 |
| A2 | `scrub_b472` | 1034 / 1027 / 902 | 5 / 0 / 1 | 0.416858 | -4 / -2 / -1 |
| A2 | `uniform_b472` | 1029 / 1028 / 902 | 5 / 1 / 2 | 0.417325 | 0 / -3 / -2 |
| A2 | `out_b472` | 1028 / 1026 / 899 | 6 / 2 / 0 | 0.417990 | 1 / -1 / 1 |
| A2 | `phase_b472` | 1030 / 1027 / 901 | 4 / 1 / 1 | 0.417517 | 0 / -2 / -1 |
| A2 | `fixed_c472` | 1030 / 1026 / 900 | 3 / 1 / 0 | 0.417007 | 0 / -1 / 0 |
| A2 | `reverse_c472` | 1030 / 1026 / 900 | 3 / 1 / 0 | 0.416980 | 0 / -1 / 0 |
| A2 | `remember_c472` | 1029 / 1023 / 897 | 13 / 6 / 2 | 0.423285 | 0 / 1 / 2 |
| A2 | `walk_c472` | 1030 / 1027 / 901 | 10 / 4 / 4 | 0.416135 | 0 / -3 / -2 |
| A2 | `scrub_c472` | 1033 / 1026 / 901 | 4 / 0 / 0 | 0.416852 | -3 / -1 / 0 |
| A2 | `uniform_c472` | 1029 / 1027 / 900 | 8 / 3 / 2 | 0.416500 | 1 / -2 / 0 |
| A2 | `terminal_c472` | 1029 / 1024 / 898 | 14 / 7 / 4 | 0.418153 | 1 / -1 / 0 |
| A2 | `out_c472` | 1028 / 1026 / 899 | 6 / 2 / 0 | 0.418474 | 1 / -1 / 1 |
| A2 | `merge472` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417068 | -1 / -1 / 0 |
| A2 | `fixed_a473` | 1030 / 1026 / 900 | 3 / 1 / 0 | 0.417002 | 0 / -1 / 0 |
| A2 | `reverse_a473` | 1030 / 1026 / 900 | 3 / 1 / 0 | 0.416974 | 0 / -1 / 0 |
| A2 | `remember_a473` | 1028 / 1023 / 896 | 12 / 6 / 1 | 0.423255 | 1 / 1 / 3 |
| A2 | `walk_a473` | 1030 / 1027 / 901 | 10 / 4 / 4 | 0.416135 | 0 / -3 / -2 |
| A2 | `static_a473` | 1033 / 1026 / 901 | 4 / 0 / 0 | 0.416852 | -3 / -1 / 0 |
| A2 | `terminal_a473` | 1029 / 1024 / 898 | 14 / 7 / 4 | 0.418148 | 1 / -1 / 0 |
| A2 | `output_a473` | 1028 / 1026 / 899 | 8 / 3 / 1 | 0.418457 | 1 / -1 / 1 |
| A2 | `conditional473` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `frozen_b473` | 1034 / 1021 / 899 | 53 / 18 / 16 | 0.421627 | -6 / 1 / -2 |
| A2 | `reverse_b473` | 1032 / 1019 / 896 | 55 / 20 / 15 | 0.425374 | -5 / 1 / -1 |
| A2 | `recent_b473` | 1034 / 1022 / 900 | 53 / 18 / 17 | 0.420690 | -6 / 0 / -3 |
| A2 | `permuted_b473` | 1038 / 1029 / 909 | 41 / 10 / 18 | 0.415266 | -9 / -5 / -9 |
| A2 | `static_b473` | 1037 / 1027 / 906 | 46 / 11 / 16 | 0.418125 | -8 / -3 / -7 |
| A2 | `output_b473` | 1034 / 1023 / 900 | 52 / 18 / 17 | 0.421030 | -6 / -1 / -3 |
| A2 | `edge473` | 1033 / 1025 / 899 | 41 / 13 / 11 | 0.422364 | -6 / -4 / -4 |
| A2 | `frozen_c473` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `negative_c473` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417906 | -1 / -1 / 0 |
| A2 | `last_c473` | 1030 / 1026 / 900 | 3 / 1 / 0 | 0.416890 | 0 / -1 / 0 |
| A2 | `scramble_c473` | 1030 / 1026 / 900 | 3 / 1 / 0 | 0.416612 | 0 / -1 / 0 |
| A2 | `swap_c473` | 1030 / 1026 / 900 | 3 / 1 / 0 | 0.416956 | 0 / -1 / 0 |
| A2 | `mean_c473` | 1030 / 1026 / 900 | 3 / 1 / 0 | 0.416680 | 0 / -1 / 0 |
| A2 | `output_c473` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417070 | -1 / -1 / 0 |
| A2 | `shared_c473` | 1032 / 1025 / 900 | 5 / 1 / 0 | 0.416101 | -2 / 0 / 0 |
| A2 | `transfer473` | 1030 / 1026 / 900 | 3 / 1 / 0 | 0.416404 | 0 / -1 / 0 |
| A2 | `zero_a474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `reverse_a474` | 1029 / 1028 / 901 | 19 / 6 / 6 | 0.417432 | -1 / -3 / -3 |
| A2 | `no_check_a474` | 1032 / 1030 / 901 | 11 / 3 / 3 | 0.420251 | -2 / -5 / -1 |
| A2 | `erase_a474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `start_a474` | 1032 / 1030 / 901 | 11 / 3 / 3 | 0.418848 | -2 / -5 / -1 |
| A2 | `static_a474` | 1032 / 1029 / 901 | 12 / 3 / 3 | 0.420505 | -2 / -4 / -1 |
| A2 | `output_a474` | 1032 / 1030 / 901 | 11 / 3 / 3 | 0.420166 | -2 / -5 / -1 |
| A2 | `past474` | 1032 / 1030 / 901 | 11 / 3 / 3 | 0.420250 | -2 / -5 / -1 |
| A2 | `zero_b474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `reverse_b474` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417093 | -2 / -1 / 0 |
| A2 | `no_check_b474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417041 | -1 / -1 / 0 |
| A2 | `erase_b474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `start_b474` | 1032 / 1028 / 902 | 9 / 2 / 3 | 0.418231 | -2 / -3 / -1 |
| A2 | `unlimited_b474` | 1031 / 1026 / 900 | 5 / 2 / 1 | 0.418909 | -1 / -1 / 0 |
| A2 | `output_b474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417033 | -1 / -1 / 0 |
| A2 | `record0_b474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417050 | -1 / -1 / 0 |
| A2 | `record1_b474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417065 | -1 / -1 / 0 |
| A2 | `record2_b474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417060 | -1 / -1 / 0 |
| A2 | `record3_b474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417051 | -1 / -1 / 0 |
| A2 | `single474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417033 | -1 / -1 / 0 |
| A2 | `still_c474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `inverse_c474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417043 | -1 / -1 / 0 |
| A2 | `erase_c474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `start_c474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417072 | -1 / -1 / 0 |
| A2 | `no_check_c474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417083 | -1 / -1 / 0 |
| A2 | `short_c474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417079 | -1 / -1 / 0 |
| A2 | `phase_c474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417067 | -1 / -1 / 0 |
| A2 | `output_c474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417070 | -1 / -1 / 0 |
| A2 | `initial_c474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `shared_c474` | 1032 / 1026 / 900 | 6 / 2 / 1 | 0.416562 | -2 / -1 / 0 |
| A2 | `speed474` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417083 | -1 / -1 / 0 |
| A2 | `zero_a475` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `reverse_a475` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `rotate_a475` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `cut_a475` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `output_a475` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417061 | -1 / -1 / 0 |
| A2 | `refit_a475` | 1029 / 1027 / 901 | 4 / 1 / 1 | 0.416676 | 1 / -1 / 0 |
| A2 | `one475` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `zero_b475` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `reverse_b475` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417098 | -2 / -1 / 0 |
| A2 | `rotate_b475` | 1033 / 1027 / 902 | 4 / 0 / 1 | 0.417258 | -2 / -2 / -1 |
| A2 | `cut_b475` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.417160 | -2 / -1 / 0 |
| A2 | `output_b475` | 1032 / 1028 / 902 | 3 / 0 / 1 | 0.416776 | -2 / -2 / -1 |
| A2 | `refit_b475` | 1032 / 1029 / 904 | 5 / 0 / 3 | 0.417255 | -2 / -3 / -3 |
| A2 | `fixed_b475` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417127 | -1 / -1 / 0 |
| A2 | `locked_b475` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417020 | -1 / -1 / 0 |
| A2 | `plane475` | 1032 / 1028 / 902 | 3 / 0 / 1 | 0.417152 | -2 / -2 / -1 |
| A2 | `zero_c475` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `reverse_c475` | 1034 / 1026 / 901 | 5 / 0 / 0 | 0.418672 | -4 / -1 / 0 |
| A2 | `rotate_c475` | 1032 / 1028 / 901 | 9 / 1 / 1 | 0.417630 | -3 / -3 / -1 |
| A2 | `cut_c475` | 1032 / 1029 / 903 | 4 / 0 / 2 | 0.416922 | -1 / -3 / -2 |
| A2 | `output_c475` | 1033 / 1031 / 906 | 9 / 0 / 5 | 0.416592 | -2 / -5 / -5 |
| A2 | `refit_c475` | 1032 / 1031 / 905 | 5 / 0 / 4 | 0.416910 | -1 / -5 / -4 |
| A2 | `plain_c475` | 1033 / 1030 / 905 | 9 / 0 / 4 | 0.416851 | -2 / -4 / -4 |
| A2 | `learn_c475` | 1033 / 1028 / 904 | 7 / 0 / 3 | 0.416841 | -2 / -2 / -3 |
| A2 | `euclid_c475` | 1032 / 1030 / 905 | 8 / 0 / 4 | 0.417042 | -1 / -4 / -4 |
| A2 | `local475` | 1033 / 1030 / 905 | 9 / 0 / 4 | 0.417010 | -2 / -4 / -4 |
| A2 | `skip_a475` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `n_a476` | 1033 / 1024 / 900 | 8 / 2 / 1 | 0.418397 | -4 / 0 / 0 |
| A2 | `h_a476` | 1032 / 1028 / 903 | 6 / 1 / 3 | 0.416812 | -2 / -2 / -2 |
| A2 | `uniform_a476` | 1032 / 1026 / 902 | 4 / 0 / 1 | 0.417210 | -2 / -1 / -1 |
| A2 | `nov_a476` | 1032 / 1028 / 903 | 6 / 1 / 3 | 0.416817 | -2 / -2 / -2 |
| A2 | `non_a476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416825 | -1 / -2 / 0 |
| A2 | `noh_a476` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417089 | -2 / -1 / 0 |
| A2 | `reverse_a476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416865 | -1 / -2 / 0 |
| A2 | `cut_a476` | 1031 / 1028 / 901 | 3 / 0 / 0 | 0.417006 | -1 / -2 / 0 |
| A2 | `late_a476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416836 | -1 / -2 / 0 |
| A2 | `output_a476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416839 | -1 / -2 / 0 |
| A2 | `update_a476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416838 | -1 / -2 / 0 |
| A2 | `refit_a476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416840 | -1 / -2 / 0 |
| A2 | `fork476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416834 | -1 / -2 / 0 |
| A2 | `n_b476` | 1033 / 1024 / 900 | 8 / 2 / 1 | 0.418397 | -4 / 0 / 0 |
| A2 | `h_b476` | 1032 / 1028 / 903 | 6 / 1 / 3 | 0.416812 | -2 / -2 / -2 |
| A2 | `uniform_b476` | 1032 / 1026 / 902 | 4 / 0 / 1 | 0.417210 | -2 / -1 / -1 |
| A2 | `nov_b476` | 1032 / 1028 / 903 | 6 / 1 / 3 | 0.416816 | -2 / -2 / -2 |
| A2 | `non_b476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416817 | -1 / -2 / 0 |
| A2 | `noh_b476` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417085 | -2 / -1 / 0 |
| A2 | `reverse_b476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416838 | -1 / -2 / 0 |
| A2 | `cut_b476` | 1031 / 1028 / 901 | 3 / 0 / 0 | 0.416987 | -1 / -2 / 0 |
| A2 | `late_b476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416824 | -1 / -2 / 0 |
| A2 | `output_b476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416827 | -1 / -2 / 0 |
| A2 | `update_b476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416824 | -1 / -2 / 0 |
| A2 | `refit_b476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416827 | -1 / -2 / 0 |
| A2 | `d_b476` | 1033 / 1027 / 902 | 8 / 2 / 3 | 0.417833 | -3 / -2 / -2 |
| A2 | `four_b476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416839 | -1 / -2 / 0 |
| A2 | `minus_b476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416831 | -1 / -2 / 0 |
| A2 | `additive_b476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416825 | -1 / -2 / 0 |
| A2 | `learn_b476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416838 | -1 / -2 / 0 |
| A2 | `quad476` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416821 | -1 / -2 / 0 |
| A2 | `n_c476` | 1033 / 1024 / 900 | 8 / 2 / 1 | 0.418397 | -4 / 0 / 0 |
| A2 | `h_c476` | 1032 / 1028 / 903 | 6 / 1 / 3 | 0.416812 | -2 / -2 / -2 |
| A2 | `swap_c476` | 1034 / 1024 / 900 | 8 / 2 / 1 | 0.418754 | -4 / 0 / 0 |
| A2 | `noverify_c476` | 1033 / 1028 / 904 | 9 / 1 / 4 | 0.416764 | -3 / -3 / -3 |
| A2 | `noobs_c476` | 1032 / 1024 / 900 | 5 / 1 / 0 | 0.417561 | -2 / 0 / 0 |
| A2 | `reverse_c476` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.417770 | -2 / -3 / -2 |
| A2 | `cut_c476` | 1031 / 1028 / 901 | 6 / 1 / 1 | 0.417241 | -2 / -3 / -1 |
| A2 | `held_c476` | 1033 / 1027 / 902 | 7 / 2 / 3 | 0.417205 | -3 / -2 / -2 |
| A2 | `raw_c476` | 1031 / 1026 / 901 | 10 / 3 / 3 | 0.417434 | -2 / -2 / -1 |
| A2 | `fitnoverify_c476` | 1033 / 1028 / 904 | 9 / 1 / 4 | 0.416780 | -3 / -3 / -3 |
| A2 | `fitnoobs_c476` | 1032 / 1024 / 900 | 5 / 1 / 0 | 0.417396 | -2 / 0 / 0 |
| A2 | `fitheld_c476` | 1033 / 1026 / 901 | 7 / 2 / 2 | 0.417758 | -3 / -2 / -1 |
| A2 | `fitraw_c476` | 1032 / 1026 / 902 | 9 / 2 / 3 | 0.417140 | -2 / -2 / -2 |
| A2 | `signed476` | 1031 / 1026 / 901 | 10 / 3 / 3 | 0.417148 | -2 / -2 / -1 |
| A2 | `held_a477` | 1033 / 1029 / 903 | 9 / 1 / 3 | 0.416564 | -3 / -3 / -2 |
| A2 | `omit_a477` | 1032 / 1030 / 903 | 8 / 1 / 3 | 0.416896 | -2 / -4 / -2 |
| A2 | `prior_a477` | 1031 / 1029 / 903 | 8 / 1 / 3 | 0.417059 | -1 / -3 / -2 |
| A2 | `only_a477` | 1033 / 1027 / 903 | 10 / 1 / 3 | 0.417259 | -3 / -2 / -2 |
| A2 | `roll_a477` | 1031 / 1029 / 902 | 8 / 1 / 2 | 0.416873 | -1 / -4 / -2 |
| A2 | `double_a477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417141 | -1 / -1 / 0 |
| A2 | `reverse_a477` | 1032 / 1024 / 900 | 5 / 1 / 0 | 0.418118 | -2 / 0 / 0 |
| A2 | `cut_a477` | 1032 / 1028 / 901 | 4 / 0 / 0 | 0.416757 | -2 / -2 / 0 |
| A2 | `zero_a477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitheld_a477` | 1030 / 1028 / 901 | 4 / 1 / 1 | 0.416861 | 0 / -2 / 0 |
| A2 | `fitomit_a477` | 1031 / 1028 / 902 | 7 / 1 / 2 | 0.416858 | -2 / -2 / -1 |
| A2 | `fitprior_a477` | 1031 / 1029 / 903 | 8 / 1 / 3 | 0.416949 | -1 / -3 / -2 |
| A2 | `fitonly_a477` | 1032 / 1026 / 901 | 5 / 1 / 1 | 0.417050 | -2 / -1 / 0 |
| A2 | `source477` | 1033 / 1029 / 903 | 9 / 1 / 3 | 0.416758 | -3 / -3 / -2 |
| A2 | `held_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `free_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `prior_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fixed_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `roll_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `mass_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `reverse_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `cut_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `zero_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitheld_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417062 | -1 / -1 / 0 |
| A2 | `fitfree_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417071 | -1 / -1 / 0 |
| A2 | `fitprior_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitfixed_b477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `bind477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `held_c477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417069 | -1 / -1 / 0 |
| A2 | `shared_c477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417007 | -1 / -1 / 0 |
| A2 | `prior_c477` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.417046 | -2 / -2 / -1 |
| A2 | `noverify_c477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.416991 | -1 / -1 / 0 |
| A2 | `both_c477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417060 | -1 / -1 / 0 |
| A2 | `roll_c477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `reverse_c477` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417152 | -2 / -1 / 0 |
| A2 | `cut_c477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417080 | -1 / -1 / 0 |
| A2 | `zero_c477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitheld_c477` | 1031 / 1028 / 902 | 2 / 0 / 1 | 0.417097 | -1 / -2 / -1 |
| A2 | `fitshared_c477` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.417065 | -2 / -2 / -1 |
| A2 | `fitprior_c477` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.417044 | -2 / -2 / -1 |
| A2 | `fitnoverify_c477` | 1031 / 1028 / 902 | 2 / 0 / 1 | 0.417052 | -1 / -2 / -1 |
| A2 | `fitboth_c477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `latent477` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.416960 | -1 / -1 / 0 |
| A2 | `held_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `open_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `shared_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `last_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `freeze_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `reverse_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `roll_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `noverify_a478` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `zero_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitopen_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitlast_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitshared_a478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `coupled478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `held_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417045 | -1 / -1 / 0 |
| A2 | `open_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417045 | -1 / -1 / 0 |
| A2 | `shared_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417077 | -1 / -1 / 0 |
| A2 | `last_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417081 | -1 / -1 / 0 |
| A2 | `freeze_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417075 | -1 / -1 / 0 |
| A2 | `reverse_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417058 | -1 / -1 / 0 |
| A2 | `roll_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417110 | -1 / -1 / 0 |
| A2 | `noverify_b478` | 1034 / 1023 / 900 | 20 / 6 / 5 | 0.421431 | -4 / 0 / 0 |
| A2 | `cut_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417062 | -1 / -1 / 0 |
| A2 | `zero_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitopen_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitlast_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417081 | -1 / -1 / 0 |
| A2 | `fitshared_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `plain_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `scaled_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417072 | -1 / -1 / 0 |
| A2 | `fixed_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417056 | -1 / -1 / 0 |
| A2 | `fitplain_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitscaled_b478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417072 | -1 / -1 / 0 |
| A2 | `contrast478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417072 | -1 / -1 / 0 |
| A2 | `held_c478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417255 | -1 / -1 / 0 |
| A2 | `open_c478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417274 | -1 / -1 / 0 |
| A2 | `shared_c478` | 1031 / 1028 / 902 | 2 / 0 / 1 | 0.417164 | -1 / -2 / -1 |
| A2 | `last_c478` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.417037 | -2 / -1 / -1 |
| A2 | `freeze_c478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417532 | -1 / -1 / 0 |
| A2 | `reverse_c478` | 1029 / 1027 / 901 | 3 / 1 / 1 | 0.417119 | 1 / -2 / -1 |
| A2 | `roll_c478` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.416778 | -2 / -1 / -1 |
| A2 | `noverify_c478` | 1034 / 1023 / 900 | 20 / 6 / 5 | 0.421452 | -4 / 0 / 0 |
| A2 | `cut_c478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417031 | -1 / -1 / 0 |
| A2 | `zero_c478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitopen_c478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417062 | -1 / -1 / 0 |
| A2 | `fitlast_c478` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.417063 | -2 / -1 / -1 |
| A2 | `fitshared_c478` | 1032 / 1028 / 903 | 3 / 0 / 2 | 0.417486 | -2 / -2 / -2 |
| A2 | `center_c478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417059 | -1 / -1 / 0 |
| A2 | `tied_c478` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.417036 | -2 / -1 / -1 |
| A2 | `swap_c478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417105 | -1 / -1 / 0 |
| A2 | `fitcenter_c478` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fittied_c478` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.417021 | -2 / -1 / -1 |
| A2 | `split478` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.417022 | -2 / -1 / -1 |
| A2 | `held_a479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417055 | -1 / -1 / 0 |
| A2 | `open_a479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417056 | -1 / -1 / 0 |
| A2 | `shared_a479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417567 | -1 / -1 / 0 |
| A2 | `last_a479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417307 | -1 / -1 / 0 |
| A2 | `freeze_a479` | 1030 / 1026 / 900 | 4 / 1 / 0 | 0.418428 | -1 / -1 / 0 |
| A2 | `reverse_a479` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.416425 | -2 / -2 / -1 |
| A2 | `roll_a479` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417105 | -2 / -1 / 0 |
| A2 | `noverify_a479` | 1034 / 1022 / 899 | 20 / 7 / 5 | 0.422105 | -4 / 1 / 1 |
| A2 | `cut_a479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417074 | -1 / -1 / 0 |
| A2 | `zero_a479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_a479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417702 | -1 / -1 / 0 |
| A2 | `wide_a479` | 1031 / 1026 / 900 | 5 / 2 / 1 | 0.419381 | -1 / -2 / -1 |
| A2 | `trust_a479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417676 | -1 / -1 / 0 |
| A2 | `fitopen_a479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417061 | -1 / -1 / 0 |
| A2 | `fitlast_a479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417287 | -1 / -1 / 0 |
| A2 | `fitshared_a479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417943 | -1 / -1 / 0 |
| A2 | `fitwide_a479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418877 | -1 / -1 / 0 |
| A2 | `fittrust_a479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417685 | -1 / -1 / 0 |
| A2 | `motion479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417703 | -1 / -1 / 0 |
| A2 | `held_b479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417054 | -1 / -1 / 0 |
| A2 | `open_b479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417054 | -1 / -1 / 0 |
| A2 | `shared_b479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417609 | -1 / -1 / 0 |
| A2 | `last_b479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417310 | -1 / -1 / 0 |
| A2 | `freeze_b479` | 1030 / 1026 / 900 | 4 / 1 / 0 | 0.418486 | -1 / -1 / 0 |
| A2 | `reverse_b479` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.416381 | -2 / -2 / -1 |
| A2 | `roll_b479` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417089 | -2 / -1 / 0 |
| A2 | `noverify_b479` | 1034 / 1022 / 899 | 20 / 7 / 5 | 0.422155 | -4 / 1 / 1 |
| A2 | `cut_b479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417075 | -1 / -1 / 0 |
| A2 | `zero_b479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_b479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417764 | -1 / -1 / 0 |
| A2 | `wide_b479` | 1031 / 1026 / 900 | 5 / 2 / 1 | 0.419676 | -1 / -2 / -1 |
| A2 | `trust_b479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417737 | -1 / -1 / 0 |
| A2 | `fitopen_b479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417056 | -1 / -1 / 0 |
| A2 | `fitlast_b479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417287 | -1 / -1 / 0 |
| A2 | `fitshared_b479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418176 | -1 / -1 / 0 |
| A2 | `fitwide_b479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418775 | -1 / -1 / 0 |
| A2 | `fittrust_b479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417756 | -1 / -1 / 0 |
| A2 | `bare_b479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417424 | -1 / -1 / 0 |
| A2 | `duration_b479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417766 | -1 / -1 / 0 |
| A2 | `fitbare_b479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418117 | -1 / -1 / 0 |
| A2 | `fitduration_b479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417769 | -1 / -1 / 0 |
| A2 | `compact479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417766 | -1 / -1 / 0 |
| A2 | `held_c479` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417072 | -1 / -2 / -1 |
| A2 | `open_c479` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417069 | -1 / -2 / -1 |
| A2 | `shared_c479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417842 | -1 / -1 / 0 |
| A2 | `last_c479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417294 | -1 / -1 / 0 |
| A2 | `freeze_c479` | 1030 / 1025 / 899 | 5 / 2 / 0 | 0.419019 | -1 / -1 / 0 |
| A2 | `reverse_c479` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.416043 | -2 / -2 / -1 |
| A2 | `roll_c479` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.416999 | -2 / -2 / -1 |
| A2 | `noverify_c479` | 1034 / 1022 / 899 | 20 / 7 / 5 | 0.422432 | -4 / 1 / 1 |
| A2 | `cut_c479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417082 | -1 / -1 / 0 |
| A2 | `zero_c479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_c479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418088 | -1 / -1 / 0 |
| A2 | `wide_c479` | 1030 / 1026 / 900 | 6 / 2 / 1 | 0.420963 | -1 / -2 / -1 |
| A2 | `trust_c479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418078 | -1 / -1 / 0 |
| A2 | `fitopen_c479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417064 | -1 / -1 / 0 |
| A2 | `fitlast_c479` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417268 | -1 / -1 / 0 |
| A2 | `fitshared_c479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418160 | -1 / -1 / 0 |
| A2 | `fitwide_c479` | 1031 / 1025 / 899 | 4 / 2 / 0 | 0.419034 | -1 / -1 / 0 |
| A2 | `fittrust_c479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418110 | -1 / -1 / 0 |
| A2 | `source_c479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418092 | -1 / -1 / 0 |
| A2 | `unlink_c479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417892 | -1 / -1 / 0 |
| A2 | `prior_c479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418068 | -1 / -1 / 0 |
| A2 | `fitunlink_c479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418546 | -1 / -1 / 0 |
| A2 | `fitprior_c479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417829 | -1 / -1 / 0 |
| A2 | `arrival479` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418117 | -1 / -1 / 0 |
| A2 | `held_a480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417051 | -1 / -1 / 0 |
| A2 | `open_a480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417051 | -1 / -1 / 0 |
| A2 | `half_a480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417944 | -1 / -1 / 0 |
| A2 | `swap_a480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417944 | -1 / -1 / 0 |
| A2 | `recent_a480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417944 | -1 / -1 / 0 |
| A2 | `own_a480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418059 | -1 / -1 / 0 |
| A2 | `shared_a480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417840 | -1 / -1 / 0 |
| A2 | `last_a480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417347 | -1 / -1 / 0 |
| A2 | `freeze_a480` | 1031 / 1025 / 899 | 4 / 2 / 0 | 0.418653 | -1 / -1 / 0 |
| A2 | `reverse_a480` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.416235 | -2 / -2 / -1 |
| A2 | `roll_a480` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.417161 | -2 / -2 / -1 |
| A2 | `noverify_a480` | 1034 / 1022 / 899 | 20 / 7 / 5 | 0.422295 | -4 / 1 / 1 |
| A2 | `cut_a480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417073 | -1 / -1 / 0 |
| A2 | `zero_a480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_a480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417939 | -1 / -1 / 0 |
| A2 | `fitopen_a480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417056 | -1 / -1 / 0 |
| A2 | `fithalf_a480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417943 | -1 / -1 / 0 |
| A2 | `fitswap_a480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417942 | -1 / -1 / 0 |
| A2 | `fitrecent_a480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417944 | -1 / -1 / 0 |
| A2 | `sharing480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417944 | -1 / -1 / 0 |
| A2 | `held_b480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417051 | -1 / -1 / 0 |
| A2 | `open_b480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417051 | -1 / -1 / 0 |
| A2 | `half_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417943 | -1 / -1 / 0 |
| A2 | `swap_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417943 | -1 / -1 / 0 |
| A2 | `recent_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417944 | -1 / -1 / 0 |
| A2 | `own_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.418059 | -1 / -1 / 0 |
| A2 | `shared_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417839 | -1 / -1 / 0 |
| A2 | `last_b480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417347 | -1 / -1 / 0 |
| A2 | `freeze_b480` | 1031 / 1025 / 899 | 4 / 2 / 0 | 0.418652 | -1 / -1 / 0 |
| A2 | `reverse_b480` | 1032 / 1027 / 902 | 3 / 0 / 1 | 0.416235 | -2 / -2 / -1 |
| A2 | `roll_b480` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.417161 | -2 / -2 / -1 |
| A2 | `noverify_b480` | 1034 / 1022 / 899 | 20 / 7 / 5 | 0.422295 | -4 / 1 / 1 |
| A2 | `cut_b480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417073 | -1 / -1 / 0 |
| A2 | `zero_b480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417939 | -1 / -1 / 0 |
| A2 | `fitopen_b480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417056 | -1 / -1 / 0 |
| A2 | `fithalf_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417943 | -1 / -1 / 0 |
| A2 | `fitswap_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417943 | -1 / -1 / 0 |
| A2 | `fitrecent_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417944 | -1 / -1 / 0 |
| A2 | `pool_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417944 | -1 / -1 / 0 |
| A2 | `rotate_b480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417943 | -1 / -1 / 0 |
| A2 | `separate480` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417944 | -1 / -1 / 0 |
| A2 | `held_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `open_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `half_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `swap_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `recent_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `own_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417062 | -1 / -1 / 0 |
| A2 | `shared_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `last_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `freeze_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `reverse_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `roll_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `noverify_c480` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `zero_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitopen_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fithalf_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitswap_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitrecent_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitneutral_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417377 | -1 / -1 / 0 |
| A2 | `aligned_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417062 | -1 / -1 / 0 |
| A2 | `neutral_c480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417062 | -1 / -1 / 0 |
| A2 | `opposed480` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `held_a481` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417083 | -1 / -2 / -1 |
| A2 | `open_a481` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417086 | -1 / -2 / -1 |
| A2 | `static_a481` | 1031 / 1029 / 903 | 9 / 2 / 4 | 0.420118 | -1 / -4 / -3 |
| A2 | `blind_a481` | 1032 / 1030 / 904 | 6 / 0 / 3 | 0.417331 | -2 / -4 / -3 |
| A2 | `flip_a481` | 1034 / 1023 / 900 | 5 / 1 / 0 | 0.417272 | -3 / 1 / 0 |
| A2 | `reverse_a481` | 1034 / 1023 / 900 | 5 / 1 / 0 | 0.417408 | -3 / 1 / 0 |
| A2 | `roll_a481` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.417476 | -1 / -2 / -1 |
| A2 | `noverify_a481` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_a481` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417057 | -1 / -2 / -1 |
| A2 | `zero_a481` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_a481` | 1032 / 1030 / 904 | 6 / 0 / 3 | 0.417471 | -2 / -4 / -3 |
| A2 | `skipfirst_a481` | 1032 / 1030 / 904 | 6 / 0 / 3 | 0.417480 | -2 / -4 / -3 |
| A2 | `pulse_a481` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417066 | -1 / -2 / -1 |
| A2 | `fitopen_a481` | 1032 / 1029 / 904 | 5 / 0 / 3 | 0.417130 | -2 / -3 / -3 |
| A2 | `fitstatic_a481` | 1031 / 1028 / 902 | 10 / 3 / 4 | 0.421170 | -1 / -4 / -3 |
| A2 | `fitblind_a481` | 1032 / 1031 / 905 | 7 / 0 / 4 | 0.417707 | -2 / -5 / -4 |
| A2 | `provenance481` | 1032 / 1031 / 905 | 7 / 0 / 4 | 0.417572 | -2 / -5 / -4 |
| A2 | `held_b481` | 1033 / 1029 / 904 | 6 / 0 / 3 | 0.417059 | -2 / -3 / -3 |
| A2 | `open_b481` | 1032 / 1028 / 903 | 5 / 0 / 2 | 0.417061 | -2 / -2 / -2 |
| A2 | `static_b481` | 1032 / 1029 / 903 | 11 / 3 / 5 | 0.420754 | -2 / -5 / -4 |
| A2 | `blind_b481` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.417952 | -2 / -4 / -3 |
| A2 | `flip_b481` | 1034 / 1024 / 901 | 5 / 1 / 1 | 0.418014 | -3 / 1 / 0 |
| A2 | `reverse_b481` | 1034 / 1024 / 901 | 5 / 1 / 1 | 0.418057 | -3 / 1 / 0 |
| A2 | `roll_b481` | 1031 / 1027 / 901 | 8 / 2 / 2 | 0.418111 | -2 / -2 / -1 |
| A2 | `noverify_b481` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_b481` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417041 | -1 / -2 / -1 |
| A2 | `zero_b481` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_b481` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.418030 | -2 / -3 / -2 |
| A2 | `skipfirst_b481` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.418043 | -2 / -3 / -2 |
| A2 | `pulse_b481` | 1032 / 1028 / 903 | 5 / 0 / 2 | 0.417049 | -2 / -2 / -2 |
| A2 | `fitopen_b481` | 1032 / 1028 / 903 | 5 / 0 / 2 | 0.417062 | -2 / -2 / -2 |
| A2 | `fitstatic_b481` | 1032 / 1030 / 904 | 10 / 2 / 5 | 0.419379 | -2 / -5 / -4 |
| A2 | `fitblind_b481` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418164 | -2 / -4 / -3 |
| A2 | `detail481` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418227 | -2 / -4 / -3 |
| A2 | `held_c481` | 1033 / 1029 / 904 | 6 / 0 / 3 | 0.417061 | -2 / -3 / -3 |
| A2 | `open_c481` | 1032 / 1028 / 903 | 5 / 0 / 2 | 0.417062 | -2 / -2 / -2 |
| A2 | `static_c481` | 1032 / 1029 / 903 | 11 / 3 / 5 | 0.420952 | -2 / -5 / -4 |
| A2 | `blind_c481` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418147 | -2 / -4 / -3 |
| A2 | `flip_c481` | 1034 / 1024 / 901 | 5 / 1 / 1 | 0.418126 | -3 / 1 / 0 |
| A2 | `reverse_c481` | 1034 / 1024 / 901 | 5 / 1 / 1 | 0.418156 | -3 / 1 / 0 |
| A2 | `roll_c481` | 1031 / 1027 / 901 | 8 / 2 / 2 | 0.418211 | -2 / -2 / -1 |
| A2 | `noverify_c481` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_c481` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417039 | -1 / -2 / -1 |
| A2 | `zero_c481` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_c481` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.418142 | -2 / -3 / -2 |
| A2 | `skipfirst_c481` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.418155 | -2 / -3 / -2 |
| A2 | `pulse_c481` | 1032 / 1028 / 903 | 5 / 0 / 2 | 0.417055 | -2 / -2 / -2 |
| A2 | `nodir_c481` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418362 | -2 / -4 / -3 |
| A2 | `fitopen_c481` | 1032 / 1028 / 903 | 5 / 0 / 2 | 0.417062 | -2 / -2 / -2 |
| A2 | `fitstatic_c481` | 1032 / 1030 / 904 | 8 / 1 / 4 | 0.419347 | -2 / -5 / -4 |
| A2 | `fitblind_c481` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418297 | -2 / -4 / -3 |
| A2 | `fitnodir_c481` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418362 | -2 / -4 / -3 |
| A2 | `selective481` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418363 | -2 / -4 / -3 |
| A2 | `held_a482` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.417070 | -2 / -2 / -1 |
| A2 | `open_a482` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.417073 | -2 / -2 / -1 |
| A2 | `static_a482` | 1032 / 1029 / 903 | 11 / 3 / 5 | 0.420294 | -2 / -5 / -4 |
| A2 | `blind_a482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418037 | -2 / -4 / -3 |
| A2 | `flip_a482` | 1034 / 1024 / 901 | 5 / 1 / 1 | 0.417971 | -3 / 1 / 0 |
| A2 | `reverse_a482` | 1034 / 1024 / 901 | 5 / 1 / 1 | 0.417914 | -3 / 1 / 0 |
| A2 | `roll_a482` | 1032 / 1028 / 902 | 7 / 1 / 2 | 0.417948 | -2 / -3 / -2 |
| A2 | `noverify_a482` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_a482` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417044 | -1 / -2 / -1 |
| A2 | `zero_a482` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_a482` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.418018 | -2 / -3 / -2 |
| A2 | `skipfirst_a482` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.418038 | -2 / -3 / -2 |
| A2 | `pulse_a482` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.417058 | -2 / -2 / -1 |
| A2 | `nodir_a482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418218 | -2 / -4 / -3 |
| A2 | `plain_a482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418195 | -2 / -4 / -3 |
| A2 | `common_a482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418191 | -2 / -4 / -3 |
| A2 | `against_a482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418155 | -2 / -4 / -3 |
| A2 | `offset_a482` | 1031 / 1026 / 900 | 3 / 1 / 0 | 0.417219 | -1 / -1 / 0 |
| A2 | `fitopen_a482` | 1032 / 1028 / 903 | 5 / 0 / 2 | 0.417062 | -2 / -2 / -2 |
| A2 | `fitstatic_a482` | 1031 / 1028 / 902 | 9 / 2 / 3 | 0.420181 | -1 / -3 / -2 |
| A2 | `fitblind_a482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418343 | -2 / -4 / -3 |
| A2 | `fitnodir_a482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418309 | -2 / -4 / -3 |
| A2 | `fitcommon_a482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418371 | -2 / -4 / -3 |
| A2 | `spread482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418218 | -2 / -4 / -3 |
| A2 | `held_b482` | 1033 / 1029 / 904 | 6 / 0 / 3 | 0.416962 | -2 / -3 / -3 |
| A2 | `open_b482` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417004 | -1 / -2 / -1 |
| A2 | `static_b482` | 1032 / 1030 / 904 | 8 / 1 / 4 | 0.420562 | -2 / -5 / -4 |
| A2 | `blind_b482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.417855 | -2 / -4 / -3 |
| A2 | `flip_b482` | 1034 / 1024 / 901 | 5 / 1 / 1 | 0.417678 | -3 / 1 / 0 |
| A2 | `reverse_b482` | 1031 / 1024 / 899 | 8 / 3 / 1 | 0.417897 | -1 / 0 / 1 |
| A2 | `roll_b482` | 1031 / 1028 / 901 | 6 / 1 / 1 | 0.418591 | -1 / -3 / -1 |
| A2 | `noverify_b482` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_b482` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417072 | -1 / -2 / -1 |
| A2 | `zero_b482` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_b482` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.417624 | -2 / -3 / -2 |
| A2 | `skipfirst_b482` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.417424 | -2 / -3 / -2 |
| A2 | `pulse_b482` | 1032 / 1028 / 903 | 5 / 0 / 2 | 0.417063 | -2 / -2 / -2 |
| A2 | `nodir_b482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418147 | -2 / -4 / -3 |
| A2 | `plain_b482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418208 | -2 / -4 / -3 |
| A2 | `common_b482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418241 | -2 / -4 / -3 |
| A2 | `against_b482` | 1032 / 1029 / 904 | 8 / 0 / 3 | 0.418339 | -2 / -3 / -3 |
| A2 | `offset_b482` | 1033 / 1028 / 903 | 4 / 0 / 2 | 0.416846 | -2 / -3 / -2 |
| A2 | `opposite_b482` | 1032 / 1029 / 904 | 8 / 0 / 3 | 0.418139 | -2 / -3 / -3 |
| A2 | `rawrank_b482` | 1030 / 1029 / 902 | 4 / 0 / 1 | 0.417989 | -1 / -3 / -1 |
| A2 | `fitopen_b482` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.416980 | -1 / -2 / -1 |
| A2 | `fitstatic_b482` | 1032 / 1030 / 904 | 8 / 1 / 4 | 0.419815 | -2 / -5 / -4 |
| A2 | `fitblind_b482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418343 | -2 / -4 / -3 |
| A2 | `fitnodir_b482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418309 | -2 / -4 / -3 |
| A2 | `fitcommon_b482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418368 | -2 / -4 / -3 |
| A2 | `fitrawrank_b482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.417707 | -2 / -4 / -3 |
| A2 | `ranking482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.417631 | -2 / -4 / -3 |
| A2 | `held_c482` | 1033 / 1029 / 904 | 6 / 0 / 3 | 0.417055 | -2 / -3 / -3 |
| A2 | `open_c482` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.417068 | -2 / -2 / -1 |
| A2 | `static_c482` | 1032 / 1029 / 903 | 11 / 3 / 5 | 0.420922 | -2 / -5 / -4 |
| A2 | `blind_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418040 | -2 / -4 / -3 |
| A2 | `flip_c482` | 1034 / 1024 / 901 | 5 / 1 / 1 | 0.418023 | -3 / 1 / 0 |
| A2 | `reverse_c482` | 1032 / 1023 / 899 | 7 / 3 / 1 | 0.418046 | -2 / 1 / 1 |
| A2 | `roll_c482` | 1031 / 1027 / 901 | 8 / 2 / 2 | 0.418149 | -2 / -2 / -1 |
| A2 | `noverify_c482` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_c482` | 1031 / 1028 / 902 | 3 / 0 / 1 | 0.417025 | -1 / -2 / -1 |
| A2 | `zero_c482` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_c482` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.418042 | -2 / -3 / -2 |
| A2 | `skipfirst_c482` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.418072 | -2 / -3 / -2 |
| A2 | `pulse_c482` | 1032 / 1028 / 903 | 5 / 0 / 2 | 0.417028 | -2 / -2 / -2 |
| A2 | `nodir_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418261 | -2 / -4 / -3 |
| A2 | `plain_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418281 | -2 / -4 / -3 |
| A2 | `common_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418284 | -2 / -4 / -3 |
| A2 | `against_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418299 | -2 / -4 / -3 |
| A2 | `offset_c482` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417172 | -2 / -1 / 0 |
| A2 | `opposite_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418257 | -2 / -4 / -3 |
| A2 | `rawrank_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418262 | -2 / -4 / -3 |
| A2 | `pooled_c482` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417099 | -1 / -1 / 0 |
| A2 | `unit_c482` | 1033 / 1028 / 903 | 4 / 0 / 2 | 0.417521 | -2 / -3 / -2 |
| A2 | `centered_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418246 | -2 / -4 / -3 |
| A2 | `fitopen_c482` | 1032 / 1028 / 903 | 5 / 0 / 2 | 0.417052 | -2 / -2 / -2 |
| A2 | `fitstatic_c482` | 1032 / 1030 / 904 | 12 / 2 / 5 | 0.419809 | -2 / -5 / -4 |
| A2 | `fitblind_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418343 | -2 / -4 / -3 |
| A2 | `fitnodir_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418309 | -2 / -4 / -3 |
| A2 | `fitcommon_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418368 | -2 / -4 / -3 |
| A2 | `fitrawrank_c482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418283 | -2 / -4 / -3 |
| A2 | `fitpooled_c482` | 1031 / 1028 / 902 | 2 / 0 / 1 | 0.416986 | -1 / -2 / -1 |
| A2 | `fitunit_c482` | 1033 / 1028 / 903 | 5 / 0 / 2 | 0.417009 | -3 / -2 / -2 |
| A2 | `absolute482` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.418242 | -2 / -4 / -3 |
| A2 | `held_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417076 | -1 / -1 / 0 |
| A2 | `open_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417077 | -1 / -1 / 0 |
| A2 | `static_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417589 | -1 / -1 / 0 |
| A2 | `blind_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417082 | -1 / -1 / 0 |
| A2 | `flip_a483` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.417071 | -2 / -1 / 0 |
| A2 | `reverse_a483` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.417071 | -2 / -1 / 0 |
| A2 | `roll_a483` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.416663 | -2 / -1 / 0 |
| A2 | `noverify_a483` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417065 | -1 / -1 / 0 |
| A2 | `zero_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417064 | -1 / -1 / 0 |
| A2 | `skipfirst_a483` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417121 | -2 / -1 / 0 |
| A2 | `pulse_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417017 | -1 / -1 / 0 |
| A2 | `nodir_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417082 | -1 / -1 / 0 |
| A2 | `plain_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417077 | -1 / -1 / 0 |
| A2 | `opposite_a483` | 1033 / 1028 / 902 | 4 / 0 / 1 | 0.417040 | -2 / -2 / -1 |
| A2 | `scoreonly_a483` | 1030 / 1030 / 903 | 8 / 2 / 4 | 0.416421 | 0 / -5 / -3 |
| A2 | `tagonly_a483` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.417202 | -2 / -3 / -2 |
| A2 | `tagcenter_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417077 | -1 / -1 / 0 |
| A2 | `scorecenter_a483` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416717 | -1 / -2 / -1 |
| A2 | `raw_a483` | 1031 / 1027 / 901 | 5 / 1 / 1 | 0.416717 | -1 / -2 / -1 |
| A2 | `independent_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `constant_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fitopen_a483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417077 | -1 / -1 / 0 |
| A2 | `fitscoreonly_a483` | 1033 / 1028 / 903 | 12 / 2 / 4 | 0.416977 | -3 / -3 / -3 |
| A2 | `fittagcenter_a483` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.417196 | -2 / -3 / -2 |
| A2 | `fitscorecenter_a483` | 1030 / 1027 / 901 | 4 / 1 / 1 | 0.416673 | 0 / -2 / -1 |
| A2 | `fitnodir_a483` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.417167 | -2 / -1 / 0 |
| A2 | `interaction483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417079 | -1 / -1 / 0 |
| A2 | `held_b483` | 1033 / 1027 / 902 | 4 / 0 / 1 | 0.417153 | -2 / -2 / -1 |
| A2 | `open_b483` | 1033 / 1027 / 902 | 5 / 0 / 1 | 0.417238 | -3 / -2 / -1 |
| A2 | `static_b483` | 1032 / 1024 / 900 | 7 / 2 / 1 | 0.422661 | -2 / 0 / -1 |
| A2 | `blind_b483` | 1031 / 1023 / 899 | 4 / 2 / 0 | 0.420937 | -1 / 1 / 0 |
| A2 | `flip_b483` | 1033 / 1024 / 902 | 8 / 1 / 2 | 0.417940 | -4 / 0 / -1 |
| A2 | `reverse_b483` | 1033 / 1024 / 902 | 8 / 1 / 2 | 0.417940 | -4 / 0 / -1 |
| A2 | `roll_b483` | 1028 / 1024 / 899 | 9 / 3 / 1 | 0.419337 | 1 / -1 / 0 |
| A2 | `noverify_b483` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_b483` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.417049 | -2 / -1 / 0 |
| A2 | `zero_b483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_b483` | 1030 / 1023 / 899 | 3 / 2 / 0 | 0.420060 | 0 / 1 / 0 |
| A2 | `skipfirst_b483` | 1031 / 1026 / 901 | 0 / 0 / 0 | 0.420009 | 0 / 0 / 0 |
| A2 | `pulse_b483` | 1033 / 1026 / 901 | 4 / 0 / 0 | 0.417152 | -3 / -1 / 0 |
| A2 | `nodir_b483` | 1031 / 1023 / 899 | 4 / 2 / 0 | 0.420890 | -1 / 1 / 0 |
| A2 | `plain_b483` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.417531 | -2 / -1 / 0 |
| A2 | `opposite_b483` | 1031 / 1023 / 899 | 4 / 2 / 0 | 0.420956 | -1 / 1 / 0 |
| A2 | `scoreonly_b483` | 1026 / 1024 / 897 | 25 / 11 / 7 | 0.427760 | 1 / 0 / 1 |
| A2 | `tagonly_b483` | 1030 / 1027 / 902 | 12 / 3 / 4 | 0.424469 | -1 / -4 / -3 |
| A2 | `tagcenter_b483` | 1029 / 1028 / 901 | 8 / 2 / 2 | 0.420324 | 1 / -3 / -1 |
| A2 | `scorecenter_b483` | 1029 / 1021 / 895 | 15 / 9 / 3 | 0.421190 | -1 / 3 / 3 |
| A2 | `raw_b483` | 1028 / 1025 / 897 | 19 / 9 / 5 | 0.420950 | -1 / -1 / 1 |
| A2 | `independent_b483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `constant_b483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fixed_b483` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.417149 | -2 / -1 / 0 |
| A2 | `minority_b483` | 1029 / 1024 / 898 | 14 / 6 / 3 | 0.418575 | 1 / -1 / 1 |
| A2 | `fitopen_b483` | 1033 / 1028 / 903 | 5 / 0 / 2 | 0.417313 | -2 / -2 / -2 |
| A2 | `fitscoreonly_b483` | 1031 / 1026 / 901 | 5 / 2 / 2 | 0.416775 | -1 / -1 / -1 |
| A2 | `fittagcenter_b483` | 1032 / 1029 / 903 | 6 / 0 / 2 | 0.418062 | -2 / -3 / -2 |
| A2 | `fitscorecenter_b483` | 1032 / 1021 / 897 | 24 / 10 / 6 | 0.417832 | -4 / 3 / 0 |
| A2 | `fitnodir_b483` | 1030 / 1023 / 898 | 4 / 3 / 0 | 0.420652 | 0 / 1 / 1 |
| A2 | `normalized483` | 1031 / 1023 / 899 | 4 / 2 / 0 | 0.420133 | -1 / 1 / 0 |
| A2 | `held_c483` | 1033 / 1028 / 903 | 5 / 0 / 2 | 0.417003 | -2 / -3 / -2 |
| A2 | `open_c483` | 1033 / 1026 / 901 | 4 / 0 / 0 | 0.417014 | -3 / -1 / 0 |
| A2 | `static_c483` | 1033 / 1026 / 902 | 7 / 1 / 2 | 0.421456 | -3 / -1 / -2 |
| A2 | `blind_c483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417990 | -1 / -1 / 0 |
| A2 | `flip_c483` | 1032 / 1025 / 902 | 10 / 1 / 2 | 0.417462 | -4 / -1 / -1 |
| A2 | `reverse_c483` | 1033 / 1025 / 902 | 8 / 1 / 2 | 0.417516 | -4 / -1 / -1 |
| A2 | `roll_c483` | 1029 / 1026 / 900 | 7 / 2 / 1 | 0.418619 | 1 / -3 / -1 |
| A2 | `noverify_c483` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_c483` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.417118 | -2 / -1 / 0 |
| A2 | `zero_c483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_c483` | 1030 / 1025 / 900 | 5 / 2 / 1 | 0.419058 | 0 / -1 / -1 |
| A2 | `skipfirst_c483` | 1030 / 1026 / 901 | 2 / 0 / 0 | 0.418807 | 0 / -1 / 0 |
| A2 | `pulse_c483` | 1033 / 1026 / 901 | 4 / 0 / 0 | 0.417295 | -3 / -1 / 0 |
| A2 | `nodir_c483` | 1032 / 1025 / 901 | 2 / 0 / 0 | 0.419618 | -1 / 0 / 0 |
| A2 | `plain_c483` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.417341 | -2 / -1 / 0 |
| A2 | `opposite_c483` | 1032 / 1025 / 901 | 2 / 0 / 0 | 0.419791 | -1 / 0 / 0 |
| A2 | `scoreonly_c483` | 1026 / 1022 / 895 | 27 / 12 / 6 | 0.428420 | 1 / 2 / 2 |
| A2 | `tagonly_c483` | 1030 / 1027 / 902 | 12 / 3 / 4 | 0.424439 | -1 / -4 / -3 |
| A2 | `tagcenter_c483` | 1029 / 1025 / 900 | 11 / 3 / 2 | 0.423788 | -1 / -3 / -2 |
| A2 | `scorecenter_c483` | 1031 / 1026 / 900 | 15 / 6 / 5 | 0.419632 | -1 / -2 / -1 |
| A2 | `raw_c483` | 1026 / 1023 / 898 | 20 / 8 / 5 | 0.425122 | 2 / -1 / 0 |
| A2 | `independent_c483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `constant_c483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `fixed_c483` | 1032 / 1027 / 901 | 3 / 0 / 0 | 0.417094 | -2 / -1 / 0 |
| A2 | `minority_c483` | 1029 / 1024 / 898 | 14 / 6 / 3 | 0.418575 | 1 / -1 / 1 |
| A2 | `always_c483` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.419096 | -1 / -2 / -1 |
| A2 | `invertgate_c483` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417050 | -1 / -1 / 0 |
| A2 | `flatgate_c483` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.419085 | -1 / -2 / -1 |
| A2 | `nohistory_c483` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.419084 | -1 / -2 / -1 |
| A2 | `fitopen_c483` | 1031 / 1026 / 901 | 2 / 0 / 0 | 0.417173 | -1 / -1 / 0 |
| A2 | `fitscoreonly_c483` | 1030 / 1027 / 901 | 11 / 3 / 3 | 0.416678 | 0 / -4 / -2 |
| A2 | `fittagcenter_c483` | 1032 / 1030 / 904 | 7 / 0 / 3 | 0.417920 | -2 / -4 / -3 |
| A2 | `fitscorecenter_c483` | 1034 / 1023 / 900 | 17 / 4 / 3 | 0.416339 | -4 / 1 / 0 |
| A2 | `fitnodir_c483` | 1032 / 1025 / 901 | 2 / 0 / 0 | 0.419923 | -1 / 0 / 0 |
| A2 | `fitflatgate_c483` | 1031 / 1026 / 901 | 3 / 0 / 0 | 0.419152 | -1 / -1 / 0 |
| A2 | `fitnohistory_c483` | 1031 / 1026 / 901 | 3 / 0 / 0 | 0.419328 | -1 / -1 / 0 |
| A2 | `gated483` | 1032 / 1027 / 902 | 4 / 0 / 1 | 0.419088 | -1 / -2 / -1 |
| A2 | `held_a484` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417205 | -2 / -1 / 0 |
| A2 | `open_a484` | 1032 / 1026 / 901 | 3 / 0 / 0 | 0.417207 | -2 / -1 / 0 |
| A2 | `static_a484` | 1031 / 1024 / 899 | 3 / 2 / 0 | 0.421854 | 0 / 1 / 1 |
| A2 | `blind_a484` | 1031 / 1026 / 901 | 0 / 0 / 0 | 0.419811 | 0 / 0 / 0 |
| A2 | `flip_a484` | 1032 / 1025 / 900 | 6 / 1 / 0 | 0.417122 | -3 / 0 / 0 |
| A2 | `reverse_a484` | 1032 / 1025 / 900 | 6 / 1 / 0 | 0.417122 | -3 / 0 / 0 |
| A2 | `roll_a484` | 1030 / 1028 / 902 | 5 / 0 / 1 | 0.418428 | -1 / -2 / -1 |
| A2 | `noverify_a484` | 1033 / 1023 / 899 | 21 / 7 / 5 | 0.421425 | -4 / 0 / 1 |
| A2 | `cut_a484` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `zero_a484` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417063 | -1 / -1 / 0 |
| A2 | `pastonly_a484` | 1032 / 1026 / 901 | 1 / 0 / 0 | 0.419143 | -1 / 0 / 0 |
| A2 | `skipfirst_a484` | 1032 / 1026 / 901 | 1 / 0 / 0 | 0.419322 | -1 / 0 / 0 |
| A2 | `pulse_a484` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417068 | -1 / -1 / 0 |
| A2 | `nodir_a484` | 1031 / 1026 / 901 | 0 / 0 / 0 | 0.419442 | 0 / 0 / 0 |
| A2 | `plain_a484` | 1031 / 1027 / 901 | 2 / 0 / 0 | 0.417281 | -1 / -1 / 0 |
| A2 | `opposite_a484` | 1031 / 1026 / 901 | 0 / 0 / 0 | 0.419492 | 0 / 0 / 0 |
| A2 | `firstflip_a484` | 1032 / 1026 / 901 | 1 / 0 / 0 | 0.419314 | -1 / 0 / 0 |
| A2 | `alternate_a484` | 1032 / 1026 / 901 | 1 / 0 / 0 | 0.419316 | -1 / 0 / 0 |
| A2 | `between_a484` | 1033 / 1026 / 901 | 2 / 0 / 0 | 0.419631 | -2 / 0 / 0 |
| A2 | `global_a484` | 1033 / 1026 / 901 | 2 / 0 / 0 | 0.419629 | -2 / 0 / 0 |
| A2 | `firstscore_a484` | 1032 / 1027 / 902 | 1 / 0 / 1 | 0.419344 | -1 / -1 / -1 |
| A2 | `firsttag_a484` | 1032 / 1026 / 901 | 1 / 0 / 0 | 0.419324 | -1 / 0 / 0 |
| A2 | `firstplain_a484` | 1032 / 1026 / 901 | 1 / 0 / 0 | 0.419322 | -1 / 0 / 0 |
| A2 | `skipread_a484` | 1032 / 1026 / 901 | 1 / 0 / 0 | 0.419134 | -1 / 0 / 0 |
| A2 | `fitopen_a484` | 1033 / 1027 / 902 | 4 / 0 / 1 | 0.417283 | -2 / -2 / -1 |
| A2 | `fitbetween_a484` | 1031 / 1023 / 899 | 4 / 2 / 0 | 0.420510 | -1 / 1 / 0 |
| A2 | `fitfirstscore_a484` | 1031 / 1025 / 900 | 3 / 2 / 1 | 0.420801 | -1 / -1 / -1 |
| A2 | `fitfirsttag_a484` | 1032 / 1026 / 901 | 1 / 0 / 0 | 0.419196 | -1 / 0 / 0 |
| A2 | `fitnodir_a484` | 1031 / 1026 / 901 | 0 / 0 / 0 | 0.419824 | 0 / 0 / 0 |
| A2 | `switch_check` | 1031 / 1026 / 901 | 0 / 0 / 0 | 0.419327 | 0 / 0 / 0 |
| A2 | `repair_switch` | 1032 / 1027 / 903 | 17 / 4 / 6 | 0.415619 | -2 / -2 / -4 |
| B1 | `switch` | 1016 / 1017 / 891 | 0 / 0 / 0 | 0.429127 | 0 / 0 / 0 |
| B1 | `adjust` | 1015 / 1015 / 888 | 48 / 17 / 14 | 0.427282 | -1 / -1 / 0 |
| B1 | `single_gate` | 1014 / 1014 / 887 | 47 / 17 / 13 | 0.427356 | 0 / 0 / 1 |
| B1 | `adapter` | 1007 / 1007 / 882 | 81 / 29 / 20 | 0.433506 | 4 / 3 / 5 |
| B1 | `neutral` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427307 | 1 / -2 / 1 |
| B1 | `output_gate` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427362 | 1 / -2 / 1 |
| B1 | `full_neutral` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427340 | 2 / 0 / 3 |
| B1 | `full_gate` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427441 | 2 / 0 / 3 |
| B1 | `disabled` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427307 | 1 / -2 / 1 |
| B1 | `split_gate` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427414 | 2 / -1 / 2 |
| B1 | `mixture_neutral` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427334 | 2 / -1 / 2 |
| B1 | `mixture_gate` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427434 | 2 / -1 / 2 |
| B1 | `product_neutral` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427334 | 2 / -1 / 2 |
| B1 | `from_product` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427434 | 2 / -1 / 2 |
| B1 | `moment` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427334 | 2 / 0 / 3 |
| B1 | `once` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427303 | 1 / -2 / 1 |
| B1 | `pre_trust` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427415 | 2 / -1 / 2 |
| B1 | `local` | 1013 / 1016 / 888 | 52 / 17 / 14 | 0.426850 | 0 / -2 / 1 |
| B1 | `common` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427303 | 1 / -2 / 1 |
| B1 | `reverse_trust` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427231 | 1 / -2 / 1 |
| B1 | `swap_trust` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427217 | 2 / -1 / 2 |
| B1 | `single_given` | 1014 / 1014 / 887 | 47 / 17 / 13 | 0.427410 | 0 / 0 / 1 |
| B1 | `full_given` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427438 | 2 / 0 / 3 |
| B1 | `single_common` | 1015 / 1015 / 888 | 48 / 17 / 14 | 0.427263 | -1 / -1 / 0 |
| B1 | `split_common` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427303 | 1 / -2 / 1 |
| B1 | `full_common` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427325 | 2 / 0 / 3 |
| B1 | `gained` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427226 | 1 / -2 / 1 |
| B1 | `online` | 1013 / 1016 / 888 | 52 / 17 / 14 | 0.426961 | 0 / -2 / 1 |
| B1 | `low_common` | 1013 / 1016 / 888 | 52 / 17 / 14 | 0.426977 | 0 / -2 / 1 |
| B1 | `centered` | 1013 / 1016 / 888 | 52 / 17 / 14 | 0.426976 | 0 / -2 / 1 |
| B1 | `ordered` | 1013 / 1016 / 888 | 52 / 17 / 14 | 0.426974 | 0 / -2 / 1 |
| B1 | `residual` | 1013 / 1016 / 888 | 52 / 17 / 14 | 0.426978 | 0 / -2 / 1 |
| B1 | `before_fixed` | 1011 / 1013 / 884 | 57 / 21 / 14 | 0.428700 | 0 / 1 / 4 |
| B1 | `before_soft` | 1012 / 1015 / 886 | 56 / 20 / 15 | 0.427425 | 0 / -1 / 2 |
| B1 | `before_choice` | 1013 / 1016 / 888 | 52 / 17 / 14 | 0.426547 | 0 / -2 / 0 |
| B1 | `past_median` | 1011 / 1013 / 884 | 57 / 21 / 14 | 0.428726 | 0 / 1 / 4 |
| B1 | `past_quantile` | 1011 / 1013 / 884 | 57 / 21 / 14 | 0.428723 | 0 / 1 / 4 |
| B1 | `past_choice` | 1012 / 1015 / 887 | 51 / 17 / 13 | 0.426672 | 1 / -1 / 1 |
| B1 | `output_d` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427362 | 1 / -2 / 1 |
| B1 | `constant` | 1013 / 1014 / 887 | 49 / 16 / 12 | 0.427378 | 0 / 0 / 2 |
| B1 | `single_constant` | 1015 / 1014 / 887 | 48 / 17 / 13 | 0.427357 | -1 / 0 / 1 |
| B1 | `scaled` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427312 | 1 / -2 / 1 |
| B1 | `single_scaled` | 1015 / 1015 / 888 | 48 / 17 / 14 | 0.427287 | -1 / -1 / 0 |
| B1 | `shadow` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427415 | 2 / -1 / 2 |
| B1 | `single_shadow` | 1014 / 1014 / 887 | 47 / 17 / 13 | 0.427356 | 0 / 0 / 1 |
| B1 | `immediate` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427450 | 2 / -1 / 2 |
| B1 | `single_immediate` | 1014 / 1014 / 887 | 47 / 17 / 13 | 0.427396 | 0 / 0 / 1 |
| B1 | `recent` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427396 | 2 / -1 / 2 |
| B1 | `priority` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427450 | 2 / -1 / 2 |
| B1 | `single_priority` | 1014 / 1014 / 887 | 47 / 17 / 13 | 0.427396 | 0 / 0 / 1 |
| B1 | `older` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427463 | 2 / -1 / 2 |
| B1 | `single_older` | 1014 / 1014 / 887 | 47 / 17 / 13 | 0.427415 | 0 / 0 / 1 |
| B1 | `mean_lag` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427415 | 2 / -1 / 2 |
| B1 | `single_mean_lag` | 1014 / 1014 / 887 | 47 / 17 / 13 | 0.427356 | 0 / 0 / 1 |
| B1 | `hold_lag` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427429 | 2 / -1 / 2 |
| B1 | `single_hold_lag` | 1014 / 1014 / 887 | 47 / 17 / 13 | 0.427373 | 0 / 0 / 1 |
| B1 | `independent_lag` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427415 | 2 / -1 / 2 |
| B1 | `single_independent_lag` | 1014 / 1014 / 887 | 47 / 17 / 13 | 0.427356 | 0 / 0 / 1 |
| B1 | `updated` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427415 | 2 / -1 / 2 |
| B1 | `instant` | 1012 / 1015 / 887 | 50 / 16 / 12 | 0.427335 | 1 / -1 / 2 |
| B1 | `locked` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427340 | 2 / 0 / 3 |
| B1 | `rho_only` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427307 | 1 / -2 / 1 |
| B1 | `first_only` | 1012 / 1015 / 887 | 50 / 16 / 12 | 0.427306 | 1 / -1 / 2 |
| B1 | `no_first` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427339 | 2 / -1 / 2 |
| B1 | `inverse` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427209 | 1 / -2 / 1 |
| B1 | `mixed_start` | 1011 / 1015 / 887 | 49 / 16 / 12 | 0.427339 | 2 / -1 / 2 |
| B1 | `signed466` | 1012 / 1015 / 887 | 50 / 16 / 12 | 0.427377 | 1 / -1 / 2 |
| B1 | `free466` | 1012 / 1015 / 887 | 50 / 16 / 12 | 0.427367 | 1 / -1 / 2 |
| B1 | `trust466` | 1012 / 1015 / 887 | 50 / 16 / 12 | 0.427367 | 1 / -1 / 2 |
| B1 | `unweighted` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427401 | 2 / 0 / 3 |
| B1 | `current` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427401 | 2 / 0 / 3 |
| B1 | `expected` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427400 | 2 / 0 / 3 |
| B1 | `transfer` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427401 | 2 / 0 / 3 |
| B1 | `orthogonal` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427401 | 2 / 0 / 3 |
| B1 | `restricted` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427401 | 2 / 0 / 3 |
| B1 | `robust` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427401 | 2 / 0 / 3 |
| B1 | `parallel` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427401 | 2 / 0 / 3 |
| B1 | `restore_b` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427337 | 2 / 0 / 3 |
| B1 | `common_b` | 1012 / 1016 / 888 | 50 / 16 / 13 | 0.427249 | 1 / -2 / 1 |
| B1 | `triplet` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427340 | 2 / 0 / 3 |
| B1 | `early_state` | 1016 / 1013 / 888 | 48 / 16 / 13 | 0.427295 | -3 / 1 / 1 |
| B1 | `early_weight` | 1011 / 1014 / 886 | 49 / 16 / 11 | 0.427340 | 2 / 0 / 3 |
| B1 | `early_alone` | 1014 / 1015 / 888 | 48 / 16 / 13 | 0.427265 | -2 / -1 / 1 |
| B1 | `early_opposite` | 1014 / 1015 / 888 | 48 / 16 / 13 | 0.427181 | -2 / -1 / 1 |
| B1 | `early_swap` | 1016 / 1013 / 888 | 50 / 15 / 12 | 0.427609 | -3 / 0 / 1 |
| B1 | `early_project` | 1016 / 1013 / 888 | 49 / 17 / 14 | 0.427305 | -2 / 1 / 0 |
| B1 | `early_once` | 1015 / 1013 / 888 | 50 / 16 / 13 | 0.427356 | -2 / 1 / 1 |
| B1 | `early_exact` | 1015 / 1015 / 888 | 48 / 17 / 14 | 0.427282 | -1 / -1 / 0 |
| B1 | `early_exact_head` | 1014 / 1014 / 887 | 47 / 17 / 13 | 0.427257 | 0 / 0 / 1 |
| B1 | `always468` | 1016 / 1013 / 888 | 49 / 17 / 14 | 0.427312 | -2 / 1 / 0 |
| B1 | `recent468` | 1017 / 1014 / 890 | 48 / 16 / 15 | 0.427078 | -3 / 0 / -2 |
| B1 | `opposite468` | 1015 / 1011 / 887 | 49 / 16 / 12 | 0.427509 | -3 / 3 / 2 |
| B1 | `score468` | 1017 / 1014 / 889 | 48 / 16 / 14 | 0.427223 | -3 / 0 / -1 |
| B1 | `half468` | 1016 / 1013 / 888 | 48 / 16 / 13 | 0.427297 | -3 / 1 / 1 |
| B1 | `anti468` | 1016 / 1013 / 888 | 48 / 16 / 13 | 0.427298 | -3 / 1 / 1 |
| B1 | `early` | 1016 / 1013 / 888 | 48 / 16 / 13 | 0.427295 | -3 / 1 / 1 |
| B1 | `stage_full` | 1015 / 1015 / 889 | 53 / 17 / 15 | 0.425121 | -1 / -3 / -2 |
| B1 | `stage_first` | 1015 / 1017 / 892 | 54 / 15 / 16 | 0.425206 | -2 / -5 / -4 |
| B1 | `stage_drop` | 1014 / 1018 / 892 | 53 / 15 / 16 | 0.425133 | 0 / -6 / -4 |
| B1 | `stage_inverse` | 1017 / 1017 / 894 | 56 / 14 / 17 | 0.425429 | -3 / -5 / -6 |
| B1 | `stage_wire` | 1015 / 1014 / 890 | 52 / 17 / 16 | 0.425176 | -1 / -2 / -3 |
| B1 | `phase112` | 1016 / 1016 / 891 | 12 / 5 / 5 | 0.427966 | -1 / -1 / -1 |
| B1 | `phase_a469` | 1015 / 1014 / 890 | 52 / 17 / 16 | 0.425179 | -1 / -2 / -3 |
| B1 | `fold469` | 1015 / 1014 / 890 | 52 / 17 / 16 | 0.425196 | -1 / -2 / -3 |
| B1 | `fold_first469` | 1016 / 1017 / 892 | 54 / 15 / 16 | 0.425219 | -3 / -5 / -4 |
| B1 | `fold_drop469` | 1014 / 1018 / 892 | 53 / 15 / 16 | 0.425149 | 0 / -6 / -4 |
| B1 | `fold_inverse469` | 1017 / 1016 / 893 | 55 / 14 / 16 | 0.425436 | -3 / -4 / -5 |
| B1 | `answer_mean469` | 1016 / 1009 / 887 | 34 / 13 / 9 | 0.426189 | -3 / 4 / 0 |
| B1 | `answer_odds469` | 1015 / 1009 / 886 | 33 / 13 / 8 | 0.426123 | -2 / 4 / 1 |
| B1 | `static469` | 1015 / 1009 / 887 | 37 / 13 / 9 | 0.426093 | -3 / 4 / 0 |
| B1 | `anti469` | 1014 / 1010 / 887 | 34 / 13 / 9 | 0.426172 | -2 / 3 / 0 |
| B1 | `remove469` | 1012 / 1011 / 887 | 38 / 14 / 10 | 0.426061 | 1 / 1 / 1 |
| B1 | `reflect469` | 1011 / 1012 / 887 | 42 / 14 / 10 | 0.426054 | 2 / 0 / 1 |
| B1 | `adaptive_full469` | 1014 / 1009 / 886 | 37 / 13 / 8 | 0.426047 | -2 / 3 / 1 |
| B1 | `stage` | 1014 / 1009 / 886 | 37 / 13 / 8 | 0.426056 | -2 / 3 / 1 |
| B1 | `switch_drop` | 1011 / 1014 / 888 | 36 / 13 / 10 | 0.426137 | 2 / 0 / 0 |
| B1 | `switch_inverse` | 1008 / 1018 / 889 | 37 / 12 / 10 | 0.426142 | 5 / -5 / 0 |
| B1 | `switch_erase` | 1012 / 1011 / 886 | 32 / 13 / 8 | 0.426113 | 0 / 3 / 1 |
| B1 | `switch_alternate` | 1011 / 1012 / 887 | 36 / 12 / 8 | 0.426253 | 1 / 0 / 0 |
| B1 | `persist_a470` | 1014 / 1010 / 886 | 34 / 13 / 8 | 0.426121 | -1 / 3 / 1 |
| B1 | `full_a470` | 1014 / 1010 / 886 | 34 / 13 / 8 | 0.426109 | -1 / 3 / 1 |
| B1 | `revisit_b470` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426167 | -3 / 5 / 1 |
| B1 | `reset_half470` | 1011 / 1010 / 886 | 33 / 13 / 8 | 0.426110 | 1 / 4 / 1 |
| B1 | `remove_b470` | 1011 / 1013 / 887 | 33 / 13 / 9 | 0.426174 | 1 / 0 / 0 |
| B1 | `reflect_b470` | 1014 / 1018 / 891 | 32 / 11 / 11 | 0.426248 | -1 / -4 / -2 |
| B1 | `compact_b470` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426165 | -3 / 5 / 1 |
| B1 | `full_b470` | 1016 / 1008 / 886 | 33 / 12 / 7 | 0.426118 | -3 / 5 / 1 |
| B1 | `pooled_c470` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426105 | -3 / 5 / 1 |
| B1 | `reverse_c470` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426088 | -3 / 5 / 1 |
| B1 | `flat_c470` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426102 | -3 / 5 / 1 |
| B1 | `retain_c470` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426114 | -3 / 5 / 1 |
| B1 | `remove_c470` | 1011 / 1012 / 886 | 33 / 13 / 8 | 0.426094 | 1 / 1 / 1 |
| B1 | `reflect_c470` | 1013 / 1017 / 890 | 31 / 11 / 10 | 0.426149 | 0 / -3 / -1 |
| B1 | `ordered470` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426111 | -3 / 5 / 1 |
| B1 | `dense470` | 1016 / 1008 / 886 | 33 / 12 / 7 | 0.426065 | -3 / 5 / 1 |
| B1 | `retain471` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426106 | -3 / 5 / 1 |
| B1 | `remove471` | 1010 / 1012 / 886 | 32 / 13 / 8 | 0.426088 | 2 / 1 / 1 |
| B1 | `reflect471` | 1013 / 1017 / 890 | 31 / 11 / 10 | 0.426145 | 0 / -3 / -1 |
| B1 | `reverse471` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426102 | -3 / 5 / 1 |
| B1 | `evidence471` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426102 | -3 / 5 / 1 |
| B1 | `dense_a471` | 1016 / 1008 / 886 | 33 / 12 / 7 | 0.426055 | -3 / 5 / 1 |
| B1 | `flat_b471` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426107 | -3 / 5 / 1 |
| B1 | `opposite_b471` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426107 | -3 / 5 / 1 |
| B1 | `null_b471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426309 | -2 / 3 / 0 |
| B1 | `null_flat471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426309 | -2 / 3 / 0 |
| B1 | `mean_b471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426113 | -2 / 3 / 0 |
| B1 | `mean_flat471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426113 | -2 / 3 / 0 |
| B1 | `invert_b471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426140 | -2 / 3 / 0 |
| B1 | `own_b471` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426105 | -3 / 5 / 1 |
| B1 | `own_flat471` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426105 | -3 / 5 / 1 |
| B1 | `own_null471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426309 | -2 / 3 / 0 |
| B1 | `own_null_flat471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426309 | -2 / 3 / 0 |
| B1 | `common_b471` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426107 | -3 / 5 / 1 |
| B1 | `reverse_cell471` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426107 | -3 / 5 / 1 |
| B1 | `all_cell471` | 1015 / 1008 / 886 | 35 / 13 / 8 | 0.425974 | -2 / 5 / 1 |
| B1 | `none_cell471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426305 | -2 / 3 / 0 |
| B1 | `null_cell471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426309 | -2 / 3 / 0 |
| B1 | `mean_cell471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426113 | -2 / 3 / 0 |
| B1 | `invert_cell471` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426143 | -2 / 3 / 0 |
| B1 | `cells_c471` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426108 | -3 / 5 / 1 |
| B1 | `fixed472` | 1016 / 1009 / 887 | 34 / 13 / 9 | 0.426111 | -3 / 4 / 0 |
| B1 | `reverse472` | 1016 / 1009 / 887 | 34 / 13 / 9 | 0.426110 | -3 / 4 / 0 |
| B1 | `always472` | 1015 / 1008 / 886 | 35 / 13 / 8 | 0.425974 | -2 / 5 / 1 |
| B1 | `ignore472` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426309 | -2 / 3 / 0 |
| B1 | `mean472` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426118 | -2 / 3 / 0 |
| B1 | `null472` | 1015 / 1010 / 887 | 35 / 13 / 9 | 0.426309 | -2 / 3 / 0 |
| B1 | `inverse472` | 1015 / 1009 / 886 | 35 / 13 / 8 | 0.426128 | -2 / 4 / 1 |
| B1 | `carry472` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426110 | -3 / 5 / 1 |
| B1 | `output472` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426115 | -3 / 5 / 1 |
| B1 | `forecast_a472` | 1016 / 1008 / 886 | 34 / 13 / 8 | 0.426116 | -3 / 5 / 1 |
| B1 | `remember_b472` | 1019 / 1017 / 892 | 14 / 5 / 6 | 0.428063 | -4 / -2 / -2 |
| B1 | `walk_b472` | 1017 / 1012 / 885 | 11 / 7 / 1 | 0.429766 | -1 / 3 / 4 |
| B1 | `locked_b472` | 1018 / 1016 / 890 | 4 / 2 / 1 | 0.427696 | -2 / 0 / 0 |
| B1 | `equal_b472` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428204 | -1 / 0 / 0 |
| B1 | `opposite_b472` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428321 | -2 / -1 / -1 |
| B1 | `scrub_b472` | 1017 / 1016 / 890 | 4 / 2 / 1 | 0.428403 | -2 / 0 / 0 |
| B1 | `uniform_b472` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.427463 | -2 / -1 / -1 |
| B1 | `out_b472` | 1018 / 1016 / 890 | 4 / 2 / 1 | 0.427839 | -2 / 0 / 0 |
| B1 | `phase_b472` | 1018 / 1016 / 890 | 4 / 2 / 1 | 0.427879 | -2 / 0 / 0 |
| B1 | `fixed_c472` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428204 | -1 / 0 / 0 |
| B1 | `reverse_c472` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428227 | -1 / 0 / 0 |
| B1 | `remember_c472` | 1019 / 1017 / 892 | 14 / 5 / 6 | 0.428063 | -4 / -2 / -2 |
| B1 | `walk_c472` | 1017 / 1012 / 885 | 11 / 7 / 1 | 0.429766 | -1 / 3 / 4 |
| B1 | `scrub_c472` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428273 | -2 / -1 / -1 |
| B1 | `uniform_c472` | 1018 / 1015 / 889 | 5 / 3 / 1 | 0.427710 | -2 / 1 / 1 |
| B1 | `terminal_c472` | 1019 / 1015 / 889 | 9 / 5 / 3 | 0.428158 | -3 / 1 / 1 |
| B1 | `out_c472` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.427920 | -2 / -1 / -1 |
| B1 | `merge472` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fixed_a473` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428204 | -1 / 0 / 0 |
| B1 | `reverse_a473` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428227 | -1 / 0 / 0 |
| B1 | `remember_a473` | 1019 / 1017 / 892 | 14 / 5 / 6 | 0.428059 | -4 / -2 / -2 |
| B1 | `walk_a473` | 1017 / 1012 / 885 | 11 / 7 / 1 | 0.429766 | -1 / 3 / 4 |
| B1 | `static_a473` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428273 | -2 / -1 / -1 |
| B1 | `terminal_a473` | 1019 / 1015 / 889 | 9 / 5 / 3 | 0.428157 | -3 / 1 / 1 |
| B1 | `output_a473` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.427918 | -2 / -1 / -1 |
| B1 | `conditional473` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `frozen_b473` | 1008 / 1011 / 879 | 59 / 21 / 9 | 0.437936 | 4 / 0 / 7 |
| B1 | `reverse_b473` | 1008 / 1013 / 881 | 59 / 20 / 10 | 0.438159 | 4 / -2 / 5 |
| B1 | `recent_b473` | 1008 / 1011 / 879 | 59 / 21 / 9 | 0.437988 | 4 / 0 / 7 |
| B1 | `permuted_b473` | 1008 / 1007 / 876 | 64 / 28 / 13 | 0.437663 | 2 / 4 / 7 |
| B1 | `static_b473` | 1008 / 1011 / 879 | 52 / 20 / 8 | 0.435185 | 5 / 1 / 8 |
| B1 | `output_b473` | 1008 / 1011 / 879 | 59 / 21 / 9 | 0.437973 | 4 / 0 / 7 |
| B1 | `edge473` | 1007 / 1011 / 878 | 60 / 22 / 9 | 0.437755 | 5 / 0 / 8 |
| B1 | `frozen_c473` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `negative_c473` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428206 | -2 / -1 / -1 |
| B1 | `last_c473` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428267 | -1 / 0 / 0 |
| B1 | `scramble_c473` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428329 | -1 / 0 / 0 |
| B1 | `swap_c473` | 1016 / 1015 / 889 | 3 / 2 / 0 | 0.428327 | -1 / 1 / 1 |
| B1 | `mean_c473` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428252 | -1 / 0 / 0 |
| B1 | `output_c473` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428233 | -1 / 0 / 0 |
| B1 | `shared_c473` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428207 | -1 / 0 / 0 |
| B1 | `transfer473` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428274 | -1 / 0 / 0 |
| B1 | `zero_a474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `reverse_a474` | 1017 / 1015 / 889 | 10 / 4 / 2 | 0.429356 | -2 / 1 / 1 |
| B1 | `no_check_a474` | 1017 / 1016 / 890 | 6 / 3 / 2 | 0.428848 | -1 / 0 / 0 |
| B1 | `erase_a474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `start_a474` | 1016 / 1016 / 890 | 6 / 3 / 2 | 0.427014 | -1 / -1 / -1 |
| B1 | `static_a474` | 1017 / 1017 / 891 | 5 / 2 / 2 | 0.427300 | -1 / -1 / -1 |
| B1 | `output_a474` | 1017 / 1016 / 890 | 6 / 3 / 2 | 0.428697 | -1 / 0 / 0 |
| B1 | `past474` | 1017 / 1016 / 890 | 6 / 3 / 2 | 0.428748 | -1 / 0 / 0 |
| B1 | `zero_b474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `reverse_b474` | 1018 / 1016 / 891 | 5 / 1 / 1 | 0.427305 | -2 / 0 / -1 |
| B1 | `no_check_b474` | 1017 / 1016 / 890 | 4 / 2 / 1 | 0.429238 | -1 / 0 / 0 |
| B1 | `erase_b474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `start_b474` | 1018 / 1016 / 890 | 7 / 2 / 1 | 0.431895 | -2 / 0 / 0 |
| B1 | `unlimited_b474` | 1018 / 1015 / 889 | 10 / 4 / 2 | 0.431855 | -3 / 0 / 1 |
| B1 | `output_b474` | 1017 / 1016 / 890 | 4 / 2 / 1 | 0.429230 | -1 / 0 / 0 |
| B1 | `record0_b474` | 1017 / 1016 / 890 | 4 / 2 / 1 | 0.428818 | -1 / 0 / 0 |
| B1 | `record1_b474` | 1017 / 1016 / 890 | 4 / 2 / 1 | 0.429044 | -1 / 0 / 0 |
| B1 | `record2_b474` | 1017 / 1016 / 890 | 4 / 2 / 1 | 0.429066 | -1 / 0 / 0 |
| B1 | `record3_b474` | 1017 / 1016 / 890 | 4 / 2 / 1 | 0.428449 | -1 / 0 / 0 |
| B1 | `single474` | 1017 / 1016 / 890 | 4 / 2 / 1 | 0.429239 | -1 / 0 / 0 |
| B1 | `still_c474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `inverse_c474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `erase_c474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `start_c474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `no_check_c474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `short_c474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `phase_c474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `output_c474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `initial_c474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `shared_c474` | 1018 / 1019 / 892 | 8 / 3 / 4 | 0.427567 | -3 / -3 / -2 |
| B1 | `speed474` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `zero_a475` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `reverse_a475` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428246 | -1 / 0 / 0 |
| B1 | `rotate_a475` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428232 | -1 / 0 / 0 |
| B1 | `cut_a475` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `output_a475` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428287 | -1 / 0 / 0 |
| B1 | `refit_a475` | 1017 / 1015 / 889 | 3 / 2 / 0 | 0.428089 | -1 / 1 / 1 |
| B1 | `one475` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428180 | -1 / 0 / 0 |
| B1 | `zero_b475` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `reverse_b475` | 1016 / 1017 / 891 | 0 / 0 / 0 | 0.428396 | 0 / 0 / 0 |
| B1 | `rotate_b475` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.428339 | -1 / -1 / 0 |
| B1 | `cut_b475` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428162 | -1 / 0 / 0 |
| B1 | `output_b475` | 1017 / 1017 / 891 | 2 / 1 / 1 | 0.428122 | -1 / -1 / -1 |
| B1 | `refit_b475` | 1016 / 1016 / 890 | 1 / 1 / 0 | 0.428191 | 0 / 0 / 0 |
| B1 | `fixed_b475` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428175 | -1 / 0 / 0 |
| B1 | `locked_b475` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428166 | -1 / 0 / 0 |
| B1 | `plane475` | 1017 / 1015 / 889 | 3 / 2 / 0 | 0.428056 | -1 / 1 / 1 |
| B1 | `zero_c475` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `reverse_c475` | 1013 / 1012 / 884 | 9 / 7 / 0 | 0.432246 | 0 / 2 / 3 |
| B1 | `rotate_c475` | 1013 / 1016 / 888 | 7 / 3 / 0 | 0.430162 | 2 / 0 / 2 |
| B1 | `cut_c475` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.427874 | -1 / 0 / 0 |
| B1 | `output_c475` | 1011 / 1014 / 884 | 12 / 8 / 1 | 0.432278 | 1 / 1 / 4 |
| B1 | `refit_c475` | 1012 / 1015 / 885 | 11 / 7 / 1 | 0.431251 | 0 / 1 / 3 |
| B1 | `plain_c475` | 1017 / 1015 / 889 | 3 / 2 / 0 | 0.428860 | -1 / 1 / 1 |
| B1 | `learn_c475` | 1014 / 1016 / 889 | 3 / 2 / 0 | 0.428333 | 1 / 0 / 1 |
| B1 | `euclid_c475` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428117 | -1 / 0 / 0 |
| B1 | `local475` | 1015 / 1017 / 890 | 2 / 1 / 0 | 0.428304 | 0 / -1 / 0 |
| B1 | `skip_a475` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `n_a476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.433713 | 0 / 2 / 2 |
| B1 | `h_a476` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428704 | -1 / 0 / 0 |
| B1 | `uniform_a476` | 1015 / 1015 / 887 | 5 / 4 / 0 | 0.430905 | -1 / 1 / 2 |
| B1 | `nov_a476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.433700 | 0 / 2 / 2 |
| B1 | `non_a476` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428215 | -1 / 0 / 0 |
| B1 | `noh_a476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432853 | 0 / 2 / 2 |
| B1 | `reverse_a476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432457 | 0 / 2 / 2 |
| B1 | `cut_a476` | 1016 / 1015 / 889 | 4 / 2 / 0 | 0.428780 | -1 / 1 / 1 |
| B1 | `late_a476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432538 | 0 / 2 / 2 |
| B1 | `output_a476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432016 | 0 / 2 / 2 |
| B1 | `update_a476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432827 | 0 / 2 / 2 |
| B1 | `refit_a476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432186 | 0 / 2 / 2 |
| B1 | `fork476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432846 | 0 / 2 / 2 |
| B1 | `n_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.433713 | 0 / 2 / 2 |
| B1 | `h_b476` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428704 | -1 / 0 / 0 |
| B1 | `uniform_b476` | 1015 / 1015 / 887 | 5 / 4 / 0 | 0.430905 | -1 / 1 / 2 |
| B1 | `nov_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.433703 | 0 / 2 / 2 |
| B1 | `non_b476` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428214 | -1 / 0 / 0 |
| B1 | `noh_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432927 | 0 / 2 / 2 |
| B1 | `reverse_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.433195 | 0 / 2 / 2 |
| B1 | `cut_b476` | 1016 / 1015 / 889 | 4 / 2 / 0 | 0.428768 | -1 / 1 / 1 |
| B1 | `late_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432620 | 0 / 2 / 2 |
| B1 | `output_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432066 | 0 / 2 / 2 |
| B1 | `update_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432904 | 0 / 2 / 2 |
| B1 | `refit_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432202 | 0 / 2 / 2 |
| B1 | `d_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.433959 | 0 / 2 / 2 |
| B1 | `four_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432083 | 0 / 2 / 2 |
| B1 | `minus_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432958 | 0 / 2 / 2 |
| B1 | `additive_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432941 | 0 / 2 / 2 |
| B1 | `learn_b476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432948 | 0 / 2 / 2 |
| B1 | `quad476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.432920 | 0 / 2 / 2 |
| B1 | `n_c476` | 1013 / 1014 / 886 | 7 / 5 / 0 | 0.433713 | 0 / 2 / 2 |
| B1 | `h_c476` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428704 | -1 / 0 / 0 |
| B1 | `swap_c476` | 1016 / 1016 / 889 | 3 / 2 / 0 | 0.428781 | -1 / 0 / 1 |
| B1 | `noverify_c476` | 1015 / 1016 / 889 | 5 / 3 / 1 | 0.429023 | 0 / -1 / 0 |
| B1 | `noobs_c476` | 1017 / 1014 / 888 | 4 / 3 / 0 | 0.429131 | -1 / 2 / 2 |
| B1 | `reverse_c476` | 1016 / 1016 / 889 | 3 / 2 / 0 | 0.428839 | -1 / 0 / 1 |
| B1 | `cut_c476` | 1017 / 1016 / 890 | 4 / 2 / 1 | 0.428627 | -1 / 0 / 0 |
| B1 | `held_c476` | 1013 / 1014 / 886 | 8 / 6 / 1 | 0.432968 | 1 / 1 / 3 |
| B1 | `raw_c476` | 1014 / 1013 / 886 | 15 / 9 / 4 | 0.431525 | 0 / 1 / 2 |
| B1 | `fitnoverify_c476` | 1015 / 1016 / 889 | 5 / 3 / 1 | 0.429045 | 0 / -1 / 0 |
| B1 | `fitnoobs_c476` | 1017 / 1014 / 888 | 4 / 3 / 0 | 0.429279 | -1 / 2 / 2 |
| B1 | `fitheld_c476` | 1013 / 1014 / 886 | 8 / 6 / 1 | 0.433381 | 1 / 1 / 3 |
| B1 | `fitraw_c476` | 1017 / 1017 / 891 | 11 / 5 / 5 | 0.429895 | -2 / -2 / -2 |
| B1 | `signed476` | 1015 / 1015 / 888 | 6 / 4 / 1 | 0.430062 | 0 / 0 / 1 |
| B1 | `held_a477` | 1011 / 1012 / 883 | 15 / 11 / 3 | 0.437028 | 3 / 1 / 4 |
| B1 | `omit_a477` | 1016 / 1014 / 888 | 7 / 5 / 2 | 0.430655 | -1 / 1 / 1 |
| B1 | `prior_a477` | 1014 / 1013 / 886 | 7 / 6 / 1 | 0.431283 | 1 / 2 / 3 |
| B1 | `only_a477` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.428754 | -1 / -1 / 0 |
| B1 | `roll_a477` | 1015 / 1013 / 886 | 10 / 7 / 2 | 0.431451 | 0 / 1 / 2 |
| B1 | `double_a477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428769 | -1 / 0 / 0 |
| B1 | `reverse_a477` | 1013 / 1014 / 885 | 8 / 6 / 0 | 0.432351 | 0 / 1 / 2 |
| B1 | `cut_a477` | 1018 / 1016 / 890 | 6 / 3 / 2 | 0.428942 | -2 / -1 / -1 |
| B1 | `zero_a477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitheld_a477` | 1015 / 1015 / 888 | 7 / 5 / 2 | 0.433165 | 0 / 0 / 1 |
| B1 | `fitomit_a477` | 1016 / 1015 / 889 | 6 / 4 / 2 | 0.430411 | -1 / 0 / 0 |
| B1 | `fitprior_a477` | 1015 / 1014 / 887 | 4 / 4 / 0 | 0.429776 | 0 / 2 / 2 |
| B1 | `fitonly_a477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428197 | -1 / 0 / 0 |
| B1 | `source477` | 1015 / 1014 / 887 | 9 / 6 / 2 | 0.431464 | 0 / 1 / 2 |
| B1 | `held_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428218 | -1 / 0 / 0 |
| B1 | `free_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428203 | -1 / 0 / 0 |
| B1 | `prior_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428215 | -1 / 0 / 0 |
| B1 | `fixed_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428213 | -1 / 0 / 0 |
| B1 | `roll_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428208 | -1 / 0 / 0 |
| B1 | `mass_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428215 | -1 / 0 / 0 |
| B1 | `reverse_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428222 | -1 / 0 / 0 |
| B1 | `cut_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428219 | -1 / 0 / 0 |
| B1 | `zero_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitheld_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428221 | -1 / 0 / 0 |
| B1 | `fitfree_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428195 | -1 / 0 / 0 |
| B1 | `fitprior_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428215 | -1 / 0 / 0 |
| B1 | `fitfixed_b477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428213 | -1 / 0 / 0 |
| B1 | `bind477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428211 | -1 / 0 / 0 |
| B1 | `held_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428180 | -1 / 0 / 0 |
| B1 | `shared_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428220 | -1 / 0 / 0 |
| B1 | `prior_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428209 | -1 / 0 / 0 |
| B1 | `noverify_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428209 | -1 / 0 / 0 |
| B1 | `both_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428215 | -1 / 0 / 0 |
| B1 | `roll_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428215 | -1 / 0 / 0 |
| B1 | `reverse_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428226 | -1 / 0 / 0 |
| B1 | `cut_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428210 | -1 / 0 / 0 |
| B1 | `zero_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitheld_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428190 | -1 / 0 / 0 |
| B1 | `fitshared_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitprior_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428211 | -1 / 0 / 0 |
| B1 | `fitnoverify_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428213 | -1 / 0 / 0 |
| B1 | `fitboth_c477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `latent477` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428210 | -1 / 0 / 0 |
| B1 | `held_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `open_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `shared_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `last_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `freeze_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `reverse_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `roll_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `noverify_a478` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `zero_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitopen_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitlast_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitshared_a478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `coupled478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `held_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `open_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `shared_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `last_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `freeze_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `reverse_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `roll_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `noverify_b478` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `zero_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitopen_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitlast_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitshared_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `plain_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `scaled_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fixed_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428238 | -1 / 0 / 0 |
| B1 | `fitplain_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitscaled_b478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `contrast478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `held_c478` | 1015 / 1018 / 890 | 5 / 2 / 1 | 0.428714 | 0 / -2 / 0 |
| B1 | `open_c478` | 1015 / 1018 / 890 | 5 / 2 / 1 | 0.428633 | 0 / -2 / 0 |
| B1 | `shared_c478` | 1016 / 1018 / 891 | 3 / 1 / 1 | 0.428575 | 0 / -2 / -1 |
| B1 | `last_c478` | 1017 / 1018 / 891 | 5 / 2 / 2 | 0.428236 | -1 / -2 / -1 |
| B1 | `freeze_c478` | 1016 / 1017 / 890 | 5 / 2 / 1 | 0.428336 | 0 / -1 / 0 |
| B1 | `reverse_c478` | 1017 / 1018 / 891 | 3 / 1 / 1 | 0.427438 | -1 / -2 / -1 |
| B1 | `roll_c478` | 1016 / 1018 / 891 | 6 / 1 / 1 | 0.428064 | -1 / -1 / -1 |
| B1 | `noverify_c478` | 1013 / 1014 / 888 | 27 / 12 / 9 | 0.437643 | 0 / 1 / -1 |
| B1 | `cut_c478` | 1016 / 1016 / 889 | 4 / 2 / 0 | 0.428443 | -1 / 0 / 1 |
| B1 | `zero_c478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitopen_c478` | 1015 / 1018 / 890 | 5 / 2 / 1 | 0.428487 | 0 / -2 / 0 |
| B1 | `fitlast_c478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitshared_c478` | 1017 / 1018 / 891 | 4 / 1 / 1 | 0.428564 | -1 / -2 / -1 |
| B1 | `center_c478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428225 | -1 / 0 / 0 |
| B1 | `tied_c478` | 1016 / 1017 / 890 | 5 / 2 / 1 | 0.429181 | 0 / -1 / 0 |
| B1 | `swap_c478` | 1016 / 1015 / 889 | 3 / 2 / 0 | 0.428719 | -1 / 1 / 1 |
| B1 | `fitcenter_c478` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fittied_c478` | 1016 / 1017 / 890 | 5 / 2 / 1 | 0.429165 | 0 / -1 / 0 |
| B1 | `split478` | 1016 / 1017 / 890 | 5 / 2 / 1 | 0.429205 | 0 / -1 / 0 |
| B1 | `held_a479` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.428173 | -1 / -1 / 0 |
| B1 | `open_a479` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.428170 | -1 / -1 / 0 |
| B1 | `shared_a479` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.427445 | -2 / -1 / -1 |
| B1 | `last_a479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427749 | -2 / -1 / 0 |
| B1 | `freeze_a479` | 1018 / 1017 / 890 | 6 / 3 / 2 | 0.427611 | -3 / -1 / 0 |
| B1 | `reverse_a479` | 1016 / 1016 / 889 | 3 / 2 / 0 | 0.430996 | -1 / 0 / 1 |
| B1 | `roll_a479` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428865 | -1 / 0 / 0 |
| B1 | `noverify_a479` | 1012 / 1013 / 886 | 24 / 11 / 6 | 0.436230 | 1 / 2 / 0 |
| B1 | `cut_a479` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428177 | -1 / 0 / 0 |
| B1 | `zero_a479` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_a479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427528 | -2 / -1 / 0 |
| B1 | `wide_a479` | 1017 / 1016 / 887 | 12 / 7 / 3 | 0.429326 | -2 / 0 / 3 |
| B1 | `trust_a479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427518 | -2 / -1 / 0 |
| B1 | `fitopen_a479` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.428163 | -1 / -1 / 0 |
| B1 | `fitlast_a479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427757 | -2 / -1 / 0 |
| B1 | `fitshared_a479` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.427311 | -2 / -1 / -1 |
| B1 | `fitwide_a479` | 1017 / 1018 / 891 | 6 / 2 / 2 | 0.428439 | -2 / -2 / -1 |
| B1 | `fittrust_a479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427514 | -2 / -1 / 0 |
| B1 | `motion479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427505 | -2 / -1 / 0 |
| B1 | `held_b479` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427991 | -1 / -1 / 0 |
| B1 | `open_b479` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427991 | -1 / -1 / 0 |
| B1 | `shared_b479` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.427316 | -2 / -1 / -1 |
| B1 | `last_b479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427675 | -2 / -1 / 0 |
| B1 | `freeze_b479` | 1018 / 1017 / 890 | 6 / 3 / 2 | 0.427530 | -3 / -1 / 0 |
| B1 | `reverse_b479` | 1017 / 1017 / 891 | 3 / 1 / 1 | 0.430776 | -1 / -1 / -1 |
| B1 | `roll_b479` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428259 | -1 / 0 / 0 |
| B1 | `noverify_b479` | 1012 / 1013 / 886 | 24 / 11 / 6 | 0.436200 | 1 / 2 / 0 |
| B1 | `cut_b479` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428177 | -1 / 0 / 0 |
| B1 | `zero_b479` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_b479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427495 | -2 / -1 / 0 |
| B1 | `wide_b479` | 1017 / 1016 / 887 | 12 / 7 / 3 | 0.428565 | -2 / 0 / 3 |
| B1 | `trust_b479` | 1018 / 1017 / 890 | 7 / 3 / 2 | 0.427360 | -2 / -1 / 0 |
| B1 | `fitopen_b479` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427885 | -1 / -1 / 0 |
| B1 | `fitlast_b479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427757 | -2 / -1 / 0 |
| B1 | `fitshared_b479` | 1018 / 1018 / 891 | 5 / 2 / 2 | 0.427105 | -2 / -2 / -1 |
| B1 | `fitwide_b479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427412 | -2 / -1 / 0 |
| B1 | `fittrust_b479` | 1018 / 1017 / 890 | 7 / 3 / 2 | 0.427357 | -2 / -1 / 0 |
| B1 | `bare_b479` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427656 | -1 / -1 / 0 |
| B1 | `duration_b479` | 1017 / 1016 / 889 | 6 / 3 / 1 | 0.427351 | -2 / 0 / 1 |
| B1 | `fitbare_b479` | 1017 / 1016 / 889 | 6 / 3 / 1 | 0.427385 | -2 / 0 / 1 |
| B1 | `fitduration_b479` | 1017 / 1016 / 889 | 6 / 3 / 1 | 0.427352 | -2 / 0 / 1 |
| B1 | `compact479` | 1017 / 1016 / 889 | 6 / 3 / 1 | 0.427352 | -2 / 0 / 1 |
| B1 | `held_c479` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427969 | -1 / -1 / 0 |
| B1 | `open_c479` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427968 | -1 / -1 / 0 |
| B1 | `shared_c479` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.427315 | -2 / -1 / -1 |
| B1 | `last_c479` | 1017 / 1018 / 891 | 4 / 1 / 1 | 0.427675 | -2 / -2 / -1 |
| B1 | `freeze_c479` | 1019 / 1017 / 891 | 5 / 2 / 2 | 0.427145 | -3 / -1 / -1 |
| B1 | `reverse_c479` | 1017 / 1017 / 891 | 3 / 1 / 1 | 0.430789 | -1 / -1 / -1 |
| B1 | `roll_c479` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.427896 | -1 / 0 / 0 |
| B1 | `noverify_c479` | 1012 / 1013 / 886 | 24 / 11 / 6 | 0.436205 | 1 / 2 / 0 |
| B1 | `cut_c479` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428175 | -1 / 0 / 0 |
| B1 | `zero_c479` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_c479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427483 | -2 / -1 / 0 |
| B1 | `wide_c479` | 1018 / 1017 / 889 | 10 / 5 / 3 | 0.428230 | -2 / -1 / 1 |
| B1 | `trust_c479` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427320 | -2 / -2 / -1 |
| B1 | `fitopen_c479` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427883 | -1 / -1 / 0 |
| B1 | `fitlast_c479` | 1017 / 1018 / 891 | 4 / 1 / 1 | 0.427763 | -2 / -2 / -1 |
| B1 | `fitshared_c479` | 1018 / 1018 / 891 | 5 / 2 / 2 | 0.427112 | -2 / -2 / -1 |
| B1 | `fitwide_c479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427343 | -2 / -1 / 0 |
| B1 | `fittrust_c479` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427318 | -2 / -2 / -1 |
| B1 | `source_c479` | 1018 / 1017 / 890 | 7 / 3 / 2 | 0.427340 | -2 / -1 / 0 |
| B1 | `unlink_c479` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.427349 | -2 / -1 / -1 |
| B1 | `prior_c479` | 1017 / 1017 / 890 | 5 / 2 / 1 | 0.427360 | -2 / -1 / 0 |
| B1 | `fitunlink_c479` | 1018 / 1017 / 890 | 6 / 3 / 2 | 0.427266 | -2 / -1 / 0 |
| B1 | `fitprior_c479` | 1017 / 1018 / 891 | 4 / 1 / 1 | 0.427456 | -2 / -2 / -1 |
| B1 | `arrival479` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427313 | -2 / -2 / -1 |
| B1 | `held_a480` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427938 | -1 / -1 / 0 |
| B1 | `open_a480` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427946 | -1 / -1 / 0 |
| B1 | `half_a480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `swap_a480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `recent_a480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `own_a480` | 1017 / 1017 / 889 | 8 / 4 / 2 | 0.427311 | -2 / -1 / 1 |
| B1 | `shared_a480` | 1019 / 1018 / 892 | 4 / 1 / 2 | 0.427152 | -3 / -2 / -2 |
| B1 | `last_a480` | 1017 / 1018 / 891 | 4 / 1 / 1 | 0.427697 | -2 / -2 / -1 |
| B1 | `freeze_a480` | 1018 / 1017 / 890 | 6 / 3 / 2 | 0.427322 | -3 / -1 / 0 |
| B1 | `reverse_a480` | 1017 / 1017 / 891 | 3 / 1 / 1 | 0.431352 | -1 / -1 / -1 |
| B1 | `roll_a480` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428181 | -2 / -1 / -1 |
| B1 | `noverify_a480` | 1012 / 1012 / 885 | 25 / 12 / 6 | 0.435956 | 1 / 2 / 0 |
| B1 | `cut_a480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428176 | -1 / 0 / 0 |
| B1 | `zero_a480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_a480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427377 | -2 / -2 / -1 |
| B1 | `fitopen_a480` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427916 | -1 / -1 / 0 |
| B1 | `fithalf_a480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `fitswap_a480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427222 | -2 / -2 / -1 |
| B1 | `fitrecent_a480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `sharing480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `held_b480` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427938 | -1 / -1 / 0 |
| B1 | `open_b480` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427947 | -1 / -1 / 0 |
| B1 | `half_b480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `swap_b480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `recent_b480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `own_b480` | 1017 / 1017 / 889 | 8 / 4 / 2 | 0.427311 | -2 / -1 / 1 |
| B1 | `shared_b480` | 1019 / 1018 / 892 | 4 / 1 / 2 | 0.427152 | -3 / -2 / -2 |
| B1 | `last_b480` | 1017 / 1018 / 891 | 4 / 1 / 1 | 0.427697 | -2 / -2 / -1 |
| B1 | `freeze_b480` | 1018 / 1017 / 890 | 6 / 3 / 2 | 0.427322 | -3 / -1 / 0 |
| B1 | `reverse_b480` | 1017 / 1017 / 891 | 3 / 1 / 1 | 0.431355 | -1 / -1 / -1 |
| B1 | `roll_b480` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428181 | -2 / -1 / -1 |
| B1 | `noverify_b480` | 1012 / 1012 / 885 | 25 / 12 / 6 | 0.435957 | 1 / 2 / 0 |
| B1 | `cut_b480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428176 | -1 / 0 / 0 |
| B1 | `zero_b480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_b480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427377 | -2 / -2 / -1 |
| B1 | `fitopen_b480` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427916 | -1 / -1 / 0 |
| B1 | `fithalf_b480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `fitswap_b480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `fitrecent_b480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `pool_b480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `rotate_b480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `separate480` | 1018 / 1018 / 891 | 6 / 2 / 2 | 0.427221 | -2 / -2 / -1 |
| B1 | `held_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `open_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `half_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `swap_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `recent_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `own_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428218 | -1 / 0 / 0 |
| B1 | `shared_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428215 | -1 / 0 / 0 |
| B1 | `last_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `freeze_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428217 | -1 / 0 / 0 |
| B1 | `reverse_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `roll_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `noverify_c480` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `zero_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitopen_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428204 | -1 / 0 / 0 |
| B1 | `fithalf_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitswap_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitrecent_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitneutral_c480` | 1017 / 1018 / 891 | 4 / 1 / 1 | 0.427616 | -2 / -2 / -1 |
| B1 | `aligned_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428218 | -1 / 0 / 0 |
| B1 | `neutral_c480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428217 | -1 / 0 / 0 |
| B1 | `opposed480` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `held_a481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428194 | -1 / 0 / 0 |
| B1 | `open_a481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428194 | -1 / 0 / 0 |
| B1 | `static_a481` | 1016 / 1016 / 891 | 4 / 2 / 2 | 0.431709 | -1 / -1 / -2 |
| B1 | `blind_a481` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428152 | -1 / 0 / 0 |
| B1 | `flip_a481` | 1017 / 1015 / 889 | 3 / 2 / 0 | 0.428431 | -1 / 1 / 1 |
| B1 | `reverse_a481` | 1017 / 1015 / 889 | 3 / 2 / 0 | 0.428448 | -1 / 1 / 1 |
| B1 | `roll_a481` | 1017 / 1018 / 892 | 6 / 2 / 3 | 0.427690 | -2 / -1 / -1 |
| B1 | `noverify_a481` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_a481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428209 | -1 / 0 / 0 |
| B1 | `zero_a481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_a481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428154 | -1 / 0 / 0 |
| B1 | `skipfirst_a481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428151 | -1 / 0 / 0 |
| B1 | `pulse_a481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428198 | -1 / 0 / 0 |
| B1 | `fitopen_a481` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428188 | -1 / 0 / 0 |
| B1 | `fitstatic_a481` | 1017 / 1018 / 892 | 2 / 0 / 1 | 0.427707 | -1 / -1 / -1 |
| B1 | `fitblind_a481` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428152 | -1 / 0 / 0 |
| B1 | `provenance481` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428150 | -1 / 0 / 0 |
| B1 | `held_b481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428178 | -1 / 0 / 0 |
| B1 | `open_b481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428178 | -1 / 0 / 0 |
| B1 | `static_b481` | 1014 / 1015 / 888 | 9 / 5 / 2 | 0.432153 | 0 / 0 / 1 |
| B1 | `blind_b481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428100 | -1 / 0 / 0 |
| B1 | `flip_b481` | 1017 / 1016 / 890 | 3 / 2 / 1 | 0.428457 | -1 / 0 / 0 |
| B1 | `reverse_b481` | 1017 / 1015 / 889 | 3 / 2 / 0 | 0.428493 | -1 / 1 / 1 |
| B1 | `roll_b481` | 1017 / 1017 / 891 | 7 / 3 / 3 | 0.427887 | -2 / -1 / -1 |
| B1 | `noverify_b481` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_b481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428198 | -1 / 0 / 0 |
| B1 | `zero_b481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_b481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428119 | -1 / 0 / 0 |
| B1 | `skipfirst_b481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428115 | -1 / 0 / 0 |
| B1 | `pulse_b481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428182 | -1 / 0 / 0 |
| B1 | `fitopen_b481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428167 | -1 / 0 / 0 |
| B1 | `fitstatic_b481` | 1017 / 1017 / 891 | 3 / 1 / 1 | 0.428092 | -1 / -1 / -1 |
| B1 | `fitblind_b481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428092 | -1 / 0 / 0 |
| B1 | `detail481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428097 | -1 / 0 / 0 |
| B1 | `held_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428157 | -1 / 0 / 0 |
| B1 | `open_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428157 | -1 / 0 / 0 |
| B1 | `static_c481` | 1014 / 1015 / 888 | 9 / 5 / 2 | 0.432492 | -1 / 1 / 1 |
| B1 | `blind_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428091 | -1 / 0 / 0 |
| B1 | `flip_c481` | 1017 / 1016 / 890 | 3 / 2 / 1 | 0.428662 | -1 / 0 / 0 |
| B1 | `reverse_c481` | 1017 / 1016 / 890 | 3 / 2 / 1 | 0.428716 | -1 / 0 / 0 |
| B1 | `roll_c481` | 1017 / 1019 / 892 | 7 / 2 / 3 | 0.427991 | -2 / -2 / -1 |
| B1 | `noverify_c481` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428176 | -1 / 0 / 0 |
| B1 | `zero_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428125 | -1 / 0 / 0 |
| B1 | `skipfirst_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428123 | -1 / 0 / 0 |
| B1 | `pulse_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428159 | -1 / 0 / 0 |
| B1 | `nodir_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428092 | -1 / 0 / 0 |
| B1 | `fitopen_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428167 | -1 / 0 / 0 |
| B1 | `fitstatic_c481` | 1017 / 1017 / 890 | 4 / 2 / 1 | 0.428451 | -2 / -1 / 0 |
| B1 | `fitblind_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428093 | -1 / 0 / 0 |
| B1 | `fitnodir_c481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428094 | -1 / 0 / 0 |
| B1 | `selective481` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428101 | -1 / 0 / 0 |
| B1 | `held_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428180 | -1 / 0 / 0 |
| B1 | `open_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428175 | -1 / 0 / 0 |
| B1 | `static_a482` | 1015 / 1017 / 890 | 6 / 3 / 2 | 0.432640 | -1 / -1 / 0 |
| B1 | `blind_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428098 | -1 / 0 / 0 |
| B1 | `flip_a482` | 1017 / 1016 / 890 | 3 / 2 / 1 | 0.428734 | -1 / 0 / 0 |
| B1 | `reverse_a482` | 1017 / 1016 / 890 | 3 / 2 / 1 | 0.428721 | -1 / 0 / 0 |
| B1 | `roll_a482` | 1017 / 1020 / 893 | 6 / 1 / 3 | 0.427035 | -2 / -3 / -2 |
| B1 | `noverify_a482` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428170 | -1 / 0 / 0 |
| B1 | `zero_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428149 | -1 / 0 / 0 |
| B1 | `skipfirst_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428165 | -1 / 0 / 0 |
| B1 | `pulse_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428164 | -1 / 0 / 0 |
| B1 | `nodir_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428097 | -1 / 0 / 0 |
| B1 | `plain_a482` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428076 | -1 / 0 / 0 |
| B1 | `common_a482` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428063 | -1 / 0 / 0 |
| B1 | `against_a482` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428087 | -1 / 0 / 0 |
| B1 | `offset_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428290 | -1 / 0 / 0 |
| B1 | `fitopen_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428168 | -1 / 0 / 0 |
| B1 | `fitstatic_a482` | 1016 / 1018 / 890 | 5 / 2 / 1 | 0.429839 | -1 / -2 / 0 |
| B1 | `fitblind_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428099 | -1 / 0 / 0 |
| B1 | `fitnodir_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428100 | -1 / 0 / 0 |
| B1 | `fitcommon_a482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428096 | -1 / 0 / 0 |
| B1 | `spread482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428155 | -1 / 0 / 0 |
| B1 | `held_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428158 | -1 / 0 / 0 |
| B1 | `open_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428141 | -1 / 0 / 0 |
| B1 | `static_b482` | 1016 / 1019 / 893 | 3 / 0 / 2 | 0.428439 | -1 / -2 / -2 |
| B1 | `blind_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428102 | -1 / 0 / 0 |
| B1 | `flip_b482` | 1017 / 1015 / 889 | 3 / 2 / 0 | 0.428394 | -1 / 1 / 1 |
| B1 | `reverse_b482` | 1017 / 1017 / 891 | 2 / 1 / 1 | 0.428601 | -1 / -1 / -1 |
| B1 | `roll_b482` | 1018 / 1018 / 892 | 6 / 2 / 3 | 0.428549 | -2 / -2 / -2 |
| B1 | `noverify_b482` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428200 | -1 / 0 / 0 |
| B1 | `zero_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428186 | -1 / 0 / 0 |
| B1 | `skipfirst_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428115 | -1 / 0 / 0 |
| B1 | `pulse_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428199 | -1 / 0 / 0 |
| B1 | `nodir_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428101 | -1 / 0 / 0 |
| B1 | `plain_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428089 | -1 / 0 / 0 |
| B1 | `common_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428078 | -1 / 0 / 0 |
| B1 | `against_b482` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428209 | -1 / 0 / 0 |
| B1 | `offset_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428204 | -1 / 0 / 0 |
| B1 | `opposite_b482` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428247 | -1 / 0 / 0 |
| B1 | `rawrank_b482` | 1017 / 1017 / 891 | 2 / 1 / 1 | 0.428094 | -1 / -1 / -1 |
| B1 | `fitopen_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428152 | -1 / 0 / 0 |
| B1 | `fitstatic_b482` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427659 | -1 / -1 / 0 |
| B1 | `fitblind_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428099 | -1 / 0 / 0 |
| B1 | `fitnodir_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428100 | -1 / 0 / 0 |
| B1 | `fitcommon_b482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428095 | -1 / 0 / 0 |
| B1 | `fitrawrank_b482` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428111 | -1 / 0 / 0 |
| B1 | `ranking482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428153 | -1 / 0 / 0 |
| B1 | `held_c482` | 1016 / 1016 / 890 | 1 / 1 / 0 | 0.428717 | 0 / 0 / 0 |
| B1 | `open_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428766 | -1 / 0 / 0 |
| B1 | `static_c482` | 1016 / 1019 / 893 | 3 / 0 / 2 | 0.429351 | -1 / -2 / -2 |
| B1 | `blind_c482` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428114 | -1 / 0 / 0 |
| B1 | `flip_c482` | 1015 / 1016 / 889 | 3 / 2 / 0 | 0.427965 | 0 / 0 / 1 |
| B1 | `reverse_c482` | 1015 / 1017 / 890 | 7 / 3 / 2 | 0.428624 | -1 / -1 / 0 |
| B1 | `roll_c482` | 1018 / 1015 / 889 | 9 / 5 / 3 | 0.429485 | -2 / 1 / 1 |
| B1 | `noverify_c482` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428447 | -1 / 0 / 0 |
| B1 | `zero_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_c482` | 1016 / 1016 / 890 | 1 / 1 / 0 | 0.428158 | 0 / 0 / 0 |
| B1 | `skipfirst_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428094 | -1 / 0 / 0 |
| B1 | `pulse_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428739 | -1 / 0 / 0 |
| B1 | `nodir_c482` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428118 | -1 / 0 / 0 |
| B1 | `plain_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428090 | -1 / 0 / 0 |
| B1 | `common_c482` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428049 | -1 / 0 / 0 |
| B1 | `against_c482` | 1015 / 1018 / 891 | 6 / 2 / 2 | 0.429155 | -1 / -1 / -1 |
| B1 | `offset_c482` | 1015 / 1017 / 890 | 2 / 1 / 0 | 0.428210 | 0 / -1 / 0 |
| B1 | `opposite_c482` | 1014 / 1017 / 890 | 5 / 2 / 1 | 0.429238 | 0 / 0 / 0 |
| B1 | `rawrank_c482` | 1016 / 1016 / 890 | 1 / 1 / 0 | 0.428595 | 0 / 0 / 0 |
| B1 | `pooled_c482` | 1016 / 1016 / 890 | 1 / 1 / 0 | 0.428731 | 0 / 0 / 0 |
| B1 | `unit_c482` | 1014 / 1011 / 885 | 13 / 9 / 3 | 0.437811 | -1 / 1 / 2 |
| B1 | `centered_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428142 | -1 / 0 / 0 |
| B1 | `fitopen_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428535 | -1 / 0 / 0 |
| B1 | `fitstatic_c482` | 1015 / 1018 / 891 | 1 / 0 / 0 | 0.427594 | 0 / -1 / 0 |
| B1 | `fitblind_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428099 | -1 / 0 / 0 |
| B1 | `fitnodir_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428100 | -1 / 0 / 0 |
| B1 | `fitcommon_c482` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428095 | -1 / 0 / 0 |
| B1 | `fitrawrank_c482` | 1016 / 1016 / 890 | 1 / 1 / 0 | 0.428381 | 0 / 0 / 0 |
| B1 | `fitpooled_c482` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427514 | -1 / -1 / 0 |
| B1 | `fitunit_c482` | 1017 / 1017 / 891 | 6 / 2 / 2 | 0.425645 | -2 / -1 / -1 |
| B1 | `absolute482` | 1016 / 1016 / 890 | 1 / 1 / 0 | 0.428662 | 0 / 0 / 0 |
| B1 | `held_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428199 | -1 / 0 / 0 |
| B1 | `open_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428201 | -1 / 0 / 0 |
| B1 | `static_a483` | 1017 / 1014 / 888 | 4 / 3 / 0 | 0.428910 | -1 / 2 / 2 |
| B1 | `blind_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428207 | -1 / 0 / 0 |
| B1 | `flip_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428249 | -1 / 0 / 0 |
| B1 | `reverse_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428249 | -1 / 0 / 0 |
| B1 | `roll_a483` | 1016 / 1018 / 891 | 2 / 0 / 0 | 0.428045 | -1 / -1 / 0 |
| B1 | `noverify_a483` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428209 | -1 / 0 / 0 |
| B1 | `zero_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428202 | -1 / 0 / 0 |
| B1 | `skipfirst_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428194 | -1 / 0 / 0 |
| B1 | `pulse_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428208 | -1 / 0 / 0 |
| B1 | `nodir_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428207 | -1 / 0 / 0 |
| B1 | `plain_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428210 | -1 / 0 / 0 |
| B1 | `opposite_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428238 | -1 / 0 / 0 |
| B1 | `scoreonly_a483` | 1017 / 1017 / 891 | 6 / 2 / 2 | 0.425997 | -2 / -1 / -1 |
| B1 | `tagonly_a483` | 1017 / 1015 / 889 | 3 / 2 / 0 | 0.428328 | -1 / 1 / 1 |
| B1 | `tagcenter_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428200 | -1 / 0 / 0 |
| B1 | `scorecenter_a483` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427868 | -1 / -1 / 0 |
| B1 | `raw_a483` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427882 | -1 / -1 / 0 |
| B1 | `independent_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `constant_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fitopen_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428204 | -1 / 0 / 0 |
| B1 | `fitscoreonly_a483` | 1016 / 1017 / 891 | 4 / 1 / 1 | 0.426220 | -1 / -1 / -1 |
| B1 | `fittagcenter_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428155 | -1 / 0 / 0 |
| B1 | `fitscorecenter_a483` | 1016 / 1017 / 890 | 3 / 1 / 0 | 0.427945 | -1 / -1 / 0 |
| B1 | `fitnodir_a483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428199 | -1 / 0 / 0 |
| B1 | `interaction483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428185 | -1 / 0 / 0 |
| B1 | `held_b483` | 1017 / 1016 / 889 | 4 / 2 / 0 | 0.428629 | -1 / 0 / 1 |
| B1 | `open_b483` | 1017 / 1017 / 890 | 3 / 1 / 0 | 0.428593 | -1 / -1 / 0 |
| B1 | `static_b483` | 1015 / 1016 / 889 | 6 / 2 / 0 | 0.427326 | -1 / 0 / 1 |
| B1 | `blind_b483` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428234 | -1 / 0 / 0 |
| B1 | `flip_b483` | 1018 / 1016 / 890 | 4 / 2 / 1 | 0.428109 | -2 / 0 / 0 |
| B1 | `reverse_b483` | 1018 / 1016 / 890 | 4 / 2 / 1 | 0.428109 | -2 / 0 / 0 |
| B1 | `roll_b483` | 1018 / 1017 / 892 | 4 / 1 / 2 | 0.427215 | -2 / -1 / -2 |
| B1 | `noverify_b483` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_b483` | 1017 / 1017 / 890 | 3 / 1 / 0 | 0.428307 | -1 / -1 / 0 |
| B1 | `zero_b483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_b483` | 1017 / 1018 / 892 | 1 / 0 / 1 | 0.428663 | -1 / -1 / -1 |
| B1 | `skipfirst_b483` | 1016 / 1017 / 891 | 0 / 0 / 0 | 0.429169 | 0 / 0 / 0 |
| B1 | `pulse_b483` | 1017 / 1018 / 891 | 2 / 0 / 0 | 0.428228 | -1 / -1 / 0 |
| B1 | `nodir_b483` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428192 | -1 / 0 / 0 |
| B1 | `plain_b483` | 1017 / 1018 / 891 | 2 / 0 / 0 | 0.428657 | -1 / -1 / 0 |
| B1 | `opposite_b483` | 1018 / 1016 / 890 | 4 / 2 / 1 | 0.428092 | -2 / 0 / 0 |
| B1 | `scoreonly_b483` | 1001 / 1015 / 877 | 31 / 18 / 4 | 0.437621 | 11 / -1 / 10 |
| B1 | `tagonly_b483` | 1008 / 1007 / 877 | 18 / 15 / 1 | 0.443694 | 5 / 4 / 8 |
| B1 | `tagcenter_b483` | 1016 / 1017 / 890 | 2 / 1 / 0 | 0.428931 | 0 / -1 / 0 |
| B1 | `scorecenter_b483` | 1010 / 1018 / 884 | 23 / 11 / 4 | 0.434108 | 3 / -3 / 4 |
| B1 | `raw_b483` | 1012 / 1019 / 887 | 20 / 8 / 4 | 0.432820 | 1 / -4 / 1 |
| B1 | `independent_b483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `constant_b483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fixed_b483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428248 | -1 / 0 / 0 |
| B1 | `minority_b483` | 1016 / 1014 / 888 | 5 / 4 / 1 | 0.436728 | -1 / 1 / 1 |
| B1 | `fitopen_b483` | 1017 / 1017 / 890 | 3 / 1 / 0 | 0.428604 | -1 / -1 / 0 |
| B1 | `fitscoreonly_b483` | 1017 / 1017 / 891 | 7 / 3 / 3 | 0.428804 | -2 / -1 / -1 |
| B1 | `fittagcenter_b483` | 1017 / 1018 / 891 | 2 / 0 / 0 | 0.428916 | -1 / -1 / 0 |
| B1 | `fitscorecenter_b483` | 1017 / 1018 / 892 | 5 / 1 / 2 | 0.426966 | -2 / -2 / -2 |
| B1 | `fitnodir_b483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428169 | -1 / 0 / 0 |
| B1 | `normalized483` | 1017 / 1017 / 890 | 3 / 1 / 0 | 0.429163 | -1 / -1 / 0 |
| B1 | `held_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428219 | -1 / 0 / 0 |
| B1 | `open_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428219 | -1 / 0 / 0 |
| B1 | `static_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428197 | -1 / 0 / 0 |
| B1 | `blind_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428215 | -1 / 0 / 0 |
| B1 | `flip_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428210 | -1 / 0 / 0 |
| B1 | `reverse_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428211 | -1 / 0 / 0 |
| B1 | `roll_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428208 | -1 / 0 / 0 |
| B1 | `noverify_c483` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428218 | -1 / 0 / 0 |
| B1 | `zero_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428220 | -1 / 0 / 0 |
| B1 | `skipfirst_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428220 | -1 / 0 / 0 |
| B1 | `pulse_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428219 | -1 / 0 / 0 |
| B1 | `nodir_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `plain_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428219 | -1 / 0 / 0 |
| B1 | `opposite_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428211 | -1 / 0 / 0 |
| B1 | `scoreonly_c483` | 1017 / 1015 / 889 | 3 / 2 / 0 | 0.428251 | -1 / 1 / 1 |
| B1 | `tagonly_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428234 | -1 / 0 / 0 |
| B1 | `tagcenter_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428217 | -1 / 0 / 0 |
| B1 | `scorecenter_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428243 | -1 / 0 / 0 |
| B1 | `raw_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428233 | -1 / 0 / 0 |
| B1 | `independent_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `constant_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fixed_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428256 | -1 / 0 / 0 |
| B1 | `minority_c483` | 1016 / 1014 / 888 | 5 / 4 / 1 | 0.436728 | -1 / 1 / 1 |
| B1 | `always_c483` | 1017 / 1019 / 892 | 2 / 0 / 1 | 0.429141 | -1 / -2 / -1 |
| B1 | `invertgate_c483` | 1017 / 1019 / 892 | 2 / 0 / 1 | 0.429126 | -1 / -2 / -1 |
| B1 | `flatgate_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428243 | -1 / 0 / 0 |
| B1 | `nohistory_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428222 | -1 / 0 / 0 |
| B1 | `fitopen_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428256 | -1 / 0 / 0 |
| B1 | `fitscoreonly_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `fittagcenter_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428053 | -1 / 0 / 0 |
| B1 | `fitscorecenter_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428218 | -1 / 0 / 0 |
| B1 | `fitnodir_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428179 | -1 / 0 / 0 |
| B1 | `fitflatgate_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428227 | -1 / 0 / 0 |
| B1 | `fitnohistory_c483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428222 | -1 / 0 / 0 |
| B1 | `gated483` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428222 | -1 / 0 / 0 |
| B1 | `held_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428156 | -2 / -1 / -1 |
| B1 | `open_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428170 | -2 / -1 / -1 |
| B1 | `static_a484` | 1018 / 1013 / 888 | 5 / 3 / 0 | 0.430418 | -2 / 3 / 2 |
| B1 | `blind_a484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428112 | -1 / 0 / 0 |
| B1 | `flip_a484` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428393 | -1 / 0 / 0 |
| B1 | `reverse_a484` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428393 | -1 / 0 / 0 |
| B1 | `roll_a484` | 1016 / 1019 / 893 | 3 / 0 / 2 | 0.427540 | -1 / -2 / -2 |
| B1 | `noverify_a484` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_a484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `zero_a484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_a484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428202 | -1 / 0 / 0 |
| B1 | `skipfirst_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428185 | -2 / -1 / -1 |
| B1 | `pulse_a484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428217 | -1 / 0 / 0 |
| B1 | `nodir_a484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428155 | -1 / 0 / 0 |
| B1 | `plain_a484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428200 | -1 / 0 / 0 |
| B1 | `opposite_a484` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428280 | -1 / 0 / 0 |
| B1 | `firstflip_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428185 | -2 / -1 / -1 |
| B1 | `alternate_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428187 | -2 / -1 / -1 |
| B1 | `between_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428076 | -2 / -1 / -1 |
| B1 | `global_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428078 | -2 / -1 / -1 |
| B1 | `firstscore_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428203 | -2 / -1 / -1 |
| B1 | `firsttag_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428192 | -2 / -1 / -1 |
| B1 | `firstplain_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428185 | -2 / -1 / -1 |
| B1 | `skipread_a484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428202 | -1 / 0 / 0 |
| B1 | `fitopen_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428192 | -2 / -1 / -1 |
| B1 | `fitbetween_a484` | 1016 / 1017 / 890 | 2 / 1 / 0 | 0.429151 | 0 / -1 / 0 |
| B1 | `fitfirstscore_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428202 | -2 / -1 / -1 |
| B1 | `fitfirsttag_a484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428182 | -2 / -1 / -1 |
| B1 | `fitnodir_a484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428176 | -1 / 0 / 0 |
| B1 | `within484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428185 | -2 / -1 / -1 |
| B1 | `held_b484` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428539 | -1 / 0 / 0 |
| B1 | `open_b484` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428491 | -1 / 0 / 0 |
| B1 | `static_b484` | 1016 / 1017 / 890 | 5 / 2 / 1 | 0.427536 | -1 / -1 / 0 |
| B1 | `blind_b484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428375 | -1 / 0 / 0 |
| B1 | `flip_b484` | 1018 / 1016 / 890 | 4 / 2 / 1 | 0.428068 | -2 / 0 / 0 |
| B1 | `reverse_b484` | 1018 / 1016 / 890 | 4 / 2 / 1 | 0.428068 | -2 / 0 / 0 |
| B1 | `roll_b484` | 1018 / 1018 / 892 | 3 / 1 / 2 | 0.428470 | -2 / -2 / -2 |
| B1 | `noverify_b484` | 1012 / 1014 / 887 | 23 / 10 / 6 | 0.436929 | 1 / 2 / 0 |
| B1 | `cut_b484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `zero_b484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428216 | -1 / 0 / 0 |
| B1 | `pastonly_b484` | 1017 / 1017 / 891 | 2 / 1 / 1 | 0.428758 | -1 / -1 / -1 |
| B1 | `skipfirst_b484` | 1016 / 1017 / 891 | 0 / 0 / 0 | 0.429173 | 0 / 0 / 0 |
| B1 | `pulse_b484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428160 | -1 / 0 / 0 |
| B1 | `nodir_b484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428455 | -1 / 0 / 0 |
| B1 | `plain_b484` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428757 | -1 / 0 / 0 |
| B1 | `opposite_b484` | 1018 / 1016 / 890 | 4 / 2 / 1 | 0.428203 | -2 / 0 / 0 |
| B1 | `firstflip_b484` | 1017 / 1018 / 892 | 1 / 0 / 1 | 0.429225 | -1 / -1 / -1 |
| B1 | `alternate_b484` | 1017 / 1018 / 892 | 1 / 0 / 1 | 0.429118 | -1 / -1 / -1 |
| B1 | `between_b484` | 1018 / 1020 / 893 | 3 / 0 / 2 | 0.429238 | -2 / -3 / -2 |
| B1 | `global_b484` | 1017 / 1019 / 892 | 2 / 0 / 1 | 0.428998 | -1 / -2 / -1 |
| B1 | `firstscore_b484` | 1016 / 1017 / 891 | 0 / 0 / 0 | 0.429382 | 0 / 0 / 0 |
| B1 | `firsttag_b484` | 1016 / 1016 / 889 | 4 / 3 / 1 | 0.429379 | -1 / 0 / 0 |
| B1 | `firstplain_b484` | 1016 / 1017 / 891 | 0 / 0 / 0 | 0.429168 | 0 / 0 / 0 |
| B1 | `skipread_b484` | 1017 / 1017 / 891 | 2 / 1 / 1 | 0.428821 | -1 / -1 / -1 |
| B1 | `pairwise_b484` | 1016 / 1017 / 891 | 0 / 0 / 0 | 0.429176 | 0 / 0 / 0 |
| B1 | `wire_b484` | 1016 / 1017 / 891 | 0 / 0 / 0 | 0.429176 | 0 / 0 / 0 |
| B1 | `bit_b484` | 1016 / 1017 / 891 | 0 / 0 / 0 | 0.429127 | 0 / 0 / 0 |
| B1 | `fitopen_b484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428192 | -2 / -1 / -1 |
| B1 | `fitbetween_b484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428081 | -1 / 0 / 0 |
| B1 | `fitfirstscore_b484` | 1017 / 1017 / 891 | 1 / 0 / 0 | 0.428599 | -1 / 0 / 0 |
| B1 | `fitfirsttag_b484` | 1016 / 1016 / 889 | 4 / 3 / 1 | 0.429410 | -1 / 0 / 0 |
| B1 | `fitnodir_b484` | 1017 / 1016 / 890 | 2 / 1 / 0 | 0.428176 | -1 / 0 / 0 |
| B1 | `fitpairwise_b484` | 1018 / 1017 / 891 | 3 / 1 / 1 | 0.428185 | -2 / -1 / -1 |
| B1 | `switch_check` | 1016 / 1017 / 891 | 0 / 0 / 0 | 0.429127 | 0 / 0 / 0 |
| B1 | `repair_switch` | 1013 / 1016 / 888 | 13 / 6 / 3 | 0.427588 | 1 / 0 / 1 |
| B2 | `switch` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450268 | 0 / 0 / 0 |
| B2 | `adjust` | 988 / 994 / 874 | 30 / 8 / 14 | 0.447428 | -4 / -5 / -7 |
| B2 | `single_gate` | 988 / 995 / 873 | 32 / 8 / 13 | 0.447351 | -5 / -6 / -6 |
| B2 | `adapter` | 982 / 985 / 860 | 76 / 30 / 22 | 0.458199 | 0 / -1 / 2 |
| B2 | `neutral` | 987 / 989 / 869 | 22 / 8 / 9 | 0.447237 | -3 / -1 / -2 |
| B2 | `output_gate` | 986 / 990 / 869 | 23 / 8 / 9 | 0.447159 | -2 / -1 / -2 |
| B2 | `full_neutral` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447216 | -3 / -1 / -1 |
| B2 | `full_gate` | 988 / 989 / 869 | 24 / 9 / 10 | 0.447165 | -4 / -1 / -2 |
| B2 | `disabled` | 987 / 989 / 869 | 22 / 8 / 9 | 0.447237 | -3 / -1 / -2 |
| B2 | `split_gate` | 987 / 990 / 869 | 23 / 8 / 9 | 0.447185 | -3 / -2 / -2 |
| B2 | `mixture_neutral` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447238 | -3 / -1 / -1 |
| B2 | `mixture_gate` | 987 / 990 / 869 | 25 / 9 / 10 | 0.447209 | -3 / -1 / -2 |
| B2 | `product_neutral` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447238 | -3 / -1 / -1 |
| B2 | `from_product` | 988 / 989 / 869 | 24 / 9 / 10 | 0.447209 | -4 / -1 / -2 |
| B2 | `moment` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447236 | -3 / -1 / -1 |
| B2 | `once` | 987 / 989 / 869 | 22 / 8 / 9 | 0.447247 | -3 / -1 / -2 |
| B2 | `pre_trust` | 987 / 990 / 869 | 23 / 8 / 9 | 0.447186 | -3 / -2 / -2 |
| B2 | `local` | 989 / 993 / 872 | 25 / 8 / 12 | 0.447573 | -5 / -5 / -5 |
| B2 | `common` | 987 / 989 / 869 | 22 / 8 / 9 | 0.447247 | -3 / -1 / -2 |
| B2 | `reverse_trust` | 987 / 990 / 870 | 23 / 8 / 10 | 0.447369 | -3 / -2 / -3 |
| B2 | `swap_trust` | 987 / 991 / 870 | 24 / 8 / 10 | 0.447044 | -3 / -2 / -3 |
| B2 | `single_given` | 988 / 993 / 872 | 29 / 8 / 12 | 0.447302 | -4 / -4 / -5 |
| B2 | `full_given` | 988 / 988 / 869 | 25 / 9 / 10 | 0.447167 | -4 / 0 / -2 |
| B2 | `single_common` | 988 / 994 / 874 | 30 / 8 / 14 | 0.447442 | -4 / -5 / -7 |
| B2 | `split_common` | 987 / 989 / 869 | 22 / 8 / 9 | 0.447247 | -3 / -1 / -2 |
| B2 | `full_common` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447234 | -3 / -1 / -1 |
| B2 | `gained` | 989 / 991 / 871 | 24 / 8 / 11 | 0.446811 | -5 / -3 / -4 |
| B2 | `online` | 990 / 993 / 873 | 24 / 7 / 12 | 0.446895 | -6 / -5 / -6 |
| B2 | `low_common` | 989 / 993 / 872 | 25 / 8 / 12 | 0.446878 | -5 / -5 / -5 |
| B2 | `centered` | 989 / 993 / 872 | 25 / 8 / 12 | 0.446876 | -5 / -5 / -5 |
| B2 | `ordered` | 989 / 993 / 872 | 25 / 8 / 12 | 0.446861 | -5 / -5 / -5 |
| B2 | `residual` | 989 / 993 / 872 | 25 / 8 / 12 | 0.446880 | -5 / -5 / -5 |
| B2 | `before_fixed` | 991 / 994 / 874 | 30 / 9 / 15 | 0.449367 | -7 / -7 / -8 |
| B2 | `before_soft` | 992 / 994 / 875 | 29 / 8 / 15 | 0.447888 | -8 / -7 / -9 |
| B2 | `before_choice` | 991 / 992 / 874 | 27 / 8 / 14 | 0.447067 | -7 / -5 / -8 |
| B2 | `past_median` | 991 / 995 / 875 | 31 / 9 / 16 | 0.449487 | -7 / -8 / -9 |
| B2 | `past_quantile` | 990 / 993 / 873 | 29 / 9 / 14 | 0.449489 | -6 / -6 / -7 |
| B2 | `past_choice` | 992 / 993 / 875 | 28 / 8 / 15 | 0.447148 | -8 / -5 / -8 |
| B2 | `output_d` | 986 / 990 / 869 | 23 / 8 / 9 | 0.447160 | -2 / -1 / -2 |
| B2 | `constant` | 986 / 987 / 867 | 22 / 9 / 8 | 0.447316 | -2 / 1 / 0 |
| B2 | `single_constant` | 985 / 993 / 871 | 29 / 8 / 11 | 0.447544 | -2 / -5 / -4 |
| B2 | `scaled` | 987 / 989 / 869 | 22 / 8 / 9 | 0.447243 | -3 / -1 / -2 |
| B2 | `single_scaled` | 988 / 994 / 874 | 30 / 8 / 14 | 0.447435 | -4 / -5 / -7 |
| B2 | `shadow` | 987 / 990 / 869 | 23 / 8 / 9 | 0.447190 | -3 / -2 / -2 |
| B2 | `single_shadow` | 987 / 994 / 872 | 31 / 8 / 12 | 0.447356 | -4 / -6 / -5 |
| B2 | `immediate` | 986 / 991 / 869 | 24 / 8 / 9 | 0.447196 | -2 / -2 / -2 |
| B2 | `single_immediate` | 988 / 995 / 873 | 32 / 8 / 13 | 0.447357 | -5 / -6 / -6 |
| B2 | `recent` | 986 / 991 / 869 | 24 / 8 / 9 | 0.447181 | -2 / -2 / -2 |
| B2 | `priority` | 986 / 991 / 869 | 24 / 8 / 9 | 0.447196 | -2 / -2 / -2 |
| B2 | `single_priority` | 988 / 995 / 873 | 32 / 8 / 13 | 0.447357 | -5 / -6 / -6 |
| B2 | `older` | 988 / 991 / 870 | 24 / 8 / 10 | 0.447120 | -4 / -3 / -3 |
| B2 | `single_older` | 989 / 994 / 873 | 31 / 8 / 13 | 0.447301 | -6 / -5 / -6 |
| B2 | `mean_lag` | 987 / 990 / 869 | 23 / 8 / 9 | 0.447190 | -3 / -2 / -2 |
| B2 | `single_mean_lag` | 988 / 995 / 873 | 32 / 8 / 13 | 0.447353 | -5 / -6 / -6 |
| B2 | `hold_lag` | 987 / 990 / 869 | 23 / 8 / 9 | 0.447189 | -3 / -2 / -2 |
| B2 | `single_hold_lag` | 988 / 995 / 873 | 32 / 8 / 13 | 0.447366 | -5 / -6 / -6 |
| B2 | `independent_lag` | 987 / 990 / 869 | 23 / 8 / 9 | 0.447190 | -3 / -2 / -2 |
| B2 | `single_independent_lag` | 988 / 995 / 873 | 32 / 8 / 13 | 0.447353 | -5 / -6 / -6 |
| B2 | `updated` | 987 / 990 / 869 | 23 / 8 / 9 | 0.447187 | -3 / -2 / -2 |
| B2 | `instant` | 988 / 990 / 870 | 23 / 8 / 10 | 0.447167 | -4 / -2 / -3 |
| B2 | `locked` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447233 | -3 / -1 / -1 |
| B2 | `rho_only` | 987 / 989 / 869 | 22 / 8 / 9 | 0.447237 | -3 / -1 / -2 |
| B2 | `first_only` | 987 / 989 / 869 | 22 / 8 / 9 | 0.447209 | -3 / -1 / -2 |
| B2 | `no_first` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447260 | -3 / -1 / -1 |
| B2 | `inverse` | 988 / 989 / 869 | 22 / 8 / 9 | 0.447258 | -4 / 0 / -3 |
| B2 | `mixed_start` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447259 | -3 / -1 / -1 |
| B2 | `signed466` | 987 / 989 / 869 | 22 / 8 / 9 | 0.447203 | -3 / -1 / -2 |
| B2 | `free466` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447205 | -3 / 0 / -1 |
| B2 | `trust466` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447194 | -3 / 0 / -1 |
| B2 | `unweighted` | 988 / 989 / 869 | 24 / 9 / 10 | 0.447247 | -4 / -1 / -2 |
| B2 | `current` | 988 / 989 / 869 | 24 / 9 / 10 | 0.447247 | -4 / -1 / -2 |
| B2 | `expected` | 988 / 989 / 869 | 24 / 9 / 10 | 0.447254 | -4 / -1 / -2 |
| B2 | `transfer` | 988 / 989 / 869 | 24 / 9 / 10 | 0.447246 | -4 / -1 / -2 |
| B2 | `orthogonal` | 988 / 989 / 869 | 24 / 9 / 10 | 0.447246 | -4 / -1 / -2 |
| B2 | `restricted` | 988 / 989 / 869 | 24 / 9 / 10 | 0.447246 | -4 / -1 / -2 |
| B2 | `robust` | 988 / 989 / 869 | 24 / 9 / 10 | 0.447246 | -4 / -1 / -2 |
| B2 | `parallel` | 988 / 989 / 869 | 24 / 9 / 10 | 0.447247 | -4 / -1 / -2 |
| B2 | `restore_b` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447228 | -3 / -1 / -1 |
| B2 | `common_b` | 987 / 991 / 870 | 24 / 8 / 10 | 0.447232 | -3 / -2 / -3 |
| B2 | `triplet` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447233 | -3 / -1 / -1 |
| B2 | `early_state` | 986 / 993 / 871 | 28 / 8 / 11 | 0.447238 | -2 / -4 / -4 |
| B2 | `early_weight` | 987 / 988 / 868 | 23 / 9 / 9 | 0.447231 | -3 / -1 / -1 |
| B2 | `early_alone` | 986 / 995 / 873 | 28 / 7 / 12 | 0.447222 | -2 / -5 / -6 |
| B2 | `early_opposite` | 986 / 993 / 871 | 26 / 7 / 10 | 0.447219 | -2 / -4 / -5 |
| B2 | `early_swap` | 981 / 989 / 867 | 32 / 10 / 9 | 0.447202 | 2 / -2 / -1 |
| B2 | `early_project` | 988 / 992 / 872 | 29 / 8 / 12 | 0.447373 | -4 / -3 / -5 |
| B2 | `early_once` | 983 / 990 / 868 | 29 / 9 / 9 | 0.447244 | 0 / -2 / -1 |
| B2 | `early_exact` | 988 / 994 / 874 | 30 / 8 / 14 | 0.447428 | -4 / -5 / -7 |
| B2 | `early_exact_head` | 988 / 994 / 874 | 30 / 8 / 14 | 0.447409 | -4 / -5 / -7 |
| B2 | `always468` | 988 / 992 / 872 | 29 / 8 / 12 | 0.447370 | -4 / -3 / -5 |
| B2 | `recent468` | 985 / 994 / 871 | 27 / 8 / 11 | 0.446995 | -1 / -5 / -4 |
| B2 | `opposite468` | 989 / 991 / 872 | 30 / 8 / 12 | 0.447392 | -5 / -2 / -5 |
| B2 | `score468` | 981 / 992 / 868 | 25 / 8 / 8 | 0.447142 | 1 / -4 / -1 |
| B2 | `half468` | 986 / 993 / 871 | 28 / 8 / 11 | 0.447237 | -2 / -4 / -4 |
| B2 | `anti468` | 986 / 993 / 871 | 28 / 8 / 11 | 0.447238 | -2 / -4 / -4 |
| B2 | `early` | 986 / 993 / 871 | 28 / 8 / 11 | 0.447237 | -2 / -4 / -4 |
| B2 | `stage_full` | 993 / 1002 / 879 | 40 / 9 / 20 | 0.453584 | -9 / -14 / -12 |
| B2 | `stage_first` | 988 / 996 / 873 | 32 / 8 / 13 | 0.453248 | -6 / -9 / -7 |
| B2 | `stage_drop` | 990 / 993 / 873 | 30 / 8 / 13 | 0.453201 | -7 / -6 / -7 |
| B2 | `stage_inverse` | 986 / 992 / 871 | 38 / 9 / 12 | 0.453247 | -2 / -3 / -4 |
| B2 | `stage_wire` | 991 / 1002 / 878 | 40 / 9 / 19 | 0.453510 | -7 / -13 / -11 |
| B2 | `phase112` | 991 / 994 / 873 | 25 / 6 / 11 | 0.454229 | -7 / -6 / -7 |
| B2 | `phase_a469` | 991 / 1003 / 878 | 40 / 9 / 19 | 0.453503 | -7 / -14 / -11 |
| B2 | `fold469` | 991 / 1002 / 878 | 40 / 9 / 19 | 0.453475 | -7 / -13 / -11 |
| B2 | `fold_first469` | 988 / 996 / 873 | 32 / 8 / 13 | 0.453197 | -6 / -9 / -7 |
| B2 | `fold_drop469` | 990 / 993 / 873 | 30 / 8 / 13 | 0.453175 | -7 / -6 / -7 |
| B2 | `fold_inverse469` | 986 / 993 / 871 | 38 / 9 / 12 | 0.453288 | -3 / -4 / -4 |
| B2 | `answer_mean469` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453727 | -8 / -7 / -8 |
| B2 | `answer_odds469` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453745 | -8 / -7 / -7 |
| B2 | `static469` | 993 / 993 / 873 | 27 / 7 / 12 | 0.453730 | -9 / -6 / -7 |
| B2 | `anti469` | 993 / 993 / 873 | 27 / 7 / 12 | 0.453720 | -9 / -6 / -7 |
| B2 | `remove469` | 991 / 992 / 872 | 27 / 7 / 11 | 0.453710 | -8 / -5 / -6 |
| B2 | `reflect469` | 989 / 992 / 871 | 24 / 7 / 10 | 0.453653 | -6 / -4 / -5 |
| B2 | `adaptive_full469` | 993 / 993 / 873 | 27 / 7 / 12 | 0.453750 | -9 / -6 / -7 |
| B2 | `stage` | 993 / 993 / 873 | 27 / 7 / 12 | 0.453744 | -9 / -6 / -7 |
| B2 | `switch_drop` | 992 / 992 / 872 | 26 / 7 / 11 | 0.453696 | -8 / -5 / -6 |
| B2 | `switch_inverse` | 988 / 991 / 870 | 25 / 8 / 10 | 0.453658 | -5 / -3 / -4 |
| B2 | `switch_erase` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453731 | -8 / -7 / -7 |
| B2 | `switch_alternate` | 989 / 993 / 871 | 25 / 7 / 10 | 0.453777 | -6 / -5 / -5 |
| B2 | `persist_a470` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453743 | -8 / -7 / -7 |
| B2 | `full_a470` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453751 | -8 / -7 / -7 |
| B2 | `revisit_b470` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453761 | -8 / -7 / -7 |
| B2 | `reset_half470` | 991 / 992 / 872 | 27 / 7 / 11 | 0.453708 | -8 / -5 / -6 |
| B2 | `remove_b470` | 992 / 991 / 872 | 25 / 7 / 11 | 0.453645 | -8 / -4 / -6 |
| B2 | `reflect_b470` | 989 / 991 / 871 | 27 / 8 / 11 | 0.453619 | -5 / -3 / -5 |
| B2 | `compact_b470` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453762 | -8 / -7 / -7 |
| B2 | `full_b470` | 992 / 994 / 873 | 30 / 8 / 13 | 0.453787 | -8 / -6 / -7 |
| B2 | `pooled_c470` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453741 | -8 / -7 / -7 |
| B2 | `reverse_c470` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453725 | -8 / -7 / -8 |
| B2 | `flat_c470` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453738 | -8 / -7 / -8 |
| B2 | `retain_c470` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453727 | -8 / -7 / -7 |
| B2 | `remove_c470` | 992 / 991 / 872 | 25 / 7 / 11 | 0.453660 | -8 / -4 / -6 |
| B2 | `reflect_c470` | 989 / 992 / 871 | 26 / 8 / 11 | 0.453601 | -5 / -4 / -5 |
| B2 | `ordered470` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453731 | -8 / -7 / -7 |
| B2 | `dense470` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453718 | -8 / -7 / -8 |
| B2 | `retain471` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453734 | -8 / -7 / -8 |
| B2 | `remove471` | 992 / 991 / 872 | 25 / 7 / 11 | 0.453667 | -8 / -4 / -6 |
| B2 | `reflect471` | 989 / 992 / 871 | 26 / 8 / 11 | 0.453606 | -5 / -4 / -5 |
| B2 | `reverse471` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453738 | -8 / -7 / -8 |
| B2 | `evidence471` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453738 | -8 / -7 / -8 |
| B2 | `dense_a471` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453725 | -8 / -7 / -8 |
| B2 | `flat_b471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453727 | -8 / -7 / -7 |
| B2 | `opposite_b471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453727 | -8 / -7 / -7 |
| B2 | `null_b471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453716 | -8 / -7 / -7 |
| B2 | `null_flat471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453716 | -8 / -7 / -7 |
| B2 | `mean_b471` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453750 | -8 / -7 / -8 |
| B2 | `mean_flat471` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453750 | -8 / -7 / -8 |
| B2 | `invert_b471` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453761 | -8 / -7 / -8 |
| B2 | `own_b471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453726 | -8 / -7 / -7 |
| B2 | `own_flat471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453727 | -8 / -7 / -7 |
| B2 | `own_null471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453716 | -8 / -7 / -7 |
| B2 | `own_null_flat471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453716 | -8 / -7 / -7 |
| B2 | `common_b471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453727 | -8 / -7 / -7 |
| B2 | `reverse_cell471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453728 | -8 / -7 / -7 |
| B2 | `all_cell471` | 993 / 995 / 874 | 31 / 8 / 14 | 0.453728 | -9 / -7 / -7 |
| B2 | `none_cell471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453740 | -8 / -7 / -7 |
| B2 | `null_cell471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453716 | -8 / -7 / -7 |
| B2 | `mean_cell471` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453750 | -8 / -7 / -8 |
| B2 | `invert_cell471` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453768 | -8 / -7 / -8 |
| B2 | `cells_c471` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453726 | -8 / -7 / -7 |
| B2 | `fixed472` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453761 | -8 / -7 / -8 |
| B2 | `reverse472` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453762 | -8 / -7 / -8 |
| B2 | `always472` | 993 / 994 / 873 | 30 / 8 / 13 | 0.453729 | -9 / -7 / -7 |
| B2 | `ignore472` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453716 | -8 / -7 / -7 |
| B2 | `mean472` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453751 | -8 / -7 / -8 |
| B2 | `null472` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453716 | -8 / -7 / -7 |
| B2 | `inverse472` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453777 | -8 / -7 / -8 |
| B2 | `carry472` | 992 / 996 / 874 | 30 / 7 / 13 | 0.453727 | -8 / -8 / -8 |
| B2 | `output472` | 992 / 994 / 873 | 28 / 7 / 12 | 0.453711 | -8 / -7 / -7 |
| B2 | `forecast_a472` | 992 / 995 / 874 | 29 / 7 / 13 | 0.453763 | -8 / -7 / -8 |
| B2 | `remember_b472` | 988 / 994 / 871 | 26 / 8 / 11 | 0.455249 | -6 / -5 / -6 |
| B2 | `walk_b472` | 985 / 990 / 868 | 11 / 5 / 5 | 0.448054 | -2 / -1 / -2 |
| B2 | `locked_b472` | 992 / 996 / 876 | 15 / 2 / 10 | 0.450183 | -8 / -6 / -8 |
| B2 | `equal_b472` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449796 | -2 / -2 / -1 |
| B2 | `opposite_b472` | 987 / 992 / 870 | 4 / 1 / 3 | 0.450101 | -3 / -2 / -3 |
| B2 | `scrub_b472` | 988 / 992 / 870 | 5 / 1 / 3 | 0.449484 | -4 / -2 / -3 |
| B2 | `uniform_b472` | 991 / 996 / 875 | 14 / 2 / 9 | 0.449182 | -7 / -6 / -7 |
| B2 | `out_b472` | 992 / 996 / 876 | 15 / 2 / 10 | 0.450284 | -8 / -6 / -8 |
| B2 | `phase_b472` | 991 / 995 / 874 | 13 / 2 / 8 | 0.450100 | -7 / -5 / -6 |
| B2 | `fixed_c472` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449796 | -2 / -2 / -1 |
| B2 | `reverse_c472` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449845 | -2 / -2 / -1 |
| B2 | `remember_c472` | 988 / 994 / 871 | 26 / 8 / 11 | 0.455249 | -6 / -5 / -6 |
| B2 | `walk_c472` | 985 / 990 / 868 | 11 / 5 / 5 | 0.448054 | -2 / -1 / -2 |
| B2 | `scrub_c472` | 987 / 992 / 870 | 4 / 1 / 3 | 0.449981 | -3 / -2 / -3 |
| B2 | `uniform_c472` | 987 / 991 / 870 | 10 / 4 / 6 | 0.445261 | -3 / -2 / -3 |
| B2 | `terminal_c472` | 988 / 996 / 873 | 19 / 4 / 9 | 0.451048 | -5 / -7 / -7 |
| B2 | `out_c472` | 992 / 996 / 876 | 15 / 2 / 10 | 0.450385 | -8 / -6 / -8 |
| B2 | `merge472` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449750 | -2 / -2 / -1 |
| B2 | `fixed_a473` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449793 | -2 / -2 / -1 |
| B2 | `reverse_a473` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449842 | -2 / -2 / -1 |
| B2 | `remember_a473` | 988 / 994 / 871 | 26 / 8 / 11 | 0.455201 | -6 / -5 / -6 |
| B2 | `walk_a473` | 985 / 990 / 868 | 11 / 5 / 5 | 0.448054 | -2 / -1 / -2 |
| B2 | `static_a473` | 987 / 992 / 870 | 4 / 1 / 3 | 0.449981 | -3 / -2 / -3 |
| B2 | `terminal_a473` | 988 / 996 / 873 | 19 / 4 / 9 | 0.451045 | -5 / -7 / -7 |
| B2 | `output_a473` | 992 / 996 / 876 | 15 / 2 / 10 | 0.450361 | -8 / -6 / -8 |
| B2 | `conditional473` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `frozen_b473` | 992 / 1000 / 875 | 45 / 9 / 16 | 0.449736 | -9 / -12 / -9 |
| B2 | `reverse_b473` | 984 / 990 / 864 | 54 / 19 / 15 | 0.456179 | -6 / -5 / -3 |
| B2 | `recent_b473` | 992 / 1000 / 875 | 45 / 9 / 16 | 0.449942 | -9 / -12 / -9 |
| B2 | `permuted_b473` | 988 / 1001 / 873 | 38 / 9 / 14 | 0.449259 | -6 / -12 / -8 |
| B2 | `static_b473` | 982 / 993 / 863 | 40 / 14 / 9 | 0.454174 | 0 / -6 / 2 |
| B2 | `output_b473` | 992 / 1000 / 875 | 45 / 9 / 16 | 0.450134 | -9 / -12 / -9 |
| B2 | `edge473` | 991 / 998 / 875 | 41 / 9 / 16 | 0.450785 | -8 / -10 / -9 |
| B2 | `frozen_c473` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `negative_c473` | 987 / 992 / 869 | 5 / 2 / 3 | 0.449444 | -3 / -2 / -2 |
| B2 | `last_c473` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449835 | -2 / -2 / -1 |
| B2 | `scramble_c473` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449501 | -2 / -2 / -1 |
| B2 | `swap_c473` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449907 | -2 / -3 / -1 |
| B2 | `mean_c473` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449878 | -2 / -2 / -1 |
| B2 | `output_c473` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449731 | -2 / -2 / -1 |
| B2 | `shared_c473` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449883 | -2 / -2 / -1 |
| B2 | `transfer473` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449986 | -2 / -3 / -1 |
| B2 | `zero_a474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `reverse_a474` | 987 / 990 / 867 | 19 / 7 / 6 | 0.449892 | -4 / -2 / -1 |
| B2 | `no_check_a474` | 988 / 995 / 871 | 16 / 4 / 7 | 0.451604 | -4 / -6 / -4 |
| B2 | `erase_a474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `start_a474` | 984 / 994 / 868 | 13 / 4 / 4 | 0.450616 | 0 / -5 / -1 |
| B2 | `static_a474` | 985 / 992 / 868 | 11 / 4 / 4 | 0.451016 | -1 / -3 / -1 |
| B2 | `output_a474` | 987 / 994 / 870 | 15 / 4 / 6 | 0.451385 | -3 / -5 / -3 |
| B2 | `past474` | 988 / 995 / 871 | 16 / 4 / 7 | 0.451474 | -4 / -6 / -4 |
| B2 | `zero_b474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `reverse_b474` | 987 / 989 / 869 | 11 / 4 / 5 | 0.451665 | -3 / 0 / -2 |
| B2 | `no_check_b474` | 986 / 994 / 871 | 9 / 3 / 6 | 0.449751 | -2 / -5 / -4 |
| B2 | `erase_b474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `start_b474` | 984 / 992 / 867 | 23 / 9 / 8 | 0.453357 | -2 / -5 / -2 |
| B2 | `unlimited_b474` | 988 / 996 / 872 | 25 / 8 / 12 | 0.453307 | -6 / -8 / -6 |
| B2 | `output_b474` | 986 / 994 / 871 | 9 / 3 / 6 | 0.449726 | -2 / -5 / -4 |
| B2 | `record0_b474` | 985 / 991 / 868 | 8 / 4 / 4 | 0.449019 | -1 / -2 / -1 |
| B2 | `record1_b474` | 985 / 989 / 867 | 6 / 3 / 2 | 0.449644 | -1 / 0 / 0 |
| B2 | `record2_b474` | 986 / 993 / 870 | 8 / 3 / 5 | 0.448275 | -2 / -4 / -3 |
| B2 | `record3_b474` | 986 / 994 / 871 | 11 / 4 / 7 | 0.448526 | -2 / -5 / -4 |
| B2 | `single474` | 986 / 994 / 871 | 9 / 3 / 6 | 0.449787 | -2 / -5 / -4 |
| B2 | `still_c474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `inverse_c474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `erase_c474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `start_c474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `no_check_c474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `short_c474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `phase_c474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `output_c474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `initial_c474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `shared_c474` | 989 / 993 / 871 | 6 / 1 / 4 | 0.448646 | -4 / -3 / -3 |
| B2 | `speed474` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_a475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `reverse_a475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `rotate_a475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `cut_a475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `output_a475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `refit_a475` | 984 / 992 / 867 | 7 / 3 / 2 | 0.450322 | 0 / -3 / 0 |
| B2 | `one475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_b475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `reverse_b475` | 985 / 993 / 867 | 7 / 3 / 2 | 0.449894 | -1 / -4 / 0 |
| B2 | `rotate_b475` | 985 / 991 / 867 | 7 / 3 / 2 | 0.450310 | -1 / -3 / 0 |
| B2 | `cut_b475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449664 | -2 / -2 / -1 |
| B2 | `output_b475` | 986 / 990 / 868 | 4 / 1 / 1 | 0.449878 | -1 / -1 / -1 |
| B2 | `refit_b475` | 987 / 991 / 869 | 5 / 1 / 2 | 0.449549 | -2 / -2 / -2 |
| B2 | `fixed_b475` | 986 / 990 / 868 | 5 / 2 / 2 | 0.449764 | -2 / -2 / -1 |
| B2 | `locked_b475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449701 | -2 / -2 / -1 |
| B2 | `plane475` | 986 / 990 / 868 | 4 / 1 / 1 | 0.449685 | -1 / -1 / -1 |
| B2 | `zero_c475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `reverse_c475` | 986 / 990 / 868 | 5 / 2 / 2 | 0.449740 | -2 / -1 / -1 |
| B2 | `rotate_c475` | 986 / 989 / 868 | 5 / 2 / 2 | 0.449850 | -2 / 0 / -1 |
| B2 | `cut_c475` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449646 | -2 / -2 / -1 |
| B2 | `output_c475` | 985 / 994 / 869 | 8 / 2 / 3 | 0.449721 | -1 / -5 / -2 |
| B2 | `refit_c475` | 984 / 995 / 870 | 10 / 2 / 4 | 0.449832 | 0 / -5 / -3 |
| B2 | `plain_c475` | 984 / 993 / 869 | 7 / 1 / 2 | 0.449420 | 0 / -4 / -2 |
| B2 | `learn_c475` | 986 / 991 / 869 | 6 / 2 / 3 | 0.449928 | -2 / -2 / -2 |
| B2 | `euclid_c475` | 985 / 991 / 868 | 7 / 2 / 2 | 0.449673 | -1 / -3 / -1 |
| B2 | `local475` | 986 / 992 / 869 | 7 / 2 / 3 | 0.449810 | -2 / -3 / -2 |
| B2 | `skip_a475` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `n_a476` | 983 / 994 / 868 | 13 / 4 / 4 | 0.450910 | 1 / -5 / -1 |
| B2 | `h_a476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451644 | -1 / -1 / 0 |
| B2 | `uniform_a476` | 985 / 992 / 868 | 6 / 3 / 3 | 0.450324 | -2 / -3 / -2 |
| B2 | `nov_a476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451690 | -1 / -1 / 0 |
| B2 | `non_a476` | 984 / 991 / 867 | 7 / 4 / 3 | 0.451312 | -1 / -2 / -1 |
| B2 | `noh_a476` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449749 | -2 / -2 / -1 |
| B2 | `reverse_a476` | 986 / 992 / 869 | 7 / 3 / 4 | 0.451002 | -3 / -3 / -3 |
| B2 | `cut_a476` | 985 / 992 / 868 | 6 / 3 / 3 | 0.450557 | -2 / -3 / -2 |
| B2 | `late_a476` | 984 / 991 / 867 | 7 / 4 / 3 | 0.451287 | -1 / -2 / -1 |
| B2 | `output_a476` | 984 / 991 / 867 | 7 / 4 / 3 | 0.451264 | -1 / -2 / -1 |
| B2 | `update_a476` | 984 / 991 / 867 | 7 / 4 / 3 | 0.451310 | -1 / -2 / -1 |
| B2 | `refit_a476` | 984 / 991 / 867 | 7 / 4 / 3 | 0.451129 | -1 / -2 / -1 |
| B2 | `fork476` | 984 / 991 / 867 | 7 / 4 / 3 | 0.451316 | -1 / -2 / -1 |
| B2 | `n_b476` | 983 / 994 / 868 | 13 / 4 / 4 | 0.450910 | 1 / -5 / -1 |
| B2 | `h_b476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451644 | -1 / -1 / 0 |
| B2 | `uniform_b476` | 985 / 992 / 868 | 6 / 3 / 3 | 0.450324 | -2 / -3 / -2 |
| B2 | `nov_b476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451643 | -1 / -1 / 0 |
| B2 | `non_b476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451372 | -1 / -1 / 0 |
| B2 | `noh_b476` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449743 | -2 / -2 / -1 |
| B2 | `reverse_b476` | 985 / 991 / 867 | 9 / 5 / 4 | 0.451247 | -2 / -2 / -1 |
| B2 | `cut_b476` | 985 / 992 / 868 | 6 / 3 / 3 | 0.450577 | -2 / -3 / -2 |
| B2 | `late_b476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451345 | -1 / -1 / 0 |
| B2 | `output_b476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451325 | -1 / -1 / 0 |
| B2 | `update_b476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451365 | -1 / -1 / 0 |
| B2 | `refit_b476` | 984 / 991 / 867 | 7 / 4 / 3 | 0.451245 | -1 / -2 / -1 |
| B2 | `d_b476` | 980 / 996 / 866 | 17 / 7 / 5 | 0.451821 | 3 / -7 / 0 |
| B2 | `four_b476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451321 | -1 / -1 / 0 |
| B2 | `minus_b476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451375 | -1 / -1 / 0 |
| B2 | `additive_b476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451372 | -1 / -1 / 0 |
| B2 | `learn_b476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451377 | -1 / -1 / 0 |
| B2 | `quad476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451370 | -1 / -1 / 0 |
| B2 | `n_c476` | 983 / 994 / 868 | 13 / 4 / 4 | 0.450910 | 1 / -5 / -1 |
| B2 | `h_c476` | 984 / 990 / 866 | 8 / 5 / 3 | 0.451644 | -1 / -1 / 0 |
| B2 | `swap_c476` | 986 / 991 / 868 | 9 / 4 / 4 | 0.449755 | -2 / -2 / -1 |
| B2 | `noverify_c476` | 985 / 991 / 868 | 6 / 3 / 3 | 0.450742 | -2 / -2 / -2 |
| B2 | `noobs_c476` | 985 / 991 / 868 | 5 / 2 / 2 | 0.449484 | -1 / -2 / -1 |
| B2 | `reverse_c476` | 985 / 992 / 867 | 6 / 3 / 2 | 0.450057 | -1 / -3 / 0 |
| B2 | `cut_c476` | 985 / 992 / 868 | 6 / 3 / 3 | 0.450194 | -2 / -3 / -2 |
| B2 | `held_c476` | 983 / 990 / 865 | 10 / 6 / 3 | 0.451897 | 0 / -1 / 1 |
| B2 | `raw_c476` | 985 / 991 / 867 | 9 / 5 / 4 | 0.450685 | -2 / -2 / -1 |
| B2 | `fitnoverify_c476` | 985 / 991 / 868 | 6 / 3 / 3 | 0.450666 | -2 / -2 / -2 |
| B2 | `fitnoobs_c476` | 983 / 995 / 869 | 12 / 3 / 4 | 0.449653 | 1 / -5 / -2 |
| B2 | `fitheld_c476` | 985 / 991 / 867 | 6 / 3 / 2 | 0.450270 | -1 / -2 / 0 |
| B2 | `fitraw_c476` | 983 / 991 / 866 | 11 / 5 / 3 | 0.450833 | 0 / -3 / 0 |
| B2 | `signed476` | 985 / 991 / 868 | 9 / 4 / 4 | 0.450407 | -2 / -2 / -2 |
| B2 | `held_a477` | 986 / 997 / 872 | 19 / 5 / 9 | 0.450817 | -3 / -9 / -5 |
| B2 | `omit_a477` | 986 / 999 / 872 | 19 / 5 / 9 | 0.449451 | -3 / -10 / -5 |
| B2 | `prior_a477` | 978 / 988 / 861 | 27 / 12 / 5 | 0.452059 | 1 / -3 / 1 |
| B2 | `only_a477` | 985 / 990 / 866 | 5 / 3 / 1 | 0.452011 | -1 / -1 / 1 |
| B2 | `roll_a477` | 984 / 998 / 871 | 19 / 5 / 8 | 0.449636 | -1 / -9 / -4 |
| B2 | `double_a477` | 985 / 989 / 866 | 4 / 3 / 1 | 0.451566 | -1 / 0 / 1 |
| B2 | `reverse_a477` | 986 / 990 / 868 | 6 / 3 / 3 | 0.451217 | -2 / -1 / -1 |
| B2 | `cut_a477` | 986 / 993 / 869 | 8 / 3 / 4 | 0.449426 | -2 / -4 / -2 |
| B2 | `zero_a477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitheld_a477` | 986 / 995 / 871 | 13 / 4 / 7 | 0.450564 | -2 / -6 / -4 |
| B2 | `fitomit_a477` | 985 / 995 / 869 | 15 / 4 / 5 | 0.449792 | -3 / -7 / -3 |
| B2 | `fitprior_a477` | 981 / 991 / 864 | 17 / 8 / 4 | 0.451793 | 1 / -2 / 1 |
| B2 | `fitonly_a477` | 985 / 989 / 866 | 4 / 3 / 1 | 0.450966 | -1 / 0 / 1 |
| B2 | `source477` | 982 / 996 / 868 | 18 / 5 / 5 | 0.449837 | 1 / -7 / -1 |
| B2 | `held_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449748 | -2 / -2 / -1 |
| B2 | `free_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `prior_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fixed_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `roll_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `mass_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `reverse_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `cut_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitheld_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449745 | -2 / -2 / -1 |
| B2 | `fitfree_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449695 | -2 / -2 / -1 |
| B2 | `fitprior_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitfixed_b477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `bind477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `held_c477` | 986 / 990 / 867 | 5 / 3 / 2 | 0.449819 | -2 / -1 / 0 |
| B2 | `shared_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449837 | -2 / -2 / -1 |
| B2 | `prior_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449809 | -2 / -2 / -1 |
| B2 | `noverify_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449830 | -2 / -2 / -1 |
| B2 | `both_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449735 | -2 / -2 / -1 |
| B2 | `roll_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449967 | -2 / -2 / -1 |
| B2 | `reverse_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449714 | -2 / -2 / -1 |
| B2 | `cut_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449773 | -2 / -2 / -1 |
| B2 | `zero_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitheld_c477` | 986 / 990 / 867 | 5 / 3 / 2 | 0.449824 | -2 / -1 / 0 |
| B2 | `fitshared_c477` | 985 / 990 / 867 | 3 / 2 / 1 | 0.449853 | -1 / -1 / 0 |
| B2 | `fitprior_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449823 | -2 / -2 / -1 |
| B2 | `fitnoverify_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449843 | -2 / -2 / -1 |
| B2 | `fitboth_c477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `latent477` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449831 | -2 / -2 / -1 |
| B2 | `held_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `open_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `shared_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `last_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `freeze_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `reverse_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `roll_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `noverify_a478` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitopen_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitlast_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitshared_a478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `coupled478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `held_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `open_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `shared_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `last_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `freeze_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `reverse_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `roll_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `noverify_b478` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitopen_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitlast_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449742 | -2 / -2 / -1 |
| B2 | `fitshared_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `plain_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `scaled_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fixed_b478` | 987 / 991 / 869 | 5 / 2 / 3 | 0.449670 | -3 / -2 / -2 |
| B2 | `fitplain_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitscaled_b478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `contrast478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `held_c478` | 983 / 994 / 868 | 14 / 4 / 4 | 0.450041 | 0 / -5 / -1 |
| B2 | `open_c478` | 983 / 993 / 868 | 14 / 3 / 3 | 0.450040 | 1 / -5 / -1 |
| B2 | `shared_c478` | 984 / 993 / 869 | 14 / 4 / 5 | 0.450665 | -2 / -4 / -3 |
| B2 | `last_c478` | 981 / 996 / 867 | 18 / 5 / 4 | 0.452708 | 2 / -7 / -1 |
| B2 | `freeze_c478` | 984 / 995 / 870 | 20 / 5 / 7 | 0.450238 | -1 / -6 / -5 |
| B2 | `reverse_c478` | 984 / 994 / 869 | 18 / 5 / 6 | 0.450689 | 0 / -5 / -2 |
| B2 | `roll_c478` | 980 / 993 / 868 | 21 / 6 / 6 | 0.450568 | 2 / -5 / -3 |
| B2 | `noverify_c478` | 987 / 997 / 868 | 40 / 11 / 11 | 0.455111 | -4 / -8 / -2 |
| B2 | `cut_c478` | 987 / 992 / 869 | 5 / 2 / 3 | 0.449485 | -3 / -3 / -2 |
| B2 | `zero_c478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitopen_c478` | 986 / 991 / 869 | 6 / 2 / 3 | 0.449720 | -2 / -2 / -2 |
| B2 | `fitlast_c478` | 981 / 995 / 867 | 16 / 5 / 4 | 0.451797 | 2 / -6 / -1 |
| B2 | `fitshared_c478` | 985 / 992 / 869 | 7 / 2 / 3 | 0.449735 | -1 / -3 / -2 |
| B2 | `center_c478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449776 | -2 / -2 / -1 |
| B2 | `tied_c478` | 982 / 996 / 868 | 17 / 4 / 4 | 0.451829 | 2 / -7 / -1 |
| B2 | `swap_c478` | 983 / 994 / 868 | 12 / 4 / 4 | 0.450644 | 0 / -5 / -1 |
| B2 | `fitcenter_c478` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fittied_c478` | 982 / 996 / 868 | 17 / 4 / 4 | 0.451865 | 2 / -7 / -1 |
| B2 | `split478` | 981 / 996 / 868 | 18 / 4 / 4 | 0.451869 | 3 / -7 / -1 |
| B2 | `held_a479` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449617 | -2 / -2 / -2 |
| B2 | `open_a479` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449617 | -2 / -2 / -2 |
| B2 | `shared_a479` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449608 | -2 / -2 / -2 |
| B2 | `last_a479` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449625 | -2 / -3 / -2 |
| B2 | `freeze_a479` | 987 / 992 / 869 | 4 / 1 / 2 | 0.449871 | -3 / -2 / -2 |
| B2 | `reverse_a479` | 986 / 992 / 869 | 6 / 2 / 3 | 0.449915 | -2 / -2 / -2 |
| B2 | `roll_a479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449539 | -2 / -2 / -1 |
| B2 | `noverify_a479` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452203 | -5 / -6 / -3 |
| B2 | `cut_a479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449708 | -2 / -2 / -1 |
| B2 | `zero_a479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_a479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449707 | -2 / -2 / -1 |
| B2 | `wide_a479` | 989 / 991 / 869 | 8 / 2 / 3 | 0.449164 | -4 / -2 / -1 |
| B2 | `trust_a479` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449580 | -2 / -3 / -2 |
| B2 | `fitopen_a479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `fitlast_a479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `fitshared_a479` | 987 / 992 / 870 | 5 / 1 / 3 | 0.450138 | -2 / -2 / -2 |
| B2 | `fitwide_a479` | 989 / 991 / 869 | 8 / 2 / 3 | 0.449137 | -4 / -2 / -1 |
| B2 | `fittrust_a479` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449643 | -2 / -2 / -2 |
| B2 | `motion479` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449581 | -2 / -3 / -2 |
| B2 | `held_b479` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449520 | -2 / -2 / -2 |
| B2 | `open_b479` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449518 | -2 / -2 / -2 |
| B2 | `shared_b479` | 987 / 992 / 869 | 4 / 1 / 2 | 0.449510 | -3 / -2 / -2 |
| B2 | `last_b479` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449551 | -2 / -2 / -1 |
| B2 | `freeze_b479` | 986 / 991 / 868 | 5 / 2 / 2 | 0.450007 | -2 / -2 / -1 |
| B2 | `reverse_b479` | 986 / 992 / 869 | 6 / 2 / 3 | 0.450037 | -2 / -2 / -2 |
| B2 | `roll_b479` | 987 / 993 / 869 | 6 / 2 / 3 | 0.449413 | -3 / -3 / -2 |
| B2 | `noverify_b479` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452052 | -5 / -6 / -3 |
| B2 | `cut_b479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449681 | -2 / -2 / -1 |
| B2 | `zero_b479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_b479` | 987 / 992 / 868 | 6 / 2 / 2 | 0.449681 | -3 / -3 / -1 |
| B2 | `wide_b479` | 990 / 990 / 869 | 12 / 4 / 5 | 0.449121 | -6 / -2 / -2 |
| B2 | `trust_b479` | 987 / 993 / 869 | 5 / 1 / 2 | 0.449466 | -3 / -3 / -2 |
| B2 | `fitopen_b479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitlast_b479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `fitshared_b479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449763 | -2 / -2 / -1 |
| B2 | `fitwide_b479` | 989 / 991 / 869 | 8 / 2 / 3 | 0.449155 | -4 / -2 / -1 |
| B2 | `fittrust_b479` | 987 / 993 / 869 | 5 / 1 / 2 | 0.449517 | -3 / -3 / -2 |
| B2 | `bare_b479` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449609 | -2 / -2 / -2 |
| B2 | `duration_b479` | 987 / 993 / 869 | 5 / 1 / 2 | 0.449466 | -3 / -3 / -2 |
| B2 | `fitbare_b479` | 987 / 993 / 869 | 5 / 1 / 2 | 0.449572 | -3 / -3 / -2 |
| B2 | `fitduration_b479` | 987 / 993 / 869 | 5 / 1 / 2 | 0.449468 | -3 / -3 / -2 |
| B2 | `compact479` | 987 / 993 / 869 | 5 / 1 / 2 | 0.449466 | -3 / -3 / -2 |
| B2 | `held_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `open_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `shared_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `last_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `freeze_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `reverse_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449748 | -2 / -2 / -1 |
| B2 | `roll_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `noverify_c479` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452411 | -5 / -6 / -3 |
| B2 | `cut_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `wide_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449743 | -2 / -2 / -1 |
| B2 | `trust_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `fitopen_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitlast_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `fitshared_c479` | 988 / 993 / 871 | 6 / 1 / 4 | 0.450398 | -3 / -3 / -3 |
| B2 | `fitwide_c479` | 987 / 993 / 869 | 5 / 1 / 2 | 0.449482 | -3 / -3 / -2 |
| B2 | `fittrust_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `source_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `unlink_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `prior_c479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `fitunlink_c479` | 989 / 994 / 872 | 7 / 1 / 5 | 0.450366 | -4 / -4 / -4 |
| B2 | `fitprior_c479` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449585 | -2 / -2 / -2 |
| B2 | `arrival479` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `held_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `open_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `half_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `swap_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `recent_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `own_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `shared_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `last_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `freeze_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `reverse_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `roll_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `noverify_a480` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitopen_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fithalf_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `fitswap_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `fitrecent_a480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `sharing480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `held_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `open_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `half_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `swap_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `recent_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `own_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `shared_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `last_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `freeze_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `reverse_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `roll_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `noverify_b480` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitopen_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fithalf_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `fitswap_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `fitrecent_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `pool_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `rotate_b480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `separate480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `held_c480` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449584 | -2 / -2 / -2 |
| B2 | `open_c480` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449585 | -2 / -2 / -2 |
| B2 | `half_c480` | 987 / 992 / 868 | 6 / 2 / 2 | 0.449518 | -3 / -2 / -1 |
| B2 | `swap_c480` | 987 / 992 / 868 | 6 / 2 / 2 | 0.449498 | -3 / -2 / -1 |
| B2 | `recent_c480` | 987 / 992 / 868 | 6 / 2 / 2 | 0.449525 | -3 / -2 / -1 |
| B2 | `own_c480` | 989 / 991 / 869 | 8 / 2 / 3 | 0.449188 | -4 / -2 / -1 |
| B2 | `shared_c480` | 988 / 993 / 871 | 6 / 1 / 4 | 0.450344 | -3 / -3 / -3 |
| B2 | `last_c480` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449577 | -2 / -2 / -1 |
| B2 | `freeze_c480` | 987 / 990 / 868 | 6 / 2 / 2 | 0.449931 | -3 / -1 / -1 |
| B2 | `reverse_c480` | 987 / 992 / 870 | 4 / 1 / 3 | 0.449638 | -3 / -2 / -3 |
| B2 | `roll_c480` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449537 | -2 / -3 / -1 |
| B2 | `noverify_c480` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452083 | -5 / -6 / -3 |
| B2 | `cut_c480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449701 | -2 / -2 / -1 |
| B2 | `zero_c480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_c480` | 987 / 992 / 868 | 6 / 2 / 2 | 0.449697 | -3 / -3 / -1 |
| B2 | `fitopen_c480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fithalf_c480` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449574 | -2 / -2 / -1 |
| B2 | `fitswap_c480` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449613 | -2 / -3 / -2 |
| B2 | `fitrecent_c480` | 987 / 992 / 868 | 6 / 2 / 2 | 0.449566 | -3 / -2 / -1 |
| B2 | `fitneutral_c480` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `aligned_c480` | 989 / 991 / 869 | 8 / 2 / 3 | 0.449209 | -4 / -2 / -1 |
| B2 | `neutral_c480` | 987 / 992 / 868 | 6 / 2 / 2 | 0.449390 | -3 / -2 / -1 |
| B2 | `opposed480` | 987 / 992 / 868 | 6 / 2 / 2 | 0.449540 | -3 / -2 / -1 |
| B2 | `held_a481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449796 | -2 / -2 / -1 |
| B2 | `open_a481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449803 | -2 / -2 / -1 |
| B2 | `static_a481` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449711 | -2 / -3 / -2 |
| B2 | `blind_a481` | 981 / 992 / 865 | 13 / 6 / 3 | 0.450676 | 2 / -3 / 1 |
| B2 | `flip_a481` | 987 / 991 / 869 | 5 / 2 / 3 | 0.449830 | -3 / -2 / -2 |
| B2 | `reverse_a481` | 987 / 991 / 869 | 3 / 1 / 2 | 0.449788 | -2 / -2 / -2 |
| B2 | `roll_a481` | 985 / 989 / 867 | 6 / 3 / 2 | 0.450316 | -2 / 0 / -1 |
| B2 | `noverify_a481` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_a481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449769 | -2 / -2 / -1 |
| B2 | `zero_a481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_a481` | 987 / 993 / 870 | 5 / 1 / 3 | 0.449733 | -3 / -3 / -3 |
| B2 | `skipfirst_a481` | 987 / 993 / 870 | 5 / 1 / 3 | 0.449790 | -3 / -3 / -3 |
| B2 | `pulse_a481` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449729 | -2 / -3 / -1 |
| B2 | `fitopen_a481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449785 | -2 / -2 / -1 |
| B2 | `fitstatic_a481` | 989 / 996 / 873 | 10 / 2 / 7 | 0.448553 | -6 / -6 / -7 |
| B2 | `fitblind_a481` | 987 / 993 / 870 | 5 / 1 / 3 | 0.449765 | -3 / -3 / -3 |
| B2 | `provenance481` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449781 | -2 / -3 / -2 |
| B2 | `held_b481` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449758 | -2 / -3 / -2 |
| B2 | `open_b481` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449760 | -2 / -3 / -2 |
| B2 | `static_b481` | 987 / 996 / 873 | 9 / 1 / 6 | 0.449480 | -3 / -6 / -6 |
| B2 | `blind_b481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.449947 | -1 / -2 / -1 |
| B2 | `flip_b481` | 986 / 992 / 869 | 6 / 2 / 3 | 0.449782 | -2 / -2 / -1 |
| B2 | `reverse_b481` | 985 / 992 / 868 | 7 / 3 / 3 | 0.449776 | -1 / -2 / -1 |
| B2 | `roll_b481` | 988 / 992 / 871 | 6 / 1 / 4 | 0.450265 | -3 / -3 / -3 |
| B2 | `noverify_b481` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_b481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449763 | -2 / -2 / -1 |
| B2 | `zero_b481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_b481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450051 | -1 / -2 / -1 |
| B2 | `skipfirst_b481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450054 | -1 / -2 / -1 |
| B2 | `pulse_b481` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449754 | -2 / -3 / -2 |
| B2 | `fitopen_b481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitstatic_b481` | 987 / 995 / 873 | 13 / 2 / 7 | 0.448928 | -4 / -6 / -7 |
| B2 | `fitblind_b481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450127 | -1 / -2 / -1 |
| B2 | `detail481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450087 | -1 / -2 / -1 |
| B2 | `held_c481` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449758 | -2 / -3 / -2 |
| B2 | `open_c481` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449761 | -2 / -3 / -2 |
| B2 | `static_c481` | 987 / 996 / 873 | 9 / 1 / 6 | 0.449518 | -3 / -6 / -6 |
| B2 | `blind_c481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.449938 | -1 / -2 / -1 |
| B2 | `flip_c481` | 986 / 992 / 869 | 6 / 2 / 3 | 0.449737 | -2 / -2 / -1 |
| B2 | `reverse_c481` | 985 / 992 / 868 | 7 / 3 / 3 | 0.449780 | -1 / -2 / -1 |
| B2 | `roll_c481` | 987 / 992 / 870 | 7 / 2 / 4 | 0.450249 | -3 / -3 / -3 |
| B2 | `noverify_c481` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_c481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449764 | -2 / -2 / -1 |
| B2 | `zero_c481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_c481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450034 | -1 / -2 / -1 |
| B2 | `skipfirst_c481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450036 | -1 / -2 / -1 |
| B2 | `pulse_c481` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449755 | -2 / -3 / -2 |
| B2 | `nodir_c481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450067 | -1 / -2 / -1 |
| B2 | `fitopen_c481` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitstatic_c481` | 987 / 991 / 871 | 15 / 4 / 7 | 0.448948 | -4 / -2 / -5 |
| B2 | `fitblind_c481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450153 | -1 / -2 / -1 |
| B2 | `fitnodir_c481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450068 | -1 / -2 / -1 |
| B2 | `selective481` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450070 | -1 / -2 / -1 |
| B2 | `held_a482` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449788 | -2 / -3 / -2 |
| B2 | `open_a482` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449803 | -2 / -3 / -2 |
| B2 | `static_a482` | 986 / 997 / 873 | 16 / 2 / 7 | 0.450793 | -3 / -7 / -7 |
| B2 | `blind_a482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450131 | -1 / -2 / -1 |
| B2 | `flip_a482` | 986 / 991 / 868 | 5 / 2 / 2 | 0.449476 | -2 / -1 / -1 |
| B2 | `reverse_a482` | 985 / 994 / 870 | 9 / 3 / 5 | 0.450591 | -1 / -4 / -3 |
| B2 | `roll_a482` | 986 / 990 / 869 | 7 / 2 / 3 | 0.450734 | -2 / -1 / -2 |
| B2 | `noverify_a482` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_a482` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449798 | -2 / -2 / -1 |
| B2 | `zero_a482` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_a482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450293 | -1 / -2 / -1 |
| B2 | `skipfirst_a482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450272 | -1 / -2 / -1 |
| B2 | `pulse_a482` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449810 | -2 / -3 / -2 |
| B2 | `nodir_a482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450266 | -1 / -2 / -1 |
| B2 | `plain_a482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450198 | -1 / -2 / -1 |
| B2 | `common_a482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450167 | -1 / -2 / -1 |
| B2 | `against_a482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450127 | -1 / -2 / -1 |
| B2 | `offset_a482` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449946 | -2 / -3 / -1 |
| B2 | `fitopen_a482` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449906 | -2 / -3 / -1 |
| B2 | `fitstatic_a482` | 987 / 992 / 872 | 16 / 4 / 8 | 0.449156 | -4 / -3 / -6 |
| B2 | `fitblind_a482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450190 | -1 / -2 / -1 |
| B2 | `fitnodir_a482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450282 | -1 / -2 / -1 |
| B2 | `fitcommon_a482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450087 | -1 / -2 / -1 |
| B2 | `spread482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450403 | -1 / -2 / -1 |
| B2 | `held_b482` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449968 | -2 / -3 / -2 |
| B2 | `open_b482` | 986 / 992 / 869 | 3 / 1 / 2 | 0.450020 | -2 / -2 / -2 |
| B2 | `static_b482` | 985 / 994 / 870 | 16 / 5 / 7 | 0.451867 | -3 / -5 / -5 |
| B2 | `blind_b482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450283 | -1 / -2 / -1 |
| B2 | `flip_b482` | 986 / 992 / 869 | 6 / 2 / 3 | 0.449540 | -2 / -2 / -1 |
| B2 | `reverse_b482` | 984 / 994 / 870 | 10 / 2 / 4 | 0.449549 | 0 / -5 / -3 |
| B2 | `roll_b482` | 988 / 992 / 871 | 6 / 1 / 4 | 0.451100 | -3 / -3 / -3 |
| B2 | `noverify_b482` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_b482` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449808 | -2 / -2 / -1 |
| B2 | `zero_b482` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_b482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450644 | -1 / -2 / -1 |
| B2 | `skipfirst_b482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450602 | -1 / -2 / -1 |
| B2 | `pulse_b482` | 986 / 993 / 869 | 4 / 1 / 2 | 0.450050 | -2 / -3 / -2 |
| B2 | `nodir_b482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450418 | -1 / -2 / -1 |
| B2 | `plain_b482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450431 | -1 / -2 / -1 |
| B2 | `common_b482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450346 | -1 / -2 / -1 |
| B2 | `against_b482` | 986 / 991 / 869 | 5 / 1 / 2 | 0.449952 | -1 / -2 / -1 |
| B2 | `offset_b482` | 986 / 992 / 868 | 5 / 2 / 2 | 0.450346 | -2 / -3 / -1 |
| B2 | `opposite_b482` | 985 / 991 / 869 | 6 / 1 / 2 | 0.450090 | -1 / -2 / -1 |
| B2 | `rawrank_b482` | 984 / 992 / 867 | 4 / 2 / 1 | 0.451070 | -1 / -2 / -1 |
| B2 | `fitopen_b482` | 986 / 991 / 868 | 4 / 2 / 2 | 0.450130 | -2 / -2 / -1 |
| B2 | `fitstatic_b482` | 987 / 995 / 872 | 12 / 3 / 7 | 0.450569 | -3 / -5 / -5 |
| B2 | `fitblind_b482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450190 | -1 / -2 / -1 |
| B2 | `fitnodir_b482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450282 | -1 / -2 / -1 |
| B2 | `fitcommon_b482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450079 | -1 / -2 / -1 |
| B2 | `fitrawrank_b482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450731 | -1 / -2 / -1 |
| B2 | `ranking482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450854 | -1 / -2 / -1 |
| B2 | `held_c482` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449738 | -2 / -3 / -2 |
| B2 | `open_c482` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449746 | -2 / -3 / -2 |
| B2 | `static_c482` | 986 / 997 / 873 | 16 / 2 / 7 | 0.450378 | -3 / -7 / -7 |
| B2 | `blind_c482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450133 | -1 / -2 / -1 |
| B2 | `flip_c482` | 986 / 991 / 868 | 5 / 2 / 2 | 0.449370 | -2 / -1 / -1 |
| B2 | `reverse_c482` | 985 / 994 / 870 | 9 / 3 / 5 | 0.450621 | -1 / -4 / -3 |
| B2 | `roll_c482` | 986 / 990 / 869 | 7 / 2 / 3 | 0.450575 | -2 / -1 / -2 |
| B2 | `noverify_c482` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_c482` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449779 | -2 / -2 / -1 |
| B2 | `zero_c482` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_c482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450179 | -1 / -2 / -1 |
| B2 | `skipfirst_c482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450181 | -1 / -2 / -1 |
| B2 | `pulse_c482` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449731 | -2 / -3 / -2 |
| B2 | `nodir_c482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450245 | -1 / -2 / -1 |
| B2 | `plain_c482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450174 | -1 / -2 / -1 |
| B2 | `common_c482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450168 | -1 / -2 / -1 |
| B2 | `against_c482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450228 | -1 / -2 / -1 |
| B2 | `offset_c482` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449751 | -2 / -3 / -1 |
| B2 | `opposite_c482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450253 | -1 / -2 / -1 |
| B2 | `rawrank_c482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450238 | -1 / -2 / -1 |
| B2 | `pooled_c482` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449741 | -2 / -2 / -1 |
| B2 | `unit_c482` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449661 | -2 / -3 / -1 |
| B2 | `centered_c482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450244 | -1 / -2 / -1 |
| B2 | `fitopen_c482` | 986 / 991 / 868 | 4 / 2 / 2 | 0.450119 | -2 / -2 / -1 |
| B2 | `fitstatic_c482` | 987 / 995 / 872 | 8 / 1 / 5 | 0.448911 | -3 / -5 / -5 |
| B2 | `fitblind_c482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450190 | -1 / -2 / -1 |
| B2 | `fitnodir_c482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450282 | -1 / -2 / -1 |
| B2 | `fitcommon_c482` | 985 / 992 / 868 | 3 / 1 / 1 | 0.450079 | -1 / -2 / -1 |
| B2 | `fitrawrank_c482` | 987 / 991 / 869 | 5 / 1 / 2 | 0.450031 | -2 / -2 / -1 |
| B2 | `fitpooled_c482` | 988 / 991 / 869 | 5 / 1 / 2 | 0.449567 | -3 / -3 / -2 |
| B2 | `fitunit_c482` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449794 | -2 / -2 / -1 |
| B2 | `absolute482` | 986 / 992 / 869 | 4 / 1 / 2 | 0.450237 | -1 / -2 / -1 |
| B2 | `held_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `open_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `static_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449745 | -2 / -2 / -1 |
| B2 | `blind_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `flip_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449748 | -2 / -2 / -1 |
| B2 | `reverse_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449748 | -2 / -2 / -1 |
| B2 | `roll_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449745 | -2 / -2 / -1 |
| B2 | `noverify_a483` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `skipfirst_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `pulse_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `nodir_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `plain_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `opposite_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449748 | -2 / -2 / -1 |
| B2 | `scoreonly_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449770 | -2 / -2 / -1 |
| B2 | `tagonly_a483` | 985 / 992 / 868 | 3 / 1 / 1 | 0.449958 | -1 / -2 / -1 |
| B2 | `tagcenter_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `scorecenter_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449752 | -2 / -2 / -1 |
| B2 | `raw_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449752 | -2 / -2 / -1 |
| B2 | `independent_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `constant_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fitopen_a483` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449722 | -2 / -3 / -1 |
| B2 | `fitscoreonly_a483` | 986 / 990 / 866 | 7 / 3 / 1 | 0.449934 | -2 / -2 / 1 |
| B2 | `fittagcenter_a483` | 986 / 993 / 869 | 4 / 1 / 2 | 0.449821 | -2 / -3 / -2 |
| B2 | `fitscorecenter_a483` | 986 / 992 / 870 | 3 / 0 / 2 | 0.449055 | -2 / -2 / -2 |
| B2 | `fitnodir_a483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `interaction483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449746 | -2 / -2 / -1 |
| B2 | `held_b483` | 985 / 990 / 866 | 5 / 3 / 1 | 0.450129 | -1 / -1 / 1 |
| B2 | `open_b483` | 985 / 992 / 867 | 5 / 2 / 1 | 0.449815 | -1 / -2 / 0 |
| B2 | `static_b483` | 988 / 991 / 871 | 6 / 1 / 4 | 0.449849 | -4 / -1 / -4 |
| B2 | `blind_b483` | 985 / 988 / 868 | 4 / 1 / 1 | 0.451184 | -1 / 1 / -1 |
| B2 | `flip_b483` | 985 / 992 / 867 | 11 / 5 / 4 | 0.451172 | -2 / -3 / -1 |
| B2 | `reverse_b483` | 985 / 992 / 867 | 11 / 5 / 4 | 0.451172 | -2 / -3 / -1 |
| B2 | `roll_b483` | 981 / 991 / 866 | 10 / 4 / 2 | 0.450164 | 2 / -2 / 0 |
| B2 | `noverify_b483` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_b483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449723 | -2 / -2 / -1 |
| B2 | `zero_b483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_b483` | 986 / 992 / 869 | 2 / 0 / 1 | 0.450072 | -1 / -2 / -1 |
| B2 | `skipfirst_b483` | 984 / 991 / 867 | 3 / 1 / 0 | 0.450776 | 0 / -2 / 0 |
| B2 | `pulse_b483` | 985 / 993 / 868 | 6 / 2 / 2 | 0.449467 | -1 / -3 / -1 |
| B2 | `nodir_b483` | 986 / 989 / 869 | 5 / 1 / 2 | 0.451042 | -2 / 0 / -1 |
| B2 | `plain_b483` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449786 | -2 / -2 / -2 |
| B2 | `opposite_b483` | 980 / 990 / 865 | 8 / 3 / 0 | 0.451791 | 3 / -1 / 1 |
| B2 | `scoreonly_b483` | 986 / 991 / 870 | 24 / 5 / 7 | 0.455302 | -2 / -2 / -3 |
| B2 | `tagonly_b483` | 982 / 992 / 867 | 11 / 5 / 4 | 0.453312 | 1 / -3 / -1 |
| B2 | `tagcenter_b483` | 983 / 990 / 866 | 6 / 3 / 1 | 0.449336 | 1 / 0 / 1 |
| B2 | `scorecenter_b483` | 991 / 994 / 873 | 17 / 4 / 9 | 0.451228 | -6 / -4 / -6 |
| B2 | `raw_b483` | 988 / 993 / 872 | 23 / 6 / 10 | 0.451471 | -4 / -4 / -5 |
| B2 | `independent_b483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `constant_b483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fixed_b483` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449743 | -2 / -2 / -2 |
| B2 | `minority_b483` | 988 / 990 / 871 | 11 / 2 / 5 | 0.447216 | -4 / -1 / -4 |
| B2 | `fitopen_b483` | 985 / 992 / 867 | 5 / 2 / 1 | 0.449723 | -1 / -2 / 0 |
| B2 | `fitscoreonly_b483` | 984 / 993 / 868 | 7 / 1 / 1 | 0.451431 | 0 / -4 / -1 |
| B2 | `fittagcenter_b483` | 983 / 990 / 866 | 5 / 3 / 1 | 0.450900 | 1 / -1 / 1 |
| B2 | `fitscorecenter_b483` | 987 / 989 / 870 | 10 / 2 / 4 | 0.448528 | -3 / 0 / -3 |
| B2 | `fitnodir_b483` | 985 / 991 / 869 | 2 / 0 / 1 | 0.449992 | -1 / -1 / -1 |
| B2 | `normalized483` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450276 | 0 / 0 / 0 |
| B2 | `held_c483` | 984 / 991 / 866 | 6 / 3 / 1 | 0.449888 | 0 / -2 / 1 |
| B2 | `open_c483` | 984 / 993 / 867 | 6 / 2 / 1 | 0.449722 | 0 / -3 / 0 |
| B2 | `static_c483` | 984 / 991 / 867 | 9 / 3 / 2 | 0.449323 | -1 / -2 / -1 |
| B2 | `blind_c483` | 985 / 989 / 868 | 4 / 1 / 1 | 0.450792 | -1 / 0 / 0 |
| B2 | `flip_c483` | 982 / 993 / 867 | 9 / 3 / 2 | 0.451313 | 1 / -4 / -1 |
| B2 | `reverse_c483` | 983 / 993 / 867 | 8 / 3 / 2 | 0.451191 | 0 / -4 / -1 |
| B2 | `roll_c483` | 982 / 993 / 867 | 8 / 3 / 2 | 0.449467 | 2 / -4 / 0 |
| B2 | `noverify_c483` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_c483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449674 | -2 / -2 / -1 |
| B2 | `zero_c483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_c483` | 985 / 992 / 868 | 3 / 1 / 1 | 0.449956 | -1 / -2 / -1 |
| B2 | `skipfirst_c483` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450263 | 0 / 0 / 0 |
| B2 | `pulse_c483` | 985 / 993 / 868 | 6 / 2 / 2 | 0.449555 | -1 / -3 / -1 |
| B2 | `nodir_c483` | 984 / 988 / 867 | 3 / 1 / 0 | 0.450965 | 0 / 1 / 0 |
| B2 | `plain_c483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449665 | -2 / -2 / -1 |
| B2 | `opposite_c483` | 983 / 990 / 866 | 8 / 3 / 1 | 0.451533 | 0 / -1 / 0 |
| B2 | `scoreonly_c483` | 989 / 996 / 874 | 21 / 2 / 8 | 0.453405 | -5 / -6 / -7 |
| B2 | `tagonly_c483` | 983 / 993 / 868 | 7 / 3 / 3 | 0.452788 | 0 / -4 / -2 |
| B2 | `tagcenter_c483` | 984 / 990 / 867 | 2 / 1 / 0 | 0.450281 | 0 / -1 / 0 |
| B2 | `scorecenter_c483` | 987 / 993 / 872 | 20 / 4 / 8 | 0.450594 | -4 / -4 / -5 |
| B2 | `raw_c483` | 986 / 992 / 871 | 16 / 3 / 6 | 0.451330 | -3 / -3 / -5 |
| B2 | `independent_c483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `constant_c483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `fixed_c483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449686 | -2 / -2 / -1 |
| B2 | `minority_c483` | 988 / 990 / 871 | 11 / 2 / 5 | 0.447216 | -4 / -1 / -4 |
| B2 | `always_c483` | 983 / 992 / 867 | 4 / 1 / 0 | 0.450026 | 1 / -2 / 0 |
| B2 | `invertgate_c483` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449749 | -2 / -2 / -1 |
| B2 | `flatgate_c483` | 983 / 993 / 868 | 4 / 0 / 0 | 0.449910 | 1 / -3 / 0 |
| B2 | `nohistory_c483` | 982 / 993 / 867 | 5 / 1 / 0 | 0.449928 | 2 / -3 / 0 |
| B2 | `fitopen_c483` | 984 / 993 / 867 | 6 / 2 / 1 | 0.449733 | 0 / -3 / 0 |
| B2 | `fitscoreonly_c483` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449739 | -2 / -3 / -1 |
| B2 | `fittagcenter_c483` | 984 / 990 / 866 | 5 / 3 / 1 | 0.450915 | 0 / -1 / 1 |
| B2 | `fitscorecenter_c483` | 988 / 990 / 871 | 6 / 0 / 3 | 0.448370 | -3 / -1 / -3 |
| B2 | `fitnodir_c483` | 985 / 991 / 869 | 2 / 0 / 1 | 0.449933 | -1 / -1 / -1 |
| B2 | `fitflatgate_c483` | 985 / 991 / 869 | 2 / 0 / 1 | 0.449893 | -1 / -1 / -1 |
| B2 | `fitnohistory_c483` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450104 | 0 / 0 / 0 |
| B2 | `gated483` | 983 / 993 / 867 | 4 / 1 / 0 | 0.449961 | 1 / -3 / 0 |
| B2 | `held_a484` | 983 / 992 / 866 | 7 / 3 / 1 | 0.450188 | 1 / -2 / 1 |
| B2 | `open_a484` | 984 / 993 / 867 | 6 / 2 / 1 | 0.449749 | 0 / -3 / 0 |
| B2 | `static_a484` | 986 / 992 / 869 | 4 / 1 / 2 | 0.449772 | -2 / -2 / -1 |
| B2 | `blind_a484` | 985 / 989 / 868 | 4 / 1 / 1 | 0.450767 | -1 / 0 / 0 |
| B2 | `flip_a484` | 984 / 989 / 866 | 8 / 4 / 2 | 0.451409 | -1 / 0 / 0 |
| B2 | `reverse_a484` | 984 / 989 / 866 | 8 / 4 / 2 | 0.451409 | -1 / 0 / 0 |
| B2 | `roll_a484` | 981 / 993 / 868 | 11 / 3 / 3 | 0.450178 | 2 / -4 / -1 |
| B2 | `noverify_a484` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_a484` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_a484` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_a484` | 986 / 992 / 869 | 2 / 0 / 1 | 0.450340 | -1 / -2 / -1 |
| B2 | `skipfirst_a484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450585 | 0 / 0 / 0 |
| B2 | `pulse_a484` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `nodir_a484` | 985 / 989 / 868 | 4 / 1 / 1 | 0.450759 | -1 / 0 / 0 |
| B2 | `plain_a484` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449874 | -2 / -2 / -2 |
| B2 | `opposite_a484` | 983 / 990 / 867 | 8 / 3 / 2 | 0.451107 | 0 / -1 / -1 |
| B2 | `firstflip_a484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450587 | 0 / 0 / 0 |
| B2 | `alternate_a484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450589 | 0 / 0 / 0 |
| B2 | `between_a484` | 985 / 991 / 868 | 1 / 0 / 0 | 0.450236 | 0 / -1 / 0 |
| B2 | `global_a484` | 985 / 991 / 868 | 1 / 0 / 0 | 0.450236 | 0 / -1 / 0 |
| B2 | `firstscore_a484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450594 | 0 / 0 / 0 |
| B2 | `firsttag_a484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450589 | 0 / 0 / 0 |
| B2 | `firstplain_a484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450585 | 0 / 0 / 0 |
| B2 | `skipread_a484` | 986 / 992 / 869 | 2 / 0 / 1 | 0.450342 | -1 / -2 / -1 |
| B2 | `fitopen_a484` | 985 / 992 / 867 | 5 / 2 / 1 | 0.449811 | -1 / -2 / 0 |
| B2 | `fitbetween_a484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450295 | 0 / 0 / 0 |
| B2 | `fitfirstscore_a484` | 984 / 992 / 868 | 2 / 0 / 0 | 0.450578 | 0 / -2 / 0 |
| B2 | `fitfirsttag_a484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450591 | 0 / 0 / 0 |
| B2 | `fitnodir_a484` | 985 / 991 / 869 | 2 / 0 / 1 | 0.450056 | -1 / -1 / -1 |
| B2 | `within484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450584 | 0 / 0 / 0 |
| B2 | `held_b484` | 982 / 991 / 865 | 6 / 3 / 0 | 0.450427 | 2 / -2 / 2 |
| B2 | `open_b484` | 983 / 993 / 866 | 8 / 3 / 1 | 0.449759 | 1 / -3 / 1 |
| B2 | `static_b484` | 988 / 991 / 870 | 4 / 1 / 3 | 0.449546 | -3 / -1 / -2 |
| B2 | `blind_b484` | 986 / 989 / 869 | 5 / 1 / 2 | 0.450552 | -2 / 0 / -1 |
| B2 | `flip_b484` | 984 / 991 / 867 | 9 / 3 / 2 | 0.451516 | -1 / -2 / -1 |
| B2 | `reverse_b484` | 984 / 991 / 867 | 9 / 3 / 2 | 0.451516 | -1 / -2 / -1 |
| B2 | `roll_b484` | 983 / 993 / 869 | 10 / 3 / 4 | 0.450259 | 1 / -4 / -2 |
| B2 | `noverify_b484` | 989 / 994 / 870 | 32 / 9 / 11 | 0.452412 | -5 / -6 / -3 |
| B2 | `cut_b484` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `zero_b484` | 986 / 991 / 868 | 4 / 2 / 2 | 0.449747 | -2 / -2 / -1 |
| B2 | `pastonly_b484` | 986 / 992 / 869 | 2 / 0 / 1 | 0.449822 | -1 / -2 / -1 |
| B2 | `skipfirst_b484` | 984 / 990 / 867 | 2 / 1 / 0 | 0.450886 | 0 / 0 / 0 |
| B2 | `pulse_b484` | 986 / 992 / 868 | 5 / 2 / 2 | 0.449201 | -2 / -3 / -1 |
| B2 | `nodir_b484` | 986 / 989 / 869 | 5 / 1 / 2 | 0.450528 | -2 / 0 / -1 |
| B2 | `plain_b484` | 986 / 992 / 869 | 3 / 1 / 2 | 0.449788 | -2 / -2 / -2 |
| B2 | `opposite_b484` | 983 / 990 / 867 | 8 / 3 / 2 | 0.451391 | 0 / -1 / -1 |
| B2 | `firstflip_b484` | 984 / 992 / 868 | 2 / 0 / 0 | 0.451288 | 0 / -2 / 0 |
| B2 | `alternate_b484` | 985 / 991 / 868 | 1 / 0 / 0 | 0.450932 | 0 / -1 / 0 |
| B2 | `between_b484` | 985 / 990 / 867 | 2 / 1 / 0 | 0.450547 | 0 / -1 / 0 |
| B2 | `global_b484` | 984 / 993 / 868 | 3 / 0 / 0 | 0.450305 | 0 / -3 / 0 |
| B2 | `firstscore_b484` | 984 / 992 / 869 | 5 / 1 / 2 | 0.450709 | 0 / -3 / -2 |
| B2 | `firsttag_b484` | 984 / 991 / 867 | 2 / 1 / 0 | 0.450634 | 0 / -1 / 0 |
| B2 | `firstplain_b484` | 984 / 990 / 867 | 2 / 1 / 0 | 0.450822 | 0 / 0 / 0 |
| B2 | `skipread_b484` | 985 / 991 / 868 | 3 / 1 / 1 | 0.450202 | -1 / -1 / -1 |
| B2 | `pairwise_b484` | 984 / 990 / 867 | 2 / 1 / 0 | 0.450885 | 0 / 0 / 0 |
| B2 | `wire_b484` | 984 / 990 / 867 | 2 / 1 / 0 | 0.450885 | 0 / 0 / 0 |
| B2 | `bit_b484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450268 | 0 / 0 / 0 |
| B2 | `fitopen_b484` | 985 / 992 / 867 | 5 / 2 / 1 | 0.449811 | -1 / -2 / 0 |
| B2 | `fitbetween_b484` | 985 / 989 / 868 | 4 / 1 / 1 | 0.450901 | -1 / 0 / 0 |
| B2 | `fitfirstscore_b484` | 985 / 991 / 869 | 2 / 0 / 1 | 0.449596 | -1 / -1 / -1 |
| B2 | `fitfirsttag_b484` | 984 / 991 / 867 | 2 / 1 / 0 | 0.449765 | 0 / -1 / 0 |
| B2 | `fitnodir_b484` | 985 / 991 / 868 | 2 / 1 / 1 | 0.449726 | -1 / -1 / -1 |
| B2 | `fitpairwise_b484` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450584 | 0 / 0 / 0 |
| B2 | `switch_check` | 985 / 990 / 868 | 0 / 0 / 0 | 0.450268 | 0 / 0 / 0 |
| B2 | `repair_switch` | 994 / 995 / 876 | 25 / 5 / 13 | 0.444421 | -10 / -7 / -10 |
| C1 | `switch` | 994 / 993 / 860 | 0 / 0 / 0 | 0.446465 | 0 / 0 / 0 |
| C1 | `adjust` | 999 / 994 / 863 | 29 / 7 / 10 | 0.444852 | -6 / -5 / -4 |
| C1 | `single_gate` | 998 / 994 / 862 | 28 / 7 / 9 | 0.444765 | -5 / -5 / -3 |
| C1 | `adapter` | 995 / 986 / 856 | 72 / 30 / 26 | 0.449749 | -7 / -2 / -5 |
| C1 | `neutral` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445663 | -5 / -6 / -5 |
| C1 | `output_gate` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445538 | -5 / -6 / -5 |
| C1 | `full_neutral` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445676 | -5 / -6 / -5 |
| C1 | `full_gate` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445624 | -5 / -6 / -5 |
| C1 | `disabled` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445663 | -5 / -6 / -5 |
| C1 | `split_gate` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445562 | -5 / -6 / -5 |
| C1 | `mixture_neutral` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445641 | -5 / -6 / -5 |
| C1 | `mixture_gate` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445574 | -5 / -6 / -5 |
| C1 | `product_neutral` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445641 | -5 / -6 / -5 |
| C1 | `from_product` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445574 | -5 / -6 / -5 |
| C1 | `moment` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445707 | -5 / -6 / -5 |
| C1 | `once` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445637 | -5 / -6 / -5 |
| C1 | `pre_trust` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445562 | -5 / -6 / -5 |
| C1 | `local` | 999 / 997 / 865 | 23 / 5 / 10 | 0.446332 | -6 / -6 / -6 |
| C1 | `common` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445637 | -5 / -6 / -5 |
| C1 | `reverse_trust` | 999 / 996 / 864 | 25 / 6 / 10 | 0.445713 | -5 / -5 / -5 |
| C1 | `swap_trust` | 999 / 996 / 864 | 25 / 6 / 10 | 0.445390 | -5 / -5 / -5 |
| C1 | `single_given` | 998 / 994 / 862 | 28 / 7 / 9 | 0.444840 | -5 / -5 / -3 |
| C1 | `full_given` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445589 | -5 / -6 / -5 |
| C1 | `single_common` | 999 / 994 / 863 | 29 / 7 / 10 | 0.444847 | -6 / -5 / -4 |
| C1 | `split_common` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445637 | -5 / -6 / -5 |
| C1 | `full_common` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445648 | -5 / -6 / -5 |
| C1 | `gained` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445616 | -5 / -6 / -5 |
| C1 | `online` | 999 / 997 / 865 | 23 / 5 / 10 | 0.446443 | -6 / -6 / -6 |
| C1 | `low_common` | 999 / 997 / 865 | 23 / 5 / 10 | 0.446476 | -6 / -6 / -6 |
| C1 | `centered` | 999 / 997 / 865 | 23 / 5 / 10 | 0.446480 | -6 / -6 / -6 |
| C1 | `ordered` | 999 / 997 / 865 | 23 / 5 / 10 | 0.446468 | -6 / -6 / -6 |
| C1 | `residual` | 999 / 997 / 865 | 23 / 5 / 10 | 0.446482 | -6 / -6 / -6 |
| C1 | `before_fixed` | 997 / 990 / 861 | 38 / 12 / 13 | 0.453054 | -5 / -2 / -5 |
| C1 | `before_soft` | 998 / 992 / 862 | 32 / 9 / 11 | 0.449675 | -5 / -2 / -4 |
| C1 | `before_choice` | 998 / 994 / 863 | 27 / 7 / 10 | 0.448320 | -5 / -4 / -5 |
| C1 | `past_median` | 995 / 992 / 861 | 37 / 12 / 13 | 0.453153 | -4 / -3 / -5 |
| C1 | `past_quantile` | 996 / 991 / 861 | 37 / 12 / 13 | 0.453101 | -5 / -2 / -5 |
| C1 | `past_choice` | 997 / 995 / 863 | 26 / 7 / 10 | 0.448371 | -5 / -4 / -5 |
| C1 | `output_d` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445551 | -5 / -6 / -5 |
| C1 | `constant` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445768 | -5 / -6 / -5 |
| C1 | `single_constant` | 999 / 994 / 863 | 29 / 7 / 10 | 0.444941 | -6 / -5 / -4 |
| C1 | `scaled` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445669 | -5 / -6 / -5 |
| C1 | `single_scaled` | 999 / 994 / 863 | 29 / 7 / 10 | 0.444859 | -6 / -5 / -4 |
| C1 | `shadow` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445601 | -5 / -6 / -5 |
| C1 | `single_shadow` | 998 / 994 / 862 | 28 / 7 / 9 | 0.444803 | -5 / -5 / -3 |
| C1 | `immediate` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445587 | -5 / -6 / -5 |
| C1 | `single_immediate` | 998 / 994 / 862 | 28 / 7 / 9 | 0.444801 | -5 / -5 / -3 |
| C1 | `recent` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445570 | -5 / -6 / -5 |
| C1 | `priority` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445587 | -5 / -6 / -5 |
| C1 | `single_priority` | 998 / 994 / 862 | 28 / 7 / 9 | 0.444801 | -5 / -5 / -3 |
| C1 | `older` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445606 | -5 / -6 / -5 |
| C1 | `single_older` | 998 / 994 / 862 | 28 / 7 / 9 | 0.444828 | -5 / -5 / -3 |
| C1 | `mean_lag` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445562 | -5 / -6 / -5 |
| C1 | `single_mean_lag` | 998 / 994 / 862 | 28 / 7 / 9 | 0.444765 | -5 / -5 / -3 |
| C1 | `hold_lag` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445587 | -5 / -6 / -5 |
| C1 | `single_hold_lag` | 998 / 994 / 862 | 28 / 7 / 9 | 0.444797 | -5 / -5 / -3 |
| C1 | `independent_lag` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445562 | -5 / -6 / -5 |
| C1 | `single_independent_lag` | 998 / 994 / 862 | 28 / 7 / 9 | 0.444765 | -5 / -5 / -3 |
| C1 | `updated` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445562 | -5 / -6 / -5 |
| C1 | `instant` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445666 | -5 / -6 / -5 |
| C1 | `locked` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445677 | -5 / -6 / -5 |
| C1 | `rho_only` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445663 | -5 / -6 / -5 |
| C1 | `first_only` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445651 | -5 / -6 / -5 |
| C1 | `no_first` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445664 | -5 / -6 / -5 |
| C1 | `inverse` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445742 | -5 / -6 / -5 |
| C1 | `mixed_start` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445664 | -5 / -6 / -5 |
| C1 | `signed466` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445701 | -5 / -6 / -5 |
| C1 | `free466` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445717 | -5 / -6 / -5 |
| C1 | `trust466` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445662 | -5 / -6 / -5 |
| C1 | `unweighted` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445639 | -5 / -6 / -5 |
| C1 | `current` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445635 | -5 / -6 / -5 |
| C1 | `expected` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445670 | -5 / -6 / -5 |
| C1 | `transfer` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445637 | -5 / -6 / -5 |
| C1 | `orthogonal` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445637 | -5 / -6 / -5 |
| C1 | `restricted` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445637 | -5 / -6 / -5 |
| C1 | `robust` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445637 | -5 / -6 / -5 |
| C1 | `parallel` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445639 | -5 / -6 / -5 |
| C1 | `restore_b` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445680 | -5 / -6 / -5 |
| C1 | `common_b` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445651 | -5 / -6 / -5 |
| C1 | `triplet` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445677 | -5 / -6 / -5 |
| C1 | `early_state` | 998 / 992 / 861 | 28 / 8 / 9 | 0.445480 | -5 / -3 / -2 |
| C1 | `early_weight` | 998 / 997 / 864 | 24 / 6 / 10 | 0.445677 | -5 / -6 / -5 |
| C1 | `early_alone` | 997 / 993 / 861 | 29 / 8 / 9 | 0.445492 | -4 / -4 / -2 |
| C1 | `early_opposite` | 998 / 992 / 861 | 30 / 8 / 9 | 0.445572 | -5 / -3 / -2 |
| C1 | `early_swap` | 1001 / 993 / 862 | 30 / 9 / 11 | 0.445983 | -7 / -3 / -4 |
| C1 | `early_project` | 996 / 994 / 861 | 26 / 7 / 8 | 0.445326 | -3 / -5 / -2 |
| C1 | `early_once` | 999 / 994 / 863 | 27 / 7 / 10 | 0.445528 | -6 / -3 / -4 |
| C1 | `early_exact` | 999 / 994 / 863 | 29 / 7 / 10 | 0.444853 | -6 / -5 / -4 |
| C1 | `early_exact_head` | 999 / 994 / 863 | 29 / 7 / 10 | 0.444913 | -6 / -5 / -4 |
| C1 | `always468` | 996 / 994 / 861 | 26 / 7 / 8 | 0.445326 | -3 / -5 / -2 |
| C1 | `recent468` | 997 / 993 / 862 | 26 / 7 / 9 | 0.445336 | -4 / -3 / -3 |
| C1 | `opposite468` | 996 / 992 / 860 | 27 / 8 / 8 | 0.445978 | -3 / -2 / -1 |
| C1 | `score468` | 1000 / 997 / 865 | 28 / 6 / 11 | 0.445165 | -7 / -7 / -6 |
| C1 | `half468` | 998 / 992 / 861 | 28 / 8 / 9 | 0.445482 | -5 / -3 / -2 |
| C1 | `anti468` | 998 / 992 / 861 | 28 / 8 / 9 | 0.445488 | -5 / -3 / -2 |
| C1 | `early` | 998 / 992 / 861 | 28 / 8 / 9 | 0.445480 | -5 / -3 / -2 |
| C1 | `stage_full` | 996 / 992 / 859 | 32 / 9 / 8 | 0.444189 | -4 / -4 / -2 |
| C1 | `stage_first` | 997 / 994 / 862 | 28 / 7 / 9 | 0.445067 | -4 / -4 / -3 |
| C1 | `stage_drop` | 996 / 996 / 862 | 27 / 7 / 9 | 0.445294 | -4 / -6 / -4 |
| C1 | `stage_inverse` | 1001 / 993 / 862 | 29 / 8 / 10 | 0.445916 | -8 / -3 / -4 |
| C1 | `stage_wire` | 997 / 990 / 859 | 29 / 8 / 7 | 0.444761 | -4 / -2 / -1 |
| C1 | `phase112` | 991 / 993 / 859 | 9 / 3 / 2 | 0.446081 | 1 / -2 / 0 |
| C1 | `phase_a469` | 998 / 989 / 859 | 30 / 8 / 7 | 0.444763 | -4 / -1 / -1 |
| C1 | `fold469` | 996 / 992 / 860 | 29 / 7 / 7 | 0.444735 | -4 / -4 / -2 |
| C1 | `fold_first469` | 997 / 994 / 862 | 28 / 7 / 9 | 0.445037 | -4 / -4 / -3 |
| C1 | `fold_drop469` | 994 / 997 / 862 | 27 / 7 / 9 | 0.445275 | -2 / -7 / -4 |
| C1 | `fold_inverse469` | 1001 / 993 / 862 | 29 / 8 / 10 | 0.445885 | -8 / -3 / -4 |
| C1 | `answer_mean469` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445283 | -4 / -5 / -4 |
| C1 | `answer_odds469` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445207 | -4 / -5 / -4 |
| C1 | `static469` | 998 / 996 / 863 | 19 / 4 / 7 | 0.445565 | -5 / -7 / -5 |
| C1 | `anti469` | 998 / 996 / 863 | 19 / 4 / 7 | 0.445594 | -5 / -7 / -5 |
| C1 | `remove469` | 997 / 996 / 863 | 20 / 5 / 8 | 0.445660 | -4 / -6 / -4 |
| C1 | `reflect469` | 998 / 996 / 863 | 21 / 5 / 8 | 0.445774 | -5 / -6 / -4 |
| C1 | `adaptive_full469` | 998 / 996 / 863 | 19 / 4 / 7 | 0.445402 | -5 / -7 / -5 |
| C1 | `stage` | 998 / 996 / 863 | 19 / 4 / 7 | 0.445534 | -5 / -7 / -5 |
| C1 | `switch_drop` | 997 / 996 / 863 | 20 / 5 / 8 | 0.445657 | -4 / -6 / -4 |
| C1 | `switch_inverse` | 997 / 993 / 861 | 22 / 6 / 7 | 0.445813 | -4 / -3 / -2 |
| C1 | `switch_erase` | 996 / 996 / 862 | 21 / 5 / 7 | 0.445533 | -3 / -7 / -4 |
| C1 | `switch_alternate` | 996 / 997 / 863 | 19 / 5 / 8 | 0.445587 | -3 / -7 / -4 |
| C1 | `persist_a470` | 997 / 995 / 862 | 22 / 5 / 7 | 0.445500 | -4 / -6 / -4 |
| C1 | `full_a470` | 997 / 995 / 862 | 22 / 5 / 7 | 0.445327 | -4 / -6 / -4 |
| C1 | `revisit_b470` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445314 | -4 / -5 / -4 |
| C1 | `reset_half470` | 998 / 996 / 863 | 19 / 4 / 7 | 0.445630 | -5 / -7 / -5 |
| C1 | `remove_b470` | 996 / 997 / 863 | 21 / 5 / 8 | 0.445594 | -3 / -7 / -4 |
| C1 | `reflect_b470` | 998 / 993 / 861 | 20 / 6 / 7 | 0.445827 | -5 / -2 / -2 |
| C1 | `compact_b470` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445317 | -4 / -5 / -4 |
| C1 | `full_b470` | 997 / 994 / 862 | 23 / 5 / 7 | 0.444993 | -4 / -5 / -4 |
| C1 | `pooled_c470` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445359 | -4 / -5 / -4 |
| C1 | `reverse_c470` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445349 | -4 / -5 / -4 |
| C1 | `flat_c470` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445357 | -4 / -5 / -4 |
| C1 | `retain_c470` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445349 | -4 / -5 / -4 |
| C1 | `remove_c470` | 997 / 996 / 863 | 20 / 5 / 8 | 0.445582 | -4 / -6 / -4 |
| C1 | `reflect_c470` | 998 / 993 / 861 | 20 / 6 / 7 | 0.445789 | -5 / -2 / -2 |
| C1 | `ordered470` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445350 | -4 / -5 / -4 |
| C1 | `dense470` | 997 / 995 / 862 | 22 / 5 / 7 | 0.445056 | -4 / -6 / -4 |
| C1 | `retain471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445356 | -4 / -5 / -4 |
| C1 | `remove471` | 997 / 996 / 863 | 20 / 5 / 8 | 0.445588 | -4 / -6 / -4 |
| C1 | `reflect471` | 998 / 993 / 861 | 20 / 6 / 7 | 0.445794 | -5 / -2 / -2 |
| C1 | `reverse471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445357 | -4 / -5 / -4 |
| C1 | `evidence471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445357 | -4 / -5 / -4 |
| C1 | `dense_a471` | 997 / 995 / 862 | 22 / 5 / 7 | 0.445064 | -4 / -6 / -4 |
| C1 | `flat_b471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445338 | -4 / -5 / -4 |
| C1 | `opposite_b471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445338 | -4 / -5 / -4 |
| C1 | `null_b471` | 998 / 993 / 862 | 24 / 5 / 7 | 0.445241 | -5 / -4 / -4 |
| C1 | `null_flat471` | 998 / 993 / 862 | 24 / 5 / 7 | 0.445241 | -5 / -4 / -4 |
| C1 | `mean_b471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445341 | -4 / -5 / -4 |
| C1 | `mean_flat471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445341 | -4 / -5 / -4 |
| C1 | `invert_b471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445409 | -4 / -5 / -4 |
| C1 | `own_b471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445339 | -4 / -5 / -4 |
| C1 | `own_flat471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445339 | -4 / -5 / -4 |
| C1 | `own_null471` | 998 / 993 / 862 | 24 / 5 / 7 | 0.445240 | -5 / -4 / -4 |
| C1 | `own_null_flat471` | 998 / 993 / 862 | 24 / 5 / 7 | 0.445241 | -5 / -4 / -4 |
| C1 | `common_b471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445338 | -4 / -5 / -4 |
| C1 | `reverse_cell471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445347 | -4 / -5 / -4 |
| C1 | `all_cell471` | 998 / 994 / 862 | 21 / 5 / 7 | 0.445447 | -5 / -5 / -4 |
| C1 | `none_cell471` | 998 / 993 / 862 | 24 / 5 / 7 | 0.445259 | -5 / -4 / -4 |
| C1 | `null_cell471` | 998 / 993 / 862 | 24 / 5 / 7 | 0.445241 | -5 / -4 / -4 |
| C1 | `mean_cell471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445341 | -4 / -5 / -4 |
| C1 | `invert_cell471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445416 | -4 / -5 / -4 |
| C1 | `cells_c471` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445330 | -4 / -5 / -4 |
| C1 | `fixed472` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445335 | -4 / -5 / -4 |
| C1 | `reverse472` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445335 | -4 / -5 / -4 |
| C1 | `always472` | 998 / 994 / 862 | 21 / 5 / 7 | 0.445477 | -5 / -5 / -4 |
| C1 | `ignore472` | 998 / 993 / 862 | 24 / 5 / 7 | 0.445241 | -5 / -4 / -4 |
| C1 | `mean472` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445339 | -4 / -5 / -4 |
| C1 | `null472` | 998 / 993 / 862 | 24 / 5 / 7 | 0.445241 | -5 / -4 / -4 |
| C1 | `inverse472` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445389 | -4 / -5 / -4 |
| C1 | `carry472` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445341 | -4 / -5 / -4 |
| C1 | `output472` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445345 | -4 / -5 / -4 |
| C1 | `forecast_a472` | 997 / 994 / 862 | 23 / 5 / 7 | 0.445333 | -4 / -5 / -4 |
| C1 | `remember_b472` | 993 / 995 / 861 | 9 / 2 / 3 | 0.446052 | 0 / -4 / -2 |
| C1 | `walk_b472` | 993 / 992 / 859 | 8 / 3 / 2 | 0.446299 | 0 / 0 / 0 |
| C1 | `locked_b472` | 993 / 994 / 860 | 4 / 1 / 1 | 0.445461 | 0 / -2 / -1 |
| C1 | `equal_b472` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `opposite_b472` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445084 | -1 / -1 / -1 |
| C1 | `scrub_b472` | 995 / 994 / 861 | 1 / 0 / 1 | 0.444928 | -1 / -1 / -1 |
| C1 | `uniform_b472` | 993 / 994 / 860 | 4 / 1 / 1 | 0.445600 | 0 / -2 / -1 |
| C1 | `out_b472` | 993 / 994 / 860 | 4 / 1 / 1 | 0.445425 | 0 / -2 / -1 |
| C1 | `phase_b472` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445118 | -1 / -1 / -1 |
| C1 | `fixed_c472` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `reverse_c472` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445078 | -1 / -1 / -1 |
| C1 | `remember_c472` | 993 / 995 / 861 | 9 / 2 / 3 | 0.446052 | 0 / -4 / -2 |
| C1 | `walk_c472` | 993 / 992 / 859 | 8 / 3 / 2 | 0.446299 | 0 / 0 / 0 |
| C1 | `scrub_c472` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445000 | -1 / -1 / -1 |
| C1 | `uniform_c472` | 997 / 993 / 861 | 5 / 1 / 2 | 0.445870 | -3 / -1 / -2 |
| C1 | `terminal_c472` | 991 / 993 / 858 | 15 / 6 / 4 | 0.449334 | 0 / -1 / -1 |
| C1 | `out_c472` | 993 / 994 / 860 | 4 / 1 / 1 | 0.445466 | 0 / -2 / -1 |
| C1 | `merge472` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fixed_a473` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445093 | -1 / -1 / -1 |
| C1 | `reverse_a473` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445078 | -1 / -1 / -1 |
| C1 | `remember_a473` | 993 / 995 / 861 | 9 / 2 / 3 | 0.446050 | 0 / -4 / -2 |
| C1 | `walk_a473` | 993 / 992 / 859 | 8 / 3 / 2 | 0.446299 | 0 / 0 / 0 |
| C1 | `static_a473` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445000 | -1 / -1 / -1 |
| C1 | `terminal_a473` | 991 / 993 / 858 | 15 / 6 / 4 | 0.449334 | 0 / -1 / -1 |
| C1 | `output_a473` | 993 / 994 / 860 | 4 / 1 / 1 | 0.445465 | 0 / -2 / -1 |
| C1 | `conditional473` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `frozen_b473` | 994 / 992 / 856 | 70 / 24 / 20 | 0.454553 | -8 / -3 / -4 |
| C1 | `reverse_b473` | 991 / 987 / 850 | 76 / 29 / 19 | 0.460192 | -5 / 1 / 1 |
| C1 | `recent_b473` | 994 / 991 / 855 | 69 / 24 / 19 | 0.454269 | -8 / -2 / -3 |
| C1 | `permuted_b473` | 996 / 980 / 851 | 77 / 33 / 24 | 0.456730 | -5 / 4 / 4 |
| C1 | `static_b473` | 991 / 987 / 849 | 66 / 26 / 15 | 0.454004 | -5 / 2 / 3 |
| C1 | `output_b473` | 994 / 991 / 855 | 69 / 24 / 19 | 0.454317 | -8 / -2 / -3 |
| C1 | `edge473` | 994 / 989 / 852 | 68 / 26 / 18 | 0.454145 | -8 / 0 / 0 |
| C1 | `frozen_c473` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `negative_c473` | 994 / 993 / 860 | 2 / 1 / 1 | 0.445039 | -1 / -1 / -1 |
| C1 | `last_c473` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445152 | -1 / -1 / -1 |
| C1 | `scramble_c473` | 994 / 993 / 860 | 2 / 1 / 1 | 0.444989 | -1 / -1 / -1 |
| C1 | `swap_c473` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445147 | -1 / -1 / -1 |
| C1 | `mean_c473` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445000 | -1 / -1 / -1 |
| C1 | `output_c473` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445101 | -1 / -1 / -1 |
| C1 | `shared_c473` | 994 / 994 / 860 | 2 / 1 / 1 | 0.444936 | -1 / -1 / -1 |
| C1 | `transfer473` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445132 | -1 / -1 / -1 |
| C1 | `zero_a474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `reverse_a474` | 998 / 996 / 863 | 5 / 1 / 4 | 0.444781 | -4 / -4 / -4 |
| C1 | `no_check_a474` | 995 / 991 / 858 | 8 / 5 / 3 | 0.447484 | -2 / 1 / 1 |
| C1 | `erase_a474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `start_a474` | 995 / 992 / 859 | 7 / 4 / 3 | 0.446588 | -2 / 0 / 0 |
| C1 | `static_a474` | 996 / 990 / 859 | 9 / 4 / 3 | 0.446988 | -3 / 2 / 0 |
| C1 | `output_a474` | 995 / 991 / 858 | 8 / 5 / 3 | 0.447507 | -2 / 1 / 1 |
| C1 | `past474` | 995 / 991 / 858 | 8 / 5 / 3 | 0.447483 | -2 / 1 / 1 |
| C1 | `zero_b474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `reverse_b474` | 995 / 994 / 861 | 3 / 1 / 2 | 0.445243 | -2 / -2 / -2 |
| C1 | `no_check_b474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445061 | -1 / -1 / -1 |
| C1 | `erase_b474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `start_b474` | 993 / 987 / 856 | 10 / 5 / 1 | 0.446766 | -1 / 4 / 2 |
| C1 | `unlimited_b474` | 995 / 987 / 857 | 12 / 5 / 2 | 0.447042 | -3 / 4 / 1 |
| C1 | `output_b474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445057 | -1 / -1 / -1 |
| C1 | `record0_b474` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445086 | -2 / -2 / -2 |
| C1 | `record1_b474` | 995 / 993 / 860 | 2 / 1 / 1 | 0.445535 | -1 / -1 / -1 |
| C1 | `record2_b474` | 995 / 993 / 860 | 2 / 1 / 1 | 0.445421 | -1 / -1 / -1 |
| C1 | `record3_b474` | 995 / 993 / 860 | 2 / 1 / 1 | 0.445446 | -1 / -1 / -1 |
| C1 | `single474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445040 | -1 / -1 / -1 |
| C1 | `still_c474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `inverse_c474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `erase_c474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `start_c474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `no_check_c474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `short_c474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `phase_c474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `output_c474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `initial_c474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `shared_c474` | 996 / 991 / 860 | 7 / 2 / 2 | 0.446919 | -3 / 0 / -1 |
| C1 | `speed474` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `zero_a475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `reverse_a475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `rotate_a475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `cut_a475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `output_a475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `refit_a475` | 996 / 995 / 862 | 5 / 0 / 2 | 0.445260 | -2 / -2 / -2 |
| C1 | `one475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `zero_b475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `reverse_b475` | 994 / 992 / 860 | 3 / 1 / 1 | 0.445227 | -1 / 0 / -1 |
| C1 | `rotate_b475` | 995 / 995 / 862 | 4 / 0 / 2 | 0.445131 | -2 / -3 / -2 |
| C1 | `cut_b475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445155 | -1 / -1 / -1 |
| C1 | `output_b475` | 996 / 995 / 862 | 6 / 0 / 2 | 0.444995 | -3 / -3 / -2 |
| C1 | `refit_b475` | 994 / 995 / 860 | 6 / 1 / 1 | 0.444918 | -1 / -3 / -1 |
| C1 | `fixed_b475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445095 | -1 / -1 / -1 |
| C1 | `locked_b475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445097 | -1 / -1 / -1 |
| C1 | `plane475` | 996 / 996 / 863 | 4 / 0 / 3 | 0.445027 | -3 / -3 / -3 |
| C1 | `zero_c475` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `reverse_c475` | 996 / 997 / 863 | 8 / 0 / 3 | 0.444927 | -2 / -4 / -3 |
| C1 | `rotate_c475` | 997 / 997 / 865 | 10 / 1 / 6 | 0.444520 | -4 / -5 / -5 |
| C1 | `cut_c475` | 994 / 993 / 860 | 2 / 1 / 1 | 0.444935 | -1 / -1 / -1 |
| C1 | `output_c475` | 994 / 995 / 861 | 8 / 2 / 3 | 0.450245 | -1 / -2 / -2 |
| C1 | `refit_c475` | 996 / 994 / 863 | 5 / 1 / 4 | 0.447756 | -2 / -1 / -3 |
| C1 | `plain_c475` | 991 / 993 / 858 | 4 / 3 / 1 | 0.445868 | 2 / 0 / 1 |
| C1 | `learn_c475` | 991 / 992 / 857 | 3 / 3 / 0 | 0.445957 | 2 / 0 / 2 |
| C1 | `euclid_c475` | 992 / 992 / 858 | 2 / 2 / 0 | 0.445556 | 1 / 0 / 1 |
| C1 | `local475` | 992 / 992 / 858 | 2 / 2 / 0 | 0.445698 | 1 / 0 / 1 |
| C1 | `skip_a475` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `n_a476` | 994 / 994 / 860 | 7 / 3 / 3 | 0.446934 | -1 / -2 / -1 |
| C1 | `h_a476` | 993 / 991 / 858 | 2 / 2 / 0 | 0.447701 | 0 / 0 / 0 |
| C1 | `uniform_a476` | 995 / 993 / 860 | 2 / 1 / 1 | 0.445977 | -1 / -1 / -1 |
| C1 | `nov_a476` | 993 / 991 / 858 | 2 / 2 / 0 | 0.447015 | 0 / 0 / 0 |
| C1 | `non_a476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445199 | -1 / -1 / -1 |
| C1 | `noh_a476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445101 | -1 / -1 / -1 |
| C1 | `reverse_a476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445191 | -1 / -1 / -1 |
| C1 | `cut_a476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445097 | -1 / -1 / -1 |
| C1 | `late_a476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445208 | -1 / -1 / -1 |
| C1 | `output_a476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445201 | -1 / -1 / -1 |
| C1 | `update_a476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445215 | -1 / -1 / -1 |
| C1 | `refit_a476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445222 | -1 / -1 / -1 |
| C1 | `fork476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445203 | -1 / -1 / -1 |
| C1 | `n_b476` | 994 / 994 / 860 | 7 / 3 / 3 | 0.446934 | -1 / -2 / -1 |
| C1 | `h_b476` | 993 / 991 / 858 | 2 / 2 / 0 | 0.447701 | 0 / 0 / 0 |
| C1 | `uniform_b476` | 995 / 993 / 860 | 2 / 1 / 1 | 0.445977 | -1 / -1 / -1 |
| C1 | `nov_b476` | 993 / 991 / 858 | 2 / 2 / 0 | 0.447112 | 0 / 0 / 0 |
| C1 | `non_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445188 | -1 / -1 / -1 |
| C1 | `noh_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445097 | -1 / -1 / -1 |
| C1 | `reverse_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445185 | -1 / -1 / -1 |
| C1 | `cut_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445094 | -1 / -1 / -1 |
| C1 | `late_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445195 | -1 / -1 / -1 |
| C1 | `output_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445188 | -1 / -1 / -1 |
| C1 | `update_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445201 | -1 / -1 / -1 |
| C1 | `refit_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445214 | -1 / -1 / -1 |
| C1 | `d_b476` | 994 / 993 / 859 | 8 / 4 / 3 | 0.449132 | -1 / -1 / 0 |
| C1 | `four_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445191 | -1 / -1 / -1 |
| C1 | `minus_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445191 | -1 / -1 / -1 |
| C1 | `additive_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445191 | -1 / -1 / -1 |
| C1 | `learn_b476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445191 | -1 / -1 / -1 |
| C1 | `quad476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445191 | -1 / -1 / -1 |
| C1 | `n_c476` | 994 / 994 / 860 | 7 / 3 / 3 | 0.446934 | -1 / -2 / -1 |
| C1 | `h_c476` | 993 / 991 / 858 | 2 / 2 / 0 | 0.447701 | 0 / 0 / 0 |
| C1 | `swap_c476` | 995 / 994 / 861 | 1 / 0 / 1 | 0.444729 | -1 / -1 / -1 |
| C1 | `noverify_c476` | 993 / 991 / 858 | 2 / 2 / 0 | 0.446126 | 0 / 0 / 0 |
| C1 | `noobs_c476` | 994 / 990 / 859 | 5 / 1 / 0 | 0.446887 | -1 / 1 / 0 |
| C1 | `reverse_c476` | 993 / 995 / 860 | 6 / 2 / 2 | 0.446263 | 0 / -3 / -1 |
| C1 | `cut_c476` | 994 / 993 / 860 | 0 / 0 / 0 | 0.445447 | 0 / 0 / 0 |
| C1 | `held_c476` | 996 / 992 / 862 | 6 / 2 / 4 | 0.447531 | -3 / -1 / -4 |
| C1 | `raw_c476` | 991 / 989 / 856 | 4 / 4 / 0 | 0.447062 | 2 / 2 / 2 |
| C1 | `fitnoverify_c476` | 993 / 991 / 858 | 2 / 2 / 0 | 0.447422 | 0 / 0 / 0 |
| C1 | `fitnoobs_c476` | 994 / 990 / 859 | 5 / 1 / 0 | 0.446903 | -1 / 1 / 0 |
| C1 | `fitheld_c476` | 997 / 993 / 863 | 5 / 1 / 4 | 0.446222 | -3 / -1 / -4 |
| C1 | `fitraw_c476` | 993 / 991 / 858 | 2 / 2 / 0 | 0.448136 | 0 / 0 / 0 |
| C1 | `signed476` | 994 / 989 / 858 | 6 / 2 / 0 | 0.447975 | -1 / 2 / 0 |
| C1 | `held_a477` | 992 / 989 / 858 | 11 / 6 / 4 | 0.452674 | 0 / 2 / 0 |
| C1 | `omit_a477` | 991 / 990 / 857 | 7 / 3 / 0 | 0.450719 | 2 / 1 / 1 |
| C1 | `prior_a477` | 991 / 990 / 857 | 7 / 3 / 0 | 0.450818 | 2 / 1 / 1 |
| C1 | `only_a477` | 994 / 992 / 859 | 1 / 1 / 0 | 0.445761 | 0 / 0 / 0 |
| C1 | `roll_a477` | 991 / 989 / 856 | 9 / 4 / 0 | 0.450543 | 1 / 2 / 2 |
| C1 | `double_a477` | 994 / 993 / 860 | 0 / 0 / 0 | 0.445234 | 0 / 0 / 0 |
| C1 | `reverse_a477` | 994 / 1000 / 865 | 14 / 3 / 8 | 0.445133 | -1 / -8 / -6 |
| C1 | `cut_a477` | 993 / 994 / 860 | 1 / 0 / 0 | 0.445851 | 0 / -1 / 0 |
| C1 | `zero_a477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitheld_a477` | 992 / 989 / 858 | 11 / 6 / 4 | 0.451478 | 0 / 2 / 0 |
| C1 | `fitomit_a477` | 994 / 990 / 859 | 5 / 1 / 0 | 0.447677 | -1 / 1 / 0 |
| C1 | `fitprior_a477` | 993 / 990 / 858 | 5 / 2 / 0 | 0.448345 | 0 / 2 / 1 |
| C1 | `fitonly_a477` | 994 / 993 / 860 | 0 / 0 / 0 | 0.445239 | 0 / 0 / 0 |
| C1 | `source477` | 992 / 989 / 857 | 8 / 3 / 0 | 0.449852 | 1 / 2 / 1 |
| C1 | `held_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `free_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `prior_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fixed_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `roll_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `mass_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `reverse_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `cut_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `zero_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitheld_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445111 | -1 / -1 / -1 |
| C1 | `fitfree_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445130 | -1 / -1 / -1 |
| C1 | `fitprior_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitfixed_b477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `bind477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `held_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445048 | -1 / -1 / -1 |
| C1 | `shared_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445171 | -1 / -1 / -1 |
| C1 | `prior_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445181 | -1 / -1 / -1 |
| C1 | `noverify_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445260 | -1 / -1 / -1 |
| C1 | `both_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445077 | -1 / -1 / -1 |
| C1 | `roll_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445071 | -1 / -1 / -1 |
| C1 | `reverse_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.444976 | -1 / -1 / -1 |
| C1 | `cut_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445139 | -1 / -1 / -1 |
| C1 | `zero_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitheld_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445045 | -1 / -1 / -1 |
| C1 | `fitshared_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445122 | -1 / -1 / -1 |
| C1 | `fitprior_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitnoverify_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445256 | -1 / -1 / -1 |
| C1 | `fitboth_c477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `latent477` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445262 | -1 / -1 / -1 |
| C1 | `held_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `open_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `shared_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `last_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `freeze_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `reverse_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `roll_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `noverify_a478` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `zero_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitopen_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitlast_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitshared_a478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `coupled478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `held_b478` | 996 / 993 / 861 | 2 / 0 / 1 | 0.445065 | -2 / -1 / -1 |
| C1 | `open_b478` | 996 / 993 / 861 | 2 / 0 / 1 | 0.445064 | -2 / -1 / -1 |
| C1 | `shared_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445088 | -1 / -1 / -1 |
| C1 | `last_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445071 | -1 / -1 / -1 |
| C1 | `freeze_b478` | 998 / 995 / 863 | 4 / 0 / 3 | 0.445083 | -4 / -3 / -3 |
| C1 | `reverse_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445126 | -1 / -1 / -1 |
| C1 | `roll_b478` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445174 | -1 / -1 / -1 |
| C1 | `noverify_b478` | 992 / 990 / 850 | 33 / 15 / 5 | 0.454777 | 0 / 0 / 7 |
| C1 | `cut_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445078 | -1 / -1 / -1 |
| C1 | `zero_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitopen_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitlast_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445089 | -1 / -1 / -1 |
| C1 | `fitshared_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `plain_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445090 | -1 / -1 / -1 |
| C1 | `scaled_b478` | 996 / 993 / 861 | 2 / 0 / 1 | 0.445073 | -2 / -1 / -1 |
| C1 | `fixed_b478` | 997 / 994 / 862 | 3 / 0 / 2 | 0.445069 | -3 / -2 / -2 |
| C1 | `fitplain_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitscaled_b478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `contrast478` | 997 / 994 / 862 | 3 / 0 / 2 | 0.445070 | -3 / -2 / -2 |
| C1 | `held_c478` | 998 / 996 / 865 | 10 / 0 / 5 | 0.445259 | -5 / -4 / -5 |
| C1 | `open_c478` | 999 / 996 / 866 | 11 / 0 / 6 | 0.445064 | -5 / -4 / -6 |
| C1 | `shared_c478` | 997 / 993 / 863 | 7 / 0 / 3 | 0.444864 | -3 / -1 / -3 |
| C1 | `last_c478` | 1000 / 996 / 866 | 11 / 0 / 6 | 0.443888 | -6 / -5 / -6 |
| C1 | `freeze_c478` | 997 / 996 / 864 | 12 / 0 / 4 | 0.445476 | -4 / -5 / -4 |
| C1 | `reverse_c478` | 998 / 994 / 862 | 8 / 1 / 3 | 0.446719 | -4 / -2 / -2 |
| C1 | `roll_c478` | 998 / 994 / 863 | 8 / 0 / 3 | 0.445371 | -4 / -3 / -3 |
| C1 | `noverify_c478` | 994 / 992 / 852 | 38 / 15 / 7 | 0.454143 | -2 / -2 / 5 |
| C1 | `cut_c478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445084 | -1 / -1 / -1 |
| C1 | `zero_c478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitopen_c478` | 996 / 993 / 862 | 3 / 0 / 2 | 0.445075 | -2 / -1 / -2 |
| C1 | `fitlast_c478` | 1000 / 996 / 867 | 10 / 0 / 7 | 0.444123 | -6 / -4 / -7 |
| C1 | `fitshared_c478` | 997 / 995 / 863 | 5 / 0 / 3 | 0.444972 | -3 / -3 / -3 |
| C1 | `center_c478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445102 | -1 / -1 / -1 |
| C1 | `tied_c478` | 1000 / 996 / 867 | 11 / 0 / 7 | 0.443816 | -6 / -4 / -7 |
| C1 | `swap_c478` | 1000 / 994 / 864 | 8 / 0 / 4 | 0.445593 | -6 / -2 / -4 |
| C1 | `fitcenter_c478` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fittied_c478` | 1000 / 995 / 866 | 11 / 0 / 6 | 0.443837 | -6 / -3 / -6 |
| C1 | `split478` | 1000 / 995 / 866 | 11 / 0 / 6 | 0.443930 | -6 / -3 / -6 |
| C1 | `held_a479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445081 | -1 / -1 / -1 |
| C1 | `open_a479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445080 | -1 / -1 / -1 |
| C1 | `shared_a479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445143 | -1 / -1 / -1 |
| C1 | `last_a479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.444979 | -1 / -1 / -1 |
| C1 | `freeze_a479` | 995 / 995 / 864 | 9 / 1 / 5 | 0.445753 | -2 / -3 / -4 |
| C1 | `reverse_a479` | 994 / 993 / 860 | 2 / 1 / 1 | 0.445875 | -1 / -1 / -1 |
| C1 | `roll_a479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445006 | -1 / -1 / -1 |
| C1 | `noverify_a479` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454236 | -1 / 0 / 6 |
| C1 | `cut_a479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445184 | -1 / -1 / -1 |
| C1 | `zero_a479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_a479` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445106 | -1 / -1 / -1 |
| C1 | `wide_a479` | 993 / 992 / 859 | 8 / 3 / 2 | 0.446437 | 0 / 0 / -1 |
| C1 | `trust_a479` | 994 / 993 / 860 | 3 / 1 / 1 | 0.445116 | -1 / -1 / -1 |
| C1 | `fitopen_a479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445029 | -1 / -1 / -1 |
| C1 | `fitlast_a479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445002 | -1 / -1 / -1 |
| C1 | `fitshared_a479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445209 | -1 / -1 / -1 |
| C1 | `fitwide_a479` | 993 / 994 / 860 | 4 / 1 / 1 | 0.445311 | 0 / -2 / -1 |
| C1 | `fittrust_a479` | 994 / 993 / 860 | 3 / 1 / 1 | 0.445118 | -1 / -1 / -1 |
| C1 | `motion479` | 994 / 993 / 860 | 3 / 1 / 1 | 0.445108 | -1 / -1 / -1 |
| C1 | `held_b479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445003 | -1 / -1 / -1 |
| C1 | `open_b479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445003 | -1 / -1 / -1 |
| C1 | `shared_b479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445044 | -1 / -1 / -1 |
| C1 | `last_b479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.444974 | -1 / -1 / -1 |
| C1 | `freeze_b479` | 995 / 995 / 864 | 9 / 1 / 5 | 0.445755 | -2 / -3 / -4 |
| C1 | `reverse_b479` | 997 / 996 / 864 | 6 / 1 / 5 | 0.445830 | -3 / -3 / -4 |
| C1 | `roll_b479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445126 | -1 / -1 / -1 |
| C1 | `noverify_b479` | 996 / 991 / 853 | 33 / 12 / 5 | 0.454181 | -3 / -1 / 5 |
| C1 | `cut_b479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445184 | -1 / -1 / -1 |
| C1 | `zero_b479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_b479` | 994 / 992 / 860 | 1 / 0 / 0 | 0.445286 | 0 / 0 / 0 |
| C1 | `wide_b479` | 991 / 994 / 859 | 8 / 3 / 2 | 0.447401 | 1 / -2 / -1 |
| C1 | `trust_b479` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445257 | 0 / -1 / 0 |
| C1 | `fitopen_b479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445021 | -1 / -1 / -1 |
| C1 | `fitlast_b479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445002 | -1 / -1 / -1 |
| C1 | `fitshared_b479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445050 | -1 / -1 / -1 |
| C1 | `fitwide_b479` | 992 / 992 / 859 | 3 / 1 / 0 | 0.445514 | 1 / 0 / 0 |
| C1 | `fittrust_b479` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445262 | 0 / -1 / 0 |
| C1 | `bare_b479` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445114 | -1 / -1 / -1 |
| C1 | `duration_b479` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445246 | 0 / -1 / 0 |
| C1 | `fitbare_b479` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445287 | 0 / -1 / 0 |
| C1 | `fitduration_b479` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445246 | 0 / -1 / 0 |
| C1 | `compact479` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445246 | 0 / -1 / 0 |
| C1 | `held_c479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445060 | -1 / -1 / -1 |
| C1 | `open_c479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445055 | -1 / -1 / -1 |
| C1 | `shared_c479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445137 | -1 / -1 / -1 |
| C1 | `last_c479` | 995 / 993 / 860 | 3 / 1 / 1 | 0.445164 | -1 / -1 / -1 |
| C1 | `freeze_c479` | 995 / 995 / 864 | 9 / 1 / 5 | 0.445679 | -2 / -3 / -4 |
| C1 | `reverse_c479` | 996 / 995 / 862 | 8 / 3 / 5 | 0.445872 | -3 / -3 / -4 |
| C1 | `roll_c479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445043 | -1 / -1 / -1 |
| C1 | `noverify_c479` | 995 / 992 / 853 | 34 / 12 / 5 | 0.454450 | -3 / -2 / 5 |
| C1 | `cut_c479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445186 | -1 / -1 / -1 |
| C1 | `zero_c479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_c479` | 994 / 992 / 860 | 1 / 0 / 0 | 0.445481 | 0 / 0 / 0 |
| C1 | `wide_c479` | 989 / 990 / 856 | 12 / 6 / 2 | 0.450058 | 2 / 0 / 0 |
| C1 | `trust_c479` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445537 | 0 / -1 / 0 |
| C1 | `fitopen_c479` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445052 | -1 / -1 / -1 |
| C1 | `fitlast_c479` | 995 / 993 / 860 | 3 / 1 / 1 | 0.445163 | -1 / -1 / -1 |
| C1 | `fitshared_c479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445153 | -1 / -1 / -1 |
| C1 | `fitwide_c479` | 992 / 993 / 859 | 3 / 1 / 0 | 0.445742 | 1 / -1 / 0 |
| C1 | `fittrust_c479` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445551 | 0 / -1 / 0 |
| C1 | `source_c479` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445291 | 0 / -1 / 0 |
| C1 | `unlink_c479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445379 | -1 / -1 / -1 |
| C1 | `prior_c479` | 994 / 994 / 861 | 3 / 0 / 1 | 0.445176 | -1 / -2 / -1 |
| C1 | `fitunlink_c479` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445354 | -1 / -1 / -1 |
| C1 | `fitprior_c479` | 994 / 994 / 861 | 3 / 0 / 1 | 0.445169 | -1 / -2 / -1 |
| C1 | `arrival479` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445514 | 0 / -1 / 0 |
| C1 | `held_a480` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445001 | -1 / -1 / -1 |
| C1 | `open_a480` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445005 | -1 / -1 / -1 |
| C1 | `half_a480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `swap_a480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445162 | -1 / -1 / -1 |
| C1 | `recent_a480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `own_a480` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445301 | 0 / -1 / 0 |
| C1 | `shared_a480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445047 | -1 / -1 / -1 |
| C1 | `last_a480` | 995 / 993 / 860 | 3 / 1 / 1 | 0.445074 | -1 / -1 / -1 |
| C1 | `freeze_a480` | 995 / 995 / 864 | 9 / 1 / 5 | 0.445611 | -2 / -3 / -4 |
| C1 | `reverse_a480` | 995 / 994 / 861 | 3 / 1 / 2 | 0.445954 | -2 / -2 / -2 |
| C1 | `roll_a480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445076 | -1 / -1 / -1 |
| C1 | `noverify_a480` | 996 / 991 / 853 | 33 / 12 / 5 | 0.454186 | -3 / -1 / 5 |
| C1 | `cut_a480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445179 | -1 / -1 / -1 |
| C1 | `zero_a480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_a480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445204 | -1 / -1 / -1 |
| C1 | `fitopen_a480` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445018 | -1 / -1 / -1 |
| C1 | `fithalf_a480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `fitswap_a480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445162 | -1 / -1 / -1 |
| C1 | `fitrecent_a480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `sharing480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `held_b480` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445001 | -1 / -1 / -1 |
| C1 | `open_b480` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445005 | -1 / -1 / -1 |
| C1 | `half_b480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `swap_b480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `recent_b480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `own_b480` | 993 / 993 / 860 | 2 / 0 / 0 | 0.445301 | 0 / -1 / 0 |
| C1 | `shared_b480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445047 | -1 / -1 / -1 |
| C1 | `last_b480` | 995 / 993 / 860 | 3 / 1 / 1 | 0.445074 | -1 / -1 / -1 |
| C1 | `freeze_b480` | 995 / 995 / 864 | 9 / 1 / 5 | 0.445611 | -2 / -3 / -4 |
| C1 | `reverse_b480` | 995 / 994 / 861 | 3 / 1 / 2 | 0.445955 | -2 / -2 / -2 |
| C1 | `roll_b480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445076 | -1 / -1 / -1 |
| C1 | `noverify_b480` | 996 / 991 / 853 | 33 / 12 / 5 | 0.454186 | -3 / -1 / 5 |
| C1 | `cut_b480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445179 | -1 / -1 / -1 |
| C1 | `zero_b480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_b480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445204 | -1 / -1 / -1 |
| C1 | `fitopen_b480` | 994 / 994 / 860 | 2 / 1 / 1 | 0.445018 | -1 / -1 / -1 |
| C1 | `fithalf_b480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `fitswap_b480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `fitrecent_b480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `pool_b480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `rotate_b480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `separate480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445161 | -1 / -1 / -1 |
| C1 | `held_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `open_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `half_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `swap_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `recent_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `own_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `shared_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `last_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `freeze_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445091 | -1 / -1 / -1 |
| C1 | `reverse_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `roll_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `noverify_c480` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454766 | -1 / 0 / 7 |
| C1 | `cut_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `zero_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitopen_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fithalf_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitswap_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitrecent_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitneutral_c480` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445093 | -1 / -1 / -1 |
| C1 | `aligned_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `neutral_c480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `opposed480` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `held_a481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445158 | -1 / -1 / -1 |
| C1 | `open_a481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445159 | -1 / -1 / -1 |
| C1 | `static_a481` | 994 / 990 / 859 | 6 / 1 / 0 | 0.447023 | 0 / 1 / 0 |
| C1 | `blind_a481` | 994 / 992 / 860 | 1 / 0 / 0 | 0.445491 | 0 / 0 / 0 |
| C1 | `flip_a481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445067 | -1 / -1 / -1 |
| C1 | `reverse_a481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445074 | -1 / -1 / -1 |
| C1 | `roll_a481` | 994 / 997 / 863 | 17 / 3 / 6 | 0.446502 | -2 / -5 / -4 |
| C1 | `noverify_a481` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_a481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445075 | -1 / -1 / -1 |
| C1 | `zero_a481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_a481` | 994 / 992 / 860 | 1 / 0 / 0 | 0.445562 | 0 / 0 / 0 |
| C1 | `skipfirst_a481` | 994 / 992 / 860 | 1 / 0 / 0 | 0.445561 | 0 / 0 / 0 |
| C1 | `pulse_a481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445168 | -1 / -1 / -1 |
| C1 | `fitopen_a481` | 995 / 993 / 861 | 2 / 0 / 1 | 0.445225 | -1 / -1 / -1 |
| C1 | `fitstatic_a481` | 993 / 989 / 858 | 7 / 2 / 0 | 0.446965 | 0 / 2 / 1 |
| C1 | `fitblind_a481` | 994 / 992 / 860 | 1 / 0 / 0 | 0.445753 | 0 / 0 / 0 |
| C1 | `provenance481` | 994 / 992 / 860 | 1 / 0 / 0 | 0.445680 | 0 / 0 / 0 |
| C1 | `held_b481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445114 | -1 / -1 / -1 |
| C1 | `open_b481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445115 | -1 / -1 / -1 |
| C1 | `static_b481` | 995 / 992 / 859 | 8 / 1 / 0 | 0.447304 | -1 / -1 / 0 |
| C1 | `blind_b481` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445359 | -2 / -2 / -2 |
| C1 | `flip_b481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445242 | -1 / -1 / -1 |
| C1 | `reverse_b481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445344 | -1 / -1 / -1 |
| C1 | `roll_b481` | 992 / 993 / 861 | 17 / 4 / 5 | 0.446280 | -1 / -1 / -4 |
| C1 | `noverify_b481` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_b481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445065 | -1 / -1 / -1 |
| C1 | `zero_b481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_b481` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445443 | -2 / -2 / -2 |
| C1 | `skipfirst_b481` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445440 | -2 / -2 / -2 |
| C1 | `pulse_b481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445127 | -1 / -1 / -1 |
| C1 | `fitopen_b481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445144 | -1 / -1 / -1 |
| C1 | `fitstatic_b481` | 995 / 991 / 860 | 6 / 0 / 0 | 0.446593 | -1 / 0 / 0 |
| C1 | `fitblind_b481` | 996 / 994 / 862 | 3 / 0 / 2 | 0.445676 | -2 / -2 / -2 |
| C1 | `detail481` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445524 | -2 / -2 / -2 |
| C1 | `held_c481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445117 | -1 / -1 / -1 |
| C1 | `open_c481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445119 | -1 / -1 / -1 |
| C1 | `static_c481` | 995 / 992 / 859 | 8 / 1 / 0 | 0.447212 | -1 / -1 / 0 |
| C1 | `blind_c481` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445418 | -2 / -2 / -2 |
| C1 | `flip_c481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445340 | -1 / -1 / -1 |
| C1 | `reverse_c481` | 996 / 993 / 861 | 2 / 0 / 1 | 0.445306 | -2 / -1 / -1 |
| C1 | `roll_c481` | 993 / 993 / 862 | 15 / 3 / 5 | 0.446081 | -1 / -1 / -4 |
| C1 | `noverify_c481` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_c481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445062 | -1 / -1 / -1 |
| C1 | `zero_c481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_c481` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445502 | -2 / -2 / -2 |
| C1 | `skipfirst_c481` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445509 | -2 / -2 / -2 |
| C1 | `pulse_c481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445125 | -1 / -1 / -1 |
| C1 | `nodir_c481` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445597 | -2 / -2 / -2 |
| C1 | `fitopen_c481` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445144 | -1 / -1 / -1 |
| C1 | `fitstatic_c481` | 996 / 994 / 861 | 3 / 0 / 1 | 0.445393 | -2 / -2 / -1 |
| C1 | `fitblind_c481` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445745 | -3 / -2 / -2 |
| C1 | `fitnodir_c481` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445585 | -2 / -2 / -2 |
| C1 | `selective481` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445598 | -2 / -2 / -2 |
| C1 | `held_a482` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445126 | -1 / -1 / -1 |
| C1 | `open_a482` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445130 | -1 / -1 / -1 |
| C1 | `static_a482` | 995 / 992 / 859 | 8 / 1 / 0 | 0.446944 | -1 / -1 / 0 |
| C1 | `blind_a482` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445615 | -2 / -2 / -2 |
| C1 | `flip_a482` | 994 / 993 / 860 | 2 / 1 / 1 | 0.445672 | -1 / -1 / -1 |
| C1 | `reverse_a482` | 996 / 993 / 861 | 2 / 0 / 1 | 0.445274 | -2 / -1 / -1 |
| C1 | `roll_a482` | 993 / 994 / 863 | 16 / 3 / 6 | 0.445898 | -1 / -2 / -5 |
| C1 | `noverify_a482` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_a482` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445049 | -1 / -1 / -1 |
| C1 | `zero_a482` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_a482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445754 | -3 / -2 / -2 |
| C1 | `skipfirst_a482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445788 | -3 / -2 / -2 |
| C1 | `pulse_a482` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445128 | -1 / -1 / -1 |
| C1 | `nodir_a482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445906 | -3 / -2 / -2 |
| C1 | `plain_a482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445805 | -3 / -2 / -2 |
| C1 | `common_a482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445788 | -3 / -2 / -2 |
| C1 | `against_a482` | 996 / 994 / 862 | 3 / 0 / 2 | 0.445625 | -2 / -2 / -2 |
| C1 | `offset_a482` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445236 | -2 / -2 / -2 |
| C1 | `fitopen_a482` | 996 / 994 / 862 | 3 / 0 / 2 | 0.445188 | -2 / -1 / -2 |
| C1 | `fitstatic_a482` | 997 / 993 / 861 | 4 / 0 / 1 | 0.445656 | -3 / -1 / -1 |
| C1 | `fitblind_a482` | 998 / 992 / 862 | 5 / 0 / 2 | 0.445945 | -4 / -2 / -2 |
| C1 | `fitnodir_a482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445898 | -3 / -2 / -2 |
| C1 | `fitcommon_a482` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445529 | -2 / -2 / -2 |
| C1 | `spread482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445906 | -3 / -2 / -2 |
| C1 | `held_b482` | 995 / 995 / 861 | 3 / 0 / 1 | 0.444976 | -2 / -2 / -1 |
| C1 | `open_b482` | 994 / 994 / 860 | 2 / 0 / 0 | 0.444976 | -1 / -1 / 0 |
| C1 | `static_b482` | 996 / 993 / 861 | 17 / 2 / 3 | 0.445925 | -3 / -2 / -1 |
| C1 | `blind_b482` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445437 | -2 / -2 / -2 |
| C1 | `flip_b482` | 995 / 995 / 861 | 5 / 0 / 1 | 0.445105 | -2 / -3 / -1 |
| C1 | `reverse_b482` | 996 / 993 / 861 | 2 / 0 / 1 | 0.445638 | -2 / -1 / -1 |
| C1 | `roll_b482` | 993 / 1000 / 865 | 20 / 3 / 8 | 0.445799 | -1 / -8 / -5 |
| C1 | `noverify_b482` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_b482` | 995 / 995 / 861 | 3 / 0 / 1 | 0.444998 | -2 / -2 / -1 |
| C1 | `zero_b482` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_b482` | 995 / 995 / 862 | 4 / 0 / 2 | 0.445359 | -2 / -3 / -2 |
| C1 | `skipfirst_b482` | 996 / 994 / 862 | 3 / 0 / 2 | 0.445454 | -2 / -2 / -2 |
| C1 | `pulse_b482` | 994 / 996 / 861 | 4 / 0 / 1 | 0.444896 | -1 / -3 / -1 |
| C1 | `nodir_b482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445781 | -3 / -2 / -2 |
| C1 | `plain_b482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445786 | -3 / -2 / -2 |
| C1 | `common_b482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445840 | -3 / -2 / -2 |
| C1 | `against_b482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.446060 | -3 / -2 / -2 |
| C1 | `offset_b482` | 993 / 995 / 860 | 3 / 0 / 0 | 0.444700 | 0 / -2 / 0 |
| C1 | `opposite_b482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445988 | -3 / -2 / -2 |
| C1 | `rawrank_b482` | 995 / 997 / 862 | 5 / 0 / 2 | 0.444901 | -1 / -4 / -2 |
| C1 | `fitopen_b482` | 995 / 995 / 862 | 8 / 1 / 3 | 0.444577 | -3 / -2 / -3 |
| C1 | `fitstatic_b482` | 997 / 991 / 861 | 4 / 0 / 1 | 0.445310 | -3 / 0 / -1 |
| C1 | `fitblind_b482` | 998 / 992 / 862 | 5 / 0 / 2 | 0.445945 | -4 / -2 / -2 |
| C1 | `fitnodir_b482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445898 | -3 / -2 / -2 |
| C1 | `fitcommon_b482` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445532 | -2 / -2 / -2 |
| C1 | `fitrawrank_b482` | 994 / 997 / 863 | 6 / 1 / 4 | 0.444535 | -1 / -4 / -3 |
| C1 | `ranking482` | 996 / 995 / 862 | 7 / 0 / 2 | 0.445309 | -2 / -4 / -2 |
| C1 | `held_c482` | 997 / 991 / 861 | 7 / 0 / 1 | 0.444692 | -4 / 0 / -1 |
| C1 | `open_c482` | 995 / 992 / 860 | 10 / 1 / 1 | 0.444799 | -2 / -1 / 0 |
| C1 | `static_c482` | 997 / 993 / 862 | 18 / 2 / 4 | 0.446726 | -4 / -3 / -2 |
| C1 | `blind_c482` | 996 / 994 / 862 | 3 / 0 / 2 | 0.445615 | -2 / -2 / -2 |
| C1 | `flip_c482` | 999 / 994 / 863 | 18 / 2 / 5 | 0.445164 | -7 / -4 / -4 |
| C1 | `reverse_c482` | 995 / 993 / 860 | 4 / 1 / 1 | 0.446400 | -2 / -1 / -1 |
| C1 | `roll_c482` | 987 / 996 / 859 | 24 / 8 / 7 | 0.448830 | 4 / -4 / -1 |
| C1 | `noverify_c482` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_c482` | 995 / 995 / 861 | 3 / 0 / 1 | 0.445040 | -2 / -2 / -1 |
| C1 | `zero_c482` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_c482` | 996 / 992 / 861 | 7 / 1 / 2 | 0.445499 | -3 / -2 / -1 |
| C1 | `skipfirst_c482` | 997 / 989 / 861 | 8 / 0 / 1 | 0.445312 | -4 / 1 / -1 |
| C1 | `pulse_c482` | 994 / 996 / 861 | 4 / 0 / 1 | 0.444957 | -1 / -3 / -1 |
| C1 | `nodir_c482` | 994 / 992 / 860 | 8 / 2 / 2 | 0.446163 | -1 / -1 / -1 |
| C1 | `plain_c482` | 993 / 991 / 859 | 9 / 3 / 2 | 0.446098 | 0 / 0 / 0 |
| C1 | `common_c482` | 994 / 992 / 860 | 8 / 2 / 2 | 0.446210 | -1 / -1 / -1 |
| C1 | `against_c482` | 996 / 992 / 862 | 6 / 0 / 2 | 0.447132 | -2 / -2 / -2 |
| C1 | `offset_c482` | 998 / 996 / 864 | 15 / 1 / 5 | 0.444301 | -5 / -5 / -4 |
| C1 | `opposite_c482` | 998 / 992 / 862 | 5 / 0 / 2 | 0.446987 | -4 / -2 / -2 |
| C1 | `rawrank_c482` | 997 / 988 / 860 | 11 / 1 / 1 | 0.444793 | -4 / 3 / -1 |
| C1 | `pooled_c482` | 998 / 994 / 863 | 8 / 0 / 3 | 0.444563 | -4 / -3 / -3 |
| C1 | `unit_c482` | 992 / 995 / 861 | 30 / 8 / 9 | 0.446561 | 1 / -5 / -3 |
| C1 | `centered_c482` | 996 / 993 / 861 | 9 / 1 / 2 | 0.445762 | -3 / -2 / -1 |
| C1 | `fitopen_c482` | 1000 / 994 / 864 | 15 / 1 / 5 | 0.444622 | -6 / -3 / -4 |
| C1 | `fitstatic_c482` | 997 / 992 / 860 | 6 / 1 / 1 | 0.447661 | -3 / -1 / -1 |
| C1 | `fitblind_c482` | 998 / 992 / 862 | 5 / 0 / 2 | 0.445945 | -4 / -2 / -2 |
| C1 | `fitnodir_c482` | 997 / 993 / 862 | 4 / 0 / 2 | 0.445898 | -3 / -2 / -2 |
| C1 | `fitcommon_c482` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445532 | -2 / -2 / -2 |
| C1 | `fitrawrank_c482` | 992 / 991 / 860 | 15 / 3 / 3 | 0.445851 | 0 / -1 / -1 |
| C1 | `fitpooled_c482` | 997 / 995 / 863 | 7 / 0 / 3 | 0.444745 | -3 / -3 / -3 |
| C1 | `fitunit_c482` | 994 / 994 / 860 | 2 / 1 / 1 | 0.446417 | -1 / -1 / -1 |
| C1 | `absolute482` | 995 / 991 / 861 | 12 / 1 / 2 | 0.445207 | -2 / 0 / -2 |
| C1 | `held_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445089 | -1 / -1 / -1 |
| C1 | `open_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445088 | -1 / -1 / -1 |
| C1 | `static_a483` | 995 / 995 / 861 | 4 / 0 / 1 | 0.445329 | -2 / -3 / -1 |
| C1 | `blind_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445105 | -1 / -1 / -1 |
| C1 | `flip_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445071 | -1 / -1 / -1 |
| C1 | `reverse_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445071 | -1 / -1 / -1 |
| C1 | `roll_a483` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445036 | -2 / -2 / -2 |
| C1 | `noverify_a483` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445084 | -1 / -1 / -1 |
| C1 | `zero_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445121 | -1 / -1 / -1 |
| C1 | `skipfirst_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445097 | -1 / -1 / -1 |
| C1 | `pulse_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445110 | -1 / -1 / -1 |
| C1 | `nodir_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445105 | -1 / -1 / -1 |
| C1 | `plain_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445097 | -1 / -1 / -1 |
| C1 | `opposite_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445087 | -1 / -1 / -1 |
| C1 | `scoreonly_a483` | 1001 / 998 / 868 | 24 / 4 / 12 | 0.444828 | -7 / -7 / -9 |
| C1 | `tagonly_a483` | 996 / 995 / 862 | 2 / 0 / 2 | 0.445258 | -2 / -2 / -2 |
| C1 | `tagcenter_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445112 | -1 / -1 / -1 |
| C1 | `scorecenter_a483` | 997 / 994 / 862 | 8 / 0 / 2 | 0.444902 | -3 / -3 / -2 |
| C1 | `raw_a483` | 997 / 994 / 862 | 8 / 0 / 2 | 0.444908 | -3 / -3 / -2 |
| C1 | `independent_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `constant_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fitopen_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445087 | -1 / -1 / -1 |
| C1 | `fitscoreonly_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445757 | -1 / -1 / -1 |
| C1 | `fittagcenter_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445182 | -1 / -1 / -1 |
| C1 | `fitscorecenter_a483` | 997 / 994 / 863 | 7 / 0 / 3 | 0.444824 | -4 / -3 / -3 |
| C1 | `fitnodir_a483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445094 | -1 / -1 / -1 |
| C1 | `interaction483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445118 | -1 / -1 / -1 |
| C1 | `held_b483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445202 | -1 / -1 / -1 |
| C1 | `open_b483` | 994 / 993 / 860 | 0 / 0 / 0 | 0.445278 | 0 / 0 / 0 |
| C1 | `static_b483` | 995 / 991 / 859 | 4 / 1 / 0 | 0.449334 | -2 / 1 / 0 |
| C1 | `blind_b483` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447291 | -1 / -2 / -1 |
| C1 | `flip_b483` | 994 / 995 / 861 | 4 / 1 / 2 | 0.445600 | -1 / -3 / -2 |
| C1 | `reverse_b483` | 994 / 995 / 861 | 4 / 1 / 2 | 0.445600 | -1 / -3 / -2 |
| C1 | `roll_b483` | 995 / 993 / 860 | 6 / 2 / 2 | 0.447764 | -1 / -1 / -1 |
| C1 | `noverify_b483` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_b483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445038 | -1 / -1 / -1 |
| C1 | `zero_b483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_b483` | 993 / 993 / 859 | 1 / 1 / 0 | 0.446917 | 0 / 0 / 0 |
| C1 | `skipfirst_b483` | 994 / 994 / 860 | 1 / 0 / 0 | 0.447170 | 0 / -1 / 0 |
| C1 | `pulse_b483` | 993 / 993 / 859 | 1 / 1 / 0 | 0.445286 | 0 / 0 / 0 |
| C1 | `nodir_b483` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447307 | -1 / -2 / -1 |
| C1 | `plain_b483` | 994 / 993 / 860 | 0 / 0 / 0 | 0.445476 | 0 / 0 / 0 |
| C1 | `opposite_b483` | 994 / 993 / 860 | 2 / 1 / 1 | 0.446864 | -1 / -1 / -1 |
| C1 | `scoreonly_b483` | 988 / 988 / 855 | 43 / 18 / 13 | 0.458377 | 3 / 2 / 1 |
| C1 | `tagonly_b483` | 992 / 986 / 855 | 14 / 7 / 2 | 0.455297 | 1 / 4 / 2 |
| C1 | `tagcenter_b483` | 995 / 995 / 861 | 13 / 1 / 2 | 0.447321 | -2 / -4 / -1 |
| C1 | `scorecenter_b483` | 993 / 990 / 855 | 32 / 14 / 9 | 0.453647 | 0 / 0 / 2 |
| C1 | `raw_b483` | 992 / 991 / 856 | 36 / 13 / 9 | 0.455353 | 0 / -1 / 0 |
| C1 | `independent_b483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `constant_b483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fixed_b483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445223 | -1 / -1 / -1 |
| C1 | `minority_b483` | 993 / 990 / 859 | 13 / 3 / 2 | 0.452085 | 0 / 1 / -1 |
| C1 | `fitopen_b483` | 995 / 993 / 861 | 1 / 0 / 1 | 0.445220 | -1 / 0 / -1 |
| C1 | `fitscoreonly_b483` | 996 / 994 / 862 | 8 / 1 / 3 | 0.445536 | -2 / -2 / -2 |
| C1 | `fittagcenter_b483` | 992 / 993 / 858 | 4 / 2 / 0 | 0.447132 | 1 / -1 / 1 |
| C1 | `fitscorecenter_b483` | 997 / 992 / 862 | 5 / 0 / 2 | 0.444938 | -3 / -1 / -2 |
| C1 | `fitnodir_b483` | 992 / 992 / 857 | 4 / 3 / 0 | 0.447841 | 1 / 0 / 2 |
| C1 | `normalized483` | 994 / 992 / 859 | 1 / 1 / 0 | 0.447348 | 0 / 0 / 0 |
| C1 | `held_c483` | 994 / 995 / 861 | 2 / 0 / 1 | 0.445555 | -1 / -2 / -1 |
| C1 | `open_c483` | 996 / 994 / 862 | 2 / 0 / 2 | 0.445148 | -2 / -1 / -2 |
| C1 | `static_c483` | 996 / 991 / 859 | 10 / 3 / 2 | 0.450059 | -3 / 1 / 0 |
| C1 | `blind_c483` | 994 / 993 / 860 | 0 / 0 / 0 | 0.446122 | 0 / 0 / 0 |
| C1 | `flip_c483` | 994 / 996 / 862 | 5 / 1 / 3 | 0.445735 | -2 / -3 / -2 |
| C1 | `reverse_c483` | 993 / 995 / 861 | 4 / 1 / 2 | 0.445707 | -1 / -2 / -1 |
| C1 | `roll_c483` | 995 / 995 / 860 | 7 / 2 / 2 | 0.447516 | -2 / -3 / -1 |
| C1 | `noverify_c483` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_c483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445002 | -1 / -1 / -1 |
| C1 | `zero_c483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_c483` | 990 / 993 / 857 | 4 / 3 / 0 | 0.447240 | 2 / -1 / 1 |
| C1 | `skipfirst_c483` | 993 / 992 / 859 | 1 / 1 / 0 | 0.447046 | 0 / 0 / 0 |
| C1 | `pulse_c483` | 992 / 994 / 859 | 2 / 1 / 0 | 0.445348 | 1 / -1 / 0 |
| C1 | `nodir_c483` | 994 / 994 / 860 | 1 / 0 / 0 | 0.446835 | 0 / -1 / 0 |
| C1 | `plain_c483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445389 | -1 / -1 / -1 |
| C1 | `opposite_c483` | 993 / 994 / 860 | 5 / 2 / 2 | 0.445791 | -1 / -1 / -1 |
| C1 | `scoreonly_c483` | 985 / 990 / 855 | 44 / 19 / 14 | 0.455169 | 6 / -1 / 2 |
| C1 | `tagonly_c483` | 992 / 987 / 855 | 13 / 7 / 2 | 0.454990 | 1 / 3 / 2 |
| C1 | `tagcenter_c483` | 996 / 989 / 858 | 10 / 4 / 2 | 0.450029 | -2 / 1 / 1 |
| C1 | `scorecenter_c483` | 998 / 987 / 858 | 37 / 13 / 11 | 0.451936 | -7 / 3 / -1 |
| C1 | `raw_c483` | 995 / 984 / 855 | 34 / 13 / 8 | 0.453981 | -3 / 5 / 1 |
| C1 | `independent_c483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `constant_c483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `fixed_c483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445167 | -1 / -1 / -1 |
| C1 | `minority_c483` | 993 / 990 / 859 | 13 / 3 / 2 | 0.452085 | 0 / 1 / -1 |
| C1 | `always_c483` | 991 / 993 / 857 | 5 / 3 / 0 | 0.447927 | 1 / -1 / 1 |
| C1 | `invertgate_c483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445125 | -1 / -1 / -1 |
| C1 | `flatgate_c483` | 991 / 993 / 857 | 5 / 3 / 0 | 0.447867 | 1 / -1 / 1 |
| C1 | `nohistory_c483` | 992 / 993 / 858 | 4 / 2 / 0 | 0.447492 | 1 / -1 / 1 |
| C1 | `fitopen_c483` | 996 / 994 / 862 | 2 / 0 / 2 | 0.445106 | -2 / -1 / -2 |
| C1 | `fitscoreonly_c483` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445087 | -1 / -1 / -1 |
| C1 | `fittagcenter_c483` | 994 / 994 / 860 | 3 / 1 / 1 | 0.445770 | -1 / -2 / -1 |
| C1 | `fitscorecenter_c483` | 996 / 994 / 862 | 3 / 0 / 2 | 0.444981 | -2 / -2 / -2 |
| C1 | `fitnodir_c483` | 992 / 992 / 857 | 4 / 3 / 0 | 0.447589 | 1 / 0 / 2 |
| C1 | `fitflatgate_c483` | 992 / 992 / 858 | 3 / 2 / 0 | 0.447410 | 1 / 0 / 1 |
| C1 | `fitnohistory_c483` | 992 / 992 / 858 | 3 / 2 / 0 | 0.447365 | 1 / 0 / 1 |
| C1 | `gated483` | 991 / 992 / 857 | 4 / 3 / 0 | 0.447770 | 1 / 0 / 1 |
| C1 | `held_a484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445307 | -1 / -1 / -1 |
| C1 | `open_a484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.445312 | 0 / 0 / 0 |
| C1 | `static_a484` | 994 / 990 / 859 | 8 / 2 / 1 | 0.449949 | -1 / 2 / 0 |
| C1 | `blind_a484` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447840 | -1 / -2 / -1 |
| C1 | `flip_a484` | 996 / 995 / 862 | 4 / 1 / 3 | 0.445353 | -2 / -2 / -2 |
| C1 | `reverse_a484` | 996 / 995 / 862 | 4 / 1 / 3 | 0.445353 | -2 / -2 / -2 |
| C1 | `roll_a484` | 997 / 994 / 862 | 9 / 1 / 3 | 0.447310 | -4 / -3 / -2 |
| C1 | `noverify_a484` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_a484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `zero_a484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_a484` | 994 / 993 / 859 | 4 / 2 / 1 | 0.447468 | -1 / -1 / 0 |
| C1 | `skipfirst_a484` | 994 / 993 / 859 | 4 / 2 / 1 | 0.447948 | -1 / -1 / 0 |
| C1 | `pulse_a484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445090 | -1 / -1 / -1 |
| C1 | `nodir_a484` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447840 | -1 / -2 / -1 |
| C1 | `plain_a484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445522 | -1 / -1 / -1 |
| C1 | `opposite_a484` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447694 | -1 / -2 / -1 |
| C1 | `firstflip_a484` | 994 / 993 / 859 | 4 / 2 / 1 | 0.447954 | -1 / -1 / 0 |
| C1 | `alternate_a484` | 994 / 993 / 859 | 4 / 2 / 1 | 0.447949 | -1 / -1 / 0 |
| C1 | `between_a484` | 992 / 992 / 857 | 4 / 3 / 0 | 0.448424 | 1 / 0 / 2 |
| C1 | `global_a484` | 992 / 992 / 857 | 4 / 3 / 0 | 0.448422 | 1 / 0 / 2 |
| C1 | `firstscore_a484` | 994 / 992 / 859 | 3 / 2 / 1 | 0.447951 | -1 / 0 / 0 |
| C1 | `firsttag_a484` | 994 / 993 / 859 | 4 / 2 / 1 | 0.447949 | -1 / -1 / 0 |
| C1 | `firstplain_a484` | 994 / 993 / 859 | 4 / 2 / 1 | 0.447947 | -1 / -1 / 0 |
| C1 | `skipread_a484` | 994 / 993 / 859 | 4 / 2 / 1 | 0.447474 | -1 / -1 / 0 |
| C1 | `fitopen_a484` | 996 / 994 / 862 | 2 / 0 / 2 | 0.445237 | -2 / -1 / -2 |
| C1 | `fitbetween_a484` | 994 / 992 / 859 | 1 / 1 / 0 | 0.447475 | 0 / 0 / 0 |
| C1 | `fitfirstscore_a484` | 995 / 993 / 860 | 2 / 1 / 1 | 0.447539 | -1 / -1 / -1 |
| C1 | `fitfirsttag_a484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.447513 | -1 / -1 / -1 |
| C1 | `fitnodir_a484` | 993 / 993 / 859 | 5 / 2 / 1 | 0.448135 | 0 / -1 / 0 |
| C1 | `within484` | 994 / 993 / 859 | 4 / 2 / 1 | 0.447942 | -1 / -1 / 0 |
| C1 | `held_b484` | 994 / 995 / 861 | 2 / 0 / 1 | 0.445120 | -1 / -2 / -1 |
| C1 | `open_b484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.445296 | 0 / 0 / 0 |
| C1 | `static_b484` | 994 / 995 / 860 | 5 / 1 / 1 | 0.449889 | -1 / -2 / -1 |
| C1 | `blind_b484` | 994 / 992 / 859 | 1 / 1 / 0 | 0.447854 | 0 / 0 / 0 |
| C1 | `flip_b484` | 996 / 997 / 863 | 4 / 0 / 3 | 0.445070 | -3 / -4 / -3 |
| C1 | `reverse_b484` | 996 / 997 / 863 | 4 / 0 / 3 | 0.445070 | -3 / -4 / -3 |
| C1 | `roll_b484` | 998 / 994 / 862 | 6 / 0 / 2 | 0.447711 | -4 / -3 / -2 |
| C1 | `noverify_b484` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_b484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `zero_b484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_b484` | 994 / 992 / 859 | 3 / 2 / 1 | 0.447447 | -1 / 0 / 0 |
| C1 | `skipfirst_b484` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447643 | -1 / -2 / -1 |
| C1 | `pulse_b484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.445257 | 0 / 0 / 0 |
| C1 | `nodir_b484` | 993 / 991 / 858 | 2 / 2 / 0 | 0.447920 | 0 / 1 / 1 |
| C1 | `plain_b484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445534 | -1 / -1 / -1 |
| C1 | `opposite_b484` | 993 / 991 / 858 | 2 / 2 / 0 | 0.448010 | 0 / 1 / 1 |
| C1 | `firstflip_b484` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447515 | -1 / -2 / -1 |
| C1 | `alternate_b484` | 994 / 992 / 859 | 1 / 1 / 0 | 0.447477 | 0 / 0 / 0 |
| C1 | `between_b484` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447881 | -1 / -2 / -1 |
| C1 | `global_b484` | 994 / 993 / 859 | 2 / 1 / 0 | 0.447990 | 0 / -1 / 0 |
| C1 | `firstscore_b484` | 992 / 992 / 858 | 6 / 2 / 0 | 0.447655 | 1 / 0 / 1 |
| C1 | `firsttag_b484` | 993 / 991 / 858 | 2 / 2 / 0 | 0.447900 | 0 / 1 / 1 |
| C1 | `firstplain_b484` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447658 | -1 / -2 / -1 |
| C1 | `skipread_b484` | 994 / 993 / 859 | 4 / 2 / 1 | 0.447282 | -1 / -1 / 0 |
| C1 | `pairwise_b484` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447639 | -1 / -2 / -1 |
| C1 | `wire_b484` | 995 / 994 / 860 | 3 / 1 / 1 | 0.447639 | -1 / -2 / -1 |
| C1 | `bit_b484` | 994 / 993 / 859 | 2 / 1 / 0 | 0.447795 | 0 / -1 / 0 |
| C1 | `fitopen_b484` | 996 / 994 / 862 | 2 / 0 / 2 | 0.445237 | -2 / -1 / -2 |
| C1 | `fitbetween_b484` | 992 / 994 / 859 | 2 / 1 / 0 | 0.447262 | 1 / -1 / 0 |
| C1 | `fitfirstscore_b484` | 994 / 990 / 860 | 7 / 1 / 1 | 0.445690 | -1 / 1 / -1 |
| C1 | `fitfirsttag_b484` | 993 / 992 / 859 | 1 / 1 / 0 | 0.447653 | 0 / 0 / 0 |
| C1 | `fitnodir_b484` | 992 / 992 / 858 | 4 / 2 / 0 | 0.448178 | 1 / 0 / 1 |
| C1 | `fitpairwise_b484` | 994 / 993 / 859 | 4 / 2 / 1 | 0.447942 | -1 / -1 / 0 |
| C1 | `classes484` | 994 / 993 / 859 | 2 / 1 / 0 | 0.447795 | 0 / -1 / 0 |
| C1 | `held_c484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.445350 | 0 / 0 / 0 |
| C1 | `open_c484` | 996 / 994 / 862 | 2 / 0 / 2 | 0.445274 | -2 / -1 / -2 |
| C1 | `static_c484` | 996 / 995 / 863 | 5 / 0 / 3 | 0.447524 | -3 / -2 / -3 |
| C1 | `blind_c484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.446151 | 0 / 0 / 0 |
| C1 | `flip_c484` | 994 / 996 / 861 | 3 / 0 / 1 | 0.445265 | -1 / -3 / -1 |
| C1 | `reverse_c484` | 994 / 996 / 861 | 3 / 0 / 1 | 0.445266 | -1 / -3 / -1 |
| C1 | `roll_c484` | 996 / 992 / 861 | 6 / 1 / 2 | 0.446733 | -3 / 0 / -1 |
| C1 | `noverify_c484` | 994 / 989 / 850 | 36 / 15 / 5 | 0.454767 | -1 / 0 / 7 |
| C1 | `cut_c484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `zero_c484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445092 | -1 / -1 / -1 |
| C1 | `pastonly_c484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.446082 | -1 / -1 / -1 |
| C1 | `skipfirst_c484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.446417 | 0 / 0 / 0 |
| C1 | `pulse_c484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445194 | -1 / -1 / -1 |
| C1 | `nodir_c484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.446342 | 0 / 0 / 0 |
| C1 | `plain_c484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.445350 | 0 / 0 / 0 |
| C1 | `opposite_c484` | 995 / 996 / 862 | 4 / 0 / 2 | 0.445688 | -2 / -3 / -2 |
| C1 | `firstflip_c484` | 994 / 994 / 860 | 1 / 0 / 0 | 0.446336 | 0 / -1 / 0 |
| C1 | `alternate_c484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.446409 | 0 / 0 / 0 |
| C1 | `between_c484` | 993 / 993 / 859 | 4 / 2 / 1 | 0.446689 | 0 / -1 / 0 |
| C1 | `global_c484` | 993 / 993 / 859 | 2 / 1 / 0 | 0.446388 | 0 / -1 / 0 |
| C1 | `firstscore_c484` | 996 / 994 / 861 | 3 / 0 / 1 | 0.446467 | -2 / -2 / -1 |
| C1 | `firsttag_c484` | 996 / 995 / 862 | 5 / 1 / 3 | 0.446206 | -2 / -2 / -2 |
| C1 | `firstplain_c484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.446461 | -1 / -1 / -1 |
| C1 | `skipread_c484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.445982 | -1 / -1 / -1 |
| C1 | `pairwise_c484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.446417 | 0 / 0 / 0 |
| C1 | `wire_c484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.446417 | 0 / 0 / 0 |
| C1 | `bit_c484` | 994 / 993 / 860 | 0 / 0 / 0 | 0.446483 | 0 / 0 / 0 |
| C1 | `flat_c484` | 996 / 994 / 862 | 3 / 0 / 2 | 0.446481 | -2 / -1 / -2 |
| C1 | `nomoments_c484` | 994 / 992 / 860 | 1 / 0 / 0 | 0.446458 | 0 / 0 / 0 |
| C1 | `regular_c484` | 994 / 994 / 860 | 2 / 1 / 1 | 0.446125 | 0 / -1 / 0 |
| C1 | `fitopen_c484` | 996 / 994 / 862 | 2 / 0 / 2 | 0.445237 | -2 / -1 / -2 |
| C1 | `fitbetween_c484` | 992 / 994 / 859 | 2 / 1 / 0 | 0.447262 | 1 / -1 / 0 |
| C1 | `fitfirstscore_c484` | 995 / 992 / 861 | 3 / 0 / 1 | 0.447530 | -1 / 0 / -1 |
| C1 | `fitfirsttag_c484` | 994 / 991 / 859 | 4 / 2 / 1 | 0.447898 | -1 / 1 / 0 |
| C1 | `fitnodir_c484` | 991 / 990 / 857 | 5 / 3 / 0 | 0.448169 | 2 / 2 / 2 |
| C1 | `fitpairwise_c484` | 995 / 995 / 861 | 2 / 0 / 1 | 0.447299 | -1 / -2 / -1 |
| C1 | `fitflat_c484` | 994 / 991 / 859 | 2 / 1 / 0 | 0.447734 | 0 / 1 / 0 |
| C1 | `fitnomoments_c484` | 995 / 994 / 861 | 1 / 0 / 1 | 0.446455 | -1 / -1 / -1 |
| C1 | `switch_check` | 994 / 993 / 860 | 0 / 0 / 0 | 0.446465 | 0 / 0 / 0 |
| C1 | `repair_switch` | 995 / 995 / 862 | 16 / 6 / 8 | 0.443037 | -5 / -5 / -6 |
| C2 | `switch` | 990 / 1000 / 870 | 0 / 0 / 0 | 0.442653 | 0 / 0 / 0 |
| C2 | `adjust` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441972 | -8 / -6 / -6 |
| C2 | `single_gate` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441793 | -8 / -6 / -6 |
| C2 | `adapter` | 1000 / 997 / 873 | 61 / 21 / 24 | 0.446086 | -12 / -1 / -5 |
| C2 | `neutral` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441621 | -10 / -7 / -7 |
| C2 | `output_gate` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441591 | -10 / -7 / -7 |
| C2 | `full_neutral` | 998 / 1006 / 876 | 26 / 8 / 14 | 0.441680 | -9 / -7 / -7 |
| C2 | `full_gate` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441449 | -10 / -7 / -7 |
| C2 | `disabled` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441621 | -10 / -7 / -7 |
| C2 | `split_gate` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441408 | -10 / -7 / -7 |
| C2 | `mixture_neutral` | 998 / 1006 / 876 | 26 / 8 / 14 | 0.441552 | -9 / -7 / -7 |
| C2 | `mixture_gate` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441324 | -10 / -7 / -7 |
| C2 | `product_neutral` | 998 / 1006 / 876 | 26 / 8 / 14 | 0.441552 | -9 / -7 / -7 |
| C2 | `from_product` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441324 | -10 / -7 / -7 |
| C2 | `moment` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441687 | -10 / -7 / -7 |
| C2 | `once` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441631 | -10 / -7 / -7 |
| C2 | `pre_trust` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441409 | -10 / -7 / -7 |
| C2 | `local` | 1000 / 1007 / 877 | 27 / 8 / 15 | 0.441132 | -11 / -8 / -8 |
| C2 | `common` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441631 | -10 / -7 / -7 |
| C2 | `reverse_trust` | 999 / 1005 / 875 | 27 / 9 / 14 | 0.441854 | -10 / -6 / -6 |
| C2 | `swap_trust` | 999 / 1005 / 875 | 27 / 9 / 14 | 0.441594 | -10 / -6 / -6 |
| C2 | `single_given` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441751 | -8 / -6 / -6 |
| C2 | `full_given` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441480 | -10 / -7 / -7 |
| C2 | `single_common` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441965 | -8 / -6 / -6 |
| C2 | `split_common` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441631 | -10 / -7 / -7 |
| C2 | `full_common` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441682 | -10 / -7 / -7 |
| C2 | `gained` | 1000 / 1007 / 877 | 27 / 8 / 15 | 0.441229 | -11 / -8 / -8 |
| C2 | `online` | 1001 / 1008 / 878 | 28 / 8 / 16 | 0.440953 | -12 / -9 / -9 |
| C2 | `low_common` | 1001 / 1008 / 878 | 28 / 8 / 16 | 0.440995 | -12 / -9 / -9 |
| C2 | `centered` | 1001 / 1008 / 878 | 28 / 8 / 16 | 0.440986 | -12 / -9 / -9 |
| C2 | `ordered` | 1001 / 1008 / 878 | 28 / 8 / 16 | 0.441003 | -12 / -9 / -9 |
| C2 | `residual` | 1001 / 1008 / 878 | 28 / 8 / 16 | 0.440996 | -12 / -9 / -9 |
| C2 | `before_fixed` | 1000 / 1008 / 879 | 32 / 9 / 18 | 0.440171 | -11 / -10 / -10 |
| C2 | `before_soft` | 1001 / 1009 / 880 | 29 / 7 / 17 | 0.440186 | -12 / -11 / -11 |
| C2 | `before_choice` | 1001 / 1010 / 880 | 28 / 7 / 17 | 0.438999 | -12 / -11 / -11 |
| C2 | `past_median` | 1000 / 1008 / 879 | 32 / 9 / 18 | 0.440233 | -11 / -10 / -10 |
| C2 | `past_quantile` | 1000 / 1008 / 879 | 32 / 9 / 18 | 0.440175 | -11 / -10 / -10 |
| C2 | `past_choice` | 1000 / 1010 / 880 | 28 / 7 / 17 | 0.438928 | -11 / -11 / -11 |
| C2 | `output_d` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441581 | -10 / -7 / -7 |
| C2 | `constant` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441659 | -10 / -7 / -7 |
| C2 | `single_constant` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.442009 | -8 / -6 / -6 |
| C2 | `scaled` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441616 | -10 / -7 / -7 |
| C2 | `single_scaled` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441968 | -8 / -6 / -6 |
| C2 | `shadow` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441428 | -10 / -7 / -7 |
| C2 | `single_shadow` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441813 | -8 / -6 / -6 |
| C2 | `immediate` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441478 | -10 / -7 / -7 |
| C2 | `single_immediate` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441847 | -8 / -6 / -6 |
| C2 | `recent` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441522 | -10 / -7 / -7 |
| C2 | `priority` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441478 | -10 / -7 / -7 |
| C2 | `single_priority` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441847 | -8 / -6 / -6 |
| C2 | `older` | 998 / 1006 / 876 | 26 / 8 / 14 | 0.441544 | -9 / -7 / -7 |
| C2 | `single_older` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441932 | -8 / -6 / -6 |
| C2 | `mean_lag` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441409 | -10 / -7 / -7 |
| C2 | `single_mean_lag` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441793 | -8 / -6 / -6 |
| C2 | `hold_lag` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441472 | -10 / -7 / -7 |
| C2 | `single_hold_lag` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441844 | -8 / -6 / -6 |
| C2 | `independent_lag` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441409 | -10 / -7 / -7 |
| C2 | `single_independent_lag` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441793 | -8 / -6 / -6 |
| C2 | `updated` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441409 | -10 / -7 / -7 |
| C2 | `instant` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441693 | -10 / -7 / -7 |
| C2 | `locked` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441693 | -10 / -7 / -7 |
| C2 | `rho_only` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441621 | -10 / -7 / -7 |
| C2 | `first_only` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441709 | -10 / -7 / -7 |
| C2 | `no_first` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441575 | -10 / -7 / -7 |
| C2 | `inverse` | 999 / 1005 / 875 | 27 / 9 / 14 | 0.441664 | -10 / -6 / -6 |
| C2 | `mixed_start` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441575 | -10 / -7 / -7 |
| C2 | `signed466` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441726 | -10 / -7 / -7 |
| C2 | `free466` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441742 | -10 / -7 / -7 |
| C2 | `trust466` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441699 | -10 / -7 / -7 |
| C2 | `unweighted` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441651 | -10 / -7 / -7 |
| C2 | `current` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441643 | -10 / -7 / -7 |
| C2 | `expected` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441619 | -10 / -7 / -7 |
| C2 | `transfer` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441648 | -10 / -7 / -7 |
| C2 | `orthogonal` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441649 | -10 / -7 / -7 |
| C2 | `restricted` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441648 | -10 / -7 / -7 |
| C2 | `robust` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441649 | -10 / -7 / -7 |
| C2 | `parallel` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441651 | -10 / -7 / -7 |
| C2 | `restore_b` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441708 | -10 / -7 / -7 |
| C2 | `common_b` | 998 / 1006 / 876 | 26 / 8 / 14 | 0.441670 | -9 / -7 / -7 |
| C2 | `triplet` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441693 | -10 / -7 / -7 |
| C2 | `early_state` | 1000 / 1006 / 877 | 26 / 8 / 15 | 0.441836 | -10 / -7 / -8 |
| C2 | `early_weight` | 999 / 1006 / 876 | 26 / 8 / 14 | 0.441693 | -10 / -7 / -7 |
| C2 | `early_alone` | 1000 / 1006 / 877 | 26 / 8 / 15 | 0.441749 | -10 / -7 / -8 |
| C2 | `early_opposite` | 1000 / 1006 / 877 | 26 / 8 / 15 | 0.441785 | -10 / -7 / -8 |
| C2 | `early_swap` | 996 / 1006 / 875 | 23 / 7 / 12 | 0.441784 | -7 / -7 / -6 |
| C2 | `early_project` | 1000 / 1007 / 878 | 31 / 9 / 17 | 0.441910 | -11 / -8 / -9 |
| C2 | `early_once` | 998 / 1005 / 875 | 25 / 8 / 13 | 0.441837 | -9 / -6 / -6 |
| C2 | `early_exact` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441972 | -8 / -6 / -6 |
| C2 | `early_exact_head` | 997 / 1005 / 875 | 30 / 10 / 15 | 0.441966 | -8 / -6 / -6 |
| C2 | `always468` | 1000 / 1007 / 878 | 31 / 9 / 17 | 0.441910 | -11 / -8 / -9 |
| C2 | `recent468` | 999 / 1006 / 876 | 30 / 9 / 15 | 0.441740 | -10 / -8 / -7 |
| C2 | `opposite468` | 999 / 1003 / 875 | 25 / 8 / 13 | 0.441825 | -9 / -4 / -6 |
| C2 | `score468` | 998 / 1007 / 876 | 28 / 9 / 15 | 0.441950 | -8 / -8 / -7 |
| C2 | `half468` | 1000 / 1006 / 877 | 26 / 8 / 15 | 0.441838 | -10 / -7 / -8 |
| C2 | `anti468` | 1000 / 1006 / 877 | 26 / 8 / 15 | 0.441839 | -10 / -7 / -8 |
| C2 | `early` | 1000 / 1006 / 877 | 26 / 8 / 15 | 0.441837 | -10 / -7 / -8 |
| C2 | `stage_full` | 1000 / 1001 / 877 | 28 / 8 / 15 | 0.439813 | -11 / -2 / -8 |
| C2 | `stage_first` | 997 / 1005 / 877 | 23 / 7 / 14 | 0.439385 | -7 / -6 / -8 |
| C2 | `stage_drop` | 996 / 1003 / 876 | 23 / 8 / 14 | 0.439254 | -7 / -4 / -7 |
| C2 | `stage_inverse` | 994 / 1003 / 874 | 23 / 8 / 12 | 0.439377 | -5 / -4 / -5 |
| C2 | `stage_wire` | 999 / 1003 / 878 | 27 / 7 / 15 | 0.439676 | -11 / -4 / -9 |
| C2 | `phase112` | 993 / 998 / 871 | 10 / 4 / 5 | 0.440225 | -3 / 1 / -2 |
| C2 | `phase_a469` | 999 / 1003 / 878 | 27 / 7 / 15 | 0.439711 | -11 / -4 / -9 |
| C2 | `fold469` | 998 / 1002 / 877 | 28 / 8 / 15 | 0.439672 | -10 / -3 / -8 |
| C2 | `fold_first469` | 997 / 1005 / 877 | 23 / 7 / 14 | 0.439366 | -7 / -6 / -8 |
| C2 | `fold_drop469` | 996 / 1003 / 876 | 23 / 8 / 14 | 0.439235 | -7 / -4 / -7 |
| C2 | `fold_inverse469` | 994 / 1003 / 874 | 23 / 8 / 12 | 0.439423 | -5 / -4 / -5 |
| C2 | `answer_mean469` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439818 | -11 / -2 / -8 |
| C2 | `answer_odds469` | 1000 / 1003 / 878 | 24 / 7 / 15 | 0.439751 | -11 / -4 / -9 |
| C2 | `static469` | 997 / 1003 / 877 | 18 / 5 / 12 | 0.439766 | -8 / -4 / -8 |
| C2 | `anti469` | 997 / 1003 / 877 | 18 / 5 / 12 | 0.439763 | -8 / -4 / -8 |
| C2 | `remove469` | 999 / 1006 / 880 | 16 / 3 / 13 | 0.439707 | -9 / -6 / -9 |
| C2 | `reflect469` | 999 / 1005 / 879 | 17 / 4 / 13 | 0.439700 | -9 / -5 / -8 |
| C2 | `adaptive_full469` | 998 / 1002 / 877 | 18 / 5 / 12 | 0.439808 | -9 / -3 / -8 |
| C2 | `stage` | 997 / 1003 / 877 | 18 / 5 / 12 | 0.439775 | -8 / -4 / -8 |
| C2 | `switch_drop` | 999 / 1006 / 880 | 16 / 3 / 13 | 0.439624 | -9 / -6 / -9 |
| C2 | `switch_inverse` | 998 / 1006 / 879 | 15 / 3 / 12 | 0.439600 | -8 / -6 / -9 |
| C2 | `switch_erase` | 999 / 1004 / 879 | 20 / 5 / 14 | 0.439751 | -10 / -5 / -10 |
| C2 | `switch_alternate` | 998 / 1004 / 878 | 16 / 4 / 12 | 0.439889 | -8 / -4 / -8 |
| C2 | `persist_a470` | 997 / 1003 / 877 | 18 / 5 / 12 | 0.439740 | -8 / -4 / -8 |
| C2 | `full_a470` | 999 / 1000 / 876 | 20 / 6 / 12 | 0.439783 | -10 / -1 / -7 |
| C2 | `revisit_b470` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439727 | -11 / -2 / -8 |
| C2 | `reset_half470` | 997 / 1004 / 877 | 19 / 6 / 13 | 0.439828 | -8 / -5 / -8 |
| C2 | `remove_b470` | 1000 / 1007 / 881 | 17 / 3 / 14 | 0.439553 | -10 / -7 / -10 |
| C2 | `reflect_b470` | 998 / 1006 / 878 | 16 / 4 / 12 | 0.439575 | -8 / -6 / -8 |
| C2 | `compact_b470` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439714 | -11 / -2 / -8 |
| C2 | `full_b470` | 998 / 1002 / 877 | 24 / 7 / 14 | 0.439757 | -9 / -3 / -8 |
| C2 | `pooled_c470` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439687 | -11 / -2 / -8 |
| C2 | `reverse_c470` | 999 / 1000 / 876 | 24 / 8 / 14 | 0.439719 | -10 / -2 / -7 |
| C2 | `flat_c470` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439687 | -11 / -2 / -8 |
| C2 | `retain_c470` | 999 / 1000 / 876 | 24 / 8 / 14 | 0.439731 | -10 / -2 / -7 |
| C2 | `remove_c470` | 999 / 1006 / 880 | 18 / 4 / 14 | 0.439598 | -9 / -7 / -10 |
| C2 | `reflect_c470` | 997 / 1006 / 878 | 16 / 4 / 12 | 0.439598 | -7 / -7 / -8 |
| C2 | `ordered470` | 999 / 1000 / 876 | 24 / 8 / 14 | 0.439723 | -10 / -2 / -7 |
| C2 | `dense470` | 997 / 1001 / 876 | 25 / 8 / 14 | 0.439766 | -8 / -3 / -7 |
| C2 | `retain471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439695 | -11 / -2 / -8 |
| C2 | `remove471` | 1000 / 1007 / 881 | 17 / 3 / 14 | 0.439562 | -10 / -7 / -10 |
| C2 | `reflect471` | 998 / 1007 / 879 | 15 / 3 / 12 | 0.439563 | -8 / -7 / -9 |
| C2 | `reverse471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439687 | -11 / -2 / -8 |
| C2 | `evidence471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439687 | -11 / -2 / -8 |
| C2 | `dense_a471` | 998 / 1002 / 877 | 24 / 7 / 14 | 0.439729 | -9 / -3 / -8 |
| C2 | `flat_b471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439678 | -11 / -2 / -8 |
| C2 | `opposite_b471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439678 | -11 / -2 / -8 |
| C2 | `null_b471` | 1001 / 1003 / 879 | 23 / 6 / 15 | 0.439653 | -11 / -4 / -10 |
| C2 | `null_flat471` | 1001 / 1003 / 879 | 23 / 6 / 15 | 0.439653 | -11 / -4 / -10 |
| C2 | `mean_b471` | 1000 / 1002 / 878 | 22 / 6 / 14 | 0.439675 | -11 / -3 / -9 |
| C2 | `mean_flat471` | 1000 / 1002 / 878 | 22 / 6 / 14 | 0.439675 | -11 / -3 / -9 |
| C2 | `invert_b471` | 999 / 1001 / 877 | 23 / 7 / 14 | 0.439651 | -10 / -2 / -8 |
| C2 | `own_b471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439676 | -11 / -2 / -8 |
| C2 | `own_flat471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439676 | -11 / -2 / -8 |
| C2 | `own_null471` | 1001 / 1003 / 879 | 23 / 6 / 15 | 0.439653 | -11 / -4 / -10 |
| C2 | `own_null_flat471` | 1001 / 1003 / 879 | 23 / 6 / 15 | 0.439653 | -11 / -4 / -10 |
| C2 | `common_b471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439678 | -11 / -2 / -8 |
| C2 | `reverse_cell471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439671 | -11 / -2 / -8 |
| C2 | `all_cell471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439717 | -11 / -2 / -8 |
| C2 | `none_cell471` | 1001 / 1003 / 879 | 23 / 6 / 15 | 0.439668 | -11 / -4 / -10 |
| C2 | `null_cell471` | 1001 / 1003 / 879 | 23 / 6 / 15 | 0.439653 | -11 / -4 / -10 |
| C2 | `mean_cell471` | 1000 / 1002 / 878 | 22 / 6 / 14 | 0.439675 | -11 / -3 / -9 |
| C2 | `invert_cell471` | 999 / 1001 / 877 | 23 / 7 / 14 | 0.439651 | -10 / -2 / -8 |
| C2 | `cells_c471` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439685 | -11 / -2 / -8 |
| C2 | `fixed472` | 1000 / 1002 / 878 | 22 / 6 / 14 | 0.439679 | -11 / -3 / -9 |
| C2 | `reverse472` | 1000 / 1002 / 878 | 22 / 6 / 14 | 0.439677 | -11 / -3 / -9 |
| C2 | `always472` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439739 | -11 / -2 / -8 |
| C2 | `ignore472` | 1001 / 1003 / 879 | 23 / 6 / 15 | 0.439653 | -11 / -4 / -10 |
| C2 | `mean472` | 1000 / 1002 / 878 | 22 / 6 / 14 | 0.439675 | -11 / -3 / -9 |
| C2 | `null472` | 1001 / 1003 / 879 | 23 / 6 / 15 | 0.439653 | -11 / -4 / -10 |
| C2 | `inverse472` | 1000 / 1002 / 878 | 22 / 6 / 14 | 0.439676 | -11 / -3 / -9 |
| C2 | `carry472` | 1000 / 1002 / 878 | 22 / 6 / 14 | 0.439695 | -11 / -3 / -9 |
| C2 | `output472` | 1000 / 1001 / 877 | 23 / 7 / 14 | 0.439676 | -11 / -2 / -8 |
| C2 | `forecast_a472` | 1000 / 1002 / 878 | 22 / 6 / 14 | 0.439679 | -11 / -3 / -9 |
| C2 | `remember_b472` | 991 / 998 / 870 | 8 / 4 / 4 | 0.440561 | -1 / 1 / -1 |
| C2 | `walk_b472` | 993 / 1002 / 871 | 12 / 5 / 6 | 0.442390 | -4 / -3 / -2 |
| C2 | `locked_b472` | 992 / 1000 / 871 | 4 / 1 / 2 | 0.440224 | -2 / -1 / -2 |
| C2 | `equal_b472` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442019 | -2 / 0 / -2 |
| C2 | `opposite_b472` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.442300 | -3 / 0 / -2 |
| C2 | `scrub_b472` | 992 / 1001 / 871 | 6 / 2 / 3 | 0.441509 | -2 / -1 / -1 |
| C2 | `uniform_b472` | 992 / 1000 / 870 | 7 / 3 / 3 | 0.440396 | -2 / -1 / -1 |
| C2 | `out_b472` | 992 / 1000 / 871 | 4 / 1 / 2 | 0.440431 | -2 / -1 / -2 |
| C2 | `phase_b472` | 992 / 999 / 870 | 5 / 2 / 2 | 0.440663 | -2 / 0 / -1 |
| C2 | `fixed_c472` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442019 | -2 / 0 / -2 |
| C2 | `reverse_c472` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442030 | -2 / 0 / -2 |
| C2 | `remember_c472` | 991 / 998 / 870 | 8 / 4 / 4 | 0.440561 | -1 / 1 / -1 |
| C2 | `walk_c472` | 993 / 1002 / 871 | 12 / 5 / 6 | 0.442390 | -4 / -3 / -2 |
| C2 | `scrub_c472` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441996 | -3 / 0 / -2 |
| C2 | `uniform_c472` | 993 / 1000 / 870 | 9 / 4 / 4 | 0.441654 | -3 / -1 / -1 |
| C2 | `terminal_c472` | 994 / 1000 / 872 | 14 / 5 / 7 | 0.440494 | -5 / -1 / -3 |
| C2 | `out_c472` | 992 / 1000 / 871 | 4 / 1 / 2 | 0.440460 | -2 / -1 / -2 |
| C2 | `merge472` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `fixed_a473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442020 | -2 / 0 / -2 |
| C2 | `reverse_a473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442031 | -2 / 0 / -2 |
| C2 | `remember_a473` | 991 / 999 / 871 | 7 / 3 / 4 | 0.440563 | -1 / 0 / -2 |
| C2 | `walk_a473` | 993 / 1002 / 871 | 12 / 5 / 6 | 0.442390 | -4 / -3 / -2 |
| C2 | `static_a473` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441996 | -3 / 0 / -2 |
| C2 | `terminal_a473` | 994 / 1000 / 872 | 14 / 5 / 7 | 0.440494 | -5 / -1 / -3 |
| C2 | `output_a473` | 992 / 1000 / 871 | 4 / 1 / 2 | 0.440461 | -2 / -1 / -2 |
| C2 | `conditional473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `frozen_b473` | 997 / 1000 / 872 | 60 / 22 / 24 | 0.450261 | -9 / -4 / -4 |
| C2 | `reverse_b473` | 996 / 997 / 869 | 64 / 25 / 24 | 0.452064 | -9 / -1 / -2 |
| C2 | `recent_b473` | 998 / 1000 / 873 | 59 / 21 / 24 | 0.448878 | -9 / -4 / -5 |
| C2 | `permuted_b473` | 992 / 992 / 862 | 53 / 23 / 15 | 0.446364 | -4 / 4 / 5 |
| C2 | `static_b473` | 999 / 998 / 873 | 59 / 21 / 24 | 0.448769 | -10 / -3 / -5 |
| C2 | `output_b473` | 998 / 1000 / 873 | 61 / 22 / 25 | 0.449292 | -9 / -4 / -5 |
| C2 | `edge473` | 1001 / 1003 / 877 | 57 / 18 / 25 | 0.446363 | -12 / -6 / -9 |
| C2 | `frozen_c473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `negative_c473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441908 | -2 / 0 / -2 |
| C2 | `last_c473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442027 | -2 / 0 / -2 |
| C2 | `scramble_c473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442131 | -2 / 0 / -2 |
| C2 | `swap_c473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442030 | -2 / 0 / -2 |
| C2 | `mean_c473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441942 | -2 / 0 / -2 |
| C2 | `output_c473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441960 | -2 / 0 / -2 |
| C2 | `shared_c473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442078 | -2 / 0 / -2 |
| C2 | `transfer473` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442143 | -2 / 0 / -2 |
| C2 | `zero_a474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `reverse_a474` | 988 / 993 / 864 | 16 / 11 / 5 | 0.448833 | -1 / 2 / 2 |
| C2 | `no_check_a474` | 993 / 1002 / 874 | 18 / 6 / 10 | 0.441114 | -5 / -3 / -5 |
| C2 | `erase_a474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `start_a474` | 995 / 999 / 873 | 14 / 5 / 8 | 0.441301 | -6 / -1 / -4 |
| C2 | `static_a474` | 993 / 998 / 872 | 11 / 4 / 6 | 0.442446 | -4 / 0 / -3 |
| C2 | `output_a474` | 993 / 1002 / 874 | 18 / 6 / 10 | 0.441049 | -5 / -3 / -5 |
| C2 | `past474` | 993 / 1002 / 874 | 18 / 6 / 10 | 0.441056 | -5 / -3 / -5 |
| C2 | `zero_b474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `reverse_b474` | 992 / 998 / 870 | 4 / 2 / 2 | 0.442783 | -2 / 1 / -1 |
| C2 | `no_check_b474` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441588 | -3 / -1 / -3 |
| C2 | `erase_b474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `start_b474` | 993 / 999 / 872 | 13 / 5 / 7 | 0.444077 | -4 / 0 / -3 |
| C2 | `unlimited_b474` | 989 / 995 / 867 | 18 / 10 / 7 | 0.443399 | -1 / 3 / 1 |
| C2 | `output_b474` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441592 | -3 / -1 / -3 |
| C2 | `record0_b474` | 992 / 1000 / 871 | 5 / 2 / 3 | 0.441450 | -2 / -1 / -2 |
| C2 | `record1_b474` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441720 | -3 / -1 / -3 |
| C2 | `record2_b474` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441495 | -3 / -1 / -3 |
| C2 | `record3_b474` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441960 | -3 / -1 / -3 |
| C2 | `single474` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441604 | -3 / -1 / -3 |
| C2 | `still_c474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `inverse_c474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `erase_c474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `start_c474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `no_check_c474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `short_c474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `phase_c474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `output_c474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `initial_c474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `shared_c474` | 990 / 1000 / 870 | 12 / 5 / 5 | 0.441483 | -1 / -1 / -1 |
| C2 | `speed474` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `zero_a475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `reverse_a475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441920 | -2 / 0 / -2 |
| C2 | `rotate_a475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441923 | -2 / 0 / -2 |
| C2 | `cut_a475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `output_a475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441973 | -2 / 0 / -2 |
| C2 | `refit_a475` | 993 / 999 / 872 | 4 / 1 / 3 | 0.442386 | -3 / 0 / -3 |
| C2 | `one475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441935 | -2 / 0 / -2 |
| C2 | `zero_b475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `reverse_b475` | 992 / 1001 / 872 | 2 / 0 / 2 | 0.441894 | -2 / -1 / -2 |
| C2 | `rotate_b475` | 993 / 1001 / 873 | 5 / 1 / 4 | 0.441954 | -3 / -1 / -3 |
| C2 | `cut_b475` | 992 / 1000 / 872 | 4 / 1 / 3 | 0.441979 | -2 / -1 / -3 |
| C2 | `output_b475` | 992 / 1000 / 872 | 6 / 2 / 4 | 0.442499 | -2 / -1 / -3 |
| C2 | `refit_b475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441983 | -2 / 0 / -2 |
| C2 | `fixed_b475` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441982 | -1 / 0 / -1 |
| C2 | `locked_b475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `plane475` | 993 / 1001 / 873 | 5 / 1 / 4 | 0.442097 | -3 / -2 / -4 |
| C2 | `zero_c475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `reverse_c475` | 988 / 996 / 866 | 8 / 6 / 2 | 0.446000 | 0 / 1 / 1 |
| C2 | `rotate_c475` | 990 / 995 / 867 | 6 / 4 / 1 | 0.444103 | -1 / 0 / -1 |
| C2 | `cut_c475` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441846 | -2 / 0 / -2 |
| C2 | `output_c475` | 991 / 999 / 870 | 9 / 4 / 4 | 0.441083 | -2 / -1 / -1 |
| C2 | `refit_c475` | 992 / 999 / 870 | 10 / 4 / 4 | 0.441473 | -3 / -1 / -1 |
| C2 | `plain_c475` | 991 / 998 / 869 | 3 / 2 / 1 | 0.443035 | -1 / 1 / 0 |
| C2 | `learn_c475` | 992 / 1000 / 872 | 4 / 1 / 3 | 0.441427 | -2 / -1 / -2 |
| C2 | `euclid_c475` | 992 / 999 / 871 | 5 / 2 / 3 | 0.441303 | -2 / 0 / -2 |
| C2 | `local475` | 992 / 1001 / 872 | 5 / 1 / 3 | 0.441581 | -2 / -2 / -2 |
| C2 | `skip_a475` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `n_a476` | 988 / 990 / 864 | 14 / 8 / 2 | 0.447181 | -1 / 7 / 3 |
| C2 | `h_a476` | 993 / 998 / 872 | 5 / 1 / 3 | 0.444023 | -3 / 1 / -2 |
| C2 | `uniform_a476` | 991 / 996 / 869 | 6 / 3 / 2 | 0.443390 | -2 / 2 / 0 |
| C2 | `nov_a476` | 990 / 995 / 868 | 10 / 5 / 3 | 0.445448 | -2 / 3 / 0 |
| C2 | `non_a476` | 993 / 999 / 872 | 4 / 1 / 3 | 0.442111 | -3 / 0 / -2 |
| C2 | `noh_a476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442779 | -2 / 1 / -1 |
| C2 | `reverse_a476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442561 | -2 / 1 / -1 |
| C2 | `cut_a476` | 993 / 999 / 872 | 4 / 1 / 3 | 0.442001 | -3 / 0 / -2 |
| C2 | `late_a476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442769 | -2 / 1 / -1 |
| C2 | `output_a476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442829 | -2 / 1 / -1 |
| C2 | `update_a476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442852 | -2 / 1 / -1 |
| C2 | `refit_a476` | 991 / 997 / 869 | 7 / 4 / 3 | 0.443426 | -2 / 2 / 0 |
| C2 | `fork476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442825 | -2 / 1 / -1 |
| C2 | `n_b476` | 988 / 990 / 864 | 14 / 8 / 2 | 0.447181 | -1 / 7 / 3 |
| C2 | `h_b476` | 993 / 998 / 872 | 5 / 1 / 3 | 0.444023 | -3 / 1 / -2 |
| C2 | `uniform_b476` | 991 / 996 / 869 | 6 / 3 / 2 | 0.443390 | -2 / 2 / 0 |
| C2 | `nov_b476` | 989 / 993 / 866 | 11 / 6 / 2 | 0.445548 | -1 / 5 / 2 |
| C2 | `non_b476` | 993 / 999 / 872 | 4 / 1 / 3 | 0.442091 | -3 / 0 / -2 |
| C2 | `noh_b476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442659 | -2 / 1 / -1 |
| C2 | `reverse_b476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442650 | -2 / 1 / -1 |
| C2 | `cut_b476` | 993 / 999 / 872 | 4 / 1 / 3 | 0.441972 | -3 / 0 / -2 |
| C2 | `late_b476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442666 | -2 / 1 / -1 |
| C2 | `output_b476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442716 | -2 / 1 / -1 |
| C2 | `update_b476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442734 | -2 / 1 / -1 |
| C2 | `refit_b476` | 991 / 997 / 869 | 7 / 4 / 3 | 0.443271 | -2 / 2 / 0 |
| C2 | `d_b476` | 986 / 989 / 862 | 14 / 9 / 1 | 0.449023 | 0 / 8 / 4 |
| C2 | `four_b476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442830 | -2 / 1 / -1 |
| C2 | `minus_b476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442837 | -2 / 1 / -1 |
| C2 | `additive_b476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442771 | -2 / 1 / -1 |
| C2 | `learn_b476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442770 | -2 / 1 / -1 |
| C2 | `quad476` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442708 | -2 / 1 / -1 |
| C2 | `n_c476` | 988 / 990 / 864 | 14 / 8 / 2 | 0.447181 | -1 / 7 / 3 |
| C2 | `h_c476` | 993 / 998 / 872 | 5 / 1 / 3 | 0.444023 | -3 / 1 / -2 |
| C2 | `swap_c476` | 990 / 999 / 869 | 1 / 1 / 0 | 0.442456 | 0 / 0 / 0 |
| C2 | `noverify_c476` | 994 / 999 / 873 | 5 / 1 / 4 | 0.442444 | -4 / 0 / -3 |
| C2 | `noobs_c476` | 988 / 998 / 867 | 3 / 3 / 0 | 0.442985 | 1 / 0 / 1 |
| C2 | `reverse_c476` | 988 / 994 / 866 | 10 / 6 / 2 | 0.445072 | -1 / 3 / 1 |
| C2 | `cut_c476` | 993 / 999 / 872 | 4 / 1 / 3 | 0.442432 | -3 / 0 / -2 |
| C2 | `held_c476` | 989 / 997 / 868 | 7 / 4 / 2 | 0.445561 | 0 / 1 / 1 |
| C2 | `raw_c476` | 991 / 999 / 871 | 13 / 6 / 7 | 0.442984 | -2 / -1 / -2 |
| C2 | `fitnoverify_c476` | 994 / 999 / 873 | 5 / 1 / 4 | 0.442612 | -4 / 0 / -3 |
| C2 | `fitnoobs_c476` | 988 / 998 / 867 | 5 / 4 / 1 | 0.443152 | 0 / 0 / 0 |
| C2 | `fitheld_c476` | 989 / 998 / 868 | 6 / 4 / 2 | 0.443939 | 0 / 0 / 0 |
| C2 | `fitraw_c476` | 990 / 997 / 870 | 10 / 5 / 5 | 0.443988 | -2 / 1 / -2 |
| C2 | `signed476` | 989 / 998 / 868 | 4 / 3 / 1 | 0.443273 | 0 / 0 / 1 |
| C2 | `held_a477` | 990 / 991 / 863 | 17 / 10 / 3 | 0.446943 | -2 / 5 / 4 |
| C2 | `omit_a477` | 992 / 997 / 870 | 7 / 3 / 3 | 0.441165 | -2 / 1 / -1 |
| C2 | `prior_a477` | 992 / 997 / 870 | 7 / 3 / 3 | 0.441299 | -2 / 1 / -1 |
| C2 | `only_a477` | 993 / 994 / 867 | 11 / 5 / 2 | 0.444970 | -4 / 3 / 1 |
| C2 | `roll_a477` | 993 / 997 / 870 | 6 / 2 / 2 | 0.441937 | -3 / 1 / -1 |
| C2 | `double_a477` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.442673 | -3 / -1 / -3 |
| C2 | `reverse_a477` | 990 / 997 / 868 | 8 / 5 / 3 | 0.444711 | -1 / 1 / 0 |
| C2 | `cut_a477` | 994 / 999 / 873 | 5 / 1 / 4 | 0.442029 | -4 / 0 / -3 |
| C2 | `zero_a477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitheld_a477` | 992 / 996 / 867 | 10 / 5 / 2 | 0.444746 | -3 / 2 / 2 |
| C2 | `fitomit_a477` | 991 / 995 / 869 | 8 / 3 / 2 | 0.441808 | -2 / 3 / 0 |
| C2 | `fitprior_a477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441848 | -2 / 0 / -2 |
| C2 | `fitonly_a477` | 993 / 994 / 867 | 11 / 5 / 2 | 0.444313 | -4 / 3 / 1 |
| C2 | `source477` | 992 / 995 / 867 | 11 / 5 / 2 | 0.443204 | -4 / 3 / 1 |
| C2 | `held_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441990 | -2 / 0 / -2 |
| C2 | `free_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441948 | -2 / 0 / -2 |
| C2 | `prior_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441926 | -2 / 0 / -2 |
| C2 | `fixed_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441955 | -2 / 0 / -2 |
| C2 | `roll_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441929 | -2 / 0 / -2 |
| C2 | `mass_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `reverse_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441903 | -2 / 0 / -2 |
| C2 | `cut_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `zero_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitheld_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441935 | -2 / 0 / -2 |
| C2 | `fitfree_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441934 | -2 / 0 / -2 |
| C2 | `fitprior_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `fitfixed_b477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441954 | -2 / 0 / -2 |
| C2 | `bind477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441953 | -2 / 0 / -2 |
| C2 | `held_c477` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442020 | -2 / 1 / -2 |
| C2 | `shared_c477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441677 | -2 / 0 / -2 |
| C2 | `prior_c477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441640 | -2 / 0 / -2 |
| C2 | `noverify_c477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441888 | -2 / 0 / -2 |
| C2 | `both_c477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441772 | -2 / 0 / -2 |
| C2 | `roll_c477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441842 | -2 / 0 / -2 |
| C2 | `reverse_c477` | 991 / 998 / 870 | 4 / 2 / 2 | 0.442020 | -1 / 1 / -1 |
| C2 | `cut_c477` | 993 / 999 / 872 | 4 / 1 / 3 | 0.441932 | -3 / 0 / -3 |
| C2 | `zero_c477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitheld_c477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442149 | -2 / 0 / -2 |
| C2 | `fitshared_c477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441882 | -2 / 0 / -2 |
| C2 | `fitprior_c477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441699 | -2 / 0 / -2 |
| C2 | `fitnoverify_c477` | 991 / 999 / 870 | 4 / 2 / 2 | 0.441965 | -1 / 0 / -1 |
| C2 | `fitboth_c477` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441897 | -2 / 0 / -2 |
| C2 | `latent477` | 993 / 999 / 872 | 4 / 1 / 3 | 0.441706 | -3 / 0 / -3 |
| C2 | `held_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `open_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `shared_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `last_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `freeze_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `reverse_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `roll_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `noverify_a478` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `zero_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitopen_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitlast_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitshared_a478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `coupled478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `held_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `open_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `shared_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `last_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `freeze_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `reverse_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `roll_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `noverify_b478` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `zero_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitopen_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `fitlast_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitshared_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `plain_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `scaled_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `fixed_b478` | 994 / 1001 / 874 | 4 / 0 / 4 | 0.441927 | -4 / -1 / -4 |
| C2 | `fitplain_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitscaled_b478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `contrast478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `held_c478` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441897 | -3 / 0 / -2 |
| C2 | `open_c478` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441897 | -3 / 0 / -2 |
| C2 | `shared_c478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441902 | -2 / 0 / -2 |
| C2 | `last_c478` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441896 | -1 / 0 / -1 |
| C2 | `freeze_c478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441941 | -2 / 0 / -2 |
| C2 | `reverse_c478` | 993 / 999 / 872 | 4 / 1 / 3 | 0.441955 | -3 / 0 / -2 |
| C2 | `roll_c478` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441926 | -4 / 0 / -3 |
| C2 | `noverify_c478` | 989 / 986 / 861 | 48 / 20 / 11 | 0.452340 | -4 / 8 / 2 |
| C2 | `cut_c478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441930 | -2 / 0 / -2 |
| C2 | `zero_c478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitopen_c478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442046 | -2 / 0 / -1 |
| C2 | `fitlast_c478` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441881 | -1 / 0 / -1 |
| C2 | `fitshared_c478` | 994 / 999 / 872 | 6 / 2 / 4 | 0.441373 | -4 / 0 / -2 |
| C2 | `center_c478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `tied_c478` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441896 | -1 / 0 / -1 |
| C2 | `swap_c478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441945 | -2 / 0 / -2 |
| C2 | `fitcenter_c478` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fittied_c478` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441903 | -1 / 0 / -1 |
| C2 | `split478` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441897 | -1 / 0 / -1 |
| C2 | `held_a479` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441746 | -3 / 0 / -2 |
| C2 | `open_a479` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441755 | -3 / 0 / -2 |
| C2 | `shared_a479` | 991 / 999 / 870 | 4 / 2 / 2 | 0.440901 | -1 / 0 / -1 |
| C2 | `last_a479` | 993 / 999 / 873 | 6 / 1 / 4 | 0.441801 | -3 / 0 / -3 |
| C2 | `freeze_a479` | 996 / 1001 / 875 | 7 / 1 / 6 | 0.439729 | -6 / -1 / -5 |
| C2 | `reverse_a479` | 989 / 994 / 866 | 10 / 6 / 2 | 0.445546 | -1 / 4 / 2 |
| C2 | `roll_a479` | 992 / 1001 / 873 | 6 / 1 / 4 | 0.441973 | -2 / -2 / -3 |
| C2 | `noverify_a479` | 989 / 986 / 862 | 50 / 20 / 12 | 0.450927 | -4 / 8 / 1 |
| C2 | `cut_a479` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441858 | -2 / 0 / -2 |
| C2 | `zero_a479` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_a479` | 993 / 1001 / 873 | 5 / 1 / 4 | 0.441016 | -3 / -1 / -3 |
| C2 | `wide_a479` | 996 / 1002 / 876 | 13 / 3 / 9 | 0.441484 | -7 / -3 / -8 |
| C2 | `trust_a479` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440889 | -4 / -1 / -4 |
| C2 | `fitopen_a479` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441728 | -4 / 0 / -3 |
| C2 | `fitlast_a479` | 994 / 1001 / 874 | 4 / 0 / 4 | 0.441754 | -4 / -1 / -4 |
| C2 | `fitshared_a479` | 991 / 999 / 870 | 4 / 2 / 2 | 0.440949 | -1 / 0 / -1 |
| C2 | `fitwide_a479` | 995 / 1000 / 874 | 9 / 2 / 6 | 0.440874 | -5 / -1 / -5 |
| C2 | `fittrust_a479` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440886 | -4 / -1 / -4 |
| C2 | `motion479` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440890 | -4 / -1 / -4 |
| C2 | `held_b479` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441650 | -4 / 0 / -3 |
| C2 | `open_b479` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441658 | -4 / 0 / -3 |
| C2 | `shared_b479` | 991 / 999 / 870 | 4 / 2 / 2 | 0.440932 | -1 / 0 / -1 |
| C2 | `last_b479` | 993 / 999 / 873 | 6 / 1 / 4 | 0.441813 | -3 / 0 / -3 |
| C2 | `freeze_b479` | 996 / 1001 / 875 | 7 / 1 / 6 | 0.439726 | -6 / -1 / -5 |
| C2 | `reverse_b479` | 990 / 994 / 866 | 13 / 7 / 3 | 0.446824 | -1 / 4 / 2 |
| C2 | `roll_b479` | 993 / 1001 / 874 | 7 / 1 / 5 | 0.442236 | -3 / -2 / -4 |
| C2 | `noverify_b479` | 989 / 985 / 861 | 51 / 21 / 12 | 0.450976 | -4 / 9 / 2 |
| C2 | `cut_b479` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441857 | -2 / 0 / -2 |
| C2 | `zero_b479` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_b479` | 993 / 1001 / 873 | 5 / 1 / 4 | 0.440830 | -3 / -1 / -3 |
| C2 | `wide_b479` | 996 / 1003 / 876 | 13 / 3 / 9 | 0.441109 | -7 / -4 / -8 |
| C2 | `trust_b479` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440692 | -4 / -1 / -4 |
| C2 | `fitopen_b479` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441658 | -4 / 0 / -3 |
| C2 | `fitlast_b479` | 994 / 1001 / 874 | 4 / 0 / 4 | 0.441754 | -4 / -1 / -4 |
| C2 | `fitshared_b479` | 991 / 999 / 870 | 4 / 2 / 2 | 0.440940 | -1 / 0 / -1 |
| C2 | `fitwide_b479` | 995 / 1001 / 875 | 8 / 1 / 6 | 0.440652 | -5 / -2 / -5 |
| C2 | `fittrust_b479` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440690 | -4 / -1 / -4 |
| C2 | `bare_b479` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440902 | -4 / -1 / -4 |
| C2 | `duration_b479` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440714 | -4 / -1 / -4 |
| C2 | `fitbare_b479` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440890 | -4 / -1 / -4 |
| C2 | `fitduration_b479` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440714 | -4 / -1 / -4 |
| C2 | `compact479` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440713 | -4 / -1 / -4 |
| C2 | `held_c479` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441657 | -4 / 0 / -3 |
| C2 | `open_c479` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441653 | -4 / 0 / -3 |
| C2 | `shared_c479` | 991 / 999 / 870 | 4 / 2 / 2 | 0.440898 | -1 / 0 / -1 |
| C2 | `last_c479` | 994 / 1001 / 874 | 4 / 0 / 4 | 0.441729 | -4 / -1 / -4 |
| C2 | `freeze_c479` | 996 / 1001 / 875 | 7 / 1 / 6 | 0.439978 | -6 / -1 / -5 |
| C2 | `reverse_c479` | 990 / 993 / 865 | 12 / 7 / 2 | 0.446738 | -1 / 4 / 2 |
| C2 | `roll_c479` | 994 / 1001 / 875 | 6 / 0 / 5 | 0.442090 | -4 / -2 / -5 |
| C2 | `noverify_c479` | 989 / 986 / 861 | 50 / 21 / 12 | 0.450952 | -4 / 8 / 2 |
| C2 | `cut_c479` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441859 | -2 / 0 / -2 |
| C2 | `zero_c479` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_c479` | 993 / 1001 / 873 | 5 / 1 / 4 | 0.440819 | -3 / -1 / -3 |
| C2 | `wide_c479` | 996 / 1003 / 876 | 13 / 3 / 9 | 0.440929 | -7 / -4 / -8 |
| C2 | `trust_c479` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440628 | -4 / -1 / -4 |
| C2 | `fitopen_c479` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441653 | -4 / 0 / -3 |
| C2 | `fitlast_c479` | 993 / 1001 / 873 | 3 / 0 / 3 | 0.441650 | -3 / -1 / -3 |
| C2 | `fitshared_c479` | 991 / 999 / 870 | 4 / 2 / 2 | 0.440896 | -1 / 0 / -1 |
| C2 | `fitwide_c479` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440563 | -4 / -1 / -4 |
| C2 | `fittrust_c479` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440626 | -4 / -1 / -4 |
| C2 | `source_c479` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440722 | -4 / -1 / -4 |
| C2 | `unlink_c479` | 991 / 999 / 870 | 4 / 2 / 2 | 0.440546 | -1 / 0 / -1 |
| C2 | `prior_c479` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440909 | -4 / -1 / -4 |
| C2 | `fitunlink_c479` | 991 / 999 / 870 | 4 / 2 / 2 | 0.440467 | -1 / 0 / -1 |
| C2 | `fitprior_c479` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440912 | -4 / -1 / -4 |
| C2 | `arrival479` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440648 | -4 / -1 / -4 |
| C2 | `held_a480` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441618 | -4 / 0 / -3 |
| C2 | `open_a480` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441631 | -4 / 0 / -3 |
| C2 | `half_a480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440778 | -4 / -1 / -4 |
| C2 | `swap_a480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440777 | -4 / -1 / -4 |
| C2 | `recent_a480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440779 | -4 / -1 / -4 |
| C2 | `own_a480` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440711 | -4 / -1 / -4 |
| C2 | `shared_a480` | 991 / 999 / 870 | 4 / 2 / 2 | 0.440931 | -1 / 0 / -1 |
| C2 | `last_a480` | 993 / 1001 / 873 | 3 / 0 / 3 | 0.441544 | -3 / -1 / -3 |
| C2 | `freeze_a480` | 996 / 1001 / 875 | 7 / 1 / 6 | 0.440172 | -6 / -1 / -5 |
| C2 | `reverse_a480` | 992 / 996 / 868 | 9 / 4 / 2 | 0.445357 | -3 / 2 / 1 |
| C2 | `roll_a480` | 993 / 1002 / 874 | 6 / 1 / 5 | 0.442181 | -3 / -2 / -4 |
| C2 | `noverify_a480` | 989 / 986 / 861 | 50 / 21 / 12 | 0.451222 | -4 / 8 / 2 |
| C2 | `cut_a480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441857 | -2 / 0 / -2 |
| C2 | `zero_a480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_a480` | 992 / 1000 / 872 | 4 / 1 / 3 | 0.440994 | -2 / 0 / -2 |
| C2 | `fitopen_a480` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441642 | -4 / 0 / -3 |
| C2 | `fithalf_a480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440778 | -4 / -1 / -4 |
| C2 | `fitswap_a480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440777 | -4 / -1 / -4 |
| C2 | `fitrecent_a480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440779 | -4 / -1 / -4 |
| C2 | `sharing480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440779 | -4 / -1 / -4 |
| C2 | `held_b480` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441618 | -4 / 0 / -3 |
| C2 | `open_b480` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441631 | -4 / 0 / -3 |
| C2 | `half_b480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440778 | -4 / -1 / -4 |
| C2 | `swap_b480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440778 | -4 / -1 / -4 |
| C2 | `recent_b480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440778 | -4 / -1 / -4 |
| C2 | `own_b480` | 994 / 1000 / 874 | 7 / 1 / 5 | 0.440711 | -4 / -1 / -4 |
| C2 | `shared_b480` | 991 / 999 / 870 | 4 / 2 / 2 | 0.440931 | -1 / 0 / -1 |
| C2 | `last_b480` | 993 / 1001 / 873 | 3 / 0 / 3 | 0.441543 | -3 / -1 / -3 |
| C2 | `freeze_b480` | 996 / 1001 / 875 | 7 / 1 / 6 | 0.440172 | -6 / -1 / -5 |
| C2 | `reverse_b480` | 992 / 996 / 868 | 9 / 4 / 2 | 0.445361 | -3 / 2 / 1 |
| C2 | `roll_b480` | 993 / 1002 / 874 | 6 / 1 / 5 | 0.442178 | -3 / -2 / -4 |
| C2 | `noverify_b480` | 989 / 986 / 861 | 50 / 21 / 12 | 0.451222 | -4 / 8 / 2 |
| C2 | `cut_b480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441857 | -2 / 0 / -2 |
| C2 | `zero_b480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_b480` | 992 / 1000 / 872 | 4 / 1 / 3 | 0.440993 | -2 / 0 / -2 |
| C2 | `fitopen_b480` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441642 | -4 / 0 / -3 |
| C2 | `fithalf_b480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440778 | -4 / -1 / -4 |
| C2 | `fitswap_b480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440778 | -4 / -1 / -4 |
| C2 | `fitrecent_b480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440778 | -4 / -1 / -4 |
| C2 | `pool_b480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440779 | -4 / -1 / -4 |
| C2 | `rotate_b480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440778 | -4 / -1 / -4 |
| C2 | `separate480` | 994 / 1001 / 874 | 6 / 1 / 5 | 0.440778 | -4 / -1 / -4 |
| C2 | `held_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441930 | -2 / 0 / -2 |
| C2 | `open_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441930 | -2 / 0 / -2 |
| C2 | `half_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441892 | -2 / 0 / -2 |
| C2 | `swap_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441896 | -2 / 0 / -2 |
| C2 | `recent_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441891 | -2 / 0 / -2 |
| C2 | `own_c480` | 993 / 999 / 872 | 4 / 1 / 3 | 0.441593 | -3 / 0 / -2 |
| C2 | `shared_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442220 | -2 / 0 / -2 |
| C2 | `last_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441942 | -2 / 0 / -2 |
| C2 | `freeze_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441634 | -2 / 0 / -2 |
| C2 | `reverse_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442007 | -2 / 0 / -2 |
| C2 | `roll_c480` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441914 | -4 / 0 / -3 |
| C2 | `noverify_c480` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452300 | -5 / 8 / 1 |
| C2 | `cut_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441931 | -2 / 0 / -2 |
| C2 | `zero_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441885 | -2 / 0 / -2 |
| C2 | `fitopen_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441927 | -2 / 0 / -2 |
| C2 | `fithalf_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441892 | -2 / 0 / -2 |
| C2 | `fitswap_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441896 | -2 / 0 / -2 |
| C2 | `fitrecent_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441891 | -2 / 0 / -2 |
| C2 | `fitneutral_c480` | 993 / 1001 / 873 | 5 / 1 / 4 | 0.441169 | -3 / -1 / -3 |
| C2 | `aligned_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441638 | -2 / 0 / -2 |
| C2 | `neutral_c480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441754 | -2 / 0 / -2 |
| C2 | `opposed480` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441888 | -2 / 0 / -2 |
| C2 | `held_a481` | 991 / 998 / 870 | 4 / 2 / 2 | 0.441837 | -1 / 1 / -1 |
| C2 | `open_a481` | 991 / 998 / 870 | 4 / 2 / 2 | 0.441828 | -1 / 1 / -1 |
| C2 | `static_a481` | 987 / 990 / 862 | 16 / 11 / 3 | 0.448669 | 2 / 7 / 5 |
| C2 | `blind_a481` | 990 / 997 / 868 | 6 / 4 / 2 | 0.442606 | -1 / 2 / 1 |
| C2 | `flip_a481` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.442252 | -3 / 0 / -2 |
| C2 | `reverse_a481` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.442259 | -3 / 0 / -2 |
| C2 | `roll_a481` | 989 / 999 / 868 | 6 / 3 / 1 | 0.445775 | -1 / 0 / 1 |
| C2 | `noverify_a481` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_a481` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441921 | -2 / 0 / -2 |
| C2 | `zero_a481` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_a481` | 990 / 997 / 868 | 6 / 4 / 2 | 0.442688 | -1 / 2 / 1 |
| C2 | `skipfirst_a481` | 991 / 997 / 869 | 5 / 3 / 2 | 0.442654 | -1 / 2 / 0 |
| C2 | `pulse_a481` | 991 / 998 / 870 | 4 / 2 / 2 | 0.441831 | -1 / 1 / -1 |
| C2 | `fitopen_a481` | 991 / 998 / 870 | 4 / 2 / 2 | 0.441808 | -1 / 1 / -1 |
| C2 | `fitstatic_a481` | 990 / 998 / 869 | 5 / 3 / 2 | 0.442175 | 0 / 1 / 0 |
| C2 | `fitblind_a481` | 991 / 998 / 869 | 7 / 4 / 3 | 0.442893 | -2 / 1 / 0 |
| C2 | `provenance481` | 990 / 997 / 868 | 6 / 4 / 2 | 0.442873 | -1 / 2 / 1 |
| C2 | `held_b481` | 992 / 998 / 871 | 5 / 2 / 3 | 0.441855 | -2 / 1 / -1 |
| C2 | `open_b481` | 991 / 998 / 870 | 4 / 2 / 2 | 0.441848 | -1 / 1 / -1 |
| C2 | `static_b481` | 988 / 991 / 863 | 21 / 12 / 5 | 0.448316 | -1 / 6 / 4 |
| C2 | `blind_b481` | 991 / 998 / 870 | 6 / 3 / 3 | 0.442516 | -2 / 1 / -1 |
| C2 | `flip_b481` | 991 / 999 / 870 | 2 / 1 / 1 | 0.442253 | -1 / 0 / -1 |
| C2 | `reverse_b481` | 991 / 999 / 870 | 2 / 1 / 1 | 0.442263 | -1 / 0 / -1 |
| C2 | `roll_b481` | 989 / 999 / 868 | 6 / 3 / 1 | 0.445697 | -1 / 0 / 1 |
| C2 | `noverify_b481` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_b481` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441934 | -2 / 0 / -2 |
| C2 | `zero_b481` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_b481` | 991 / 998 / 870 | 6 / 3 / 3 | 0.442591 | -2 / 1 / -1 |
| C2 | `skipfirst_b481` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442560 | -2 / 1 / -2 |
| C2 | `pulse_b481` | 992 / 998 / 871 | 5 / 2 / 3 | 0.441850 | -2 / 1 / -1 |
| C2 | `fitopen_b481` | 992 / 998 / 871 | 5 / 2 / 3 | 0.441841 | -2 / 1 / -1 |
| C2 | `fitstatic_b481` | 987 / 999 / 868 | 9 / 5 / 3 | 0.442782 | 1 / -2 / -1 |
| C2 | `fitblind_b481` | 991 / 998 / 870 | 6 / 3 / 3 | 0.442791 | -2 / 1 / -1 |
| C2 | `detail481` | 991 / 998 / 870 | 6 / 3 / 3 | 0.442764 | -2 / 1 / -1 |
| C2 | `held_c481` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441871 | -2 / 0 / -2 |
| C2 | `open_c481` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441867 | -2 / 0 / -2 |
| C2 | `static_c481` | 988 / 991 / 863 | 21 / 12 / 5 | 0.447903 | -1 / 6 / 4 |
| C2 | `blind_c481` | 992 / 999 / 872 | 4 / 1 / 3 | 0.442610 | -2 / 0 / -2 |
| C2 | `flip_c481` | 991 / 999 / 870 | 2 / 1 / 1 | 0.442119 | -1 / 0 / -1 |
| C2 | `reverse_c481` | 991 / 999 / 870 | 2 / 1 / 1 | 0.442159 | -1 / 0 / -1 |
| C2 | `roll_c481` | 989 / 999 / 868 | 6 / 3 / 1 | 0.445421 | -1 / 0 / 1 |
| C2 | `noverify_c481` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_c481` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441932 | -2 / 0 / -2 |
| C2 | `zero_c481` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_c481` | 992 / 999 / 872 | 4 / 1 / 3 | 0.442546 | -2 / 0 / -2 |
| C2 | `skipfirst_c481` | 992 / 999 / 872 | 4 / 1 / 3 | 0.442516 | -2 / 0 / -2 |
| C2 | `pulse_c481` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441868 | -2 / 0 / -2 |
| C2 | `nodir_c481` | 991 / 998 / 870 | 6 / 3 / 3 | 0.442752 | -2 / 1 / -1 |
| C2 | `fitopen_c481` | 992 / 998 / 871 | 5 / 2 / 3 | 0.441843 | -2 / 1 / -1 |
| C2 | `fitstatic_c481` | 988 / 1000 / 869 | 6 / 3 / 2 | 0.441504 | 1 / -2 / -1 |
| C2 | `fitblind_c481` | 992 / 999 / 872 | 4 / 1 / 3 | 0.442647 | -2 / 0 / -2 |
| C2 | `fitnodir_c481` | 992 / 999 / 872 | 4 / 1 / 3 | 0.442651 | -2 / 0 / -2 |
| C2 | `selective481` | 991 / 998 / 870 | 6 / 3 / 3 | 0.442697 | -2 / 1 / -1 |
| C2 | `held_a482` | 992 / 998 / 871 | 5 / 2 / 3 | 0.441886 | -2 / 1 / -1 |
| C2 | `open_a482` | 992 / 998 / 871 | 5 / 2 / 3 | 0.441839 | -2 / 1 / -1 |
| C2 | `static_a482` | 989 / 992 / 865 | 23 / 12 / 7 | 0.449098 | -2 / 5 / 2 |
| C2 | `blind_a482` | 990 / 997 / 869 | 6 / 3 / 2 | 0.443399 | -1 / 2 / 0 |
| C2 | `flip_a482` | 992 / 1000 / 871 | 3 / 1 / 2 | 0.442333 | -2 / 0 / -1 |
| C2 | `reverse_a482` | 991 / 999 / 870 | 2 / 1 / 1 | 0.442412 | -1 / 0 / -1 |
| C2 | `roll_a482` | 985 / 1000 / 867 | 12 / 5 / 2 | 0.446671 | 2 / -1 / 1 |
| C2 | `noverify_a482` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_a482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441922 | -2 / 0 / -2 |
| C2 | `zero_a482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_a482` | 990 / 997 / 869 | 6 / 3 / 2 | 0.442686 | -1 / 2 / 0 |
| C2 | `skipfirst_a482` | 990 / 997 / 869 | 6 / 3 / 2 | 0.442739 | -1 / 2 / 0 |
| C2 | `pulse_a482` | 992 / 998 / 871 | 5 / 2 / 3 | 0.441830 | -2 / 1 / -1 |
| C2 | `nodir_a482` | 990 / 997 / 869 | 6 / 3 / 2 | 0.443682 | -1 / 2 / 0 |
| C2 | `plain_a482` | 989 / 997 / 868 | 5 / 3 / 1 | 0.443874 | -1 / 2 / 0 |
| C2 | `common_a482` | 989 / 997 / 868 | 5 / 3 / 1 | 0.443832 | -1 / 2 / 0 |
| C2 | `against_a482` | 991 / 998 / 870 | 4 / 2 / 2 | 0.442150 | -2 / 1 / -1 |
| C2 | `offset_a482` | 991 / 999 / 870 | 4 / 2 / 2 | 0.442080 | -1 / 0 / 0 |
| C2 | `fitopen_a482` | 992 / 998 / 871 | 5 / 2 / 3 | 0.441838 | -2 / 1 / -1 |
| C2 | `fitstatic_a482` | 989 / 1001 / 870 | 7 / 3 / 3 | 0.441760 | 0 / -2 / -1 |
| C2 | `fitblind_a482` | 991 / 999 / 871 | 5 / 2 / 3 | 0.442819 | -2 / 0 / -2 |
| C2 | `fitnodir_a482` | 990 / 997 / 869 | 6 / 3 / 2 | 0.442992 | -1 / 2 / 0 |
| C2 | `fitcommon_a482` | 991 / 998 / 870 | 6 / 3 / 3 | 0.442825 | -2 / 1 / -1 |
| C2 | `spread482` | 990 / 997 / 869 | 6 / 3 / 2 | 0.442933 | -1 / 2 / 0 |
| C2 | `held_b482` | 991 / 999 / 871 | 3 / 1 / 2 | 0.441943 | -1 / 0 / -1 |
| C2 | `open_b482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441865 | -2 / 0 / -2 |
| C2 | `static_b482` | 989 / 991 / 863 | 19 / 11 / 4 | 0.447422 | -2 / 6 / 5 |
| C2 | `blind_b482` | 991 / 998 / 871 | 4 / 1 / 2 | 0.442920 | -1 / 1 / -1 |
| C2 | `flip_b482` | 991 / 999 / 870 | 2 / 1 / 1 | 0.442207 | -1 / 0 / -1 |
| C2 | `reverse_b482` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.442193 | -3 / 0 / -2 |
| C2 | `roll_b482` | 988 / 998 / 867 | 7 / 4 / 1 | 0.445699 | 0 / 1 / 2 |
| C2 | `noverify_b482` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_b482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441897 | -2 / 0 / -2 |
| C2 | `zero_b482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_b482` | 990 / 998 / 870 | 5 / 2 / 2 | 0.442447 | -1 / 1 / -1 |
| C2 | `skipfirst_b482` | 990 / 998 / 870 | 3 / 1 / 1 | 0.442611 | 0 / 1 / 0 |
| C2 | `pulse_b482` | 992 / 998 / 871 | 5 / 2 / 3 | 0.441804 | -2 / 1 / -1 |
| C2 | `nodir_b482` | 990 / 998 / 870 | 5 / 2 / 2 | 0.443045 | -1 / 1 / -1 |
| C2 | `plain_b482` | 991 / 998 / 870 | 6 / 3 / 3 | 0.442607 | -2 / 1 / -1 |
| C2 | `common_b482` | 992 / 998 / 871 | 5 / 2 / 3 | 0.442491 | -2 / 1 / -2 |
| C2 | `against_b482` | 992 / 999 / 871 | 5 / 2 / 3 | 0.441867 | -3 / 0 / -2 |
| C2 | `offset_b482` | 990 / 998 / 869 | 3 / 2 / 1 | 0.442271 | 0 / 1 / 0 |
| C2 | `opposite_b482` | 993 / 999 / 872 | 7 / 2 / 4 | 0.442934 | -3 / 0 / -2 |
| C2 | `rawrank_b482` | 991 / 997 / 870 | 5 / 2 / 2 | 0.442918 | -1 / 2 / 0 |
| C2 | `fitopen_b482` | 992 / 999 / 872 | 4 / 1 / 3 | 0.441830 | -2 / 0 / -2 |
| C2 | `fitstatic_b482` | 989 / 1001 / 870 | 7 / 3 / 3 | 0.441879 | 0 / -2 / -1 |
| C2 | `fitblind_b482` | 991 / 999 / 871 | 5 / 2 / 3 | 0.442819 | -2 / 0 / -2 |
| C2 | `fitnodir_b482` | 990 / 997 / 869 | 6 / 3 / 2 | 0.442992 | -1 / 2 / 0 |
| C2 | `fitcommon_b482` | 991 / 998 / 870 | 6 / 3 / 3 | 0.442842 | -2 / 1 / -1 |
| C2 | `fitrawrank_b482` | 991 / 997 / 870 | 5 / 2 / 2 | 0.442816 | -1 / 2 / 0 |
| C2 | `ranking482` | 990 / 998 / 870 | 5 / 2 / 2 | 0.442650 | -1 / 1 / -1 |
| C2 | `held_c482` | 990 / 998 / 869 | 3 / 2 / 1 | 0.442325 | 0 / 1 / 0 |
| C2 | `open_c482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442323 | -2 / 0 / -2 |
| C2 | `static_c482` | 988 / 990 / 862 | 20 / 12 / 4 | 0.448368 | -1 / 7 / 5 |
| C2 | `blind_c482` | 991 / 997 / 870 | 5 / 2 / 2 | 0.442747 | -1 / 2 / 0 |
| C2 | `flip_c482` | 991 / 999 / 870 | 2 / 1 / 1 | 0.442770 | -1 / 0 / -1 |
| C2 | `reverse_c482` | 994 / 1001 / 874 | 7 / 1 / 5 | 0.441751 | -4 / -1 / -4 |
| C2 | `roll_c482` | 987 / 998 / 867 | 9 / 5 / 2 | 0.444880 | 0 / 1 / 1 |
| C2 | `noverify_c482` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_c482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441915 | -2 / 0 / -2 |
| C2 | `zero_c482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_c482` | 990 / 998 / 869 | 3 / 2 / 1 | 0.442671 | 0 / 1 / 0 |
| C2 | `skipfirst_c482` | 990 / 998 / 869 | 3 / 2 / 1 | 0.443109 | 0 / 1 / 0 |
| C2 | `pulse_c482` | 993 / 999 / 872 | 4 / 1 / 3 | 0.441908 | -3 / 0 / -2 |
| C2 | `nodir_c482` | 991 / 997 / 870 | 5 / 2 / 2 | 0.442717 | -1 / 2 / 0 |
| C2 | `plain_c482` | 991 / 999 / 871 | 3 / 1 / 2 | 0.442227 | -1 / 0 / -1 |
| C2 | `common_c482` | 992 / 999 / 872 | 4 / 1 / 3 | 0.441996 | -2 / 0 / -2 |
| C2 | `against_c482` | 995 / 1001 / 875 | 8 / 1 / 6 | 0.441509 | -5 / -2 / -6 |
| C2 | `offset_c482` | 990 / 998 / 869 | 3 / 2 / 1 | 0.443099 | 0 / 1 / 0 |
| C2 | `opposite_c482` | 995 / 1001 / 876 | 10 / 1 / 7 | 0.442309 | -5 / -2 / -6 |
| C2 | `rawrank_c482` | 990 / 997 / 869 | 4 / 2 / 1 | 0.443264 | 0 / 2 / 0 |
| C2 | `pooled_c482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442420 | -2 / 0 / -2 |
| C2 | `unit_c482` | 989 / 998 / 868 | 11 / 6 / 4 | 0.448184 | 0 / 0 / 0 |
| C2 | `centered_c482` | 990 / 997 / 869 | 4 / 2 / 1 | 0.442651 | 0 / 2 / 0 |
| C2 | `fitopen_c482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442341 | -2 / 0 / -2 |
| C2 | `fitstatic_c482` | 989 / 1001 / 870 | 7 / 3 / 3 | 0.442110 | 0 / -2 / -1 |
| C2 | `fitblind_c482` | 991 / 999 / 871 | 5 / 2 / 3 | 0.442819 | -2 / 0 / -2 |
| C2 | `fitnodir_c482` | 990 / 997 / 869 | 6 / 3 / 2 | 0.442992 | -1 / 2 / 0 |
| C2 | `fitcommon_c482` | 991 / 998 / 870 | 6 / 3 / 3 | 0.442843 | -2 / 1 / -1 |
| C2 | `fitrawrank_c482` | 990 / 998 / 869 | 3 / 2 / 1 | 0.443143 | 0 / 1 / 0 |
| C2 | `fitpooled_c482` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442824 | -2 / 0 / -2 |
| C2 | `fitunit_c482` | 993 / 1001 / 873 | 3 / 0 / 3 | 0.441957 | -3 / -1 / -3 |
| C2 | `absolute482` | 990 / 997 / 869 | 4 / 2 / 1 | 0.443238 | 0 / 2 / 0 |
| C2 | `held_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441905 | -2 / 0 / -2 |
| C2 | `open_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441913 | -2 / 0 / -2 |
| C2 | `static_a483` | 993 / 1000 / 872 | 6 / 2 / 4 | 0.442856 | -3 / 0 / -2 |
| C2 | `blind_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442127 | -2 / 0 / -2 |
| C2 | `flip_a483` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441882 | -3 / 0 / -2 |
| C2 | `reverse_a483` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441882 | -3 / 0 / -2 |
| C2 | `roll_a483` | 991 / 999 / 870 | 2 / 1 / 1 | 0.442027 | -1 / 0 / -1 |
| C2 | `noverify_a483` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441934 | -2 / 0 / -2 |
| C2 | `zero_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442129 | -2 / 0 / -2 |
| C2 | `skipfirst_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442082 | -2 / 0 / -2 |
| C2 | `pulse_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441948 | -2 / 0 / -2 |
| C2 | `nodir_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442126 | -2 / 0 / -2 |
| C2 | `plain_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441943 | -2 / 0 / -2 |
| C2 | `opposite_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442128 | -2 / 0 / -2 |
| C2 | `scoreonly_a483` | 989 / 999 / 868 | 2 / 2 / 0 | 0.442386 | 0 / 0 / 1 |
| C2 | `tagonly_a483` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441994 | -1 / 0 / -1 |
| C2 | `tagcenter_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442069 | -2 / 0 / -2 |
| C2 | `scorecenter_a483` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.442451 | -2 / 0 / -2 |
| C2 | `raw_a483` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442411 | -1 / 0 / -1 |
| C2 | `independent_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `constant_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitopen_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fitscoreonly_a483` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.441874 | 0 / -1 / -1 |
| C2 | `fittagcenter_a483` | 992 / 999 / 872 | 4 / 1 / 3 | 0.442038 | -2 / 0 / -2 |
| C2 | `fitscorecenter_a483` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.442344 | -2 / 0 / -2 |
| C2 | `fitnodir_a483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442124 | -2 / 0 / -2 |
| C2 | `interaction483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442124 | -2 / 0 / -2 |
| C2 | `held_b483` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441990 | -1 / 0 / -1 |
| C2 | `open_b483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441858 | -2 / 0 / -2 |
| C2 | `static_b483` | 993 / 1001 / 871 | 11 / 3 / 4 | 0.445328 | -5 / -2 / -2 |
| C2 | `blind_b483` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.443211 | -1 / 0 / -1 |
| C2 | `flip_b483` | 992 / 999 / 871 | 7 / 3 / 4 | 0.442127 | -2 / 0 / -1 |
| C2 | `reverse_b483` | 992 / 999 / 871 | 7 / 3 / 4 | 0.442127 | -2 / 0 / -1 |
| C2 | `roll_b483` | 996 / 1000 / 874 | 9 / 1 / 5 | 0.443584 | -6 / -1 / -5 |
| C2 | `noverify_b483` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_b483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441956 | -2 / 0 / -2 |
| C2 | `zero_b483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_b483` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.442885 | -1 / 0 / -1 |
| C2 | `skipfirst_b483` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442864 | 0 / 0 / 0 |
| C2 | `pulse_b483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441955 | -2 / 0 / -2 |
| C2 | `nodir_b483` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.443208 | -1 / 0 / -1 |
| C2 | `plain_b483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442133 | -2 / 0 / -2 |
| C2 | `opposite_b483` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.443196 | -1 / 0 / -1 |
| C2 | `scoreonly_b483` | 994 / 1000 / 873 | 17 / 4 / 7 | 0.446724 | -4 / -1 / -4 |
| C2 | `tagonly_b483` | 984 / 992 / 860 | 14 / 12 / 2 | 0.450868 | 3 / 4 / 5 |
| C2 | `tagcenter_b483` | 989 / 995 / 868 | 7 / 3 / 1 | 0.444752 | 0 / 3 / 1 |
| C2 | `scorecenter_b483` | 992 / 999 / 871 | 7 / 2 / 3 | 0.444975 | -2 / 0 / -2 |
| C2 | `raw_b483` | 989 / 996 / 869 | 9 / 3 / 2 | 0.445634 | 0 / 2 / 0 |
| C2 | `independent_b483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `constant_b483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fixed_b483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441977 | -2 / 0 / -2 |
| C2 | `minority_b483` | 992 / 998 / 870 | 16 / 7 / 7 | 0.447081 | -3 / 0 / -2 |
| C2 | `fitopen_b483` | 993 / 1001 / 873 | 3 / 0 / 3 | 0.442158 | -3 / -1 / -3 |
| C2 | `fitscoreonly_b483` | 984 / 990 / 862 | 30 / 15 / 7 | 0.448673 | 4 / 6 / 5 |
| C2 | `fittagcenter_b483` | 991 / 998 / 870 | 4 / 2 / 2 | 0.442847 | -1 / 0 / -1 |
| C2 | `fitscorecenter_b483` | 990 / 1001 / 871 | 5 / 2 / 3 | 0.444153 | -1 / -2 / -2 |
| C2 | `fitnodir_b483` | 991 / 999 / 870 | 6 / 3 / 3 | 0.442319 | -1 / 0 / 0 |
| C2 | `normalized483` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.443083 | 0 / 0 / 0 |
| C2 | `held_c483` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.442149 | -3 / 0 / -2 |
| C2 | `open_c483` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.442006 | -2 / 0 / -2 |
| C2 | `static_c483` | 992 / 998 / 870 | 6 / 3 / 3 | 0.442326 | -2 / 1 / -1 |
| C2 | `blind_c483` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442920 | 0 / 0 / 0 |
| C2 | `flip_c483` | 991 / 998 / 870 | 4 / 2 / 2 | 0.442378 | -1 / 1 / -1 |
| C2 | `reverse_c483` | 993 / 998 / 871 | 7 / 3 / 4 | 0.442761 | -3 / 1 / -2 |
| C2 | `roll_c483` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442777 | -1 / 0 / -1 |
| C2 | `noverify_c483` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_c483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441960 | -2 / 0 / -2 |
| C2 | `zero_c483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_c483` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.441839 | -2 / 0 / -2 |
| C2 | `skipfirst_c483` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.442093 | -2 / 0 / -2 |
| C2 | `pulse_c483` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.441769 | -2 / 0 / -2 |
| C2 | `nodir_c483` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.442784 | -1 / 0 / -1 |
| C2 | `plain_c483` | 991 / 999 / 870 | 2 / 1 / 1 | 0.442123 | -1 / 0 / -1 |
| C2 | `opposite_c483` | 992 / 997 / 870 | 6 / 3 / 3 | 0.442179 | -2 / 2 / -1 |
| C2 | `scoreonly_c483` | 992 / 999 / 869 | 25 / 10 / 9 | 0.444490 | -4 / -1 / -2 |
| C2 | `tagonly_c483` | 986 / 995 / 863 | 11 / 9 / 2 | 0.446781 | 1 / 1 / 2 |
| C2 | `tagcenter_c483` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.441946 | -2 / 0 / -2 |
| C2 | `scorecenter_c483` | 993 / 998 / 869 | 25 / 10 / 9 | 0.445946 | -4 / 0 / -1 |
| C2 | `raw_c483` | 995 / 1000 / 871 | 25 / 9 / 10 | 0.446187 | -6 / -2 / -3 |
| C2 | `independent_c483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `constant_c483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `fixed_c483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441944 | -2 / 0 / -2 |
| C2 | `minority_c483` | 992 / 998 / 870 | 16 / 7 / 7 | 0.447081 | -3 / 0 / -2 |
| C2 | `always_c483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442183 | -2 / 0 / -1 |
| C2 | `invertgate_c483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441855 | -2 / 0 / -2 |
| C2 | `flatgate_c483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442123 | -2 / 0 / -1 |
| C2 | `nohistory_c483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441985 | -2 / 0 / -1 |
| C2 | `fitopen_c483` | 994 / 1001 / 874 | 4 / 0 / 4 | 0.442070 | -4 / -1 / -4 |
| C2 | `fitscoreonly_c483` | 992 / 1001 / 872 | 7 / 2 / 4 | 0.441765 | -2 / -2 / -3 |
| C2 | `fittagcenter_c483` | 989 / 999 / 869 | 3 / 2 / 1 | 0.442612 | 0 / 0 / 0 |
| C2 | `fitscorecenter_c483` | 988 / 998 / 867 | 16 / 7 / 4 | 0.442109 | 1 / 0 / 1 |
| C2 | `fitnodir_c483` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.442582 | -2 / 0 / -2 |
| C2 | `fitflatgate_c483` | 993 / 1000 / 872 | 4 / 1 / 3 | 0.441870 | -3 / 0 / -2 |
| C2 | `fitnohistory_c483` | 994 / 1000 / 873 | 5 / 1 / 4 | 0.441883 | -4 / 0 / -3 |
| C2 | `gated483` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442108 | -2 / 0 / -1 |
| C2 | `held_a484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.441951 | -1 / 0 / -1 |
| C2 | `open_a484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441807 | -2 / 0 / -2 |
| C2 | `static_a484` | 992 / 999 / 868 | 12 / 5 / 3 | 0.445405 | -4 / 0 / 0 |
| C2 | `blind_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442938 | 0 / 0 / 0 |
| C2 | `flip_a484` | 992 / 999 / 871 | 7 / 3 / 4 | 0.442167 | -2 / 0 / -1 |
| C2 | `reverse_a484` | 992 / 999 / 871 | 7 / 3 / 4 | 0.442167 | -2 / 0 / -1 |
| C2 | `roll_a484` | 993 / 1000 / 873 | 4 / 0 / 3 | 0.442919 | -3 / -1 / -3 |
| C2 | `noverify_a484` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_a484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `zero_a484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_a484` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.442805 | -1 / 0 / -1 |
| C2 | `skipfirst_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442940 | 0 / 0 / 0 |
| C2 | `pulse_a484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441930 | -2 / 0 / -2 |
| C2 | `nodir_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442929 | 0 / 0 / 0 |
| C2 | `plain_a484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442128 | -2 / 0 / -2 |
| C2 | `opposite_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442912 | 0 / 0 / 0 |
| C2 | `firstflip_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442941 | 0 / 0 / 0 |
| C2 | `alternate_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442934 | 0 / 0 / 0 |
| C2 | `between_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.443182 | 0 / 0 / 0 |
| C2 | `global_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.443179 | 0 / 0 / 0 |
| C2 | `firstscore_a484` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.442909 | -1 / 0 / -1 |
| C2 | `firsttag_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442938 | 0 / 0 / 0 |
| C2 | `firstplain_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442940 | 0 / 0 / 0 |
| C2 | `skipread_a484` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.442804 | -1 / 0 / -1 |
| C2 | `fitopen_a484` | 993 / 1001 / 873 | 3 / 0 / 3 | 0.442087 | -3 / -1 / -3 |
| C2 | `fitbetween_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442820 | 0 / 0 / 0 |
| C2 | `fitfirstscore_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442908 | 0 / 0 / 0 |
| C2 | `fitfirsttag_a484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442928 | 0 / 0 / 0 |
| C2 | `fitnodir_a484` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.442674 | -1 / 0 / -1 |
| C2 | `within484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442939 | 0 / 0 / 0 |
| C2 | `held_b484` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441934 | -1 / 0 / -1 |
| C2 | `open_b484` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.441857 | -2 / 0 / -2 |
| C2 | `static_b484` | 994 / 998 / 870 | 7 / 3 / 3 | 0.443400 | -4 / 1 / -1 |
| C2 | `blind_b484` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.443141 | -1 / 0 / -1 |
| C2 | `flip_b484` | 993 / 999 / 872 | 6 / 2 / 4 | 0.442166 | -3 / 0 / -2 |
| C2 | `reverse_b484` | 993 / 999 / 872 | 6 / 2 / 4 | 0.442166 | -3 / 0 / -2 |
| C2 | `roll_b484` | 995 / 1001 / 874 | 7 / 1 / 5 | 0.442812 | -5 / -2 / -5 |
| C2 | `noverify_b484` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_b484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `zero_b484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_b484` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.442693 | -1 / 0 / -1 |
| C2 | `skipfirst_b484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442620 | -1 / 0 / -1 |
| C2 | `pulse_b484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441895 | -2 / 0 / -2 |
| C2 | `nodir_b484` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.443139 | -1 / 0 / -1 |
| C2 | `plain_b484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.442101 | -2 / 0 / -2 |
| C2 | `opposite_b484` | 991 / 999 / 870 | 4 / 2 / 2 | 0.442788 | -1 / 0 / -1 |
| C2 | `firstflip_b484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442559 | -1 / 0 / -1 |
| C2 | `alternate_b484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442479 | -1 / 0 / -1 |
| C2 | `between_b484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442674 | -1 / 0 / -1 |
| C2 | `global_b484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442702 | 0 / 0 / 0 |
| C2 | `firstscore_b484` | 990 / 999 / 869 | 1 / 1 / 0 | 0.442023 | 0 / 0 / 0 |
| C2 | `firsttag_b484` | 991 / 999 / 871 | 3 / 1 / 2 | 0.442900 | -2 / 0 / -2 |
| C2 | `firstplain_b484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442676 | -1 / 0 / -1 |
| C2 | `skipread_b484` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.442565 | -2 / 0 / -2 |
| C2 | `pairwise_b484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442622 | -1 / 0 / -1 |
| C2 | `wire_b484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442622 | -1 / 0 / -1 |
| C2 | `bit_b484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442727 | 0 / 0 / 0 |
| C2 | `fitopen_b484` | 993 / 1001 / 873 | 3 / 0 / 3 | 0.442087 | -3 / -1 / -3 |
| C2 | `fitbetween_b484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.443095 | 0 / 0 / 0 |
| C2 | `fitfirstscore_b484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.441890 | -1 / 0 / -1 |
| C2 | `fitfirsttag_b484` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.443050 | -2 / 0 / -2 |
| C2 | `fitnodir_b484` | 991 / 1000 / 871 | 3 / 1 / 2 | 0.443087 | -1 / 0 / -1 |
| C2 | `fitpairwise_b484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442939 | 0 / 0 / 0 |
| C2 | `classes484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442727 | 0 / 0 / 0 |
| C2 | `held_c484` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441945 | -1 / 0 / -1 |
| C2 | `open_c484` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.441874 | -2 / 0 / -2 |
| C2 | `static_c484` | 993 / 998 / 869 | 9 / 4 / 3 | 0.443764 | -4 / 1 / -1 |
| C2 | `blind_c484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442697 | -1 / 0 / -1 |
| C2 | `flip_c484` | 993 / 999 / 872 | 6 / 2 / 4 | 0.442030 | -3 / 0 / -2 |
| C2 | `reverse_c484` | 992 / 999 / 871 | 5 / 2 / 3 | 0.442044 | -2 / 0 / -1 |
| C2 | `roll_c484` | 995 / 1002 / 875 | 7 / 1 / 6 | 0.442832 | -5 / -3 / -6 |
| C2 | `noverify_c484` | 990 / 986 / 862 | 49 / 20 / 12 | 0.452371 | -5 / 8 / 1 |
| C2 | `cut_c484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `zero_c484` | 992 / 999 / 871 | 3 / 1 / 2 | 0.441928 | -2 / 0 / -2 |
| C2 | `pastonly_c484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442557 | -1 / 0 / -1 |
| C2 | `skipfirst_c484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442670 | -1 / 0 / -1 |
| C2 | `pulse_c484` | 991 / 999 / 870 | 2 / 1 / 1 | 0.441888 | -1 / 0 / -1 |
| C2 | `nodir_c484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442741 | -1 / 0 / -1 |
| C2 | `plain_c484` | 991 / 999 / 870 | 2 / 1 / 1 | 0.442013 | -1 / 0 / -1 |
| C2 | `opposite_c484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442536 | -1 / 0 / -1 |
| C2 | `firstflip_c484` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.442626 | -2 / 0 / -2 |
| C2 | `alternate_c484` | 990 / 1000 / 870 | 0 / 0 / 0 | 0.442489 | 0 / 0 / 0 |
| C2 | `between_c484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442669 | -1 / 0 / -1 |
| C2 | `global_c484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442737 | 0 / 0 / 0 |
| C2 | `firstscore_c484` | 994 / 1001 / 874 | 4 / 0 / 4 | 0.442648 | -4 / -1 / -4 |
| C2 | `firsttag_c484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442763 | -1 / 0 / -1 |
| C2 | `firstplain_c484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442676 | -1 / 0 / -1 |
| C2 | `skipread_c484` | 992 / 1000 / 872 | 2 / 0 / 2 | 0.442592 | -2 / 0 / -2 |
| C2 | `pairwise_c484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442664 | -1 / 0 / -1 |
| C2 | `wire_c484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442664 | -1 / 0 / -1 |
| C2 | `bit_c484` | 989 / 1000 / 869 | 1 / 1 / 0 | 0.442643 | 0 / 0 / 0 |
| C2 | `flat_c484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442599 | -1 / 0 / -1 |
| C2 | `nomoments_c484` | 990 / 1000 / 870 | 0 / 0 / 0 | 0.442646 | 0 / 0 / 0 |
| C2 | `regular_c484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442756 | 0 / 0 / 0 |
| C2 | `fitopen_c484` | 993 / 1001 / 873 | 3 / 0 / 3 | 0.442087 | -3 / -1 / -3 |
| C2 | `fitbetween_c484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.443095 | 0 / 0 / 0 |
| C2 | `fitfirstscore_c484` | 992 / 1001 / 872 | 2 / 0 / 2 | 0.441965 | -2 / -1 / -2 |
| C2 | `fitfirsttag_c484` | 991 / 1000 / 871 | 1 / 0 / 1 | 0.442944 | -1 / 0 / -1 |
| C2 | `fitnodir_c484` | 991 / 999 / 870 | 6 / 3 / 3 | 0.442088 | -2 / 0 / -1 |
| C2 | `fitpairwise_c484` | 990 / 1000 / 870 | 2 / 1 / 1 | 0.442934 | 0 / 0 / 0 |
| C2 | `fitflat_c484` | 989 / 1000 / 869 | 1 / 1 / 0 | 0.442629 | 0 / 0 / 0 |
| C2 | `fitnomoments_c484` | 990 / 1000 / 870 | 0 / 0 / 0 | 0.442629 | 0 / 0 / 0 |
| C2 | `switch_check` | 990 / 1000 / 870 | 0 / 0 / 0 | 0.442653 | 0 / 0 / 0 |
| C2 | `repair_switch` | 994 / 1004 / 875 | 8 / 0 / 5 | 0.440379 | -4 / -5 / -5 |

</details>

<details>
<summary>2. 확인 시점에 따른 동시 적중</summary>

T는 실제 확인 시점이다. N은 T부터 실제 확인의 정보만 제외한다. 아래 구간은 겹칠 수 있다.

| 평가 | 조건 | 판독 | P | V | N | 단계 전수 | 112칸 | 단일 직접 | 어댑터 | 정정 |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | T 전 | 737 | 496 | 496 | 496 | 489 | 494 | 492 | 492 | 494 |
| A1 | T | 64 | 43 | 43 | 42 | 44 | 43 | 44 | 45 | 44 |
| A1 | T 후 | 479 | 341 | 343 | 335 | 339 | 340 | 333 | 335 | 341 |
| A1 | T+2부터 | 415 | 303 | 305 | 297 | 301 | 302 | 296 | 298 | 303 |
| A1 | T+2부터 음수 | 211 | 148 | 149 | 145 | 147 | 148 | 146 | 146 | 148 |
| A1 | T+2부터 양수 | 204 | 155 | 156 | 152 | 154 | 154 | 150 | 152 | 155 |
| A1 | T까지 | 801 | 539 | 539 | 538 | 533 | 537 | 536 | 537 | 538 |
| A1 | T+1 | 64 | 38 | 38 | 38 | 38 | 38 | 37 | 37 | 38 |
| A1 | 연동 T+1부터 | 141 | 79 | 79 | 79 | 78 | 79 | 79 | 79 | 79 |
| A1 | 무관 T+1부터 | 338 | 262 | 264 | 256 | 261 | 261 | 254 | 256 | 262 |
| A1 | 손상 T+1부터 | 231 | 169 | 171 | 170 | 170 | 171 | 169 | 171 | 169 |
| A1 | 무손상 T+1부터 | 248 | 172 | 172 | 165 | 169 | 169 | 164 | 164 | 172 |
| A1 | 한 곳 손상 전체 | 320 | 229 | 231 | 231 | 231 | 232 | 231 | 230 | 229 |
| A1 | 전체 손상 전체 | 320 | 224 | 224 | 223 | 223 | 223 | 222 | 221 | 223 |
| A2 | T 전 | 745 | 513 | 513 | 513 | 512 | 513 | 512 | 508 | 516 |
| A2 | T | 64 | 49 | 49 | 47 | 47 | 47 | 47 | 44 | 48 |
| A2 | T 후 | 471 | 339 | 339 | 339 | 339 | 337 | 341 | 340 | 339 |
| A2 | T+2부터 | 407 | 290 | 290 | 290 | 290 | 287 | 293 | 293 | 290 |
| A2 | T+2부터 음수 | 130 | 89 | 89 | 90 | 88 | 88 | 92 | 94 | 89 |
| A2 | T+2부터 양수 | 277 | 201 | 201 | 200 | 202 | 199 | 201 | 199 | 201 |
| A2 | T까지 | 809 | 562 | 562 | 560 | 559 | 560 | 559 | 552 | 564 |
| A2 | T+1 | 64 | 49 | 49 | 49 | 49 | 50 | 48 | 47 | 49 |
| A2 | 연동 T+1부터 | 162 | 102 | 102 | 102 | 103 | 101 | 103 | 104 | 102 |
| A2 | 무관 T+1부터 | 309 | 237 | 237 | 237 | 236 | 236 | 238 | 236 | 237 |
| A2 | 손상 T+1부터 | 245 | 176 | 176 | 176 | 178 | 177 | 179 | 181 | 176 |
| A2 | 무손상 T+1부터 | 226 | 163 | 163 | 163 | 161 | 160 | 162 | 159 | 163 |
| A2 | 한 곳 손상 전체 | 320 | 221 | 221 | 220 | 220 | 220 | 223 | 218 | 223 |
| A2 | 전체 손상 전체 | 320 | 224 | 224 | 224 | 226 | 225 | 225 | 222 | 224 |
| B1 | T 전 | 782 | 513 | 513 | 513 | 513 | 512 | 516 | 505 | 511 |
| B1 | T | 64 | 49 | 49 | 51 | 44 | 49 | 43 | 45 | 47 |
| B1 | T 후 | 434 | 329 | 328 | 323 | 332 | 330 | 329 | 332 | 330 |
| B1 | T+2부터 | 370 | 285 | 284 | 281 | 287 | 286 | 285 | 288 | 286 |
| B1 | T+2부터 음수 | 155 | 115 | 115 | 111 | 117 | 116 | 116 | 119 | 116 |
| B1 | T+2부터 양수 | 215 | 170 | 169 | 170 | 170 | 170 | 169 | 169 | 170 |
| B1 | T까지 | 846 | 562 | 562 | 564 | 557 | 561 | 559 | 550 | 558 |
| B1 | T+1 | 64 | 44 | 44 | 42 | 45 | 44 | 44 | 44 | 44 |
| B1 | 연동 T+1부터 | 141 | 87 | 86 | 87 | 88 | 86 | 89 | 88 | 88 |
| B1 | 무관 T+1부터 | 293 | 242 | 242 | 236 | 244 | 244 | 240 | 244 | 242 |
| B1 | 손상 T+1부터 | 197 | 155 | 154 | 152 | 154 | 154 | 154 | 155 | 156 |
| B1 | 무손상 T+1부터 | 237 | 174 | 174 | 171 | 178 | 176 | 175 | 177 | 174 |
| B1 | 한 곳 손상 전체 | 320 | 233 | 232 | 231 | 228 | 230 | 230 | 226 | 230 |
| B1 | 전체 손상 전체 | 320 | 219 | 219 | 219 | 217 | 219 | 218 | 217 | 219 |
| B2 | T 전 | 703 | 485 | 485 | 485 | 486 | 484 | 484 | 472 | 486 |
| B2 | T | 64 | 38 | 38 | 40 | 40 | 39 | 40 | 39 | 39 |
| B2 | T 후 | 513 | 345 | 345 | 345 | 353 | 350 | 350 | 349 | 351 |
| B2 | T+2부터 | 449 | 305 | 305 | 304 | 313 | 310 | 309 | 309 | 310 |
| B2 | T+2부터 음수 | 184 | 130 | 131 | 131 | 133 | 130 | 135 | 130 | 131 |
| B2 | T+2부터 양수 | 265 | 175 | 174 | 173 | 180 | 180 | 174 | 179 | 179 |
| B2 | T까지 | 767 | 523 | 523 | 525 | 526 | 523 | 524 | 511 | 525 |
| B2 | T+1 | 64 | 40 | 40 | 41 | 40 | 40 | 41 | 40 | 41 |
| B2 | 연동 T+1부터 | 166 | 94 | 95 | 97 | 99 | 96 | 98 | 97 | 95 |
| B2 | 무관 T+1부터 | 347 | 251 | 250 | 248 | 254 | 254 | 252 | 252 | 256 |
| B2 | 손상 T+1부터 | 242 | 160 | 159 | 160 | 165 | 162 | 164 | 164 | 166 |
| B2 | 무손상 T+1부터 | 271 | 185 | 186 | 185 | 188 | 188 | 186 | 185 | 185 |
| B2 | 한 곳 손상 전체 | 320 | 203 | 201 | 204 | 207 | 204 | 204 | 205 | 208 |
| B2 | 전체 손상 전체 | 320 | 218 | 219 | 218 | 220 | 219 | 221 | 220 | 221 |
| C1 | T 전 | 700 | 459 | 459 | 459 | 454 | 456 | 459 | 453 | 458 |
| C1 | T | 64 | 49 | 49 | 39 | 52 | 49 | 52 | 46 | 51 |
| C1 | T 후 | 516 | 352 | 353 | 352 | 353 | 354 | 352 | 357 | 353 |
| C1 | T+2부터 | 452 | 307 | 308 | 307 | 309 | 309 | 308 | 312 | 308 |
| C1 | T+2부터 음수 | 142 | 87 | 88 | 88 | 88 | 89 | 88 | 88 | 88 |
| C1 | T+2부터 양수 | 310 | 220 | 220 | 219 | 221 | 220 | 220 | 224 | 220 |
| C1 | T까지 | 764 | 508 | 508 | 498 | 506 | 505 | 511 | 499 | 509 |
| C1 | T+1 | 64 | 45 | 45 | 45 | 44 | 45 | 44 | 45 | 45 |
| C1 | 연동 T+1부터 | 188 | 112 | 112 | 115 | 112 | 113 | 113 | 112 | 112 |
| C1 | 무관 T+1부터 | 328 | 240 | 241 | 237 | 241 | 241 | 239 | 245 | 241 |
| C1 | 손상 T+1부터 | 241 | 160 | 161 | 161 | 161 | 161 | 158 | 163 | 161 |
| C1 | 무손상 T+1부터 | 275 | 192 | 192 | 191 | 192 | 193 | 194 | 194 | 192 |
| C1 | 한 곳 손상 전체 | 320 | 212 | 213 | 212 | 215 | 213 | 212 | 209 | 212 |
| C1 | 전체 손상 전체 | 320 | 221 | 221 | 217 | 222 | 220 | 223 | 225 | 223 |
| C2 | T 전 | 711 | 478 | 478 | 478 | 479 | 478 | 478 | 479 | 480 |
| C2 | T | 64 | 35 | 35 | 35 | 36 | 35 | 36 | 35 | 37 |
| C2 | T 후 | 505 | 357 | 358 | 349 | 362 | 358 | 361 | 359 | 358 |
| C2 | T+2부터 | 441 | 314 | 315 | 306 | 317 | 315 | 316 | 315 | 315 |
| C2 | T+2부터 음수 | 175 | 129 | 130 | 126 | 133 | 130 | 132 | 130 | 129 |
| C2 | T+2부터 양수 | 266 | 185 | 185 | 180 | 184 | 185 | 184 | 185 | 186 |
| C2 | T까지 | 775 | 513 | 513 | 513 | 515 | 513 | 514 | 514 | 517 |
| C2 | T+1 | 64 | 43 | 43 | 43 | 45 | 43 | 45 | 44 | 43 |
| C2 | 연동 T+1부터 | 203 | 123 | 124 | 127 | 128 | 124 | 128 | 126 | 123 |
| C2 | 무관 T+1부터 | 302 | 234 | 234 | 222 | 234 | 234 | 233 | 233 | 235 |
| C2 | 손상 T+1부터 | 247 | 171 | 172 | 162 | 176 | 172 | 174 | 173 | 172 |
| C2 | 무손상 T+1부터 | 258 | 186 | 186 | 187 | 186 | 186 | 187 | 186 | 186 |
| C2 | 한 곳 손상 전체 | 320 | 232 | 233 | 225 | 237 | 233 | 237 | 239 | 236 |
| C2 | 전체 손상 전체 | 320 | 207 | 207 | 206 | 207 | 207 | 207 | 205 | 208 |

</details>

<details>
<summary>3. 상태 갱신 이후의 고침과 잃음</summary>

T+1부터 주 후보 P를 각 대조와 비교했다. Brier 이득은 대조에서 P의 평균 오차를 뺀 값이다. 확률 변경은 총변동거리 10⁻¹⁰ 초과다.

| 평가 | 대조 | 건수 | P 동시 | 대조 동시 | 고침 | 잃음 | 대조 Brier | P Brier | Brier 이득 | 확률 변경 | 평균 TV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | `conditional473` | 479 | 341 | 343 | 0 | 2 | 0.407918 | 0.408300 | -0.000382 | 264 | 0.00981 |
| A1 | `motion479` | 479 | 341 | 343 | 1 | 3 | 0.406930 | 0.408300 | -0.00137 | 470 | 0.0145 |
| A1 | `fitshared_b479` | 479 | 341 | 342 | 1 | 2 | 0.406627 | 0.408300 | -0.00167 | 473 | 0.0152 |
| A1 | `compact479` | 479 | 341 | 343 | 1 | 3 | 0.406874 | 0.408300 | -0.00143 | 470 | 0.0159 |
| A1 | `arrival479` | 479 | 341 | 343 | 1 | 3 | 0.407019 | 0.408300 | -0.00128 | 470 | 0.0138 |
| A1 | `sharing480` | 479 | 341 | 342 | 1 | 2 | 0.406737 | 0.408300 | -0.00156 | 473 | 0.0157 |
| A1 | `separate480` | 479 | 341 | 342 | 1 | 2 | 0.406735 | 0.408300 | -0.00156 | 473 | 0.0157 |
| A1 | `opposed480` | 479 | 341 | 343 | 0 | 2 | 0.407917 | 0.408300 | -0.000383 | 473 | 0.00981 |
| A1 | `provenance481` | 479 | 341 | 340 | 2 | 1 | 0.409877 | 0.408300 | 0.00158 | 362 | 0.0126 |
| A1 | `detail481` | 479 | 341 | 341 | 2 | 2 | 0.409930 | 0.408300 | 0.00163 | 304 | 0.012 |
| A1 | `selective481` | 479 | 341 | 341 | 2 | 2 | 0.410063 | 0.408300 | 0.00176 | 304 | 0.0123 |
| A1 | `spread482` | 479 | 341 | 340 | 3 | 2 | 0.409830 | 0.408300 | 0.00153 | 304 | 0.0123 |
| A1 | `ranking482` | 479 | 341 | 339 | 3 | 1 | 0.411405 | 0.408300 | 0.00311 | 304 | 0.0141 |
| A1 | `absolute482` | 479 | 341 | 340 | 2 | 1 | 0.411458 | 0.408300 | 0.00316 | 476 | 0.0202 |
| A1 | `interaction483` | 479 | 341 | 343 | 0 | 2 | 0.408120 | 0.408300 | -0.000179 | 304 | 0.00955 |
| A1 | `normalized483` | 479 | 341 | 343 | 0 | 2 | 0.407791 | 0.408300 | -0.000508 | 304 | 0.00829 |
| A1 | `gated483` | 479 | 341 | 345 | 0 | 4 | 0.407779 | 0.408300 | -0.00052 | 304 | 0.00884 |
| A1 | `held_a484` | 479 | 341 | 342 | 0 | 1 | 0.407438 | 0.408300 | -0.000862 | 243 | 0.00823 |
| A1 | `open_a484` | 479 | 341 | 342 | 0 | 1 | 0.407738 | 0.408300 | -0.000562 | 243 | 0.00816 |
| A1 | `static_a484` | 479 | 341 | 336 | 6 | 1 | 0.413467 | 0.408300 | 0.00517 | 404 | 0.0256 |
| A1 | `blind_a484` | 479 | 341 | 343 | 1 | 3 | 0.411237 | 0.408300 | 0.00294 | 264 | 0.0129 |
| A1 | `flip_a484` | 479 | 341 | 342 | 1 | 2 | 0.408612 | 0.408300 | 0.000312 | 264 | 0.0208 |
| A1 | `reverse_a484` | 479 | 341 | 342 | 1 | 2 | 0.408612 | 0.408300 | 0.000312 | 264 | 0.0208 |
| A1 | `roll_a484` | 479 | 341 | 343 | 1 | 3 | 0.409631 | 0.408300 | 0.00133 | 359 | 0.0181 |
| A1 | `noverify_a484` | 479 | 341 | 335 | 8 | 2 | 0.418388 | 0.408300 | 0.0101 | 479 | 0.0453 |
| A1 | `cut_a484` | 479 | 341 | 343 | 0 | 2 | 0.407918 | 0.408300 | -0.000382 | 264 | 0.00981 |
| A1 | `zero_a484` | 479 | 341 | 343 | 0 | 2 | 0.407918 | 0.408300 | -0.000382 | 264 | 0.00981 |
| A1 | `pastonly_a484` | 479 | 341 | 342 | 0 | 1 | 0.408761 | 0.408300 | 0.000461 | 264 | 0.00543 |
| A1 | `skipfirst_a484` | 479 | 341 | 341 | 0 | 0 | 0.408310 | 0.408300 | 1e-05 | 64 | 5.09e-05 |
| A1 | `pulse_a484` | 479 | 341 | 343 | 0 | 2 | 0.407904 | 0.408300 | -0.000395 | 264 | 0.00979 |
| A1 | `nodir_a484` | 479 | 341 | 343 | 1 | 3 | 0.410711 | 0.408300 | 0.00241 | 264 | 0.0125 |
| A1 | `plain_a484` | 479 | 341 | 340 | 1 | 0 | 0.408762 | 0.408300 | 0.000462 | 264 | 0.00604 |
| A1 | `opposite_a484` | 479 | 341 | 343 | 0 | 2 | 0.409466 | 0.408300 | 0.00117 | 264 | 0.0183 |
| A1 | `firstflip_a484` | 479 | 341 | 341 | 0 | 0 | 0.408327 | 0.408300 | 2.74e-05 | 64 | 9.53e-05 |
| A1 | `alternate_a484` | 479 | 341 | 341 | 0 | 0 | 0.408312 | 0.408300 | 1.27e-05 | 64 | 6.51e-05 |
| A1 | `between_a484` | 479 | 341 | 341 | 1 | 1 | 0.407274 | 0.408300 | -0.00103 | 304 | 0.00755 |
| A1 | `global_a484` | 479 | 341 | 341 | 1 | 1 | 0.407247 | 0.408300 | -0.00105 | 304 | 0.00748 |
| A1 | `firstscore_a484` | 479 | 341 | 341 | 0 | 0 | 0.408265 | 0.408300 | -3.42e-05 | 109 | 0.000122 |
| A1 | `firsttag_a484` | 479 | 341 | 341 | 0 | 0 | 0.408281 | 0.408300 | -1.83e-05 | 64 | 6.15e-05 |
| A1 | `firstplain_a484` | 479 | 341 | 341 | 0 | 0 | 0.408308 | 0.408300 | 8.78e-06 | 64 | 4.8e-05 |
| A1 | `skipread_a484` | 479 | 341 | 342 | 0 | 1 | 0.408771 | 0.408300 | 0.000472 | 264 | 0.00544 |
| A1 | `fitopen_a484` | 479 | 341 | 342 | 0 | 1 | 0.407631 | 0.408300 | -0.000669 | 264 | 0.00856 |
| A1 | `fitbetween_a484` | 479 | 341 | 344 | 0 | 3 | 0.407616 | 0.408300 | -0.000683 | 304 | 0.00838 |
| A1 | `fitfirstscore_a484` | 479 | 341 | 341 | 0 | 0 | 0.408258 | 0.408300 | -4.17e-05 | 309 | 0.000227 |
| A1 | `fitfirsttag_a484` | 479 | 341 | 341 | 0 | 0 | 0.408270 | 0.408300 | -2.94e-05 | 264 | 0.000158 |
| A1 | `fitnodir_a484` | 479 | 341 | 342 | 1 | 2 | 0.409412 | 0.408300 | 0.00111 | 264 | 0.0113 |
| A1 | `adjust` | 479 | 341 | 333 | 11 | 3 | 0.404824 | 0.408300 | -0.00348 | 476 | 0.0392 |
| A1 | `phase112` | 479 | 341 | 340 | 4 | 3 | 0.407500 | 0.408300 | -0.000799 | 476 | 0.0446 |
| A1 | `stage_full` | 479 | 341 | 339 | 6 | 4 | 0.403793 | 0.408300 | -0.00451 | 476 | 0.0551 |
| A1 | `adapter` | 479 | 341 | 335 | 18 | 12 | 0.408887 | 0.408300 | 0.000588 | 477 | 0.0565 |
| A2 | `conditional473` | 471 | 339 | 339 | 0 | 0 | 0.384920 | 0.391075 | -0.00615 | 295 | 0.0125 |
| A2 | `motion479` | 471 | 339 | 339 | 0 | 0 | 0.386661 | 0.391075 | -0.00441 | 459 | 0.0152 |
| A2 | `fitshared_b479` | 471 | 339 | 338 | 1 | 0 | 0.387945 | 0.391075 | -0.00313 | 461 | 0.0166 |
| A2 | `compact479` | 471 | 339 | 338 | 1 | 0 | 0.386832 | 0.391075 | -0.00424 | 459 | 0.0154 |
| A2 | `arrival479` | 471 | 339 | 338 | 1 | 0 | 0.387786 | 0.391075 | -0.00329 | 459 | 0.0166 |
| A2 | `sharing480` | 471 | 339 | 338 | 1 | 0 | 0.387316 | 0.391075 | -0.00376 | 461 | 0.016 |
| A2 | `separate480` | 471 | 339 | 338 | 1 | 0 | 0.387314 | 0.391075 | -0.00376 | 461 | 0.016 |
| A2 | `opposed480` | 471 | 339 | 339 | 0 | 0 | 0.384920 | 0.391075 | -0.00616 | 460 | 0.0125 |
| A2 | `provenance481` | 471 | 339 | 343 | 0 | 4 | 0.386303 | 0.391075 | -0.00477 | 372 | 0.0131 |
| A2 | `detail481` | 471 | 339 | 342 | 0 | 3 | 0.388085 | 0.391075 | -0.00299 | 341 | 0.0129 |
| A2 | `selective481` | 471 | 339 | 342 | 0 | 3 | 0.388453 | 0.391075 | -0.00262 | 341 | 0.0131 |
| A2 | `spread482` | 471 | 339 | 342 | 0 | 3 | 0.388059 | 0.391075 | -0.00302 | 341 | 0.0128 |
| A2 | `ranking482` | 471 | 339 | 342 | 0 | 3 | 0.386464 | 0.391075 | -0.00461 | 341 | 0.0138 |
| A2 | `absolute482` | 471 | 339 | 342 | 0 | 3 | 0.388126 | 0.391075 | -0.00295 | 471 | 0.0136 |
| A2 | `interaction483` | 471 | 339 | 339 | 0 | 0 | 0.384963 | 0.391075 | -0.00611 | 341 | 0.0125 |
| A2 | `normalized483` | 471 | 339 | 337 | 2 | 0 | 0.393263 | 0.391075 | 0.00219 | 341 | 0.00747 |
| A2 | `gated483` | 471 | 339 | 340 | 0 | 1 | 0.390425 | 0.391075 | -0.00065 | 341 | 0.00818 |
| A2 | `held_a484` | 471 | 339 | 339 | 0 | 0 | 0.385306 | 0.391075 | -0.00577 | 273 | 0.00975 |
| A2 | `open_a484` | 471 | 339 | 339 | 0 | 0 | 0.385312 | 0.391075 | -0.00576 | 273 | 0.01 |
| A2 | `static_a484` | 471 | 339 | 337 | 2 | 0 | 0.397940 | 0.391075 | 0.00687 | 393 | 0.0169 |
| A2 | `blind_a484` | 471 | 339 | 339 | 0 | 0 | 0.392390 | 0.391075 | 0.00132 | 295 | 0.00204 |
| A2 | `flip_a484` | 471 | 339 | 338 | 1 | 0 | 0.385080 | 0.391075 | -0.00599 | 295 | 0.0295 |
| A2 | `reverse_a484` | 471 | 339 | 338 | 1 | 0 | 0.385080 | 0.391075 | -0.00599 | 295 | 0.0295 |
| A2 | `roll_a484` | 471 | 339 | 340 | 0 | 1 | 0.388630 | 0.391075 | -0.00244 | 346 | 0.0261 |
| A2 | `noverify_a484` | 471 | 339 | 339 | 2 | 2 | 0.391930 | 0.391075 | 0.000855 | 471 | 0.0503 |
| A2 | `cut_a484` | 471 | 339 | 339 | 0 | 0 | 0.384920 | 0.391075 | -0.00615 | 295 | 0.0125 |
| A2 | `zero_a484` | 471 | 339 | 339 | 0 | 0 | 0.384920 | 0.391075 | -0.00615 | 295 | 0.0125 |
| A2 | `pastonly_a484` | 471 | 339 | 339 | 0 | 0 | 0.390573 | 0.391075 | -0.000502 | 295 | 0.00297 |
| A2 | `skipfirst_a484` | 471 | 339 | 339 | 0 | 0 | 0.391060 | 0.391075 | -1.49e-05 | 107 | 0.000123 |
| A2 | `pulse_a484` | 471 | 339 | 339 | 0 | 0 | 0.384935 | 0.391075 | -0.00614 | 295 | 0.0125 |
| A2 | `nodir_a484` | 471 | 339 | 339 | 0 | 0 | 0.391387 | 0.391075 | 0.000312 | 295 | 0.00134 |
| A2 | `plain_a484` | 471 | 339 | 339 | 0 | 0 | 0.385514 | 0.391075 | -0.00556 | 295 | 0.0101 |
| A2 | `opposite_a484` | 471 | 339 | 339 | 0 | 0 | 0.391521 | 0.391075 | 0.000447 | 295 | 0.00255 |
| A2 | `firstflip_a484` | 471 | 339 | 339 | 0 | 0 | 0.391037 | 0.391075 | -3.78e-05 | 107 | 0.000238 |
| A2 | `alternate_a484` | 471 | 339 | 339 | 0 | 0 | 0.391043 | 0.391075 | -3.2e-05 | 107 | 0.000169 |
| A2 | `between_a484` | 471 | 339 | 339 | 0 | 0 | 0.391899 | 0.391075 | 0.000825 | 341 | 0.00308 |
| A2 | `global_a484` | 471 | 339 | 339 | 0 | 0 | 0.391895 | 0.391075 | 0.00082 | 341 | 0.00304 |
| A2 | `firstscore_a484` | 471 | 339 | 340 | 0 | 1 | 0.391120 | 0.391075 | 4.57e-05 | 130 | 0.000548 |
| A2 | `firsttag_a484` | 471 | 339 | 339 | 0 | 0 | 0.391065 | 0.391075 | -9.96e-06 | 107 | 0.000157 |
| A2 | `firstplain_a484` | 471 | 339 | 339 | 0 | 0 | 0.391061 | 0.391075 | -1.35e-05 | 107 | 0.000117 |
| A2 | `skipread_a484` | 471 | 339 | 339 | 0 | 0 | 0.390549 | 0.391075 | -0.000525 | 295 | 0.00301 |
| A2 | `fitopen_a484` | 471 | 339 | 340 | 0 | 1 | 0.385517 | 0.391075 | -0.00556 | 295 | 0.0136 |
| A2 | `fitbetween_a484` | 471 | 339 | 337 | 2 | 0 | 0.394287 | 0.391075 | 0.00321 | 341 | 0.00775 |
| A2 | `fitfirstscore_a484` | 471 | 339 | 338 | 2 | 1 | 0.395079 | 0.391075 | 0.004 | 318 | 0.00699 |
| A2 | `fitfirsttag_a484` | 471 | 339 | 339 | 0 | 0 | 0.390718 | 0.391075 | -0.000356 | 295 | 0.000691 |
| A2 | `fitnodir_a484` | 471 | 339 | 339 | 0 | 0 | 0.392425 | 0.391075 | 0.00135 | 295 | 0.0021 |
| A2 | `adjust` | 471 | 339 | 341 | 4 | 6 | 0.381674 | 0.391075 | -0.0094 | 471 | 0.0424 |
| A2 | `phase112` | 471 | 339 | 337 | 3 | 1 | 0.400092 | 0.391075 | 0.00902 | 471 | 0.0392 |
| A2 | `stage_full` | 471 | 339 | 339 | 4 | 4 | 0.399546 | 0.391075 | 0.00847 | 471 | 0.0506 |
| A2 | `adapter` | 471 | 339 | 340 | 12 | 13 | 0.393327 | 0.391075 | 0.00225 | 471 | 0.0641 |
| B1 | `conditional473` | 434 | 329 | 328 | 1 | 0 | 0.360421 | 0.363108 | -0.00269 | 234 | 0.00951 |
| B1 | `motion479` | 434 | 329 | 328 | 2 | 1 | 0.358324 | 0.363108 | -0.00478 | 425 | 0.0191 |
| B1 | `fitshared_b479` | 434 | 329 | 329 | 2 | 2 | 0.357144 | 0.363108 | -0.00596 | 425 | 0.0222 |
| B1 | `compact479` | 434 | 329 | 327 | 3 | 1 | 0.357870 | 0.363108 | -0.00524 | 425 | 0.0205 |
| B1 | `arrival479` | 434 | 329 | 329 | 2 | 2 | 0.357758 | 0.363108 | -0.00535 | 425 | 0.0202 |
| B1 | `sharing480` | 434 | 329 | 329 | 2 | 2 | 0.357486 | 0.363108 | -0.00562 | 425 | 0.0224 |
| B1 | `separate480` | 434 | 329 | 329 | 2 | 2 | 0.357486 | 0.363108 | -0.00562 | 425 | 0.0224 |
| B1 | `opposed480` | 434 | 329 | 328 | 1 | 0 | 0.360421 | 0.363108 | -0.00269 | 424 | 0.00951 |
| B1 | `provenance481` | 434 | 329 | 329 | 0 | 0 | 0.360227 | 0.363108 | -0.00288 | 317 | 0.0114 |
| B1 | `detail481` | 434 | 329 | 328 | 1 | 0 | 0.360069 | 0.363108 | -0.00304 | 277 | 0.0108 |
| B1 | `selective481` | 434 | 329 | 328 | 1 | 0 | 0.360080 | 0.363108 | -0.00303 | 277 | 0.0118 |
| B1 | `spread482` | 434 | 329 | 328 | 1 | 0 | 0.360240 | 0.363108 | -0.00287 | 277 | 0.012 |
| B1 | `ranking482` | 434 | 329 | 328 | 1 | 0 | 0.360235 | 0.363108 | -0.00287 | 277 | 0.0128 |
| B1 | `absolute482` | 434 | 329 | 328 | 1 | 0 | 0.361735 | 0.363108 | -0.00137 | 431 | 0.0222 |
| B1 | `interaction483` | 434 | 329 | 328 | 1 | 0 | 0.360329 | 0.363108 | -0.00278 | 277 | 0.0101 |
| B1 | `normalized483` | 434 | 329 | 328 | 1 | 0 | 0.363213 | 0.363108 | 0.000105 | 277 | 0.00501 |
| B1 | `gated483` | 434 | 329 | 328 | 1 | 0 | 0.360438 | 0.363108 | -0.00267 | 277 | 0.00943 |
| B1 | `within484` | 434 | 329 | 329 | 1 | 1 | 0.360329 | 0.363108 | -0.00278 | 234 | 0.0127 |
| B1 | `held_b484` | 434 | 329 | 329 | 0 | 0 | 0.361374 | 0.363108 | -0.00173 | 234 | 0.00687 |
| B1 | `open_b484` | 434 | 329 | 329 | 0 | 0 | 0.361231 | 0.363108 | -0.00188 | 234 | 0.007 |
| B1 | `static_b484` | 434 | 329 | 328 | 2 | 1 | 0.358415 | 0.363108 | -0.00469 | 341 | 0.0198 |
| B1 | `blind_b484` | 434 | 329 | 328 | 1 | 0 | 0.360889 | 0.363108 | -0.00222 | 234 | 0.0101 |
| B1 | `flip_b484` | 434 | 329 | 328 | 2 | 1 | 0.359985 | 0.363108 | -0.00312 | 234 | 0.0173 |
| B1 | `reverse_b484` | 434 | 329 | 328 | 2 | 1 | 0.359985 | 0.363108 | -0.00312 | 234 | 0.0173 |
| B1 | `roll_b484` | 434 | 329 | 330 | 1 | 2 | 0.361169 | 0.363108 | -0.00194 | 325 | 0.0219 |
| B1 | `noverify_b484` | 434 | 329 | 323 | 7 | 1 | 0.382620 | 0.363108 | 0.0195 | 434 | 0.0648 |
| B1 | `cut_b484` | 434 | 329 | 328 | 1 | 0 | 0.360421 | 0.363108 | -0.00269 | 234 | 0.00951 |
| B1 | `zero_b484` | 434 | 329 | 328 | 1 | 0 | 0.360421 | 0.363108 | -0.00269 | 234 | 0.00951 |
| B1 | `pastonly_b484` | 434 | 329 | 329 | 1 | 1 | 0.362017 | 0.363108 | -0.00109 | 233 | 0.00579 |
| B1 | `skipfirst_b484` | 434 | 329 | 329 | 0 | 0 | 0.363243 | 0.363108 | 0.000135 | 234 | 0.00172 |
| B1 | `pulse_b484` | 434 | 329 | 328 | 1 | 0 | 0.360255 | 0.363108 | -0.00285 | 234 | 0.00971 |
| B1 | `nodir_b484` | 434 | 329 | 328 | 1 | 0 | 0.361124 | 0.363108 | -0.00198 | 234 | 0.0108 |
| B1 | `plain_b484` | 434 | 329 | 329 | 0 | 0 | 0.362016 | 0.363108 | -0.00109 | 234 | 0.00396 |
| B1 | `opposite_b484` | 434 | 329 | 328 | 2 | 1 | 0.360383 | 0.363108 | -0.00272 | 234 | 0.0171 |
| B1 | `firstflip_b484` | 434 | 329 | 330 | 0 | 1 | 0.363397 | 0.363108 | 0.000289 | 234 | 0.00339 |
| B1 | `alternate_b484` | 434 | 329 | 330 | 0 | 1 | 0.363079 | 0.363108 | -2.87e-05 | 232 | 0.00237 |
| B1 | `between_b484` | 434 | 329 | 331 | 0 | 2 | 0.363435 | 0.363108 | 0.000327 | 277 | 0.00697 |
| B1 | `global_b484` | 434 | 329 | 330 | 0 | 1 | 0.362727 | 0.363108 | -0.00038 | 277 | 0.00466 |
| B1 | `firstscore_b484` | 434 | 329 | 329 | 0 | 0 | 0.363858 | 0.363108 | 0.000751 | 354 | 0.00224 |
| B1 | `firsttag_b484` | 434 | 329 | 327 | 3 | 1 | 0.363850 | 0.363108 | 0.000743 | 223 | 0.00499 |
| B1 | `firstplain_b484` | 434 | 329 | 329 | 0 | 0 | 0.363228 | 0.363108 | 0.00012 | 234 | 0.00156 |
| B1 | `skipread_b484` | 434 | 329 | 329 | 1 | 1 | 0.362205 | 0.363108 | -0.000903 | 234 | 0.00597 |
| B1 | `pairwise_b484` | 434 | 329 | 329 | 0 | 0 | 0.363250 | 0.363108 | 0.000142 | 234 | 0.00172 |
| B1 | `wire_b484` | 434 | 329 | 329 | 0 | 0 | 0.363250 | 0.363108 | 0.000142 | 234 | 0.00172 |
| B1 | `bit_b484` | 434 | 329 | 329 | 0 | 0 | 0.363108 | 0.363108 | 4.8e-20 | 0 | 3.69e-19 |
| B1 | `fitopen_b484` | 434 | 329 | 329 | 1 | 1 | 0.360350 | 0.363108 | -0.00276 | 234 | 0.0107 |
| B1 | `fitbetween_b484` | 434 | 329 | 328 | 1 | 0 | 0.360020 | 0.363108 | -0.00309 | 277 | 0.0127 |
| B1 | `fitfirstscore_b484` | 434 | 329 | 329 | 0 | 0 | 0.361550 | 0.363108 | -0.00156 | 366 | 0.00641 |
| B1 | `fitfirsttag_b484` | 434 | 329 | 327 | 3 | 1 | 0.363940 | 0.363108 | 0.000833 | 234 | 0.00515 |
| B1 | `fitnodir_b484` | 434 | 329 | 328 | 1 | 0 | 0.360303 | 0.363108 | -0.0028 | 234 | 0.01 |
| B1 | `fitpairwise_b484` | 434 | 329 | 329 | 1 | 1 | 0.360329 | 0.363108 | -0.00278 | 234 | 0.0127 |
| B1 | `adjust` | 434 | 329 | 329 | 5 | 5 | 0.361241 | 0.363108 | -0.00187 | 431 | 0.0433 |
| B1 | `phase112` | 434 | 329 | 330 | 2 | 3 | 0.356440 | 0.363108 | -0.00667 | 431 | 0.0304 |
| B1 | `stage_full` | 434 | 329 | 332 | 3 | 6 | 0.351198 | 0.363108 | -0.0119 | 431 | 0.0468 |
| B1 | `adapter` | 434 | 329 | 332 | 6 | 9 | 0.359255 | 0.363108 | -0.00385 | 434 | 0.0637 |
| B2 | `conditional473` | 513 | 345 | 345 | 2 | 2 | 0.442122 | 0.443423 | -0.0013 | 280 | 0.0109 |
| B2 | `motion479` | 513 | 345 | 346 | 1 | 2 | 0.441708 | 0.443423 | -0.00171 | 503 | 0.0127 |
| B2 | `fitshared_b479` | 513 | 345 | 345 | 2 | 2 | 0.442162 | 0.443423 | -0.00126 | 502 | 0.0111 |
| B2 | `compact479` | 513 | 345 | 346 | 1 | 2 | 0.441422 | 0.443423 | -0.002 | 503 | 0.0142 |
| B2 | `arrival479` | 513 | 345 | 345 | 2 | 2 | 0.442120 | 0.443423 | -0.0013 | 503 | 0.0109 |
| B2 | `sharing480` | 513 | 345 | 345 | 2 | 2 | 0.442121 | 0.443423 | -0.0013 | 503 | 0.0109 |
| B2 | `separate480` | 513 | 345 | 345 | 2 | 2 | 0.442121 | 0.443423 | -0.0013 | 503 | 0.0109 |
| B2 | `opposed480` | 513 | 345 | 345 | 2 | 2 | 0.441605 | 0.443423 | -0.00182 | 503 | 0.0134 |
| B2 | `provenance481` | 513 | 345 | 346 | 1 | 2 | 0.442207 | 0.443423 | -0.00122 | 384 | 0.0109 |
| B2 | `detail481` | 513 | 345 | 345 | 1 | 1 | 0.442971 | 0.443423 | -0.000452 | 322 | 0.0102 |
| B2 | `selective481` | 513 | 345 | 345 | 1 | 1 | 0.442929 | 0.443423 | -0.000494 | 322 | 0.0101 |
| B2 | `spread482` | 513 | 345 | 346 | 1 | 2 | 0.443759 | 0.443423 | 0.000336 | 322 | 0.0103 |
| B2 | `ranking482` | 513 | 345 | 345 | 1 | 1 | 0.444885 | 0.443423 | 0.00146 | 322 | 0.0108 |
| B2 | `absolute482` | 513 | 345 | 346 | 1 | 2 | 0.443345 | 0.443423 | -7.73e-05 | 508 | 0.0104 |
| B2 | `interaction483` | 513 | 345 | 345 | 2 | 2 | 0.442120 | 0.443423 | -0.0013 | 322 | 0.0109 |
| B2 | `normalized483` | 513 | 345 | 345 | 0 | 0 | 0.443443 | 0.443423 | 2.03e-05 | 322 | 0.00752 |
| B2 | `gated483` | 513 | 345 | 344 | 1 | 0 | 0.442656 | 0.443423 | -0.000767 | 322 | 0.00611 |
| B2 | `within484` | 513 | 345 | 345 | 0 | 0 | 0.444211 | 0.443423 | 0.000788 | 280 | 0.00425 |
| B2 | `held_b484` | 513 | 345 | 342 | 3 | 0 | 0.443819 | 0.443423 | 0.000396 | 280 | 0.00909 |
| B2 | `open_b484` | 513 | 345 | 343 | 3 | 1 | 0.442151 | 0.443423 | -0.00127 | 280 | 0.0103 |
| B2 | `static_b484` | 513 | 345 | 347 | 1 | 3 | 0.441621 | 0.443423 | -0.0018 | 430 | 0.0172 |
| B2 | `blind_b484` | 513 | 345 | 346 | 1 | 2 | 0.444131 | 0.443423 | 0.000709 | 280 | 0.0107 |
| B2 | `flip_b484` | 513 | 345 | 344 | 3 | 2 | 0.446536 | 0.443423 | 0.00311 | 280 | 0.0214 |
| B2 | `reverse_b484` | 513 | 345 | 344 | 3 | 2 | 0.446536 | 0.443423 | 0.00311 | 280 | 0.0214 |
| B2 | `roll_b484` | 513 | 345 | 346 | 3 | 4 | 0.443399 | 0.443423 | -2.34e-05 | 378 | 0.0198 |
| B2 | `noverify_b484` | 513 | 345 | 345 | 7 | 7 | 0.452643 | 0.443423 | 0.00922 | 513 | 0.0586 |
| B2 | `cut_b484` | 513 | 345 | 345 | 2 | 2 | 0.442122 | 0.443423 | -0.0013 | 280 | 0.0109 |
| B2 | `zero_b484` | 513 | 345 | 345 | 2 | 2 | 0.442122 | 0.443423 | -0.0013 | 280 | 0.0109 |
| B2 | `pastonly_b484` | 513 | 345 | 346 | 0 | 1 | 0.442309 | 0.443423 | -0.00111 | 280 | 0.00475 |
| B2 | `skipfirst_b484` | 513 | 345 | 344 | 1 | 0 | 0.444964 | 0.443423 | 0.00154 | 280 | 0.00423 |
| B2 | `pulse_b484` | 513 | 345 | 345 | 2 | 2 | 0.440760 | 0.443423 | -0.00266 | 280 | 0.0101 |
| B2 | `nodir_b484` | 513 | 345 | 346 | 1 | 2 | 0.444071 | 0.443423 | 0.000649 | 280 | 0.0104 |
| B2 | `plain_b484` | 513 | 345 | 346 | 1 | 2 | 0.442224 | 0.443423 | -0.0012 | 280 | 0.00801 |
| B2 | `opposite_b484` | 513 | 345 | 344 | 3 | 2 | 0.446225 | 0.443423 | 0.0028 | 280 | 0.0153 |
| B2 | `firstflip_b484` | 513 | 345 | 345 | 0 | 0 | 0.445967 | 0.443423 | 0.00254 | 280 | 0.00764 |
| B2 | `alternate_b484` | 513 | 345 | 345 | 0 | 0 | 0.445079 | 0.443423 | 0.00166 | 267 | 0.00484 |
| B2 | `between_b484` | 513 | 345 | 344 | 1 | 0 | 0.444118 | 0.443423 | 0.000695 | 322 | 0.00777 |
| B2 | `global_b484` | 513 | 345 | 345 | 0 | 0 | 0.443515 | 0.443423 | 9.26e-05 | 322 | 0.00539 |
| B2 | `firstscore_b484` | 513 | 345 | 346 | 1 | 2 | 0.444523 | 0.443423 | 0.0011 | 444 | 0.00783 |
| B2 | `firsttag_b484` | 513 | 345 | 344 | 1 | 0 | 0.444337 | 0.443423 | 0.000914 | 280 | 0.00396 |
| B2 | `firstplain_b484` | 513 | 345 | 344 | 1 | 0 | 0.444805 | 0.443423 | 0.00138 | 280 | 0.00387 |
| B2 | `skipread_b484` | 513 | 345 | 345 | 1 | 1 | 0.443258 | 0.443423 | -0.000165 | 280 | 0.00632 |
| B2 | `pairwise_b484` | 513 | 345 | 344 | 1 | 0 | 0.444962 | 0.443423 | 0.00154 | 280 | 0.00422 |
| B2 | `wire_b484` | 513 | 345 | 344 | 1 | 0 | 0.444962 | 0.443423 | 0.00154 | 280 | 0.00422 |
| B2 | `bit_b484` | 513 | 345 | 345 | 0 | 0 | 0.443423 | 0.443423 | 3.38e-20 | 0 | 4.56e-19 |
| B2 | `fitopen_b484` | 513 | 345 | 344 | 2 | 1 | 0.442282 | 0.443423 | -0.00114 | 280 | 0.0112 |
| B2 | `fitbetween_b484` | 513 | 345 | 345 | 1 | 1 | 0.445002 | 0.443423 | 0.00158 | 322 | 0.0102 |
| B2 | `fitfirstscore_b484` | 513 | 345 | 346 | 0 | 1 | 0.441746 | 0.443423 | -0.00168 | 444 | 0.00976 |
| B2 | `fitfirsttag_b484` | 513 | 345 | 344 | 1 | 0 | 0.442168 | 0.443423 | -0.00126 | 280 | 0.00808 |
| B2 | `fitnodir_b484` | 513 | 345 | 345 | 1 | 1 | 0.442070 | 0.443423 | -0.00135 | 280 | 0.0095 |
| B2 | `fitpairwise_b484` | 513 | 345 | 345 | 0 | 0 | 0.444211 | 0.443423 | 0.000788 | 280 | 0.00425 |
| B2 | `adjust` | 513 | 345 | 350 | 4 | 9 | 0.437558 | 0.443423 | -0.00586 | 508 | 0.0316 |
| B2 | `phase112` | 513 | 345 | 350 | 5 | 10 | 0.453441 | 0.443423 | 0.01 | 508 | 0.0437 |
| B2 | `stage_full` | 513 | 345 | 353 | 7 | 15 | 0.452477 | 0.443423 | 0.00905 | 508 | 0.0529 |
| B2 | `adapter` | 513 | 345 | 349 | 7 | 11 | 0.442805 | 0.443423 | -0.000618 | 513 | 0.0689 |
| C1 | `conditional473` | 516 | 352 | 353 | 0 | 1 | 0.404587 | 0.407994 | -0.00341 | 249 | 0.00894 |
| C1 | `motion479` | 516 | 352 | 352 | 1 | 1 | 0.404626 | 0.407994 | -0.00337 | 505 | 0.0164 |
| C1 | `fitshared_b479` | 516 | 352 | 353 | 0 | 1 | 0.404483 | 0.407994 | -0.00351 | 506 | 0.0171 |
| C1 | `compact479` | 516 | 352 | 352 | 0 | 0 | 0.404970 | 0.407994 | -0.00302 | 505 | 0.0176 |
| C1 | `arrival479` | 516 | 352 | 352 | 0 | 0 | 0.405635 | 0.407994 | -0.00236 | 505 | 0.0187 |
| C1 | `sharing480` | 516 | 352 | 353 | 0 | 1 | 0.404758 | 0.407994 | -0.00324 | 506 | 0.0176 |
| C1 | `separate480` | 516 | 352 | 353 | 0 | 1 | 0.404759 | 0.407994 | -0.00323 | 506 | 0.0176 |
| C1 | `opposed480` | 516 | 352 | 353 | 0 | 1 | 0.404588 | 0.407994 | -0.00341 | 506 | 0.00894 |
| C1 | `provenance481` | 516 | 352 | 352 | 0 | 0 | 0.406046 | 0.407994 | -0.00195 | 341 | 0.00743 |
| C1 | `detail481` | 516 | 352 | 354 | 0 | 2 | 0.405660 | 0.407994 | -0.00233 | 288 | 0.00655 |
| C1 | `selective481` | 516 | 352 | 354 | 0 | 2 | 0.405842 | 0.407994 | -0.00215 | 288 | 0.00648 |
| C1 | `spread482` | 516 | 352 | 354 | 0 | 2 | 0.406607 | 0.407994 | -0.00139 | 288 | 0.00689 |
| C1 | `ranking482` | 516 | 352 | 354 | 0 | 2 | 0.405127 | 0.407994 | -0.00287 | 288 | 0.00671 |
| C1 | `absolute482` | 516 | 352 | 353 | 1 | 2 | 0.404874 | 0.407994 | -0.00312 | 514 | 0.0107 |
| C1 | `interaction483` | 516 | 352 | 353 | 0 | 1 | 0.404653 | 0.407994 | -0.00334 | 288 | 0.00859 |
| C1 | `normalized483` | 516 | 352 | 351 | 1 | 0 | 0.410183 | 0.407994 | 0.00219 | 288 | 0.00704 |
| C1 | `gated483` | 516 | 352 | 349 | 3 | 0 | 0.411230 | 0.407994 | 0.00324 | 288 | 0.00622 |
| C1 | `within484` | 516 | 352 | 351 | 2 | 1 | 0.411658 | 0.407994 | 0.00366 | 249 | 0.00693 |
| C1 | `classes484` | 516 | 352 | 351 | 1 | 0 | 0.411292 | 0.407994 | 0.0033 | 249 | 0.00755 |
| C1 | `held_c484` | 516 | 352 | 352 | 0 | 0 | 0.405229 | 0.407994 | -0.00277 | 249 | 0.00605 |
| C1 | `open_c484` | 516 | 352 | 354 | 0 | 2 | 0.405038 | 0.407994 | -0.00296 | 249 | 0.00628 |
| C1 | `static_c484` | 516 | 352 | 355 | 0 | 3 | 0.410620 | 0.407994 | 0.00263 | 411 | 0.0216 |
| C1 | `blind_c484` | 516 | 352 | 352 | 0 | 0 | 0.407214 | 0.407994 | -0.000779 | 249 | 0.00502 |
| C1 | `flip_c484` | 516 | 352 | 353 | 0 | 1 | 0.405017 | 0.407994 | -0.00298 | 249 | 0.0162 |
| C1 | `reverse_c484` | 516 | 352 | 353 | 0 | 1 | 0.405018 | 0.407994 | -0.00298 | 249 | 0.0162 |
| C1 | `roll_c484` | 516 | 352 | 353 | 1 | 2 | 0.408658 | 0.407994 | 0.000665 | 396 | 0.0168 |
| C1 | `noverify_c484` | 516 | 352 | 352 | 5 | 5 | 0.413926 | 0.407994 | 0.00593 | 516 | 0.0516 |
| C1 | `cut_c484` | 516 | 352 | 353 | 0 | 1 | 0.404587 | 0.407994 | -0.00341 | 249 | 0.00894 |
| C1 | `zero_c484` | 516 | 352 | 353 | 0 | 1 | 0.404587 | 0.407994 | -0.00341 | 249 | 0.00894 |
| C1 | `pastonly_c484` | 516 | 352 | 353 | 0 | 1 | 0.407043 | 0.407994 | -0.00095 | 249 | 0.00407 |
| C1 | `skipfirst_c484` | 516 | 352 | 352 | 0 | 0 | 0.407874 | 0.407994 | -0.00012 | 249 | 0.00123 |
| C1 | `pulse_c484` | 516 | 352 | 353 | 0 | 1 | 0.404841 | 0.407994 | -0.00315 | 249 | 0.00839 |
| C1 | `nodir_c484` | 516 | 352 | 352 | 0 | 0 | 0.407689 | 0.407994 | -0.000304 | 249 | 0.00537 |
| C1 | `plain_c484` | 516 | 352 | 352 | 0 | 0 | 0.405227 | 0.407994 | -0.00277 | 249 | 0.00652 |
| C1 | `opposite_c484` | 516 | 352 | 354 | 0 | 2 | 0.406066 | 0.407994 | -0.00193 | 249 | 0.00896 |
| C1 | `firstflip_c484` | 516 | 352 | 352 | 0 | 0 | 0.407674 | 0.407994 | -0.00032 | 249 | 0.00238 |
| C1 | `alternate_c484` | 516 | 352 | 352 | 0 | 0 | 0.407856 | 0.407994 | -0.000138 | 249 | 0.00125 |
| C1 | `between_c484` | 516 | 352 | 351 | 2 | 1 | 0.408549 | 0.407994 | 0.000556 | 288 | 0.00466 |
| C1 | `global_c484` | 516 | 352 | 351 | 1 | 0 | 0.407804 | 0.407994 | -0.00019 | 288 | 0.00421 |
| C1 | `firstscore_c484` | 516 | 352 | 353 | 0 | 1 | 0.407998 | 0.407994 | 4.13e-06 | 440 | 0.00266 |
| C1 | `firsttag_c484` | 516 | 352 | 354 | 1 | 3 | 0.407350 | 0.407994 | -0.000644 | 249 | 0.0025 |
| C1 | `firstplain_c484` | 516 | 352 | 353 | 0 | 1 | 0.407984 | 0.407994 | -9.3e-06 | 249 | 0.00103 |
| C1 | `skipread_c484` | 516 | 352 | 353 | 0 | 1 | 0.406795 | 0.407994 | -0.0012 | 249 | 0.00462 |
| C1 | `pairwise_c484` | 516 | 352 | 352 | 0 | 0 | 0.407874 | 0.407994 | -0.00012 | 249 | 0.00122 |
| C1 | `wire_c484` | 516 | 352 | 352 | 0 | 0 | 0.407874 | 0.407994 | -0.00012 | 249 | 0.00122 |
| C1 | `bit_c484` | 516 | 352 | 352 | 0 | 0 | 0.408038 | 0.407994 | 4.4e-05 | 136 | 0.000205 |
| C1 | `flat_c484` | 516 | 352 | 354 | 0 | 2 | 0.408032 | 0.407994 | 3.88e-05 | 249 | 0.000972 |
| C1 | `nomoments_c484` | 516 | 352 | 352 | 0 | 0 | 0.407976 | 0.407994 | -1.74e-05 | 249 | 0.00023 |
| C1 | `regular_c484` | 516 | 352 | 352 | 1 | 1 | 0.407151 | 0.407994 | -0.000843 | 249 | 0.00252 |
| C1 | `fitopen_c484` | 516 | 352 | 354 | 0 | 2 | 0.404948 | 0.407994 | -0.00305 | 249 | 0.00733 |
| C1 | `fitbetween_c484` | 516 | 352 | 351 | 1 | 0 | 0.409970 | 0.407994 | 0.00198 | 288 | 0.00688 |
| C1 | `fitfirstscore_c484` | 516 | 352 | 353 | 0 | 1 | 0.410636 | 0.407994 | 0.00264 | 440 | 0.00894 |
| C1 | `fitfirsttag_c484` | 516 | 352 | 351 | 2 | 1 | 0.411548 | 0.407994 | 0.00355 | 249 | 0.0068 |
| C1 | `fitnodir_c484` | 516 | 352 | 349 | 3 | 0 | 0.412220 | 0.407994 | 0.00423 | 249 | 0.00724 |
| C1 | `fitpairwise_c484` | 516 | 352 | 353 | 0 | 1 | 0.410063 | 0.407994 | 0.00207 | 249 | 0.00578 |
| C1 | `fitflat_c484` | 516 | 352 | 351 | 1 | 0 | 0.411141 | 0.407994 | 0.00315 | 249 | 0.00711 |
| C1 | `fitnomoments_c484` | 516 | 352 | 353 | 0 | 1 | 0.407968 | 0.407994 | -2.56e-05 | 249 | 0.0011 |
| C1 | `adjust` | 516 | 352 | 352 | 3 | 3 | 0.404943 | 0.407994 | -0.00305 | 514 | 0.0317 |
| C1 | `phase112` | 516 | 352 | 354 | 0 | 2 | 0.406202 | 0.407994 | -0.00179 | 514 | 0.0256 |
| C1 | `stage_full` | 516 | 352 | 353 | 1 | 2 | 0.403343 | 0.407994 | -0.00465 | 514 | 0.0353 |
| C1 | `adapter` | 516 | 352 | 357 | 5 | 10 | 0.410877 | 0.407994 | 0.00288 | 515 | 0.0486 |
| C2 | `conditional473` | 505 | 357 | 358 | 1 | 2 | 0.404032 | 0.405872 | -0.00184 | 326 | 0.00908 |
| C2 | `motion479` | 505 | 357 | 361 | 1 | 5 | 0.401403 | 0.405872 | -0.00447 | 495 | 0.0223 |
| C2 | `fitshared_b479` | 505 | 357 | 357 | 2 | 2 | 0.401529 | 0.405872 | -0.00434 | 496 | 0.0204 |
| C2 | `compact479` | 505 | 357 | 361 | 1 | 5 | 0.400955 | 0.405872 | -0.00492 | 495 | 0.0266 |
| C2 | `arrival479` | 505 | 357 | 361 | 1 | 5 | 0.400790 | 0.405872 | -0.00508 | 495 | 0.025 |
| C2 | `sharing480` | 505 | 357 | 361 | 1 | 5 | 0.401122 | 0.405872 | -0.00475 | 496 | 0.0232 |
| C2 | `separate480` | 505 | 357 | 361 | 1 | 5 | 0.401119 | 0.405872 | -0.00475 | 496 | 0.0232 |
| C2 | `opposed480` | 505 | 357 | 358 | 1 | 2 | 0.403932 | 0.405872 | -0.00194 | 496 | 0.00935 |
| C2 | `provenance481` | 505 | 357 | 355 | 4 | 2 | 0.406427 | 0.405872 | 0.000556 | 427 | 0.00892 |
| C2 | `detail481` | 505 | 357 | 357 | 3 | 3 | 0.406152 | 0.405872 | 0.00028 | 374 | 0.00775 |
| C2 | `selective481` | 505 | 357 | 357 | 3 | 3 | 0.405981 | 0.405872 | 0.00011 | 374 | 0.00666 |
| C2 | `spread482` | 505 | 357 | 356 | 3 | 2 | 0.406579 | 0.405872 | 0.000708 | 374 | 0.0111 |
| C2 | `ranking482` | 505 | 357 | 357 | 2 | 2 | 0.405863 | 0.405872 | -8.79e-06 | 374 | 0.00785 |
| C2 | `absolute482` | 505 | 357 | 356 | 2 | 1 | 0.407354 | 0.405872 | 0.00148 | 503 | 0.0118 |
| C2 | `interaction483` | 505 | 357 | 358 | 1 | 2 | 0.404531 | 0.405872 | -0.00134 | 374 | 0.00701 |
| C2 | `normalized483` | 505 | 357 | 357 | 1 | 1 | 0.406960 | 0.405872 | 0.00109 | 374 | 0.00563 |
| C2 | `gated483` | 505 | 357 | 358 | 1 | 2 | 0.404488 | 0.405872 | -0.00138 | 374 | 0.0108 |
| C2 | `within484` | 505 | 357 | 357 | 1 | 1 | 0.406596 | 0.405872 | 0.000724 | 326 | 0.0049 |
| C2 | `classes484` | 505 | 357 | 357 | 1 | 1 | 0.406057 | 0.405872 | 0.000186 | 326 | 0.00349 |
| C2 | `held_c484` | 505 | 357 | 357 | 1 | 1 | 0.404077 | 0.405872 | -0.00179 | 326 | 0.00793 |
| C2 | `open_c484` | 505 | 357 | 359 | 0 | 2 | 0.403895 | 0.405872 | -0.00198 | 326 | 0.00777 |
| C2 | `static_c484` | 505 | 357 | 356 | 4 | 3 | 0.408688 | 0.405872 | 0.00282 | 428 | 0.0217 |
| C2 | `blind_c484` | 505 | 357 | 357 | 1 | 1 | 0.405983 | 0.405872 | 0.000112 | 326 | 0.00355 |
| C2 | `flip_c484` | 505 | 357 | 359 | 2 | 4 | 0.404291 | 0.405872 | -0.00158 | 326 | 0.0153 |
| C2 | `reverse_c484` | 505 | 357 | 358 | 2 | 3 | 0.404326 | 0.405872 | -0.00155 | 326 | 0.0154 |
| C2 | `roll_c484` | 505 | 357 | 362 | 1 | 6 | 0.406324 | 0.405872 | 0.000452 | 409 | 0.0191 |
| C2 | `noverify_c484` | 505 | 357 | 349 | 15 | 7 | 0.424182 | 0.405872 | 0.0183 | 505 | 0.054 |
| C2 | `cut_c484` | 505 | 357 | 358 | 1 | 2 | 0.404032 | 0.405872 | -0.00184 | 326 | 0.00908 |
| C2 | `zero_c484` | 505 | 357 | 358 | 1 | 2 | 0.404032 | 0.405872 | -0.00184 | 326 | 0.00908 |
| C2 | `pastonly_c484` | 505 | 357 | 358 | 0 | 1 | 0.405627 | 0.405872 | -0.000245 | 326 | 0.00251 |
| C2 | `skipfirst_c484` | 505 | 357 | 358 | 0 | 1 | 0.405914 | 0.405872 | 4.18e-05 | 326 | 0.00232 |
| C2 | `pulse_c484` | 505 | 357 | 357 | 1 | 1 | 0.403932 | 0.405872 | -0.00194 | 326 | 0.00797 |
| C2 | `nodir_c484` | 505 | 357 | 357 | 1 | 1 | 0.406094 | 0.405872 | 0.000222 | 326 | 0.00379 |
| C2 | `plain_c484` | 505 | 357 | 357 | 1 | 1 | 0.404248 | 0.405872 | -0.00162 | 326 | 0.00657 |
| C2 | `opposite_c484` | 505 | 357 | 357 | 1 | 1 | 0.405575 | 0.405872 | -0.000297 | 326 | 0.0054 |
| C2 | `firstflip_c484` | 505 | 357 | 359 | 0 | 2 | 0.405803 | 0.405872 | -6.83e-05 | 326 | 0.00456 |
| C2 | `alternate_c484` | 505 | 357 | 357 | 0 | 0 | 0.405454 | 0.405872 | -0.000418 | 322 | 0.00324 |
| C2 | `between_c484` | 505 | 357 | 358 | 0 | 1 | 0.405912 | 0.405872 | 4.01e-05 | 374 | 0.00328 |
| C2 | `global_c484` | 505 | 357 | 357 | 1 | 1 | 0.406084 | 0.405872 | 0.000212 | 374 | 0.00313 |
| C2 | `firstscore_c484` | 505 | 357 | 361 | 0 | 4 | 0.405857 | 0.405872 | -1.47e-05 | 439 | 0.00327 |
| C2 | `firsttag_c484` | 505 | 357 | 358 | 0 | 1 | 0.406149 | 0.405872 | 0.000278 | 326 | 0.00693 |
| C2 | `firstplain_c484` | 505 | 357 | 358 | 0 | 1 | 0.405929 | 0.405872 | 5.73e-05 | 326 | 0.00183 |
| C2 | `skipread_c484` | 505 | 357 | 359 | 0 | 2 | 0.405716 | 0.405872 | -0.000156 | 326 | 0.00379 |
| C2 | `pairwise_c484` | 505 | 357 | 358 | 0 | 1 | 0.405898 | 0.405872 | 2.61e-05 | 326 | 0.00229 |
| C2 | `wire_c484` | 505 | 357 | 358 | 0 | 1 | 0.405898 | 0.405872 | 2.61e-05 | 326 | 0.00229 |
| C2 | `bit_c484` | 505 | 357 | 356 | 1 | 0 | 0.405846 | 0.405872 | -2.57e-05 | 199 | 0.000761 |
| C2 | `flat_c484` | 505 | 357 | 357 | 1 | 1 | 0.405733 | 0.405872 | -0.000139 | 326 | 0.00144 |
| C2 | `nomoments_c484` | 505 | 357 | 357 | 0 | 0 | 0.405853 | 0.405872 | -1.9e-05 | 326 | 0.0003 |
| C2 | `regular_c484` | 505 | 357 | 357 | 1 | 1 | 0.406131 | 0.405872 | 0.00026 | 326 | 0.0023 |
| C2 | `fitopen_c484` | 505 | 357 | 360 | 0 | 3 | 0.404436 | 0.405872 | -0.00144 | 326 | 0.0123 |
| C2 | `fitbetween_c484` | 505 | 357 | 357 | 1 | 1 | 0.406992 | 0.405872 | 0.00112 | 374 | 0.00597 |
| C2 | `fitfirstscore_c484` | 505 | 357 | 359 | 0 | 2 | 0.404126 | 0.405872 | -0.00175 | 439 | 0.00843 |
| C2 | `fitfirsttag_c484` | 505 | 357 | 358 | 0 | 1 | 0.406608 | 0.405872 | 0.000736 | 326 | 0.00655 |
| C2 | `fitnodir_c484` | 505 | 357 | 357 | 3 | 3 | 0.404438 | 0.405872 | -0.00143 | 326 | 0.0157 |
| C2 | `fitpairwise_c484` | 505 | 357 | 357 | 1 | 1 | 0.406584 | 0.405872 | 0.000712 | 326 | 0.00437 |
| C2 | `fitflat_c484` | 505 | 357 | 356 | 1 | 0 | 0.405810 | 0.405872 | -6.18e-05 | 326 | 0.00168 |
| C2 | `fitnomoments_c484` | 505 | 357 | 357 | 0 | 0 | 0.405810 | 0.405872 | -6.17e-05 | 326 | 0.0012 |
| C2 | `adjust` | 505 | 357 | 361 | 4 | 8 | 0.404833 | 0.405872 | -0.00104 | 503 | 0.0362 |
| C2 | `phase112` | 505 | 357 | 358 | 2 | 3 | 0.402280 | 0.405872 | -0.00359 | 503 | 0.0325 |
| C2 | `stage_full` | 505 | 357 | 362 | 3 | 8 | 0.401817 | 0.405872 | -0.00405 | 503 | 0.0426 |
| C2 | `adapter` | 505 | 357 | 359 | 7 | 9 | 0.408229 | 0.405872 | 0.00236 | 504 | 0.0506 |

T+2부터 누적 경로와 출력 대조의 동시 적중을 비교한다. 같은 점수 출력과 V 누적 출력은 T+1에서 같은 계수로 P와 일치한다.

| 평가 | 대조 | 판독 | P 동시 | 대조 동시 | 고침 | 잃음 | P Brier | 대조 Brier | Brier 이득 |
|---|---|---|---|---|---|---|---|---|---|
| A1 | `conditional473` | 415 | 303 | 305 | 0 | 2 | 0.379918 | 0.379477 | -0.000441 |
| A1 | `motion479` | 415 | 303 | 305 | 1 | 3 | 0.379918 | 0.378555 | -0.00136 |
| A1 | `fitshared_b479` | 415 | 303 | 304 | 1 | 2 | 0.379918 | 0.378132 | -0.00179 |
| A1 | `compact479` | 415 | 303 | 305 | 1 | 3 | 0.379918 | 0.378521 | -0.0014 |
| A1 | `arrival479` | 415 | 303 | 305 | 1 | 3 | 0.379918 | 0.378644 | -0.00127 |
| A1 | `sharing480` | 415 | 303 | 304 | 1 | 2 | 0.379918 | 0.378320 | -0.0016 |
| A1 | `separate480` | 415 | 303 | 304 | 1 | 2 | 0.379918 | 0.378317 | -0.0016 |
| A1 | `opposed480` | 415 | 303 | 305 | 0 | 2 | 0.379918 | 0.379477 | -0.000441 |
| A1 | `provenance481` | 415 | 303 | 302 | 2 | 1 | 0.379918 | 0.381721 | 0.0018 |
| A1 | `detail481` | 415 | 303 | 303 | 2 | 2 | 0.379918 | 0.381763 | 0.00184 |
| A1 | `selective481` | 415 | 303 | 303 | 2 | 2 | 0.379918 | 0.381920 | 0.002 |
| A1 | `spread482` | 415 | 303 | 302 | 3 | 2 | 0.379918 | 0.381624 | 0.00171 |
| A1 | `ranking482` | 415 | 303 | 301 | 3 | 1 | 0.379918 | 0.383307 | 0.00339 |
| A1 | `absolute482` | 415 | 303 | 302 | 2 | 1 | 0.379918 | 0.383393 | 0.00347 |
| A1 | `interaction483` | 415 | 303 | 305 | 0 | 2 | 0.379918 | 0.379706 | -0.000212 |
| A1 | `normalized483` | 415 | 303 | 305 | 0 | 2 | 0.379918 | 0.379363 | -0.000555 |
| A1 | `gated483` | 415 | 303 | 307 | 0 | 4 | 0.379918 | 0.379419 | -0.000499 |
| A1 | `held_a484` | 415 | 303 | 304 | 0 | 1 | 0.379918 | 0.378923 | -0.000995 |
| A1 | `open_a484` | 415 | 303 | 304 | 0 | 1 | 0.379918 | 0.379270 | -0.000648 |
| A1 | `static_a484` | 415 | 303 | 298 | 6 | 1 | 0.379918 | 0.385883 | 0.00596 |
| A1 | `blind_a484` | 415 | 303 | 305 | 1 | 3 | 0.379918 | 0.383309 | 0.00339 |
| A1 | `flip_a484` | 415 | 303 | 304 | 1 | 2 | 0.379918 | 0.380279 | 0.000361 |
| A1 | `reverse_a484` | 415 | 303 | 304 | 1 | 2 | 0.379918 | 0.380279 | 0.000361 |
| A1 | `roll_a484` | 415 | 303 | 305 | 1 | 3 | 0.379918 | 0.381455 | 0.00154 |
| A1 | `noverify_a484` | 415 | 303 | 297 | 7 | 1 | 0.379918 | 0.390474 | 0.0106 |
| A1 | `cut_a484` | 415 | 303 | 305 | 0 | 2 | 0.379918 | 0.379477 | -0.000441 |
| A1 | `zero_a484` | 415 | 303 | 305 | 0 | 2 | 0.379918 | 0.379477 | -0.000441 |
| A1 | `pastonly_a484` | 415 | 303 | 304 | 0 | 1 | 0.379918 | 0.380451 | 0.000532 |
| A1 | `skipfirst_a484` | 415 | 303 | 303 | 0 | 0 | 0.379918 | 0.379930 | 1.16e-05 |
| A1 | `pulse_a484` | 415 | 303 | 305 | 0 | 2 | 0.379918 | 0.379462 | -0.000456 |
| A1 | `nodir_a484` | 415 | 303 | 305 | 1 | 3 | 0.379918 | 0.382701 | 0.00278 |
| A1 | `plain_a484` | 415 | 303 | 302 | 1 | 0 | 0.379918 | 0.380451 | 0.000533 |
| A1 | `opposite_a484` | 415 | 303 | 305 | 0 | 2 | 0.379918 | 0.381264 | 0.00135 |
| A1 | `firstflip_a484` | 415 | 303 | 303 | 0 | 0 | 0.379918 | 0.379950 | 3.17e-05 |
| A1 | `alternate_a484` | 415 | 303 | 303 | 0 | 0 | 0.379918 | 0.379933 | 1.47e-05 |
| A1 | `between_a484` | 415 | 303 | 303 | 1 | 1 | 0.379918 | 0.378815 | -0.0011 |
| A1 | `global_a484` | 415 | 303 | 303 | 1 | 1 | 0.379918 | 0.378783 | -0.00114 |
| A1 | `firstscore_a484` | 415 | 303 | 303 | 0 | 0 | 0.379918 | 0.379879 | -3.94e-05 |
| A1 | `firsttag_a484` | 415 | 303 | 303 | 0 | 0 | 0.379918 | 0.379897 | -2.11e-05 |
| A1 | `firstplain_a484` | 415 | 303 | 303 | 0 | 0 | 0.379918 | 0.379928 | 1.01e-05 |
| A1 | `skipread_a484` | 415 | 303 | 304 | 0 | 1 | 0.379918 | 0.380463 | 0.000545 |
| A1 | `fitopen_a484` | 415 | 303 | 304 | 0 | 1 | 0.379918 | 0.379146 | -0.000772 |
| A1 | `fitbetween_a484` | 415 | 303 | 306 | 0 | 3 | 0.379918 | 0.379183 | -0.000736 |
| A1 | `fitfirstscore_a484` | 415 | 303 | 303 | 0 | 0 | 0.379918 | 0.379870 | -4.81e-05 |
| A1 | `fitfirsttag_a484` | 415 | 303 | 303 | 0 | 0 | 0.379918 | 0.379884 | -3.4e-05 |
| A1 | `fitnodir_a484` | 415 | 303 | 304 | 1 | 2 | 0.379918 | 0.381202 | 0.00128 |
| A1 | `adjust` | 415 | 303 | 296 | 10 | 3 | 0.379918 | 0.377114 | -0.0028 |
| A1 | `phase112` | 415 | 303 | 302 | 4 | 3 | 0.379918 | 0.379309 | -0.000609 |
| A1 | `stage_full` | 415 | 303 | 301 | 6 | 4 | 0.379918 | 0.376248 | -0.00367 |
| A1 | `adapter` | 415 | 303 | 298 | 17 | 12 | 0.379918 | 0.379822 | -9.58e-05 |
| A2 | `conditional473` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.387580 | -0.00712 |
| A2 | `motion479` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.389558 | -0.00514 |
| A2 | `fitshared_b479` | 407 | 290 | 289 | 1 | 0 | 0.394703 | 0.391071 | -0.00363 |
| A2 | `compact479` | 407 | 290 | 289 | 1 | 0 | 0.394703 | 0.389753 | -0.00495 |
| A2 | `arrival479` | 407 | 290 | 289 | 1 | 0 | 0.394703 | 0.390836 | -0.00387 |
| A2 | `sharing480` | 407 | 290 | 289 | 1 | 0 | 0.394703 | 0.390320 | -0.00438 |
| A2 | `separate480` | 407 | 290 | 289 | 1 | 0 | 0.394703 | 0.390318 | -0.00438 |
| A2 | `opposed480` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.387580 | -0.00712 |
| A2 | `provenance481` | 407 | 290 | 293 | 0 | 3 | 0.394703 | 0.389198 | -0.0055 |
| A2 | `detail481` | 407 | 290 | 292 | 0 | 2 | 0.394703 | 0.391311 | -0.00339 |
| A2 | `selective481` | 407 | 290 | 292 | 0 | 2 | 0.394703 | 0.391742 | -0.00296 |
| A2 | `spread482` | 407 | 290 | 292 | 0 | 2 | 0.394703 | 0.391271 | -0.00343 |
| A2 | `ranking482` | 407 | 290 | 292 | 0 | 2 | 0.394703 | 0.389339 | -0.00536 |
| A2 | `absolute482` | 407 | 290 | 292 | 0 | 2 | 0.394703 | 0.391407 | -0.0033 |
| A2 | `interaction483` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.387621 | -0.00708 |
| A2 | `normalized483` | 407 | 290 | 288 | 2 | 0 | 0.394703 | 0.397277 | 0.00257 |
| A2 | `gated483` | 407 | 290 | 291 | 0 | 1 | 0.394703 | 0.393776 | -0.000926 |
| A2 | `held_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.388027 | -0.00668 |
| A2 | `open_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.388034 | -0.00667 |
| A2 | `static_a484` | 407 | 290 | 288 | 2 | 0 | 0.394703 | 0.402648 | 0.00795 |
| A2 | `blind_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.396225 | 0.00152 |
| A2 | `flip_a484` | 407 | 290 | 289 | 1 | 0 | 0.394703 | 0.387766 | -0.00694 |
| A2 | `reverse_a484` | 407 | 290 | 289 | 1 | 0 | 0.394703 | 0.387766 | -0.00694 |
| A2 | `roll_a484` | 407 | 290 | 291 | 0 | 1 | 0.394703 | 0.391873 | -0.00283 |
| A2 | `noverify_a484` | 407 | 290 | 290 | 2 | 2 | 0.394703 | 0.393063 | -0.00164 |
| A2 | `cut_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.387580 | -0.00712 |
| A2 | `zero_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.387580 | -0.00712 |
| A2 | `pastonly_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.394122 | -0.000581 |
| A2 | `skipfirst_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.394685 | -1.73e-05 |
| A2 | `pulse_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.387597 | -0.00711 |
| A2 | `nodir_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.395064 | 0.000361 |
| A2 | `plain_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.388268 | -0.00643 |
| A2 | `opposite_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.395220 | 0.000517 |
| A2 | `firstflip_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.394659 | -4.38e-05 |
| A2 | `alternate_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.394666 | -3.7e-05 |
| A2 | `between_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.395732 | 0.00103 |
| A2 | `global_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.395730 | 0.00103 |
| A2 | `firstscore_a484` | 407 | 290 | 291 | 0 | 1 | 0.394703 | 0.394756 | 5.29e-05 |
| A2 | `firsttag_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.394691 | -1.15e-05 |
| A2 | `firstplain_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.394687 | -1.56e-05 |
| A2 | `skipread_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.394095 | -0.000608 |
| A2 | `fitopen_a484` | 407 | 290 | 291 | 0 | 1 | 0.394703 | 0.388271 | -0.00643 |
| A2 | `fitbetween_a484` | 407 | 290 | 288 | 2 | 0 | 0.394703 | 0.398494 | 0.00379 |
| A2 | `fitfirstscore_a484` | 407 | 290 | 289 | 2 | 1 | 0.394703 | 0.399337 | 0.00463 |
| A2 | `fitfirsttag_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.394290 | -0.000412 |
| A2 | `fitnodir_a484` | 407 | 290 | 290 | 0 | 0 | 0.394703 | 0.396265 | 0.00156 |
| A2 | `adjust` | 407 | 290 | 293 | 3 | 6 | 0.394703 | 0.381897 | -0.0128 |
| A2 | `phase112` | 407 | 290 | 287 | 3 | 0 | 0.394703 | 0.405442 | 0.0107 |
| A2 | `stage_full` | 407 | 290 | 290 | 3 | 3 | 0.394703 | 0.402927 | 0.00822 |
| A2 | `adapter` | 407 | 290 | 293 | 10 | 13 | 0.394703 | 0.394536 | -0.000166 |
| B1 | `conditional473` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342625 | -0.00315 |
| B1 | `motion479` | 370 | 285 | 284 | 2 | 1 | 0.345777 | 0.340302 | -0.00547 |
| B1 | `fitshared_b479` | 370 | 285 | 285 | 2 | 2 | 0.345777 | 0.338930 | -0.00685 |
| B1 | `compact479` | 370 | 285 | 283 | 3 | 1 | 0.345777 | 0.339769 | -0.00601 |
| B1 | `arrival479` | 370 | 285 | 285 | 2 | 2 | 0.345777 | 0.339644 | -0.00613 |
| B1 | `sharing480` | 370 | 285 | 285 | 2 | 2 | 0.345777 | 0.339322 | -0.00646 |
| B1 | `separate480` | 370 | 285 | 285 | 2 | 2 | 0.345777 | 0.339323 | -0.00645 |
| B1 | `opposed480` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342626 | -0.00315 |
| B1 | `provenance481` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.342422 | -0.00336 |
| B1 | `detail481` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342277 | -0.0035 |
| B1 | `selective481` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342364 | -0.00341 |
| B1 | `spread482` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342574 | -0.0032 |
| B1 | `ranking482` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342464 | -0.00331 |
| B1 | `absolute482` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.343371 | -0.00241 |
| B1 | `interaction483` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342544 | -0.00323 |
| B1 | `normalized483` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.345587 | -0.00019 |
| B1 | `gated483` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342642 | -0.00314 |
| B1 | `within484` | 370 | 285 | 285 | 1 | 1 | 0.345777 | 0.342518 | -0.00326 |
| B1 | `held_b484` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.343743 | -0.00203 |
| B1 | `open_b484` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.343576 | -0.0022 |
| B1 | `static_b484` | 370 | 285 | 284 | 2 | 1 | 0.345777 | 0.340273 | -0.0055 |
| B1 | `blind_b484` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.343175 | -0.0026 |
| B1 | `flip_b484` | 370 | 285 | 284 | 2 | 1 | 0.345777 | 0.342114 | -0.00366 |
| B1 | `reverse_b484` | 370 | 285 | 284 | 2 | 1 | 0.345777 | 0.342114 | -0.00366 |
| B1 | `roll_b484` | 370 | 285 | 286 | 1 | 2 | 0.345777 | 0.343503 | -0.00227 |
| B1 | `noverify_b484` | 370 | 285 | 281 | 5 | 1 | 0.345777 | 0.365945 | 0.0202 |
| B1 | `cut_b484` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342625 | -0.00315 |
| B1 | `zero_b484` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342625 | -0.00315 |
| B1 | `pastonly_b484` | 370 | 285 | 285 | 1 | 1 | 0.345777 | 0.344498 | -0.00128 |
| B1 | `skipfirst_b484` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.345935 | 0.000158 |
| B1 | `pulse_b484` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342431 | -0.00335 |
| B1 | `nodir_b484` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.343450 | -0.00233 |
| B1 | `plain_b484` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.344496 | -0.00128 |
| B1 | `opposite_b484` | 370 | 285 | 284 | 2 | 1 | 0.345777 | 0.342581 | -0.0032 |
| B1 | `firstflip_b484` | 370 | 285 | 286 | 0 | 1 | 0.345777 | 0.346116 | 0.000339 |
| B1 | `alternate_b484` | 370 | 285 | 286 | 0 | 1 | 0.345777 | 0.345743 | -3.37e-05 |
| B1 | `between_b484` | 370 | 285 | 287 | 0 | 2 | 0.345777 | 0.345287 | -0.00049 |
| B1 | `global_b484` | 370 | 285 | 286 | 0 | 1 | 0.345777 | 0.345007 | -0.00077 |
| B1 | `firstscore_b484` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.346658 | 0.000881 |
| B1 | `firsttag_b484` | 370 | 285 | 283 | 3 | 1 | 0.345777 | 0.346648 | 0.000871 |
| B1 | `firstplain_b484` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.345918 | 0.000141 |
| B1 | `skipread_b484` | 370 | 285 | 285 | 1 | 1 | 0.345777 | 0.344718 | -0.00106 |
| B1 | `pairwise_b484` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.345944 | 0.000167 |
| B1 | `wire_b484` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.345944 | 0.000167 |
| B1 | `bit_b484` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.345777 | 1.31e-19 |
| B1 | `fitopen_b484` | 370 | 285 | 285 | 1 | 1 | 0.345777 | 0.342542 | -0.00324 |
| B1 | `fitbetween_b484` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342320 | -0.00346 |
| B1 | `fitfirstscore_b484` | 370 | 285 | 285 | 0 | 0 | 0.345777 | 0.343950 | -0.00183 |
| B1 | `fitfirsttag_b484` | 370 | 285 | 283 | 3 | 1 | 0.345777 | 0.346754 | 0.000977 |
| B1 | `fitnodir_b484` | 370 | 285 | 284 | 1 | 0 | 0.345777 | 0.342487 | -0.00329 |
| B1 | `fitpairwise_b484` | 370 | 285 | 285 | 1 | 1 | 0.345777 | 0.342518 | -0.00326 |
| B1 | `adjust` | 370 | 285 | 285 | 4 | 4 | 0.345777 | 0.346307 | 0.00053 |
| B1 | `phase112` | 370 | 285 | 286 | 2 | 3 | 0.345777 | 0.339315 | -0.00646 |
| B1 | `stage_full` | 370 | 285 | 287 | 3 | 5 | 0.345777 | 0.335979 | -0.0098 |
| B1 | `adapter` | 370 | 285 | 288 | 4 | 7 | 0.345777 | 0.342725 | -0.00305 |
| B2 | `conditional473` | 449 | 305 | 305 | 2 | 2 | 0.434419 | 0.432933 | -0.00149 |
| B2 | `motion479` | 449 | 305 | 306 | 1 | 2 | 0.434419 | 0.432569 | -0.00185 |
| B2 | `fitshared_b479` | 449 | 305 | 305 | 2 | 2 | 0.434419 | 0.432969 | -0.00145 |
| B2 | `compact479` | 449 | 305 | 306 | 1 | 2 | 0.434419 | 0.432322 | -0.0021 |
| B2 | `arrival479` | 449 | 305 | 305 | 2 | 2 | 0.434419 | 0.432931 | -0.00149 |
| B2 | `sharing480` | 449 | 305 | 305 | 2 | 2 | 0.434419 | 0.432932 | -0.00149 |
| B2 | `separate480` | 449 | 305 | 305 | 2 | 2 | 0.434419 | 0.432932 | -0.00149 |
| B2 | `opposed480` | 449 | 305 | 305 | 2 | 2 | 0.434419 | 0.432473 | -0.00195 |
| B2 | `provenance481` | 449 | 305 | 306 | 1 | 2 | 0.434419 | 0.432965 | -0.00145 |
| B2 | `detail481` | 449 | 305 | 305 | 1 | 1 | 0.434419 | 0.433857 | -0.000562 |
| B2 | `selective481` | 449 | 305 | 305 | 1 | 1 | 0.434419 | 0.433804 | -0.000615 |
| B2 | `spread482` | 449 | 305 | 306 | 1 | 2 | 0.434419 | 0.434658 | 0.000239 |
| B2 | `ranking482` | 449 | 305 | 305 | 1 | 1 | 0.434419 | 0.435915 | 0.0015 |
| B2 | `absolute482` | 449 | 305 | 306 | 1 | 2 | 0.434419 | 0.434238 | -0.000181 |
| B2 | `interaction483` | 449 | 305 | 305 | 2 | 2 | 0.434419 | 0.432931 | -0.00149 |
| B2 | `normalized483` | 449 | 305 | 305 | 0 | 0 | 0.434419 | 0.434510 | 9.09e-05 |
| B2 | `gated483` | 449 | 305 | 304 | 1 | 0 | 0.434419 | 0.433749 | -0.00067 |
| B2 | `within484` | 449 | 305 | 305 | 0 | 0 | 0.434419 | 0.435319 | 0.0009 |
| B2 | `held_b484` | 449 | 305 | 302 | 3 | 0 | 0.434419 | 0.434872 | 0.000453 |
| B2 | `open_b484` | 449 | 305 | 303 | 3 | 1 | 0.434419 | 0.432966 | -0.00145 |
| B2 | `static_b484` | 449 | 305 | 307 | 1 | 3 | 0.434419 | 0.432361 | -0.00206 |
| B2 | `blind_b484` | 449 | 305 | 306 | 1 | 2 | 0.434419 | 0.435229 | 0.00081 |
| B2 | `flip_b484` | 449 | 305 | 304 | 3 | 2 | 0.434419 | 0.437976 | 0.00356 |
| B2 | `reverse_b484` | 449 | 305 | 304 | 3 | 2 | 0.434419 | 0.437976 | 0.00356 |
| B2 | `roll_b484` | 449 | 305 | 306 | 3 | 4 | 0.434419 | 0.434392 | -2.68e-05 |
| B2 | `noverify_b484` | 449 | 305 | 304 | 6 | 5 | 0.434419 | 0.444874 | 0.0105 |
| B2 | `cut_b484` | 449 | 305 | 305 | 2 | 2 | 0.434419 | 0.432933 | -0.00149 |
| B2 | `zero_b484` | 449 | 305 | 305 | 2 | 2 | 0.434419 | 0.432933 | -0.00149 |
| B2 | `pastonly_b484` | 449 | 305 | 306 | 0 | 1 | 0.434419 | 0.433146 | -0.00127 |
| B2 | `skipfirst_b484` | 449 | 305 | 304 | 1 | 0 | 0.434419 | 0.436180 | 0.00176 |
| B2 | `pulse_b484` | 449 | 305 | 305 | 2 | 2 | 0.434419 | 0.431377 | -0.00304 |
| B2 | `nodir_b484` | 449 | 305 | 306 | 1 | 2 | 0.434419 | 0.435160 | 0.000741 |
| B2 | `plain_b484` | 449 | 305 | 306 | 1 | 2 | 0.434419 | 0.433050 | -0.00137 |
| B2 | `opposite_b484` | 449 | 305 | 304 | 3 | 2 | 0.434419 | 0.437620 | 0.0032 |
| B2 | `firstflip_b484` | 449 | 305 | 305 | 0 | 0 | 0.434419 | 0.437326 | 0.00291 |
| B2 | `alternate_b484` | 449 | 305 | 305 | 0 | 0 | 0.434419 | 0.436311 | 0.00189 |
| B2 | `between_b484` | 449 | 305 | 304 | 1 | 0 | 0.434419 | 0.435935 | 0.00152 |
| B2 | `global_b484` | 449 | 305 | 305 | 0 | 0 | 0.434419 | 0.434820 | 0.000401 |
| B2 | `firstscore_b484` | 449 | 305 | 306 | 1 | 2 | 0.434419 | 0.435676 | 0.00126 |
| B2 | `firsttag_b484` | 449 | 305 | 304 | 1 | 0 | 0.434419 | 0.435463 | 0.00104 |
| B2 | `firstplain_b484` | 449 | 305 | 304 | 1 | 0 | 0.434419 | 0.435998 | 0.00158 |
| B2 | `skipread_b484` | 449 | 305 | 305 | 1 | 1 | 0.434419 | 0.434231 | -0.000188 |
| B2 | `pairwise_b484` | 449 | 305 | 304 | 1 | 0 | 0.434419 | 0.436178 | 0.00176 |
| B2 | `wire_b484` | 449 | 305 | 304 | 1 | 0 | 0.434419 | 0.436178 | 0.00176 |
| B2 | `bit_b484` | 449 | 305 | 305 | 0 | 0 | 0.434419 | 0.434419 | 3.86e-20 |
| B2 | `fitopen_b484` | 449 | 305 | 304 | 2 | 1 | 0.434419 | 0.433115 | -0.0013 |
| B2 | `fitbetween_b484` | 449 | 305 | 305 | 1 | 1 | 0.434419 | 0.435768 | 0.00135 |
| B2 | `fitfirstscore_b484` | 449 | 305 | 306 | 0 | 1 | 0.434419 | 0.432503 | -0.00192 |
| B2 | `fitfirsttag_b484` | 449 | 305 | 304 | 1 | 0 | 0.434419 | 0.432985 | -0.00143 |
| B2 | `fitnodir_b484` | 449 | 305 | 305 | 1 | 1 | 0.434419 | 0.432874 | -0.00155 |
| B2 | `fitpairwise_b484` | 449 | 305 | 305 | 0 | 0 | 0.434419 | 0.435319 | 0.0009 |
| B2 | `adjust` | 449 | 305 | 309 | 3 | 7 | 0.434419 | 0.427389 | -0.00703 |
| B2 | `phase112` | 449 | 305 | 310 | 4 | 9 | 0.434419 | 0.446078 | 0.0117 |
| B2 | `stage_full` | 449 | 305 | 313 | 5 | 13 | 0.434419 | 0.444229 | 0.00981 |
| B2 | `adapter` | 449 | 305 | 309 | 5 | 9 | 0.434419 | 0.432369 | -0.00205 |
| C1 | `conditional473` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.398000 | -0.00389 |
| C1 | `motion479` | 452 | 307 | 307 | 1 | 1 | 0.401888 | 0.397783 | -0.0041 |
| C1 | `fitshared_b479` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.397662 | -0.00423 |
| C1 | `compact479` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.398176 | -0.00371 |
| C1 | `arrival479` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.398928 | -0.00296 |
| C1 | `sharing480` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.397947 | -0.00394 |
| C1 | `separate480` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.397947 | -0.00394 |
| C1 | `opposed480` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.398000 | -0.00389 |
| C1 | `provenance481` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.399713 | -0.00217 |
| C1 | `detail481` | 452 | 307 | 309 | 0 | 2 | 0.401888 | 0.399301 | -0.00259 |
| C1 | `selective481` | 452 | 307 | 309 | 0 | 2 | 0.401888 | 0.399518 | -0.00237 |
| C1 | `spread482` | 452 | 307 | 309 | 0 | 2 | 0.401888 | 0.400428 | -0.00146 |
| C1 | `ranking482` | 452 | 307 | 309 | 0 | 2 | 0.401888 | 0.398881 | -0.00301 |
| C1 | `absolute482` | 452 | 307 | 308 | 1 | 2 | 0.401888 | 0.398473 | -0.00342 |
| C1 | `interaction483` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.398096 | -0.00379 |
| C1 | `normalized483` | 452 | 307 | 306 | 1 | 0 | 0.401888 | 0.404539 | 0.00265 |
| C1 | `gated483` | 452 | 307 | 304 | 3 | 0 | 0.401888 | 0.405837 | 0.00395 |
| C1 | `within484` | 452 | 307 | 306 | 2 | 1 | 0.401888 | 0.406072 | 0.00418 |
| C1 | `classes484` | 452 | 307 | 306 | 1 | 0 | 0.401888 | 0.405654 | 0.00377 |
| C1 | `held_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.398731 | -0.00316 |
| C1 | `open_c484` | 452 | 307 | 309 | 0 | 2 | 0.401888 | 0.398514 | -0.00337 |
| C1 | `static_c484` | 452 | 307 | 310 | 0 | 3 | 0.401888 | 0.404887 | 0.003 |
| C1 | `blind_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.400998 | -0.00089 |
| C1 | `flip_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.398490 | -0.0034 |
| C1 | `reverse_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.398492 | -0.0034 |
| C1 | `roll_c484` | 452 | 307 | 308 | 1 | 2 | 0.401888 | 0.402647 | 0.000759 |
| C1 | `noverify_c484` | 452 | 307 | 307 | 4 | 4 | 0.401888 | 0.405650 | 0.00376 |
| C1 | `cut_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.398000 | -0.00389 |
| C1 | `zero_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.398000 | -0.00389 |
| C1 | `pastonly_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.400803 | -0.00108 |
| C1 | `skipfirst_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.401751 | -0.000137 |
| C1 | `pulse_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.398289 | -0.0036 |
| C1 | `nodir_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.401541 | -0.000348 |
| C1 | `plain_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.398730 | -0.00316 |
| C1 | `opposite_c484` | 452 | 307 | 309 | 0 | 2 | 0.401888 | 0.399687 | -0.0022 |
| C1 | `firstflip_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.401523 | -0.000365 |
| C1 | `alternate_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.401731 | -0.000157 |
| C1 | `between_c484` | 452 | 307 | 306 | 2 | 1 | 0.401888 | 0.402902 | 0.00101 |
| C1 | `global_c484` | 452 | 307 | 306 | 1 | 0 | 0.401888 | 0.401933 | 4.48e-05 |
| C1 | `firstscore_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.401893 | 4.72e-06 |
| C1 | `firsttag_c484` | 452 | 307 | 309 | 1 | 3 | 0.401888 | 0.401153 | -0.000735 |
| C1 | `firstplain_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.401877 | -1.06e-05 |
| C1 | `skipread_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.400519 | -0.00137 |
| C1 | `pairwise_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.401752 | -0.000137 |
| C1 | `wire_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.401752 | -0.000137 |
| C1 | `bit_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.401938 | 5.03e-05 |
| C1 | `flat_c484` | 452 | 307 | 309 | 0 | 2 | 0.401888 | 0.401932 | 4.43e-05 |
| C1 | `nomoments_c484` | 452 | 307 | 307 | 0 | 0 | 0.401888 | 0.401868 | -1.99e-05 |
| C1 | `regular_c484` | 452 | 307 | 307 | 1 | 1 | 0.401888 | 0.400926 | -0.000962 |
| C1 | `fitopen_c484` | 452 | 307 | 309 | 0 | 2 | 0.401888 | 0.398411 | -0.00348 |
| C1 | `fitbetween_c484` | 452 | 307 | 306 | 1 | 0 | 0.401888 | 0.404400 | 0.00251 |
| C1 | `fitfirstscore_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.404904 | 0.00302 |
| C1 | `fitfirsttag_c484` | 452 | 307 | 306 | 2 | 1 | 0.401888 | 0.405946 | 0.00406 |
| C1 | `fitnodir_c484` | 452 | 307 | 304 | 3 | 0 | 0.401888 | 0.406713 | 0.00483 |
| C1 | `fitpairwise_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.404251 | 0.00236 |
| C1 | `fitflat_c484` | 452 | 307 | 306 | 1 | 0 | 0.401888 | 0.405481 | 0.00359 |
| C1 | `fitnomoments_c484` | 452 | 307 | 308 | 0 | 1 | 0.401888 | 0.401859 | -2.93e-05 |
| C1 | `adjust` | 452 | 307 | 308 | 2 | 3 | 0.401888 | 0.398848 | -0.00304 |
| C1 | `phase112` | 452 | 307 | 309 | 0 | 2 | 0.401888 | 0.399142 | -0.00275 |
| C1 | `stage_full` | 452 | 307 | 309 | 0 | 2 | 0.401888 | 0.396147 | -0.00574 |
| C1 | `adapter` | 452 | 307 | 312 | 4 | 9 | 0.401888 | 0.405653 | 0.00376 |
| C2 | `conditional473` | 441 | 314 | 315 | 1 | 2 | 0.396114 | 0.394007 | -0.00211 |
| C2 | `motion479` | 441 | 314 | 318 | 1 | 5 | 0.396114 | 0.391199 | -0.00491 |
| C2 | `fitshared_b479` | 441 | 314 | 314 | 2 | 2 | 0.396114 | 0.391338 | -0.00478 |
| C2 | `compact479` | 441 | 314 | 318 | 1 | 5 | 0.396114 | 0.390687 | -0.00543 |
| C2 | `arrival479` | 441 | 314 | 318 | 1 | 5 | 0.396114 | 0.390493 | -0.00562 |
| C2 | `sharing480` | 441 | 314 | 318 | 1 | 5 | 0.396114 | 0.390878 | -0.00524 |
| C2 | `separate480` | 441 | 314 | 318 | 1 | 5 | 0.396114 | 0.390875 | -0.00524 |
| C2 | `opposed480` | 441 | 314 | 315 | 1 | 2 | 0.396114 | 0.393882 | -0.00223 |
| C2 | `provenance481` | 441 | 314 | 312 | 4 | 2 | 0.396114 | 0.396770 | 0.000656 |
| C2 | `detail481` | 441 | 314 | 314 | 3 | 3 | 0.396114 | 0.396415 | 0.000302 |
| C2 | `selective481` | 441 | 314 | 314 | 3 | 3 | 0.396114 | 0.396225 | 0.000111 |
| C2 | `spread482` | 441 | 314 | 313 | 3 | 2 | 0.396114 | 0.396940 | 0.000827 |
| C2 | `ranking482` | 441 | 314 | 314 | 2 | 2 | 0.396114 | 0.396191 | 7.76e-05 |
| C2 | `absolute482` | 441 | 314 | 313 | 2 | 1 | 0.396114 | 0.397849 | 0.00173 |
| C2 | `interaction483` | 441 | 314 | 315 | 1 | 2 | 0.396114 | 0.394559 | -0.00155 |
| C2 | `normalized483` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.397275 | 0.00116 |
| C2 | `gated483` | 441 | 314 | 315 | 1 | 2 | 0.396114 | 0.394435 | -0.00168 |
| C2 | `within484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.396943 | 0.00083 |
| C2 | `classes484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.396326 | 0.000212 |
| C2 | `held_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.394059 | -0.00206 |
| C2 | `open_c484` | 441 | 314 | 316 | 0 | 2 | 0.396114 | 0.393851 | -0.00226 |
| C2 | `static_c484` | 441 | 314 | 313 | 4 | 3 | 0.396114 | 0.399338 | 0.00322 |
| C2 | `blind_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.396242 | 0.000128 |
| C2 | `flip_c484` | 441 | 314 | 316 | 2 | 4 | 0.396114 | 0.394304 | -0.00181 |
| C2 | `reverse_c484` | 441 | 314 | 315 | 2 | 3 | 0.396114 | 0.394344 | -0.00177 |
| C2 | `roll_c484` | 441 | 314 | 319 | 1 | 6 | 0.396114 | 0.396631 | 0.000518 |
| C2 | `noverify_c484` | 441 | 314 | 306 | 12 | 4 | 0.396114 | 0.414827 | 0.0187 |
| C2 | `cut_c484` | 441 | 314 | 315 | 1 | 2 | 0.396114 | 0.394007 | -0.00211 |
| C2 | `zero_c484` | 441 | 314 | 315 | 1 | 2 | 0.396114 | 0.394007 | -0.00211 |
| C2 | `pastonly_c484` | 441 | 314 | 315 | 0 | 1 | 0.396114 | 0.395833 | -0.00028 |
| C2 | `skipfirst_c484` | 441 | 314 | 315 | 0 | 1 | 0.396114 | 0.396162 | 4.79e-05 |
| C2 | `pulse_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.393892 | -0.00222 |
| C2 | `nodir_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.396368 | 0.000255 |
| C2 | `plain_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.394254 | -0.00186 |
| C2 | `opposite_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.395773 | -0.00034 |
| C2 | `firstflip_c484` | 441 | 314 | 316 | 0 | 2 | 0.396114 | 0.396036 | -7.82e-05 |
| C2 | `alternate_c484` | 441 | 314 | 314 | 0 | 0 | 0.396114 | 0.395636 | -0.000478 |
| C2 | `between_c484` | 441 | 314 | 315 | 0 | 1 | 0.396114 | 0.396078 | -3.61e-05 |
| C2 | `global_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.396293 | 0.00018 |
| C2 | `firstscore_c484` | 441 | 314 | 318 | 0 | 4 | 0.396114 | 0.396097 | -1.69e-05 |
| C2 | `firsttag_c484` | 441 | 314 | 315 | 0 | 1 | 0.396114 | 0.396432 | 0.000318 |
| C2 | `firstplain_c484` | 441 | 314 | 315 | 0 | 1 | 0.396114 | 0.396179 | 6.56e-05 |
| C2 | `skipread_c484` | 441 | 314 | 316 | 0 | 2 | 0.396114 | 0.395935 | -0.000179 |
| C2 | `pairwise_c484` | 441 | 314 | 315 | 0 | 1 | 0.396114 | 0.396144 | 2.99e-05 |
| C2 | `wire_c484` | 441 | 314 | 315 | 0 | 1 | 0.396114 | 0.396144 | 2.99e-05 |
| C2 | `bit_c484` | 441 | 314 | 313 | 1 | 0 | 0.396114 | 0.396084 | -2.95e-05 |
| C2 | `flat_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.395955 | -0.000159 |
| C2 | `nomoments_c484` | 441 | 314 | 314 | 0 | 0 | 0.396114 | 0.396092 | -2.18e-05 |
| C2 | `regular_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.396411 | 0.000297 |
| C2 | `fitopen_c484` | 441 | 314 | 317 | 0 | 3 | 0.396114 | 0.394470 | -0.00164 |
| C2 | `fitbetween_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.397277 | 0.00116 |
| C2 | `fitfirstscore_c484` | 441 | 314 | 316 | 0 | 2 | 0.396114 | 0.394115 | -0.002 |
| C2 | `fitfirsttag_c484` | 441 | 314 | 315 | 0 | 1 | 0.396114 | 0.396957 | 0.000843 |
| C2 | `fitnodir_c484` | 441 | 314 | 314 | 3 | 3 | 0.396114 | 0.394472 | -0.00164 |
| C2 | `fitpairwise_c484` | 441 | 314 | 314 | 1 | 1 | 0.396114 | 0.396929 | 0.000816 |
| C2 | `fitflat_c484` | 441 | 314 | 313 | 1 | 0 | 0.396114 | 0.396043 | -7.08e-05 |
| C2 | `fitnomoments_c484` | 441 | 314 | 314 | 0 | 0 | 0.396114 | 0.396043 | -7.06e-05 |
| C2 | `adjust` | 441 | 314 | 316 | 4 | 6 | 0.396114 | 0.396053 | -6.1e-05 |
| C2 | `phase112` | 441 | 314 | 315 | 2 | 3 | 0.396114 | 0.391813 | -0.0043 |
| C2 | `stage_full` | 441 | 314 | 317 | 3 | 6 | 0.396114 | 0.392287 | -0.00383 |
| C2 | `adapter` | 441 | 314 | 315 | 7 | 8 | 0.396114 | 0.399238 | 0.00312 |

</details>

<details>
<summary>4. 이미 전달한 상태의 효과</summary>

T+2부터 현재 점수 적용 여부를 달리한 네 가지 조건을 비교했다. H는 직전 V에서 P의 점수만 적용하며 J는 직전 P에서 현재 점수만 제거한다. 상호작용은 네 답에서 P−H−J+V의 절댓값 합의 절반이다.

| 평가 | 판독 | V | H | J | P | P와 J만 정답 | V와 H만 정답 | P와 H의 TV > 10⁻⁶ | J와 V의 TV > 10⁻⁶ | 평균 상호작용 | 최대 상호작용 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 415 | 305 | 304 | 304 | 303 | 0 | 1 | 242 | 242 | 0.00205 | 0.0675 |
| A2 | 407 | 290 | 290 | 290 | 290 | 0 | 0 | 273 | 273 | 0.00209 | 0.0587 |
| B1 | 370 | 284 | 285 | 285 | 285 | 0 | 0 | 233 | 233 | 0.00169 | 0.031 |
| B2 | 449 | 305 | 302 | 306 | 305 | 2 | 0 | 280 | 280 | 0.00244 | 0.0832 |
| C1 | 452 | 308 | 307 | 308 | 307 | 0 | 0 | 249 | 249 | 0.00142 | 0.04 |
| C2 | 441 | 315 | 314 | 315 | 314 | 1 | 1 | 326 | 326 | 0.00108 | 0.0399 |

T+1에서 P와 첫 쓰기를 생략한 경로의 최빈 답이 같았던 모든 이력만 따로 비교한다. 고침과 잃음은 판독 단위다. 이력별 이득은 T+2부터 두 경로의 적중 차이와 Brier 감소를 각각 이력 안에서 평균한 뒤 이력 간 평균을 낸 값이다. 분모가 0인 경우에는 계산하지 않는다.

| 평가 | 같은 이력 | 후속 판독 | 고침 | 잃음 | 이력별 적중 이득 | 이력별 Brier 이득 | Brier 개선 이력 | Brier 악화 이력 |
|---|---|---|---|---|---|---|---|---|
| A1 | 64 | 415 | 0 | 0 | 0 | 2.16e-05 | 10 | 9 |
| A2 | 64 | 407 | 0 | 0 | 0 | -6.46e-06 | 11 | 13 |
| B1 | 64 | 370 | 0 | 0 | 0 | 0.000241 | 26 | 17 |
| B2 | 64 | 449 | 1 | 0 | 0.00223 | 0.00188 | 17 | 25 |
| C1 | 64 | 452 | 0 | 0 | 0 | -0.000148 | 16 | 23 |
| C2 | 64 | 441 | 0 | 1 | -0.00223 | 1.84e-05 | 24 | 24 |

</details>

<details>
<summary>5. 현재 답은 유지하면서 다음 판단을 바꾼 경로</summary>

T+1에 첫 쓰기를 한 경로를 P, 그 한 번만 생략하고 나머지를 독립 재계산한 경로를 S라 한다. T+2의 다음 답은 그 시점의 보정 전과 후로 구분한다. 변화 횟수는 총변동거리 10⁻⁶을 넘을 때 세었다. 답 보존 오차는 T+1 네 확률의 최대 절댓값 차이다.

| 평가 | 이력 | 첫 상태 변화 | 첫 이동 평균 TV | 답 보존 오차 | 다음 상태 변화 | 다음 관측 우도비 변화 | 다음 보정 전 변화 | 보정 후 변화 | 다음 확률식 오차 |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 64 | 19 | 0.00208 | 1.11e-16 | 19 | 17 | 18 | 18 | 1.11e-16 |
| A2 | 64 | 24 | 0.00278 | 1.11e-16 | 24 | 24 | 24 | 24 | 1.11e-16 |
| B1 | 64 | 43 | 0.0145 | 1.11e-16 | 43 | 42 | 43 | 43 | 3.33e-16 |
| B2 | 64 | 42 | 0.0139 | 1.11e-16 | 42 | 41 | 42 | 42 | 2.22e-16 |
| C1 | 64 | 39 | 0.00901 | 1.11e-16 | 39 | 39 | 39 | 39 | 1.11e-16 |
| C2 | 64 | 48 | 0.0136 | 1.11e-16 | 48 | 48 | 48 | 48 | 2.22e-16 |

다음 관측 우도비는 P와 S의 비가 1과 10⁻⁶을 넘게 차이 난 경우를 센다. 다음 확률식 오차는 이동량과 전이 행으로 복원한 확률과 실제 다음 보정 전 답의 최대 절댓값 차이다. 다음 표의 앞 숫자는 가시 상태, 뒤 숫자는 해당 상태에 따라 전달된 확인 표지다. 0은 S, 1은 P에서 가져왔다. 보정 전은 표지를 읽기 전의 비교다. 뒤의 네 조합은 같은 계수로 T+2에서만 다시 읽었다.

| 평가 | 교체 | 변화 | 평균 TV | 최대 TV | 기존 동시 | 교체 동시 | 고침 | 잃음 | 평균 Brier 이득 |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 보정 전 | 18 | 0.00012 | 0.00364 | 39 | 39 | 0 | 0 | 0.000112 |
| A1 | 00 → 11 | 18 | 0.000164 | 0.00564 | 39 | 39 | 0 | 0 | 0.000172 |
| A1 | 00 → 10 | 18 | 0.00013 | 0.00412 | 39 | 39 | 0 | 0 | 0.000169 |
| A1 | 00 → 01 | 13 | 5.35e-05 | 0.00162 | 39 | 39 | 0 | 0 | -1.28e-06 |
| A1 | 01 → 11 | 18 | 0.000131 | 0.00415 | 39 | 39 | 0 | 0 | 0.000173 |
| A1 | 10 → 11 | 13 | 5.35e-05 | 0.00167 | 39 | 39 | 0 | 0 | 2.33e-06 |
| A2 | 보정 전 | 24 | 0.000106 | 0.00148 | 48 | 48 | 0 | 0 | 3.73e-05 |
| A2 | 00 → 11 | 24 | 0.000122 | 0.00152 | 48 | 48 | 0 | 0 | 4.38e-05 |
| A2 | 00 → 10 | 24 | 0.000121 | 0.0015 | 48 | 48 | 0 | 0 | 4.34e-05 |
| A2 | 00 → 01 | 20 | 5.04e-06 | 7.6e-05 | 48 | 48 | 0 | 0 | 5.71e-07 |
| A2 | 01 → 11 | 24 | 0.000121 | 0.00151 | 48 | 48 | 0 | 0 | 4.32e-05 |
| A2 | 10 → 11 | 20 | 4.51e-06 | 7.2e-05 | 48 | 48 | 0 | 0 | 4.23e-07 |
| B1 | 보정 전 | 43 | 0.00259 | 0.0164 | 47 | 47 | 0 | 0 | 0.000761 |
| B1 | 00 → 11 | 43 | 0.00274 | 0.0249 | 48 | 48 | 0 | 0 | 0.000841 |
| B1 | 00 → 10 | 43 | 0.00273 | 0.0249 | 48 | 48 | 0 | 0 | 0.000797 |
| B1 | 00 → 01 | 39 | 8.03e-05 | 0.00116 | 48 | 48 | 0 | 0 | 4.89e-05 |
| B1 | 01 → 11 | 43 | 0.00273 | 0.025 | 48 | 48 | 0 | 0 | 0.000792 |
| B1 | 10 → 11 | 39 | 7.62e-05 | 0.00109 | 48 | 48 | 0 | 0 | 4.38e-05 |
| B2 | 보정 전 | 42 | 0.00498 | 0.0466 | 37 | 37 | 0 | 0 | 0.0021 |
| B2 | 00 → 11 | 42 | 0.00556 | 0.0621 | 36 | 36 | 0 | 0 | 0.000571 |
| B2 | 00 → 10 | 42 | 0.00555 | 0.0622 | 36 | 36 | 0 | 0 | 0.000546 |
| B2 | 00 → 01 | 39 | 0.000114 | 0.00135 | 36 | 36 | 0 | 0 | 1.11e-05 |
| B2 | 01 → 11 | 42 | 0.00555 | 0.0624 | 36 | 36 | 0 | 0 | 0.00056 |
| B2 | 10 → 11 | 39 | 0.000101 | 0.00117 | 36 | 36 | 0 | 0 | 2.45e-05 |
| C1 | 보정 전 | 39 | 0.00217 | 0.0171 | 44 | 44 | 0 | 0 | -0.000601 |
| C1 | 00 → 11 | 39 | 0.00236 | 0.0229 | 44 | 44 | 0 | 0 | -0.000592 |
| C1 | 00 → 10 | 39 | 0.00236 | 0.0228 | 44 | 44 | 0 | 0 | -0.000597 |
| C1 | 00 → 01 | 36 | 6e-05 | 0.000721 | 44 | 44 | 0 | 0 | 8.1e-06 |
| C1 | 01 → 11 | 39 | 0.00236 | 0.0229 | 44 | 44 | 0 | 0 | -0.0006 |
| C1 | 10 → 11 | 36 | 5.94e-05 | 0.000718 | 44 | 44 | 0 | 0 | 5.17e-06 |
| C2 | 보정 전 | 48 | 0.00354 | 0.0379 | 46 | 46 | 0 | 0 | 0.00124 |
| C2 | 00 → 11 | 48 | 0.00374 | 0.0381 | 46 | 46 | 0 | 0 | 0.00121 |
| C2 | 00 → 10 | 48 | 0.00372 | 0.0382 | 46 | 46 | 0 | 0 | 0.00119 |
| C2 | 00 → 01 | 44 | 4.67e-05 | 0.000309 | 46 | 46 | 0 | 0 | 1.4e-05 |
| C2 | 01 → 11 | 48 | 0.00372 | 0.0382 | 46 | 46 | 0 | 0 | 0.0012 |
| C2 | 10 → 11 | 44 | 4.93e-05 | 0.000294 | 46 | 46 | 0 | 0 | 1.61e-05 |

상호작용은 네 답에서 11−10−01+00의 절댓값 합의 절반이다. A에서 가능한 쌍은 허용 이동량이 10⁻¹⁰ 초과인 쌍, 움직인 쌍은 실제 이동량이 그 기준을 넘은 쌍이다. B부터는 같은 판독행끼리 모은 집단 수와 그중 어느 한 상태에서 그 기준을 넘게 움직인 집단 수를 표시한다. 배선과 쌍 총질량 변화는 각각 해당 주변분포가 총변동거리 10⁻⁶을 넘게 달라진 이력 수다.

| 평가 | 상호작용 변화 | 평균 상호작용 | 가능한 쌍 또는 집단 | 움직인 쌍 또는 집단 | 배선 변화 | 쌍 변화 | 최대 단일 이동량 | 판독행 4종 이력 | 판독행 8종 이력 |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 10 | 2.47e-06 | 1192 | 370 | 0 | 0 | 0.0137 | 32 | 32 |
| A2 | 8 | 7.62e-07 | 1204 | 480 | 0 | 0 | 0.00783 | 32 | 32 |
| B1 | 25 | 1.73e-05 | 384 | 227 | 43 | 43 | 0.0319 | 32 | 32 |
| B2 | 28 | 2.9e-05 | 384 | 212 | 42 | 42 | 0.0132 | 32 | 32 |
| C1 | 28 | 6.78e-06 | 384 | 209 | 39 | 39 | 0.00938 | 32 | 32 |
| C2 | 34 | 7.54e-06 | 384 | 228 | 48 | 48 | 0.0204 | 32 | 32 |

정답을 알고 T+1의 질량을 다르게 옮길 때 S의 T+2 보정 전 오답 중 정답을 1위에 놓을 수 있는지 분석했다. 각 칸의 세 수는 가능·불가·미결 순이다. 전체는 허용 배율 범위, 크기는 각 위치의 이동 절댓값을 실제 이동량으로 제한한 범위다. 추가 기회는 쌍에서 불가하고 넓어진 집단에서 가능한 경우다. 이 진단은 다음 단계의 보정 이후나 더 뒤의 답에는 적용되지 않는다.

| 평가 | 오답 | 쌍 | 전체 | 크기 | 추가 기회 | 추가 고침 | 크기 부족 | 배정 실패 | 고침 | 잃음 |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 25 | 0 / 25 / 0 | 0 / 25 / 0 | 0 / 25 / 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 16 | 0 / 16 / 0 | 0 / 16 / 0 | 0 / 16 / 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 17 | 1 / 16 / 0 | 4 / 13 / 0 | 2 / 15 / 0 | 3 | 0 | 2 | 2 | 0 | 0 |
| B2 | 27 | 0 / 27 / 0 | 1 / 26 / 0 | 0 / 27 / 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| C1 | 20 | 1 / 19 / 0 | 2 / 18 / 0 | 0 / 20 / 0 | 1 | 0 | 2 | 0 | 0 | 0 |
| C2 | 18 | 1 / 17 / 0 | 2 / 16 / 0 | 1 / 17 / 0 | 1 | 0 | 1 | 1 | 0 | 0 |

전체 범위에서 불가로 판정되지 않은 사건이다. 격차는 정답과 가장 강한 경쟁 답의 확률 차이다. 한도가 가장 큰 경우에도 반드시 그만큼 이동할 수 있는 것은 아니다.

| 평가 | 배선 | 이력 | 판독 | 정답 | 이전 | 이후 | 이전 격차 | 이후 격차 | TV 상한 | 이동 TV | 전체 | 크기 | 쌍 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 2 | 1 | 18 | 3 | 2 | 2 | -0.0728 | -0.0469 | 0.225 | 0.0341 | possible | excluded | excluded |
| B1 | 4 | 3 | 7 | 3 | 0 | 0 | -0.0167 | -0.0167 | 0.225 | 2.78e-17 | possible | excluded | excluded |
| B1 | 7 | 1 | 18 | 3 | 2 | 2 | -0.00815 | -0.00117 | 0.225 | 0.0199 | possible | possible | possible |
| B1 | 8 | 5 | 18 | 3 | 0 | 0 | -0.00787 | -0.0144 | 0.225 | 0.0229 | possible | possible | excluded |
| B2 | 2 | 5 | 18 | 2 | 3 | 3 | -0.0674 | -0.0745 | 0.225 | 0.00948 | possible | excluded | excluded |
| C1 | 1 | 3 | 18 | 3 | 0 | 0 | -0.182 | -0.179 | 0.225 | 0.002 | possible | excluded | excluded |
| C1 | 7 | 1 | 19 | 3 | 1 | 1 | -0.0053 | -0.0053 | 0.225 | 2.89e-17 | possible | excluded | possible |
| C2 | 4 | 5 | 12 | 2 | 1 | 1 | -0.00116 | -0.00516 | 0.225 | 0.0216 | possible | possible | possible |
| C2 | 6 | 3 | 6 | 3 | 0 | 0 | -0.0519 | -0.0482 | 0.225 | 0.0105 | possible | excluded | excluded |

C의 집단별 표지 차이를 유지한 채 강도와 방향만 자유롭게 고를 때의 판정이다. 표지에 따른 최대 이동이 TV 10⁻⁶ 초과인 집단에서 학습 계수가 .1 초과면 강화, −.1 미만이면 반전, 나머지는 약함으로 센다. 기회 손실은 전체 범위에서 가능해도 이 방향으로 불가인 건수, 배정 실패는 이 방향으로 가능한데도 학습 결과가 틀린 건수다.

| 평가 | 집단 | 강화 | 반전 | 약함 | 가능 | 불가 | 미결 | 기회 손실 | 배정 실패 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | 208 | 201 | 3 | 4 | 0 | 20 | 0 | 2 | 0 |
| C2 | 227 | 0 | 226 | 1 | 1 | 17 | 0 | 1 | 1 |

이력별 T+2 비교다. 첫 상태는 T+1의 이동 TV다. 보정 전과 네 조합 열은 각각 해당 답의 TV이며 마지막 여섯 열은 실제로 고른 답이다.

| 평가 | 배선 | 이력 | 판독 | 첫 상태 | 보정 전 | 상태만 | 표지만 | 둘 다 | 상호작용 | 정답 | S 전 | P 전 | 00 | 10 | 01 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 1 | 1 | 18 | 1.48e-17 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 1 | 2 | 18 | 0.00766 | 0.000112 | 4.34e-05 | 2.4e-05 | 3.36e-05 | 4.54e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 1 | 3 | 9 | 0 | 0 | 6.42e-17 | 6.42e-17 | 0 | 1.28e-16 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 1 | 4 | 8 | 0 | 0 | 8.67e-18 | 8.67e-18 | 0 | 1.73e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 1 | 5 | 17 | 0.00247 | 2.44e-05 | 4.46e-05 | 5.79e-05 | 2.5e-05 | 9.26e-07 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 1 | 6 | 17 | 0.0142 | 0.000409 | 0.000431 | 3.43e-05 | 0.000451 | 3.61e-06 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 1 | 7 | 10 | 0 | 0 | 7.81e-18 | 7.81e-18 | 0 | 1.56e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 1 | 8 | 11 | 0 | 0 | 7.11e-17 | 7.11e-17 | 0 | 1.42e-16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 2 | 1 | 18 | 0.0269 | 0.00364 | 0.00412 | 0.00162 | 0.00564 | 8e-05 | 0 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 2 | 2 | 18 | 4.24e-17 | 0 | 7.63e-17 | 7.63e-17 | 7.63e-17 | 7.63e-17 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 2 | 3 | 9 | 0 | 0 | 8.67e-18 | 8.67e-18 | 0 | 1.73e-17 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 2 | 4 | 13 | 0 | 0 | 1.39e-17 | 1.39e-17 | 0 | 2.78e-17 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 2 | 5 | 18 | 0.000459 | 6.94e-17 | 2.03e-07 | 7.78e-08 | 1.82e-07 | 3.11e-10 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 2 | 6 | 18 | 0.00961 | 0.00021 | 0.000185 | 0.00108 | 0.000951 | 1.2e-05 | 1 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 2 | 7 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 2 | 8 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 3 | 1 | 18 | 6.75e-18 | 1.39e-17 | 1.39e-17 | 2.78e-17 | 1.39e-17 | 5.55e-17 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 3 | 2 | 18 | 1.49e-17 | 1.39e-17 | 0 | 1.39e-17 | 0 | 1.39e-17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 3 | 3 | 9 | 0 | 0 | 8.67e-19 | 8.67e-19 | 0 | 1.73e-18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 3 | 4 | 12 | 0 | 0 | 1.39e-17 | 1.39e-17 | 0 | 2.78e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 3 | 5 | 18 | 0.00602 | 9.67e-05 | 9.73e-05 | 1.1e-05 | 0.000111 | 2.51e-06 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 3 | 6 | 17 | 1.58e-17 | 0 | 1.39e-17 | 1.39e-17 | 0 | 2.78e-17 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 3 | 7 | 18 | 0 | 0 | 1.04e-17 | 1.04e-17 | 0 | 2.08e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 3 | 8 | 8 | 0 | 0 | 6.78e-21 | 6.78e-21 | 0 | 1.36e-20 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 4 | 1 | 18 | 0.00152 | 1.7e-05 | 1.53e-05 | 6.6e-07 | 1.5e-05 | 3.64e-08 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 4 | 2 | 17 | 3.38e-17 | 2.78e-17 | 4.16e-17 | 2.78e-17 | 2.78e-17 | 4.16e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 4 | 3 | 15 | 0 | 0 | 2.78e-17 | 2.78e-17 | 0 | 5.55e-17 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 4 | 4 | 11 | 0 | 0 | 6.42e-17 | 6.42e-17 | 0 | 1.28e-16 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 4 | 5 | 16 | 0.00825 | 0.000943 | 0.00108 | 0.000388 | 0.000907 | 3.18e-05 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 4 | 6 | 18 | 2.94e-17 | 1.39e-17 | 5.55e-17 | 4.16e-17 | 2.78e-17 | 6.94e-17 | 0 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 4 | 7 | 18 | 0 | 0 | 6.16e-17 | 6.16e-17 | 0 | 1.23e-16 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 4 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 5 | 1 | 15 | 1.47e-17 | 3.47e-18 | 3.47e-18 | 0 | 6.94e-18 | 3.47e-18 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 5 | 2 | 17 | 0.000977 | 6.56e-05 | 7.16e-05 | 1.17e-07 | 7.17e-05 | 1.77e-09 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 5 | 3 | 19 | 0 | 0 | 6.33e-17 | 6.33e-17 | 0 | 1.27e-16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 5 | 4 | 11 | 0 | 0 | 5.55e-17 | 5.55e-17 | 0 | 1.11e-16 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 5 | 5 | 18 | 0.00249 | 4.59e-05 | 4.46e-05 | 4.8e-07 | 4.46e-05 | 1.54e-08 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 5 | 6 | 18 | 0.00176 | 7.91e-05 | 7.67e-05 | 4.24e-06 | 7.86e-05 | 2.73e-07 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 5 | 7 | 16 | 0 | 0 | 3.47e-18 | 3.47e-18 | 0 | 6.94e-18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 5 | 8 | 8 | 0 | 0 | 5.55e-17 | 5.55e-17 | 0 | 1.11e-16 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 6 | 1 | 17 | 2.91e-17 | 6.59e-17 | 5.55e-17 | 6.94e-18 | 5.55e-17 | 6.94e-18 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 6 | 2 | 18 | 0.00305 | 6.37e-05 | 6.11e-05 | 1.49e-05 | 6.33e-05 | 1.12e-06 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 6 | 3 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 6 | 4 | 14 | 0 | 0 | 1.73e-18 | 1.73e-18 | 0 | 3.47e-18 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 6 | 5 | 18 | 0.000691 | 1.82e-05 | 1.97e-05 | 7.61e-07 | 2.03e-05 | 1.3e-09 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 6 | 6 | 16 | 0.00213 | 5.88e-05 | 5.69e-05 | 4.44e-05 | 4.75e-05 | 4.03e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 6 | 7 | 7 | 0 | 0 | 8.67e-19 | 8.67e-19 | 0 | 1.73e-18 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 6 | 8 | 6 | 0 | 0 | 6.25e-17 | 6.25e-17 | 0 | 1.25e-16 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 7 | 1 | 18 | 0.0238 | 0.000145 | 0.000213 | 3.44e-05 | 0.000234 | 1.45e-05 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 7 | 2 | 18 | 0.00607 | 0.000174 | 0.000165 | 1.18e-05 | 0.000155 | 1.11e-06 | 1 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 7 | 3 | 13 | 0 | 0 | 5.72e-17 | 5.72e-17 | 0 | 1.14e-16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 7 | 4 | 8 | 0 | 0 | 2.86e-17 | 2.86e-17 | 0 | 5.72e-17 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 7 | 5 | 18 | 1.52e-17 | 0 | 0 | 0 | 0 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 7 | 6 | 18 | 2.6e-17 | 6.94e-18 | 6.94e-18 | 6.94e-18 | 1.39e-17 | 1.39e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 7 | 7 | 9 | 0 | 0 | 5.55e-17 | 5.55e-17 | 0 | 1.11e-16 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 7 | 8 | 8 | 0 | 0 | 5.75e-17 | 5.75e-17 | 0 | 1.15e-16 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 8 | 1 | 18 | 0.000604 | 1.01e-05 | 1.04e-05 | 1.52e-07 | 1.05e-05 | 8.59e-10 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 8 | 2 | 18 | 2.35e-17 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 8 | 3 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 8 | 4 | 8 | 0 | 0 | 6.94e-18 | 6.94e-18 | 0 | 1.39e-17 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 8 | 5 | 18 | 3.01e-17 | 3.47e-18 | 0 | 6.94e-18 | 0 | 6.94e-18 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 8 | 6 | 18 | 0.0143 | 0.00158 | 0.0016 | 8.8e-05 | 0.00163 | 5.41e-06 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 8 | 7 | 13 | 0 | 0 | 6.25e-17 | 6.25e-17 | 0 | 1.25e-16 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 8 | 8 | 12 | 0 | 0 | 5.9e-17 | 5.9e-17 | 0 | 1.18e-16 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 1 | 1 | 14 | 0.0124 | 1.62e-06 | 0.000105 | 4.11e-05 | 0.00014 | 6.88e-06 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 1 | 2 | 18 | 7.78e-18 | 5.55e-17 | 6.94e-18 | 6.25e-17 | 1.39e-17 | 8.33e-17 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 1 | 3 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 1 | 4 | 11 | 0 | 0 | 2.99e-17 | 2.99e-17 | 0 | 5.98e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 1 | 5 | 18 | 0.00501 | 0.000104 | 0.000186 | 5.72e-06 | 0.000189 | 2.54e-07 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 1 | 6 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 1 | 7 | 6 | 0 | 0 | 4.34e-19 | 4.34e-19 | 0 | 8.67e-19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 1 | 8 | 11 | 0 | 0 | 5.55e-17 | 5.55e-17 | 0 | 1.11e-16 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 2 | 1 | 15 | 0.00459 | 0.000932 | 0.00093 | 1.27e-06 | 0.000929 | 7.37e-08 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 2 | 2 | 18 | 0.00509 | 0.00133 | 0.00133 | 1.26e-06 | 0.00133 | 6.04e-08 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 2 | 3 | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 2 | 4 | 8 | 0 | 0 | 1.56e-17 | 1.56e-17 | 0 | 3.12e-17 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 2 | 5 | 16 | 0.00514 | 0.000509 | 0.000473 | 3.05e-05 | 0.000445 | 2.65e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 2 | 6 | 18 | 2.66e-18 | 0 | 5.55e-17 | 5.55e-17 | 0 | 1.11e-16 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 2 | 7 | 8 | 0 | 0 | 5.2e-18 | 5.2e-18 | 0 | 1.04e-17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 2 | 8 | 18 | 0 | 0 | 3.47e-18 | 3.47e-18 | 0 | 6.94e-18 | 1 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 3 | 1 | 18 | 0.0099 | 8.79e-06 | 1.03e-05 | 3.57e-08 | 1.03e-05 | 7.82e-09 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 3 | 2 | 18 | 0 | 0 | 2.08e-17 | 2.08e-17 | 0 | 4.16e-17 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 3 | 3 | 8 | 0 | 0 | 5.72e-17 | 5.72e-17 | 0 | 1.14e-16 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 3 | 4 | 8 | 0 | 0 | 7.98e-17 | 7.98e-17 | 0 | 1.6e-16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 3 | 5 | 14 | 0.00563 | 6.14e-05 | 6.48e-05 | 4.35e-05 | 0.000101 | 9.31e-06 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 3 | 6 | 18 | 0.0167 | 1.75e-05 | 4.87e-05 | 5.85e-06 | 4.85e-05 | 1e-06 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 3 | 7 | 18 | 0 | 0 | 8.67e-19 | 8.67e-19 | 0 | 1.73e-18 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 3 | 8 | 12 | 0 | 0 | 5.55e-17 | 5.55e-17 | 0 | 1.11e-16 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 4 | 1 | 18 | 0.00688 | 2.94e-06 | 3.62e-05 | 4.9e-06 | 4.02e-05 | 8.41e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 4 | 2 | 18 | 0.00176 | 0.000144 | 0.000134 | 1.26e-06 | 0.000134 | 7e-08 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 4 | 3 | 18 | 0 | 0 | 5.55e-17 | 5.55e-17 | 0 | 1.11e-16 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 4 | 4 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 4 | 5 | 18 | 0.0201 | 3.26e-05 | 1.27e-05 | 1.26e-05 | 1.73e-05 | 6.2e-07 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 4 | 6 | 18 | 0.00426 | 0.000697 | 0.000834 | 4.58e-06 | 0.000836 | 4.11e-08 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 4 | 7 | 19 | 0 | 0 | 1.04e-17 | 1.04e-17 | 0 | 2.08e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 4 | 8 | 9 | 0 | 0 | 6.07e-17 | 6.07e-17 | 0 | 1.21e-16 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 5 | 1 | 14 | 0.0134 | 1.63e-05 | 0.000285 | 7.6e-05 | 0.000213 | 4e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 5 | 2 | 18 | 0.00429 | 1.5e-05 | 4.67e-05 | 2e-06 | 4.87e-05 | 1.23e-07 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 5 | 3 | 11 | 0 | 0 | 5.9e-17 | 5.9e-17 | 0 | 1.18e-16 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 5 | 4 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 5 | 5 | 18 | 0.00443 | 2.6e-05 | 4.86e-05 | 1.17e-06 | 4.95e-05 | 3.92e-08 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 5 | 6 | 18 | 0.00248 | 0.000303 | 0.000358 | 5.22e-07 | 0.000358 | 2.11e-08 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 5 | 7 | 7 | 0 | 0 | 6.94e-18 | 6.94e-18 | 0 | 1.39e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 5 | 8 | 7 | 0 | 0 | 8.74e-19 | 8.74e-19 | 0 | 1.75e-18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 6 | 1 | 14 | 0.00801 | 3.51e-05 | 0.00023 | 3.26e-05 | 0.000253 | 9.87e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 6 | 2 | 18 | 0.00384 | 0.000651 | 0.000664 | 1.99e-05 | 0.000657 | 3.83e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 6 | 3 | 18 | 0 | 0 | 8.67e-19 | 8.67e-19 | 0 | 1.73e-18 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 6 | 4 | 19 | 0 | 0 | 2.17e-19 | 2.17e-19 | 0 | 4.34e-19 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 6 | 5 | 18 | 0.00299 | 9.58e-05 | 0.000102 | 4.19e-07 | 0.000103 | 4.21e-09 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 6 | 6 | 16 | 0.00506 | 1.83e-05 | 1.9e-05 | 3.29e-06 | 2.21e-05 | 2.61e-08 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 6 | 7 | 19 | 0 | 0 | 2.6e-18 | 2.6e-18 | 0 | 5.2e-18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 6 | 8 | 7 | 0 | 0 | 2.78e-17 | 2.78e-17 | 0 | 5.55e-17 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 7 | 1 | 18 | 6.33e-18 | 0 | 3.47e-18 | 3.47e-18 | 3.47e-18 | 3.47e-18 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 7 | 2 | 18 | 1.73e-18 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 7 | 3 | 14 | 0 | 0 | 2.82e-17 | 2.82e-17 | 0 | 5.64e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 7 | 4 | 7 | 0 | 0 | 2.78e-17 | 2.78e-17 | 0 | 5.55e-17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 7 | 5 | 14 | 0.0121 | 0.000251 | 0.000276 | 3.74e-06 | 0.000279 | 1.45e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 7 | 6 | 18 | 2.17e-18 | 0 | 4.16e-17 | 4.16e-17 | 0 | 8.33e-17 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 7 | 7 | 7 | 0 | 0 | 8.67e-19 | 8.67e-19 | 0 | 1.73e-18 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 7 | 8 | 9 | 0 | 0 | 8.67e-19 | 8.67e-19 | 0 | 1.73e-18 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 8 | 1 | 12 | 0.00392 | 4.34e-05 | 4.75e-05 | 2.28e-06 | 4.62e-05 | 9.94e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 8 | 2 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 8 | 3 | 15 | 0 | 0 | 1.75e-18 | 1.75e-18 | 0 | 3.5e-18 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 8 | 4 | 11 | 0 | 0 | 2.79e-17 | 2.79e-17 | 0 | 5.57e-17 | 0 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 8 | 5 | 16 | 0.0174 | 0.00148 | 0.0015 | 2.81e-05 | 0.00152 | 1.01e-05 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 8 | 6 | 18 | 0.00251 | 1.26e-05 | 2.8e-05 | 1.97e-07 | 2.8e-05 | 3.33e-09 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 8 | 7 | 19 | 0 | 0 | 6.94e-17 | 6.94e-17 | 0 | 1.39e-16 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 8 | 8 | 8 | 0 | 0 | 2.86e-17 | 2.86e-17 | 0 | 5.72e-17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 1 | 1 | 18 | 4.45e-17 | 1.39e-17 | 5.55e-17 | 4.16e-17 | 2.78e-17 | 6.94e-17 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 1 | 2 | 18 | 3.86e-17 | 1.39e-17 | 6.94e-18 | 2.08e-17 | 6.25e-17 | 7.63e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 1 | 3 | 7 | 0.0165 | 0.00315 | 0.00244 | 0.000206 | 0.0022 | 3.63e-05 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 1 | 4 | 9 | 0.00863 | 0.0034 | 0.00483 | 5.31e-05 | 0.00489 | 1.01e-05 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 1 | 5 | 18 | 4.44e-17 | 6.59e-17 | 6.94e-18 | 5.9e-17 | 1.39e-17 | 7.29e-17 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 1 | 6 | 18 | 0.00504 | 0.000331 | 0.000324 | 9.18e-05 | 0.00023 | 3.03e-06 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 1 | 7 | 11 | 4.34e-19 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 1 | 8 | 10 | 2.39e-18 | 3.39e-21 | 3.39e-21 | 0 | 3.39e-21 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 2 | 1 | 18 | 0.0341 | 0.0164 | 0.0178 | 3.74e-05 | 0.0178 | 2.79e-06 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 2 | 2 | 17 | 4.85e-17 | 1.39e-17 | 2.78e-17 | 4.16e-17 | 6.94e-18 | 7.63e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 2 | 3 | 11 | 8.67e-19 | 1.16e-16 | 1.13e-16 | 3.47e-18 | 5.72e-17 | 5.9e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 2 | 4 | 13 | 1.79e-18 | 0 | 0 | 6.94e-18 | 3.47e-18 | 3.47e-18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 2 | 5 | 18 | 0.0158 | 0.00113 | 0.00122 | 5e-06 | 0.00122 | 1.16e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 2 | 6 | 17 | 5.72e-17 | 1.39e-17 | 1.56e-17 | 1.73e-18 | 1.73e-18 | 1.56e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 2 | 7 | 11 | 3.47e-18 | 0 | 4.34e-19 | 4.34e-19 | 0 | 8.67e-19 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 2 | 8 | 6 | 0.00129 | 0.000827 | 0.000583 | 7.62e-05 | 0.000519 | 7.8e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 3 | 1 | 18 | 0.0144 | 0.000426 | 0.000319 | 2.34e-05 | 0.000299 | 3.71e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 3 | 2 | 18 | 0.0508 | 0.00978 | 0.00982 | 9.02e-05 | 0.00981 | 0.000111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 3 | 3 | 19 | 0.00181 | 0.00148 | 0.00166 | 2.1e-05 | 0.00165 | 1.61e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 3 | 4 | 10 | 0.0403 | 0.00948 | 0.00666 | 9.62e-05 | 0.00659 | 2.66e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 3 | 5 | 18 | 0.0115 | 0.000466 | 0.000359 | 9.03e-06 | 0.000352 | 3.39e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 3 | 6 | 17 | 0.0449 | 0.0142 | 0.0249 | 1.21e-05 | 0.0249 | 3.33e-05 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 3 | 7 | 19 | 0.00554 | 0.00539 | 0.00374 | 2.49e-06 | 0.00374 | 2.71e-07 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 3 | 8 | 16 | 2.78e-17 | 0 | 2.78e-17 | 2.78e-17 | 0 | 5.55e-17 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 4 | 1 | 18 | 0.0118 | 0.000684 | 0.000639 | 8.79e-06 | 0.000647 | 1.5e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 4 | 2 | 18 | 0.0386 | 0.00591 | 0.00561 | 9.21e-05 | 0.00558 | 2.34e-05 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 4 | 3 | 7 | 2.78e-17 | 2.78e-17 | 0 | 2.78e-17 | 0 | 2.78e-17 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 4 | 4 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 4 | 5 | 18 | 0.00976 | 0.00029 | 0.000354 | 3.22e-06 | 0.000353 | 1.57e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 4 | 6 | 17 | 0.0185 | 0.00748 | 0.0058 | 0.00016 | 0.00566 | 2.37e-06 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 4 | 7 | 18 | 0.0173 | 0.000168 | 0.000122 | 5.58e-07 | 0.000122 | 3.21e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 4 | 8 | 6 | 0.00504 | 0.00465 | 0.00248 | 8.5e-17 | 0.00248 | 8.85e-17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 5 | 1 | 18 | 0.00129 | 6.3e-05 | 6.64e-05 | 1.73e-05 | 5.53e-05 | 9.46e-07 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 5 | 2 | 17 | 3.57e-17 | 6.25e-17 | 8.33e-17 | 0 | 6.94e-17 | 1.39e-17 | 1 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 5 | 3 | 18 | 0.131 | 0.00433 | 0.00294 | 3.79e-06 | 0.00294 | 5.6e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 5 | 4 | 12 | 0.00425 | 0.00188 | 0.00264 | 1.36e-05 | 0.00264 | 6.27e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 5 | 5 | 18 | 0.0162 | 0.00101 | 0.00105 | 2.69e-05 | 0.00107 | 1.94e-07 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 5 | 6 | 17 | 0.0308 | 0.000769 | 0.00158 | 0.000222 | 0.00161 | 4.73e-05 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 5 | 7 | 19 | 0.0529 | 0.00947 | 0.0167 | 0.000354 | 0.0168 | 0.000365 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 5 | 8 | 10 | 0.0245 | 0.000956 | 0.00115 | 6.94e-18 | 0.00115 | 7.63e-17 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 6 | 1 | 17 | 0.0175 | 0.00239 | 0.00144 | 6.52e-06 | 0.00145 | 2.01e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 6 | 2 | 18 | 0.0549 | 0.0079 | 0.00893 | 0.00116 | 0.00977 | 0.000115 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 6 | 3 | 19 | 0.000307 | 0.000116 | 0.000107 | 4.37e-06 | 0.000108 | 5.66e-07 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 6 | 4 | 11 | 0.00852 | 0.000492 | 0.00068 | 0.00016 | 0.000796 | 1.5e-05 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 6 | 5 | 15 | 0.00801 | 0.00112 | 0.00118 | 0.00028 | 0.00144 | 1.86e-05 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 6 | 6 | 17 | 3.66e-17 | 0 | 0 | 0 | 0 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 6 | 7 | 18 | 0.00683 | 0.00497 | 0.00467 | 0.000375 | 0.00435 | 3.19e-05 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 6 | 8 | 8 | 2.17e-18 | 8.67e-19 | 1.73e-18 | 8.67e-19 | 8.67e-19 | 1.73e-18 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 7 | 1 | 18 | 0.0199 | 0.00844 | 0.0106 | 0.000315 | 0.0108 | 4.22e-05 | 3 | 2 | 2 | 3 | 3 | 3 | 3 |
| B1 | 7 | 2 | 18 | 0.0201 | 0.00379 | 0.00364 | 8.63e-05 | 0.00364 | 3.62e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 7 | 3 | 16 | 0.000783 | 9.67e-05 | 8.7e-05 | 8.91e-07 | 8.61e-05 | 1.49e-08 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 7 | 4 | 9 | 0.0043 | 0.00183 | 0.00154 | 0.000497 | 0.00137 | 0.000102 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 7 | 5 | 18 | 0.00924 | 0.00062 | 0.000543 | 6.42e-06 | 0.00055 | 1.87e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 7 | 6 | 17 | 0.015 | 0.00175 | 0.00189 | 1.91e-06 | 0.00189 | 4.38e-08 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B1 | 7 | 7 | 16 | 0.0421 | 0.00892 | 0.00492 | 3.38e-05 | 0.00488 | 3.6e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 7 | 8 | 19 | 0 | 0 | 2.71e-20 | 2.71e-20 | 0 | 5.42e-20 | 0 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 8 | 1 | 18 | 2.8e-17 | 4.16e-17 | 8.33e-17 | 2.78e-17 | 5.55e-17 | 8.33e-17 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 8 | 2 | 17 | 0.0503 | 0.00686 | 0.0062 | 0.000341 | 0.00639 | 9.19e-05 | 0 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 8 | 3 | 10 | 0.0306 | 0.00155 | 0.00212 | 0.000135 | 0.00222 | 2.39e-05 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 8 | 4 | 12 | 0.00244 | 0.000996 | 0.00137 | 6.54e-05 | 0.00138 | 4.37e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 8 | 5 | 18 | 0.0229 | 0.00948 | 0.00918 | 3.84e-05 | 0.00914 | 2.44e-06 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 8 | 6 | 18 | 4.63e-17 | 1.39e-17 | 2.78e-17 | 1.39e-17 | 2.08e-17 | 3.47e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B1 | 8 | 7 | 18 | 3.47e-18 | 0 | 8.67e-18 | 8.67e-18 | 0 | 1.73e-17 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 8 | 8 | 17 | 0 | 0 | 1.04e-17 | 1.04e-17 | 0 | 2.08e-17 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 1 | 1 | 18 | 0.00827 | 0.000504 | 0.000561 | 1.19e-05 | 0.000571 | 4.15e-07 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 1 | 2 | 18 | 3.26e-17 | 1.39e-17 | 0 | 1.39e-17 | 1.39e-17 | 2.78e-17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 1 | 3 | 6 | 0.00291 | 0.000357 | 0.00033 | 6.92e-05 | 0.00027 | 9.41e-06 | 1 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 1 | 4 | 14 | 0.00774 | 0.00567 | 0.00844 | 4.25e-06 | 0.00844 | 9.51e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 1 | 5 | 18 | 3.86e-17 | 3.47e-18 | 6.59e-17 | 5.9e-17 | 0 | 1.18e-16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 1 | 6 | 18 | 0.0429 | 0.0127 | 0.0161 | 0.000244 | 0.0163 | 8.78e-05 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 1 | 7 | 7 | 0.0295 | 0.00159 | 0.00169 | 0 | 0.00169 | 8.67e-19 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 1 | 8 | 10 | 0.0299 | 0.0083 | 0.00835 | 0.000255 | 0.00854 | 1.87e-05 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 2 | 1 | 10 | 0.00632 | 0.00029 | 0.00028 | 1.93e-05 | 0.000277 | 1.4e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 2 | 2 | 18 | 1.5e-17 | 6.94e-17 | 1.39e-17 | 6.94e-17 | 2.78e-17 | 8.33e-17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 2 | 3 | 14 | 0.0115 | 0.00176 | 0.0018 | 3.8e-05 | 0.00184 | 3.66e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 2 | 4 | 12 | 0.00996 | 0.00558 | 0.0062 | 2.28e-05 | 0.00622 | 9.15e-06 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 2 | 5 | 18 | 0.00948 | 0.00718 | 0.00692 | 4.49e-05 | 0.00694 | 8.51e-07 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 2 | 6 | 18 | 0.0328 | 0.00464 | 0.0041 | 0.000102 | 0.00406 | 9.21e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 2 | 7 | 10 | 0.0106 | 0.00195 | 0.00269 | 0.000497 | 0.00242 | 3.87e-05 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 2 | 8 | 13 | 0.0184 | 0.000617 | 0.000363 | 4.53e-08 | 0.000363 | 5.79e-09 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 3 | 1 | 15 | 0.0219 | 0.00208 | 0.00153 | 7.84e-05 | 0.00145 | 4.57e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 3 | 2 | 17 | 0.0132 | 0.000423 | 0.00113 | 0.000118 | 0.00116 | 1.26e-05 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 3 | 3 | 19 | 0.00292 | 0.00208 | 0.0019 | 4.57e-05 | 0.00191 | 3.02e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 3 | 4 | 8 | 0.0029 | 0.00109 | 0.00113 | 1.43e-05 | 0.00114 | 1.49e-06 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 3 | 5 | 18 | 0.0142 | 0.00188 | 0.00182 | 1.07e-05 | 0.00181 | 5.34e-07 | 0 | 0 | 0 | 3 | 3 | 3 | 3 |
| B2 | 3 | 6 | 18 | 0.0386 | 0.00438 | 0.00445 | 6.13e-05 | 0.00449 | 3.91e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 3 | 7 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 3 | 8 | 11 | 0.0576 | 0.0213 | 0.031 | 9.62e-06 | 0.031 | 0.000185 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 4 | 1 | 18 | 1.44e-17 | 0 | 5.72e-17 | 5.72e-17 | 5.55e-17 | 5.9e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 4 | 2 | 18 | 1.32e-17 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 4 | 3 | 10 | 0 | 0 | 1.39e-17 | 1.39e-17 | 0 | 2.79e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 4 | 4 | 18 | 0.000193 | 7.34e-05 | 7.6e-05 | 5e-05 | 0.000125 | 7.62e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 4 | 5 | 15 | 0.0206 | 0.00337 | 0.00376 | 0.000121 | 0.0038 | 2.82e-05 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 4 | 6 | 18 | 0.00809 | 0.00272 | 0.00282 | 3.21e-06 | 0.00282 | 1.02e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 4 | 7 | 10 | 7.27e-18 | 0 | 5.55e-17 | 6.25e-17 | 6.94e-18 | 1.11e-16 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 4 | 8 | 12 | 0.039 | 0.0466 | 0.0465 | 0.000947 | 0.0458 | 0.000154 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 5 | 1 | 18 | 0.0198 | 0.000835 | 0.00133 | 8.04e-06 | 0.00133 | 5.45e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 5 | 2 | 18 | 1.9e-17 | 0 | 6.94e-17 | 6.94e-17 | 6.94e-17 | 9.71e-17 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 5 | 3 | 7 | 3.47e-18 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 5 | 4 | 10 | 0 | 0 | 5.9e-17 | 5.9e-17 | 0 | 1.18e-16 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 5 | 5 | 10 | 2.68e-17 | 1.39e-17 | 6.94e-17 | 4.16e-17 | 4.16e-17 | 6.94e-17 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 5 | 6 | 18 | 0.0255 | 0.00908 | 0.019 | 0.000226 | 0.019 | 0.000247 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 5 | 7 | 12 | 0 | 0 | 5.55e-17 | 5.55e-17 | 0 | 1.11e-16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 5 | 8 | 8 | 0.00479 | 0.00189 | 0.00185 | 3.35e-05 | 0.00184 | 9.72e-06 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 6 | 1 | 15 | 2.03e-17 | 0 | 4.16e-17 | 4.16e-17 | 4.16e-17 | 4.16e-17 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 6 | 2 | 18 | 0.0322 | 0.00336 | 0.00272 | 0.00018 | 0.00276 | 1.17e-05 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 6 | 3 | 7 | 0.0478 | 0.0429 | 0.0428 | 0.000143 | 0.0427 | 0.000141 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 6 | 4 | 15 | 0.0079 | 0.00487 | 0.00503 | 2.06e-06 | 0.00503 | 9.58e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 6 | 5 | 18 | 1.57e-17 | 6.94e-18 | 0 | 6.94e-18 | 0 | 6.94e-18 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 6 | 6 | 18 | 3.66e-17 | 2.08e-17 | 1.39e-17 | 6.94e-18 | 1.39e-17 | 6.94e-18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 6 | 7 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 6 | 8 | 11 | 0.0035 | 0.000484 | 0.00053 | 3.97e-08 | 0.00053 | 7.56e-11 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 7 | 1 | 10 | 0.0293 | 0.00308 | 0.0038 | 0.000408 | 0.00367 | 2.38e-05 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 7 | 2 | 18 | 3.24e-17 | 0 | 0 | 0 | 1.39e-17 | 1.39e-17 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 7 | 3 | 19 | 0.0142 | 0.00303 | 0.00313 | 4.75e-06 | 0.00314 | 1.78e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 7 | 4 | 10 | 1.08e-19 | 0 | 7.29e-17 | 7.29e-17 | 0 | 1.46e-16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 7 | 5 | 18 | 0.0187 | 0.00163 | 0.00162 | 1.92e-05 | 0.00163 | 3.67e-07 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 7 | 6 | 19 | 0.0537 | 0.00154 | 0.00197 | 3.96e-05 | 0.00196 | 1.12e-05 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 7 | 7 | 6 | 3.9e-18 | 8.67e-19 | 0 | 8.67e-19 | 1.73e-18 | 2.6e-18 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 7 | 8 | 8 | 0.0478 | 0.0286 | 0.0156 | 7.05e-05 | 0.0155 | 1.31e-05 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 8 | 1 | 18 | 0.00511 | 0.000457 | 0.000456 | 2.74e-06 | 0.000453 | 1.11e-07 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 8 | 2 | 18 | 0.0424 | 0.0118 | 0.0129 | 0.000482 | 0.0131 | 8.98e-05 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 8 | 3 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 8 | 4 | 12 | 0.00899 | 0.00711 | 0.00905 | 0.000851 | 0.00973 | 7.58e-05 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 8 | 5 | 16 | 0.0231 | 0.000718 | 0.000643 | 0.00135 | 0.00153 | 0.000184 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 8 | 6 | 15 | 2.67e-17 | 2.78e-17 | 1.39e-17 | 1.39e-17 | 1.39e-17 | 1.39e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 8 | 7 | 16 | 0.0162 | 0.0162 | 0.0164 | 0.000327 | 0.0161 | 0.000105 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 8 | 8 | 16 | 0.052 | 0.0443 | 0.0622 | 0.000351 | 0.0621 | 0.000366 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 1 | 1 | 19 | 0.0201 | 0.00126 | 0.00111 | 2.8e-05 | 0.00109 | 7.06e-07 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 1 | 2 | 16 | 0.0241 | 0.00629 | 0.00677 | 7.62e-05 | 0.00683 | 2.1e-05 | 1 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 1 | 3 | 18 | 0.002 | 0.00305 | 0.0228 | 0.000106 | 0.0229 | 0.000134 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 1 | 4 | 7 | 0.0172 | 0.000494 | 0.000493 | 2.65e-05 | 0.000476 | 9.54e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 1 | 5 | 11 | 0.0155 | 0.00606 | 0.00628 | 8.68e-05 | 0.00634 | 1.92e-05 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 1 | 6 | 16 | 0.0353 | 0.00367 | 0.00567 | 0.000295 | 0.00558 | 4.26e-05 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 1 | 7 | 7 | 0 | 0 | 8.33e-17 | 8.33e-17 | 0 | 1.67e-16 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 1 | 8 | 9 | 0.00654 | 0.000932 | 0.00093 | 3.26e-05 | 0.000914 | 4.26e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 2 | 1 | 18 | 0.00899 | 0.000214 | 0.00017 | 9.84e-06 | 0.000164 | 1.37e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 2 | 2 | 16 | 3.83e-17 | 1.39e-17 | 6.94e-17 | 5.55e-17 | 6.94e-17 | 5.55e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 2 | 3 | 6 | 0.0108 | 0.0109 | 0.0124 | 5.9e-17 | 0.0124 | 5.9e-17 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 2 | 4 | 6 | 0 | 0 | 8.33e-17 | 8.33e-17 | 0 | 1.67e-16 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 2 | 5 | 10 | 0.0175 | 0.000637 | 0.00054 | 0.000721 | 0.00126 | 4.4e-06 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 2 | 6 | 16 | 0.0282 | 0.00574 | 0.00331 | 0.000216 | 0.00327 | 3.47e-05 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 2 | 7 | 19 | 0.00666 | 0.00519 | 0.00486 | 0.000102 | 0.00477 | 8.33e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 2 | 8 | 7 | 0 | 0 | 5.9e-17 | 5.9e-17 | 0 | 1.18e-16 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 3 | 1 | 12 | 0.0139 | 0.00201 | 0.00193 | 8.41e-05 | 0.00189 | 3.91e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 3 | 2 | 16 | 2.81e-17 | 6.94e-17 | 5.55e-17 | 1.39e-17 | 5.55e-17 | 1.39e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 3 | 3 | 19 | 1.73e-18 | 0 | 6.94e-18 | 6.94e-18 | 0 | 1.39e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 3 | 4 | 19 | 0.00186 | 0.000769 | 0.000754 | 1.7e-05 | 0.000739 | 2.84e-07 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 3 | 5 | 15 | 0.0118 | 0.00455 | 0.00419 | 1.03e-05 | 0.00419 | 7.19e-07 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 3 | 6 | 17 | 5.23e-17 | 9.71e-17 | 9.71e-17 | 0 | 2.78e-17 | 6.94e-17 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 3 | 7 | 8 | 0 | 0 | 6.94e-17 | 6.94e-17 | 0 | 1.39e-16 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 3 | 8 | 6 | 4.34e-19 | 0 | 2.78e-17 | 2.78e-17 | 0 | 5.55e-17 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 4 | 1 | 17 | 0.0153 | 0.00215 | 0.00206 | 9e-06 | 0.00206 | 4.75e-07 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 4 | 2 | 17 | 0.0177 | 0.00634 | 0.00657 | 0.000248 | 0.00673 | 2.39e-05 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 4 | 3 | 12 | 2.17e-19 | 0 | 5.72e-17 | 5.72e-17 | 0 | 1.14e-16 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 4 | 4 | 19 | 0.00927 | 0.00268 | 0.00232 | 7.92e-05 | 0.00225 | 1.3e-05 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 4 | 5 | 19 | 0.0308 | 0.000748 | 0.000524 | 0.000312 | 0.000362 | 2.31e-05 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 4 | 6 | 15 | 0.0285 | 0.00914 | 0.00878 | 5.2e-05 | 0.00876 | 3.28e-06 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 4 | 7 | 7 | 2.78e-17 | 3.47e-18 | 3.47e-18 | 0 | 3.47e-18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 4 | 8 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 5 | 1 | 19 | 0.0158 | 0.00142 | 0.00161 | 0.000157 | 0.00164 | 1.01e-05 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 5 | 2 | 16 | 0.0205 | 0.00517 | 0.0065 | 4.89e-05 | 0.00653 | 5.13e-06 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 5 | 3 | 12 | 4.61e-19 | 0 | 7.43e-18 | 2.71e-20 | 4.88e-19 | 6.97e-18 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 5 | 4 | 7 | 0.000709 | 0.000466 | 0.000459 | 6.04e-05 | 0.000399 | 4.41e-07 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 5 | 5 | 16 | 5.41e-17 | 6.94e-18 | 0 | 6.94e-18 | 6.94e-18 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 5 | 6 | 16 | 0.0353 | 0.00755 | 0.00723 | 0.00023 | 0.00712 | 1.75e-05 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 5 | 7 | 10 | 6.94e-18 | 1.47e-17 | 7.03e-17 | 8.76e-17 | 1.57e-16 | 8.67e-19 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 5 | 8 | 8 | 0.0191 | 0.0171 | 0.00932 | 2.01e-05 | 0.0093 | 1.53e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 6 | 1 | 19 | 0.0245 | 0.000849 | 0.000875 | 1.29e-05 | 0.000868 | 2.65e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 6 | 2 | 17 | 0.038 | 0.00323 | 0.00288 | 0.000224 | 0.00299 | 6.95e-06 | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 6 | 3 | 17 | 0 | 0 | 5.72e-17 | 5.72e-17 | 0 | 1.14e-16 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 6 | 4 | 13 | 0.00275 | 0.00146 | 0.00152 | 6.28e-06 | 0.00153 | 3.36e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 6 | 5 | 15 | 0.0189 | 0.00881 | 0.00967 | 3.45e-05 | 0.0097 | 3.96e-06 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 6 | 6 | 16 | 3.7e-17 | 6.94e-17 | 6.94e-17 | 0 | 0 | 6.94e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 6 | 7 | 5 | 0.00803 | 0.00113 | 0.00122 | 4.34e-05 | 0.00117 | 1.34e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 6 | 8 | 14 | 0 | 0 | 5.2e-18 | 5.2e-18 | 0 | 1.04e-17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 7 | 1 | 19 | 2.89e-17 | 1.39e-17 | 0 | 1.39e-17 | 1.39e-17 | 2.78e-17 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 7 | 2 | 17 | 3.68e-17 | 0 | 1.39e-17 | 1.39e-17 | 1.39e-17 | 1.39e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 7 | 3 | 11 | 0.00226 | 0.000502 | 0.000301 | 2.27e-06 | 0.000299 | 1.19e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 7 | 4 | 13 | 0.00226 | 0.00106 | 0.000852 | 1.44e-05 | 0.000861 | 2.41e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 7 | 5 | 17 | 1.9e-17 | 0 | 3.47e-18 | 3.47e-18 | 0 | 6.94e-18 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 7 | 6 | 17 | 4.58e-17 | 8.33e-17 | 6.94e-17 | 1.39e-17 | 6.94e-17 | 4.16e-17 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 7 | 7 | 19 | 0.012 | 0.00227 | 0.00229 | 3.47e-18 | 0.00229 | 5.9e-17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 7 | 8 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 8 | 1 | 12 | 0.0133 | 0.00197 | 0.00186 | 8.92e-05 | 0.00183 | 1.15e-05 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 8 | 2 | 17 | 0.016 | 0.00333 | 0.00318 | 8.58e-05 | 0.00309 | 5.38e-06 | 1 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 8 | 3 | 19 | 0.00632 | 0.000278 | 0.000212 | 3.67e-05 | 0.000176 | 1.28e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 8 | 4 | 13 | 0.0031 | 0.00117 | 0.00108 | 2.86e-05 | 0.00111 | 4.3e-06 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 8 | 5 | 17 | 0.0134 | 0.00791 | 0.00739 | 0.000236 | 0.00726 | 1.81e-05 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 8 | 6 | 16 | 4.38e-17 | 0 | 2.08e-17 | 5.55e-17 | 2.78e-17 | 7.63e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 8 | 7 | 12 | 0 | 0 | 9.76e-19 | 9.76e-19 | 0 | 1.95e-18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 8 | 8 | 16 | 0.00201 | 0.000149 | 0.000114 | 7.29e-07 | 0.000114 | 8.29e-08 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 1 | 1 | 14 | 0.034 | 0.00449 | 0.00467 | 5e-05 | 0.00472 | 7.3e-06 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 1 | 2 | 16 | 0.0389 | 0.0109 | 0.0102 | 0.000206 | 0.00999 | 1.19e-05 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 1 | 3 | 19 | 0.0105 | 0.000914 | 0.000939 | 3.48e-06 | 0.000943 | 8.4e-08 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 1 | 4 | 7 | 0 | 0 | 1.39e-17 | 1.39e-17 | 0 | 2.78e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 1 | 5 | 11 | 0.0242 | 0.00344 | 0.00354 | 1.72e-05 | 0.00354 | 3.82e-06 | 1 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 1 | 6 | 17 | 0.0136 | 0.00633 | 0.00598 | 2.35e-05 | 0.00598 | 3.08e-06 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 1 | 7 | 19 | 0.00911 | 0.000166 | 0.000197 | 8.25e-05 | 0.000276 | 9.95e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 1 | 8 | 9 | 0.0226 | 0.0206 | 0.0205 | 7.52e-05 | 0.0205 | 3.34e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 2 | 1 | 18 | 8.02e-17 | 3.47e-18 | 0 | 3.47e-18 | 0 | 3.47e-18 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 2 | 2 | 15 | 7.88e-17 | 1.39e-17 | 3.47e-17 | 2.08e-17 | 0 | 5.55e-17 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 2 | 3 | 19 | 0.0012 | 0.000106 | 0.000107 | 1.43e-06 | 0.000109 | 1.83e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 2 | 4 | 8 | 0.000885 | 0.000378 | 0.000502 | 0.000262 | 0.000764 | 2.43e-06 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 2 | 5 | 18 | 0.0201 | 0.000578 | 0.000494 | 2.35e-06 | 0.000495 | 3.1e-07 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 2 | 6 | 16 | 0.0136 | 0.00324 | 0.00314 | 1.25e-05 | 0.00313 | 2.15e-06 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 2 | 7 | 19 | 0.007 | 0.00339 | 0.00338 | 2.1e-07 | 0.00338 | 1.59e-08 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 2 | 8 | 8 | 8.67e-19 | 2.6e-18 | 5.81e-17 | 5.64e-17 | 1.73e-18 | 1.11e-16 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 3 | 1 | 15 | 0.0141 | 0.000618 | 0.000595 | 5.53e-06 | 0.000597 | 5.63e-07 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 3 | 2 | 16 | 0.0308 | 0.0011 | 0.000765 | 3.09e-05 | 0.000767 | 2.53e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 3 | 3 | 6 | 0.0194 | 0.00304 | 0.00293 | 0.000133 | 0.00305 | 1.68e-05 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 3 | 4 | 7 | 0.0293 | 0.0379 | 0.0382 | 0.000168 | 0.0381 | 3.11e-05 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 3 | 5 | 16 | 0.0309 | 0.0182 | 0.0168 | 7.02e-05 | 0.0169 | 4.81e-06 | 0 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 3 | 6 | 15 | 0.0206 | 0.0047 | 0.00483 | 7.56e-05 | 0.00481 | 4.73e-06 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 3 | 7 | 18 | 0.0105 | 2.22e-05 | 2.55e-05 | 4.64e-07 | 2.5e-05 | 6.41e-08 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 3 | 8 | 9 | 0 | 0 | 3.69e-18 | 3.69e-18 | 0 | 7.37e-18 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 4 | 1 | 15 | 0.0104 | 0.00146 | 0.00138 | 2.2e-06 | 0.00138 | 1.28e-08 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 4 | 2 | 16 | 0.0344 | 0.00758 | 0.0108 | 1.21e-05 | 0.0108 | 5.22e-05 | 3 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 4 | 3 | 19 | 0.00346 | 8.68e-05 | 8.97e-05 | 3.47e-08 | 8.97e-05 | 6.12e-09 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 4 | 4 | 14 | 0.0195 | 0.0086 | 0.00874 | 1.5e-05 | 0.00876 | 3.7e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 4 | 5 | 12 | 0.0216 | 0.00356 | 0.0036 | 4.89e-05 | 0.00361 | 9.66e-06 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 4 | 6 | 16 | 0.0347 | 0.00477 | 0.00914 | 0.000213 | 0.00934 | 0.00016 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 4 | 7 | 19 | 0 | 0 | 2.6e-18 | 2.6e-18 | 0 | 5.2e-18 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 4 | 8 | 10 | 0.00498 | 0.00192 | 0.00201 | 1.62e-05 | 0.00199 | 1.74e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 5 | 1 | 19 | 4.11e-17 | 1.39e-17 | 1.39e-17 | 0 | 1.39e-17 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 5 | 2 | 16 | 0.0478 | 0.00682 | 0.00594 | 0.000309 | 0.00623 | 1.73e-05 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 5 | 3 | 19 | 0.0112 | 0.00353 | 0.00368 | 0.00022 | 0.0039 | 1.69e-05 | 1 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 5 | 4 | 9 | 1.39e-17 | 0 | 1.39e-17 | 1.39e-17 | 0 | 2.78e-17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 5 | 5 | 19 | 0.0115 | 0.00178 | 0.00176 | 2.54e-06 | 0.00176 | 1.14e-07 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 5 | 6 | 15 | 0.0506 | 0.00285 | 0.0031 | 5.3e-05 | 0.00311 | 4.51e-06 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 5 | 7 | 19 | 0.000163 | 1.33e-05 | 1.37e-05 | 8.38e-09 | 1.38e-05 | 6.88e-10 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 5 | 8 | 13 | 0.0163 | 0.0011 | 0.00109 | 2.55e-05 | 0.00107 | 4.54e-07 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 6 | 1 | 18 | 1.28e-16 | 0 | 0 | 0 | 1.39e-17 | 1.39e-17 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 6 | 2 | 14 | 0.0241 | 0.00744 | 0.00752 | 0.000129 | 0.00767 | 1.77e-05 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 6 | 3 | 6 | 0.0105 | 0.00785 | 0.0094 | 3.2e-06 | 0.00941 | 5.5e-07 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 6 | 4 | 8 | 0.00313 | 0.00195 | 0.00204 | 4.38e-05 | 0.00207 | 1.28e-06 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 6 | 5 | 16 | 4.86e-17 | 6.94e-18 | 5.55e-17 | 6.25e-17 | 0 | 1.18e-16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 6 | 6 | 18 | 6.47e-17 | 0 | 6.94e-17 | 6.94e-17 | 1.39e-17 | 1.25e-16 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 6 | 7 | 19 | 0.00298 | 0.000297 | 0.000394 | 2.17e-06 | 0.000396 | 4.24e-07 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 6 | 8 | 6 | 0.000334 | 1.96e-05 | 2.48e-05 | 2.02e-05 | 4.48e-05 | 1.03e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 7 | 1 | 16 | 3.2e-17 | 9.71e-17 | 6.94e-17 | 2.78e-17 | 6.94e-17 | 2.78e-17 | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 7 | 2 | 16 | 0.0406 | 0.00619 | 0.00569 | 8.39e-06 | 0.0057 | 4.43e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 7 | 3 | 19 | 0.00697 | 0.000995 | 0.00101 | 8.83e-06 | 0.00102 | 3.91e-07 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 7 | 4 | 13 | 0.00594 | 0.00177 | 0.00177 | 0.000103 | 0.00179 | 1.3e-05 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 7 | 5 | 19 | 0.0238 | 0.00231 | 0.00228 | 8.2e-05 | 0.00222 | 1.26e-05 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 7 | 6 | 17 | 4.64e-17 | 1.39e-17 | 1.39e-17 | 0 | 0 | 1.39e-17 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 7 | 7 | 7 | 2.17e-19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 7 | 8 | 14 | 0.0127 | 0.00154 | 0.00137 | 5.16e-05 | 0.00135 | 3.26e-06 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 8 | 1 | 8 | 5.3e-17 | 7.05e-18 | 6.94e-18 | 1.08e-19 | 6.94e-18 | 1.08e-19 | 0 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 8 | 2 | 15 | 0.0272 | 0.00584 | 0.00599 | 4.3e-05 | 0.00599 | 4.45e-06 | 0 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 8 | 3 | 6 | 0.00439 | 0.000226 | 0.000221 | 1.45e-05 | 0.00021 | 1.73e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 8 | 4 | 11 | 0.00625 | 0.0046 | 0.00475 | 2.31e-05 | 0.00473 | 2.48e-06 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 8 | 5 | 14 | 0.0325 | 0.00449 | 0.00457 | 2.22e-05 | 0.00456 | 1.95e-06 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 8 | 6 | 15 | 0.0372 | 0.0075 | 0.00797 | 0.000229 | 0.0079 | 3.77e-05 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 8 | 7 | 17 | 0 | 0 | 4.34e-18 | 4.34e-18 | 0 | 8.67e-18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 8 | 8 | 6 | 0.0127 | 0.00919 | 0.014 | 6.79e-05 | 0.014 | 7.96e-06 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |

</details>

<details>
<summary>6. 배선별 성과 분포</summary>

8개 배선에서 주 경로와 각 대조의 전체 동시 적중 수 차이다. 한 배선당 160회이며 한 이력에서 나온 20회를 독립 표본으로 세지 않는다.

| 평가 | 배선 | 단일 직접 | 112칸 | 단계 전수 | 472 C | 어댑터 |
|---|---|---|---|---|---|---|
| A1 | 1 | 0 | 2 | 2 | -1 | 5 |
| A1 | 2 | 2 | 0 | 0 | 0 | 2 |
| A1 | 3 | 1 | 0 | 1 | 0 | 2 |
| A1 | 4 | 6 | 0 | 1 | 0 | 3 |
| A1 | 5 | 1 | 0 | 0 | 0 | -1 |
| A1 | 6 | 1 | -1 | 1 | 0 | -2 |
| A1 | 7 | 1 | 3 | 4 | 0 | -3 |
| A1 | 8 | -1 | -1 | -1 | -1 | 2 |
| A2 | 1 | 0 | 0 | 1 | 0 | -1 |
| A2 | 2 | 0 | 1 | -1 | 0 | 0 |
| A2 | 3 | 5 | 2 | 3 | 0 | 9 |
| A2 | 4 | -1 | 2 | 2 | 0 | 3 |
| A2 | 5 | -1 | 0 | 1 | 0 | 2 |
| A2 | 6 | -1 | -1 | -2 | 0 | -4 |
| A2 | 7 | 0 | -1 | 0 | 0 | -2 |
| A2 | 8 | -1 | 1 | -1 | 0 | 2 |
| B1 | 1 | 0 | 0 | 1 | 0 | 3 |
| B1 | 2 | 0 | -1 | -1 | 0 | 0 |
| B1 | 3 | 3 | 1 | 4 | 0 | 4 |
| B1 | 4 | 2 | 1 | 2 | 0 | 3 |
| B1 | 5 | -2 | -2 | -4 | 0 | -6 |
| B1 | 6 | -1 | 0 | -1 | 0 | 2 |
| B1 | 7 | 1 | 1 | 2 | 1 | 2 |
| B1 | 8 | 0 | 0 | -1 | 0 | 1 |
| B2 | 1 | -1 | 1 | 0 | 1 | 6 |
| B2 | 2 | 0 | 2 | 1 | 0 | 3 |
| B2 | 3 | -2 | -1 | -3 | -2 | 3 |
| B2 | 4 | 1 | -3 | -3 | 1 | 0 |
| B2 | 5 | 0 | -1 | -1 | 0 | 4 |
| B2 | 6 | -2 | -4 | -4 | 0 | -5 |
| B2 | 7 | -1 | 1 | 0 | 0 | 1 |
| B2 | 8 | -1 | 0 | -1 | 0 | -4 |
| C1 | 1 | -1 | 0 | 0 | 0 | 1 |
| C1 | 2 | -1 | 0 | -1 | 0 | -7 |
| C1 | 3 | 1 | 1 | 1 | 0 | 9 |
| C1 | 4 | 0 | 1 | -1 | 0 | -1 |
| C1 | 5 | -1 | 0 | -1 | 0 | -2 |
| C1 | 6 | -1 | -1 | 0 | -1 | 1 |
| C1 | 7 | 1 | 0 | 3 | 0 | 4 |
| C1 | 8 | -1 | 0 | 0 | 0 | -1 |
| C2 | 1 | -2 | 0 | -2 | -1 | 2 |
| C2 | 2 | 0 | 1 | 1 | 0 | -3 |
| C2 | 3 | 0 | -1 | -2 | 0 | -1 |
| C2 | 4 | -4 | 1 | -3 | 1 | -2 |
| C2 | 5 | 1 | 0 | 1 | 0 | 2 |
| C2 | 6 | -1 | 0 | -1 | 0 | -1 |
| C2 | 7 | 1 | -1 | -1 | 0 | -1 |
| C2 | 8 | 0 | -1 | 0 | -1 | 1 |

추가 분석에서는 같은 회차의 후속 평가에 포함된 앞선 후보도 확인했다. 각 후보를 그 평가의 훈련 배선에서 처음부터 다시 학습했다. 차이는 해당 후보가 기준보다 더 맞힌 수다. H와 별도 출력, 첫 쓰기 생략과 첫 점수 단독도 해당 후보와 같은 실험의 대조다. 생략 최소는 H와 별도 출력 각각을 대상으로 배선을 하나씩 뺐을 때 동시 적중 차이의 최솟값이다.

| 평가 | 후보 | 적중 | V 대비 | H 대비 | 별도 출력 대비 | 첫 쓰기 생략 대비 | 점수 단독 적합 대비 | 첫 반전 대비 | 483 B 대비 | 단일 직접 대비 | 112칸 대비 | 단계 전수 대비 | 어댑터 대비 | H 생략 최소 | 별도 출력 생략 최소 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | A | 880 | -2 | -1 | -1 | 0 | 0 | 0 | -2 | 11 | 3 | 8 | 8 | -1 | -1 |
| A2 | A | 901 | 0 | 0 | -1 | 0 | 1 | 0 | 2 | 1 | 4 | 3 | 9 | 0 | -1 |
| B1 | A | 891 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 0 | 2 | 9 | 0 | 0 |
| B1 | B | 891 | 1 | 0 | 0 | 0 | 0 | -1 | 1 | 3 | 0 | 2 | 9 | 0 | -1 |
| B2 | A | 868 | 0 | 2 | 1 | 0 | 0 | 0 | 0 | -6 | -5 | -11 | 8 | 1 | 0 |
| B2 | B | 868 | 0 | 3 | 1 | 1 | -1 | 0 | 0 | -6 | -5 | -11 | 8 | 2 | 0 |
| C1 | A | 859 | -2 | -2 | -3 | 0 | -1 | 0 | 0 | -4 | 0 | 0 | 3 | -2 | -3 |
| C1 | B | 859 | -2 | -2 | -3 | -1 | -1 | -1 | 0 | -4 | 0 | 0 | 3 | -2 | -3 |
| C1 | C | 860 | -1 | 0 | -2 | 0 | -1 | 0 | 1 | -3 | 1 | 1 | 4 | 0 | -2 |
| C2 | A | 870 | -1 | -1 | -3 | 0 | 0 | 0 | 0 | -5 | -1 | -7 | -3 | -1 | -3 |
| C2 | B | 870 | -1 | 0 | -3 | -1 | -1 | -1 | 0 | -5 | -1 | -7 | -3 | -1 | -3 |
| C2 | C | 870 | -1 | 0 | -3 | -1 | -2 | -2 | 0 | -5 | -1 | -7 | -3 | -1 | -3 |

</details>

<details>
<summary>7. 확인이 이후 관측과 어긋날 때</summary>

T+2부터 확인 사용 V와 확인 생략 N의 누적 관측 로그 우도비로 나눈다. 양수이면 V가 실제 후속 관측을 더 잘 예측했고 음수이면 N이 더 잘 예측했다. 동률은 절댓값이 10⁻¹⁰ 이하인 경우다. N에서 V로 바꿨을 때 고침과 잃음, Brier 이득을 표시한다.

| 평가 | 조건 | 판독 | 고침 | 잃음 | 순고침 | 평균 Brier 이득 |
|---|---|---|---|---|---|---|
| A1 | 양수 | 204 | 4 | 0 | 4 | 0.0113 |
| A1 | 음수 | 211 | 4 | 0 | 4 | 0.0108 |
| A1 | 전체 | 415 | 8 | 0 | 8 | 0.011 |
| A2 | 양수 | 277 | 1 | 0 | 1 | 0.00339 |
| A2 | 음수 | 130 | 1 | 2 | -1 | 0.00994 |
| A2 | 전체 | 407 | 2 | 2 | 0 | 0.00548 |
| B1 | 양수 | 215 | 0 | 1 | -1 | 0.00911 |
| B1 | 음수 | 155 | 5 | 1 | 4 | 0.043 |
| B1 | 전체 | 370 | 5 | 2 | 3 | 0.0233 |
| B2 | 양수 | 265 | 2 | 1 | 1 | 0.00509 |
| B2 | 음수 | 184 | 3 | 3 | 0 | 0.0218 |
| B2 | 전체 | 449 | 5 | 4 | 1 | 0.0119 |
| C1 | 양수 | 310 | 2 | 1 | 1 | 0.00663 |
| C1 | 음수 | 142 | 2 | 2 | 0 | 0.00987 |
| C1 | 전체 | 452 | 4 | 3 | 1 | 0.00765 |
| C2 | 양수 | 266 | 6 | 1 | 5 | 0.016 |
| C2 | 음수 | 175 | 6 | 2 | 4 | 0.0281 |
| C2 | 전체 | 441 | 12 | 3 | 9 | 0.0208 |

</details>

<details>
<summary>8. 대조 중 한 곳 이상과 답이 달랐던 사례</summary>

배선·이력·T·판독은 1부터 센다. 손상은 틀린 과거 근거 수이고, 답 0~3은 두 항목을 순서대로 두 자리 이진수로 읽은 값이다. N은 확인 우도를 제외한다. 세 출력 대조는 주 경로 점수, V에서 누적, V에서 누적해 별도 적합 순이다.

| 평가 | 배선 | 이력 | T | 판독 | 손상 | 정답 | P | V | N | 출력 1 | 출력 2 | 출력 3 | J | 첫 쓰기 생략 | 첫 쓰기 반전 | 단일 직접 | 어댑터 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 1 | 1 | 16 | 16 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A1 | 1 | 1 | 16 | 20 | 0 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| A1 | 1 | 3 | 7 | 10 | 1 | 3 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 1 | 3 | 7 | 20 | 1 | 2 | 3 | 2 | 3 | 2 | 2 | 2 | 3 | 3 | 3 | 2 | 2 |
| A1 | 1 | 4 | 6 | 15 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A1 | 1 | 6 | 15 | 15 | 0 | 3 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A1 | 1 | 7 | 8 | 2 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 0 |
| A1 | 1 | 7 | 8 | 8 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| A1 | 1 | 7 | 8 | 19 | 0 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 2 |
| A1 | 1 | 8 | 9 | 16 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| A1 | 1 | 8 | 9 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| A1 | 2 | 1 | 16 | 16 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| A1 | 2 | 3 | 7 | 1 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A1 | 2 | 3 | 7 | 8 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| A1 | 2 | 3 | 7 | 9 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 3 |
| A1 | 2 | 4 | 11 | 6 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 2 | 4 | 11 | 15 | 0 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 3 |
| A1 | 2 | 5 | 16 | 7 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 3 |
| A1 | 2 | 5 | 16 | 9 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| A1 | 2 | 5 | 16 | 12 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A1 | 2 | 5 | 16 | 13 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| A1 | 2 | 5 | 16 | 18 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| A1 | 2 | 6 | 16 | 16 | 0 | 2 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 2 | 7 | 10 | 1 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A1 | 2 | 7 | 10 | 13 | 0 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A1 | 2 | 8 | 9 | 7 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A1 | 3 | 1 | 16 | 2 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 3 | 1 | 16 | 7 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| A1 | 3 | 1 | 16 | 9 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| A1 | 3 | 1 | 16 | 18 | 4 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| A1 | 3 | 4 | 10 | 1 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 3 | 4 | 10 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| A1 | 3 | 5 | 16 | 17 | 1 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | 3 | 5 | 16 | 19 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 3 | 7 | 16 | 1 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A1 | 3 | 7 | 16 | 3 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A1 | 3 | 8 | 6 | 4 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A1 | 3 | 8 | 6 | 6 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A1 | 3 | 8 | 6 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 3 | 8 | 6 | 17 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 4 | 1 | 16 | 5 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| A1 | 4 | 1 | 16 | 8 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 3 |
| A1 | 4 | 3 | 13 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A1 | 4 | 3 | 13 | 15 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A1 | 4 | 3 | 13 | 20 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 1 |
| A1 | 4 | 4 | 9 | 3 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 4 | 4 | 9 | 6 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| A1 | 4 | 4 | 9 | 18 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| A1 | 4 | 5 | 14 | 5 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 4 | 5 | 14 | 14 | 1 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| A1 | 4 | 5 | 14 | 17 | 1 | 1 | 3 | 3 | 2 | 3 | 0 | 3 | 0 | 3 | 3 | 3 | 1 |
| A1 | 4 | 7 | 16 | 14 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| A1 | 4 | 8 | 6 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 4 | 8 | 6 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| A1 | 4 | 8 | 6 | 15 | 0 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A1 | 4 | 8 | 6 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A1 | 4 | 8 | 6 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A1 | 5 | 1 | 13 | 2 | 1 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| A1 | 5 | 1 | 13 | 5 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 5 | 1 | 13 | 13 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 5 | 5 | 16 | 18 | 4 | 3 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 5 | 7 | 14 | 14 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A1 | 5 | 7 | 14 | 19 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| A1 | 5 | 8 | 6 | 5 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| A1 | 5 | 8 | 6 | 6 | 1 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 5 | 8 | 6 | 8 | 1 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A1 | 5 | 8 | 6 | 9 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 6 | 1 | 15 | 6 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| A1 | 6 | 1 | 15 | 11 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| A1 | 6 | 1 | 15 | 12 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A1 | 6 | 1 | 15 | 19 | 4 | 3 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 6 | 3 | 11 | 12 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 3 |
| A1 | 6 | 4 | 12 | 18 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 6 | 4 | 12 | 19 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A1 | 6 | 5 | 16 | 3 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| A1 | 6 | 5 | 16 | 10 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 |
| A1 | 6 | 7 | 5 | 6 | 0 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A1 | 6 | 7 | 5 | 11 | 0 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A1 | 6 | 7 | 5 | 16 | 0 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A1 | 7 | 1 | 16 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| A1 | 7 | 1 | 16 | 8 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| A1 | 7 | 1 | 16 | 16 | 0 | 1 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| A1 | 7 | 1 | 16 | 20 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| A1 | 7 | 3 | 11 | 2 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A1 | 7 | 3 | 11 | 3 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| A1 | 7 | 3 | 11 | 11 | 4 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A1 | 7 | 7 | 7 | 2 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A1 | 7 | 7 | 7 | 7 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A1 | 7 | 7 | 7 | 9 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| A1 | 7 | 7 | 7 | 18 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| A1 | 7 | 8 | 6 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A1 | 8 | 3 | 17 | 20 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A1 | 8 | 4 | 6 | 10 | 1 | 3 | 1 | 3 | 3 | 1 | 1 | 1 | 3 | 1 | 1 | 3 | 3 |
| A1 | 8 | 5 | 16 | 12 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 3 |
| A1 | 8 | 5 | 16 | 16 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| A1 | 8 | 6 | 16 | 16 | 1 | 3 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A1 | 8 | 7 | 11 | 1 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A1 | 8 | 8 | 10 | 6 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A1 | 8 | 8 | 10 | 13 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A2 | 1 | 1 | 12 | 5 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 1 | 1 | 12 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| A2 | 1 | 1 | 12 | 12 | 0 | 0 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 1 | 2 | 16 | 16 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 0 |
| A2 | 1 | 3 | 16 | 12 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 1 | 4 | 9 | 1 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 1 | 4 | 9 | 4 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A2 | 1 | 4 | 9 | 5 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 1 | 4 | 9 | 14 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A2 | 1 | 5 | 16 | 18 | 4 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 2 |
| A2 | 1 | 7 | 4 | 20 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| A2 | 2 | 1 | 13 | 9 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 0 |
| A2 | 2 | 1 | 13 | 13 | 0 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 2 | 1 | 13 | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| A2 | 2 | 1 | 13 | 18 | 0 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| A2 | 2 | 4 | 6 | 5 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A2 | 2 | 5 | 14 | 8 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| A2 | 2 | 5 | 14 | 14 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 2 | 7 | 6 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A2 | 2 | 7 | 6 | 9 | 0 | 0 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 2 | 7 | 6 | 19 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 2 | 8 | 16 | 16 | 4 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 3 | 1 | 16 | 10 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 0 |
| A2 | 3 | 1 | 16 | 15 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| A2 | 3 | 1 | 16 | 16 | 0 | 1 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 3 | 1 | 16 | 17 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 2 |
| A2 | 3 | 3 | 6 | 6 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 3 | 4 | 6 | 3 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 3 | 4 | 6 | 17 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A2 | 3 | 4 | 6 | 20 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 3 | 5 | 12 | 5 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| A2 | 3 | 5 | 12 | 19 | 0 | 1 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| A2 | 3 | 6 | 16 | 16 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 3 | 7 | 16 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 3 | 7 | 16 | 5 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A2 | 3 | 7 | 16 | 7 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A2 | 3 | 8 | 10 | 10 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| A2 | 3 | 8 | 10 | 12 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 3 | 8 | 10 | 13 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| A2 | 3 | 8 | 10 | 14 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| A2 | 4 | 1 | 16 | 4 | 1 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| A2 | 4 | 1 | 16 | 19 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 4 | 3 | 16 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 4 | 3 | 16 | 12 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 4 | 3 | 16 | 16 | 1 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| A2 | 4 | 4 | 11 | 4 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 4 | 4 | 11 | 7 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 4 | 4 | 11 | 15 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 4 | 5 | 16 | 16 | 4 | 3 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 4 | 7 | 17 | 2 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 4 | 7 | 17 | 8 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A2 | 4 | 7 | 17 | 20 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| A2 | 4 | 8 | 7 | 10 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 4 | 8 | 7 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A2 | 4 | 8 | 7 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A2 | 5 | 1 | 12 | 7 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 5 | 1 | 12 | 8 | 1 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 5 | 1 | 12 | 15 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 5 | 3 | 9 | 1 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 5 | 3 | 9 | 10 | 0 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A2 | 5 | 3 | 9 | 17 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| A2 | 5 | 4 | 13 | 1 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| A2 | 5 | 4 | 13 | 14 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A2 | 5 | 4 | 13 | 16 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 5 | 5 | 16 | 9 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 5 | 5 | 16 | 11 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A2 | 5 | 7 | 5 | 16 | 1 | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 3 | 0 | 0 |
| A2 | 5 | 7 | 5 | 17 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 0 | 0 |
| A2 | 6 | 1 | 12 | 3 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| A2 | 6 | 1 | 12 | 10 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A2 | 6 | 3 | 16 | 1 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 6 | 3 | 16 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 6 | 3 | 16 | 4 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A2 | 6 | 3 | 16 | 16 | 0 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 6 | 4 | 17 | 4 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 6 | 4 | 17 | 6 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| A2 | 6 | 4 | 17 | 10 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A2 | 6 | 4 | 17 | 11 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| A2 | 6 | 4 | 17 | 12 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 6 | 5 | 16 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 6 | 7 | 17 | 20 | 4 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| A2 | 6 | 8 | 5 | 4 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 6 | 8 | 5 | 7 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 6 | 8 | 5 | 9 | 1 | 0 | 2 | 2 | 1 | 1 | 1 | 1 | 2 | 2 | 2 | 2 | 0 |
| A2 | 7 | 1 | 16 | 13 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A2 | 7 | 1 | 16 | 16 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| A2 | 7 | 3 | 12 | 2 | 1 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 7 | 4 | 5 | 5 | 0 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| A2 | 7 | 5 | 12 | 11 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 7 | 7 | 5 | 1 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 7 | 7 | 5 | 9 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 7 | 8 | 7 | 10 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 7 | 8 | 7 | 15 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| A2 | 7 | 8 | 7 | 18 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 8 | 1 | 10 | 10 | 0 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 8 | 1 | 10 | 17 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| A2 | 8 | 3 | 13 | 3 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| A2 | 8 | 3 | 13 | 11 | 4 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 8 | 4 | 9 | 14 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 8 | 4 | 9 | 17 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| A2 | 8 | 5 | 14 | 14 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| A2 | 8 | 5 | 14 | 17 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 2 |
| A2 | 8 | 7 | 17 | 1 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 8 | 7 | 17 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 8 | 8 | 6 | 1 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| A2 | 8 | 8 | 6 | 7 | 4 | 2 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 1 | 1 | 16 | 9 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 1 | 1 | 16 | 13 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| B1 | 1 | 1 | 16 | 16 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 1 | 1 | 16 | 18 | 0 | 0 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 1 | 3 | 5 | 5 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 1 | 4 | 7 | 7 | 0 | 0 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 1 | 5 | 16 | 4 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 3 |
| B1 | 1 | 5 | 16 | 14 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 2 |
| B1 | 1 | 6 | 16 | 16 | 1 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 1 | 8 | 8 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B1 | 2 | 1 | 16 | 13 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 2 | 1 | 16 | 18 | 1 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B1 | 2 | 3 | 9 | 19 | 0 | 3 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 2 | 4 | 11 | 12 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 2 | 4 | 11 | 13 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 2 | 5 | 16 | 6 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B1 | 2 | 5 | 16 | 7 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 3 |
| B1 | 2 | 5 | 16 | 11 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 2 | 5 | 16 | 12 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 2 | 6 | 15 | 15 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 3 | 1 | 16 | 2 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 3 | 1 | 16 | 6 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 2 |
| B1 | 3 | 1 | 16 | 7 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 3 | 1 | 16 | 8 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 3 | 1 | 16 | 14 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 3 | 1 | 16 | 20 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 3 | 4 | 8 | 2 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B1 | 3 | 5 | 16 | 2 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B1 | 3 | 7 | 17 | 13 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 3 | 8 | 14 | 18 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B1 | 4 | 1 | 16 | 6 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B1 | 4 | 1 | 16 | 7 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 4 | 1 | 16 | 8 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 4 | 1 | 16 | 11 | 4 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B1 | 4 | 3 | 5 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 4 | 3 | 5 | 7 | 1 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 4 | 3 | 5 | 13 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| B1 | 4 | 4 | 4 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 4 | 4 | 4 | 10 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 4 | 4 | 4 | 12 | 1 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 4 | 4 | 4 | 14 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 4 | 5 | 16 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| B1 | 4 | 5 | 16 | 4 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 4 | 5 | 16 | 16 | 1 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 3 |
| B1 | 4 | 8 | 4 | 2 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 4 | 8 | 4 | 4 | 0 | 3 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B1 | 4 | 8 | 4 | 7 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| B1 | 5 | 1 | 16 | 7 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 2 |
| B1 | 5 | 1 | 16 | 14 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 1 |
| B1 | 5 | 1 | 16 | 16 | 0 | 3 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 5 | 1 | 16 | 17 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 5 | 1 | 16 | 19 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 1 |
| B1 | 5 | 3 | 16 | 7 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B1 | 5 | 3 | 16 | 9 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B1 | 5 | 5 | 16 | 1 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 5 | 5 | 16 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 5 | 5 | 16 | 17 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 5 | 7 | 17 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 6 | 1 | 15 | 5 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 6 | 1 | 15 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 6 | 1 | 15 | 15 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 6 | 3 | 17 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 6 | 3 | 17 | 7 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B1 | 6 | 4 | 9 | 10 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 6 | 5 | 13 | 7 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 6 | 5 | 13 | 13 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 0 |
| B1 | 6 | 5 | 13 | 20 | 1 | 2 | 1 | 3 | 3 | 3 | 3 | 3 | 2 | 1 | 2 | 2 | 2 |
| B1 | 6 | 7 | 16 | 2 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B1 | 6 | 7 | 16 | 7 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| B1 | 6 | 8 | 6 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B1 | 6 | 8 | 6 | 9 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B1 | 7 | 1 | 16 | 5 | 1 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 1 |
| B1 | 7 | 1 | 16 | 16 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 7 | 1 | 16 | 18 | 1 | 3 | 3 | 2 | 3 | 3 | 3 | 2 | 2 | 3 | 3 | 2 | 2 |
| B1 | 7 | 2 | 16 | 16 | 1 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B1 | 7 | 3 | 14 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B1 | 7 | 4 | 7 | 12 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| B1 | 7 | 4 | 7 | 16 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| B1 | 7 | 5 | 16 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 7 | 5 | 16 | 5 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 7 | 5 | 16 | 6 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B1 | 7 | 6 | 15 | 15 | 1 | 1 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B1 | 7 | 7 | 14 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B1 | 8 | 1 | 16 | 3 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 2 |
| B1 | 8 | 1 | 16 | 11 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| B1 | 8 | 1 | 16 | 13 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 8 | 1 | 16 | 16 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B1 | 8 | 1 | 16 | 18 | 0 | 3 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| B1 | 8 | 1 | 16 | 19 | 0 | 2 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| B1 | 8 | 5 | 16 | 2 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B1 | 8 | 5 | 16 | 10 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B1 | 8 | 5 | 16 | 15 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| B1 | 8 | 5 | 16 | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B1 | 8 | 5 | 16 | 18 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 3 | 2 |
| B1 | 8 | 7 | 16 | 3 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B1 | 8 | 7 | 16 | 16 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 3 |
| B1 | 8 | 7 | 16 | 17 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B2 | 1 | 1 | 16 | 5 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B2 | 1 | 1 | 16 | 8 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| B2 | 1 | 1 | 16 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B2 | 1 | 1 | 16 | 12 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 1 | 1 | 16 | 20 | 0 | 1 | 2 | 2 | 2 | 3 | 3 | 3 | 2 | 3 | 3 | 1 | 2 |
| B2 | 1 | 3 | 4 | 4 | 0 | 2 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B2 | 1 | 4 | 12 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| B2 | 1 | 4 | 12 | 12 | 0 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B2 | 1 | 4 | 12 | 15 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| B2 | 1 | 4 | 12 | 16 | 0 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 1 |
| B2 | 1 | 5 | 16 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 1 | 5 | 16 | 3 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B2 | 1 | 5 | 16 | 10 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 2 |
| B2 | 1 | 5 | 16 | 16 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 1 | 5 | 16 | 17 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 3 |
| B2 | 1 | 7 | 5 | 8 | 1 | 0 | 3 | 3 | 3 | 3 | 2 | 2 | 2 | 3 | 3 | 3 | 3 |
| B2 | 1 | 7 | 5 | 16 | 1 | 1 | 1 | 3 | 1 | 3 | 3 | 3 | 1 | 1 | 1 | 3 | 1 |
| B2 | 1 | 8 | 8 | 6 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 2 | 1 | 8 | 1 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 2 | 1 | 8 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 2 | 1 | 8 | 8 | 4 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B2 | 2 | 1 | 8 | 18 | 4 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| B2 | 2 | 3 | 12 | 8 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 2 | 3 | 12 | 9 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 2 | 4 | 10 | 9 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B2 | 2 | 4 | 10 | 10 | 1 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 2 | 5 | 16 | 3 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| B2 | 2 | 5 | 16 | 19 | 1 | 3 | 2 | 2 | 1 | 1 | 1 | 2 | 2 | 2 | 1 | 3 | 2 |
| B2 | 2 | 7 | 8 | 8 | 4 | 2 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 2 | 7 | 8 | 9 | 4 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 2 | 8 | 11 | 9 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 2 | 8 | 11 | 15 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 3 | 1 | 13 | 19 | 4 | 3 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 2 |
| B2 | 3 | 1 | 13 | 20 | 4 | 2 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 3 | 3 | 17 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B2 | 3 | 3 | 17 | 6 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| B2 | 3 | 4 | 6 | 17 | 0 | 3 | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 0 | 0 | 0 | 3 |
| B2 | 3 | 5 | 16 | 1 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 3 | 5 | 16 | 18 | 4 | 0 | 3 | 0 | 0 | 3 | 3 | 3 | 0 | 3 | 3 | 0 | 3 |
| B2 | 3 | 7 | 4 | 5 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 3 | 7 | 4 | 13 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| B2 | 3 | 8 | 9 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 3 | 8 | 9 | 17 | 0 | 2 | 2 | 2 | 3 | 3 | 3 | 3 | 2 | 2 | 2 | 2 | 2 |
| B2 | 4 | 1 | 16 | 17 | 1 | 1 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 4 | 1 | 16 | 20 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 |
| B2 | 4 | 3 | 8 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| B2 | 4 | 4 | 16 | 4 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| B2 | 4 | 4 | 16 | 5 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 4 | 4 | 16 | 11 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 4 | 5 | 13 | 20 | 0 | 2 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 4 | 6 | 16 | 16 | 0 | 0 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 4 | 7 | 8 | 1 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B2 | 4 | 7 | 8 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 0 |
| B2 | 4 | 7 | 8 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| B2 | 4 | 7 | 8 | 10 | 0 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 4 | 7 | 8 | 20 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| B2 | 4 | 8 | 10 | 7 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 4 | 8 | 10 | 9 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 4 | 8 | 10 | 17 | 1 | 2 | 2 | 3 | 3 | 3 | 3 | 2 | 2 | 2 | 2 | 3 | 3 |
| B2 | 4 | 8 | 10 | 20 | 1 | 1 | 0 | 0 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 3 | 3 |
| B2 | 5 | 1 | 16 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 5 | 1 | 16 | 16 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B2 | 5 | 3 | 5 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 5 | 3 | 5 | 10 | 0 | 0 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 5 | 3 | 5 | 11 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 5 | 4 | 8 | 9 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 5 | 4 | 8 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| B2 | 5 | 5 | 8 | 6 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 5 | 5 | 8 | 15 | 4 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 2 |
| B2 | 5 | 7 | 10 | 10 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B2 | 5 | 8 | 6 | 6 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| B2 | 6 | 1 | 13 | 8 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 6 | 1 | 13 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 6 | 1 | 13 | 15 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 6 | 1 | 13 | 18 | 0 | 1 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 6 | 3 | 5 | 1 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 6 | 3 | 5 | 7 | 1 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| B2 | 6 | 4 | 13 | 12 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| B2 | 6 | 4 | 13 | 13 | 4 | 0 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 0 |
| B2 | 6 | 4 | 13 | 14 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 1 |
| B2 | 6 | 4 | 13 | 17 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| B2 | 6 | 5 | 16 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 6 | 5 | 16 | 3 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 6 | 7 | 9 | 9 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 6 | 8 | 9 | 20 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| B2 | 7 | 1 | 8 | 3 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 7 | 1 | 8 | 11 | 0 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 7 | 1 | 8 | 12 | 0 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| B2 | 7 | 1 | 8 | 14 | 0 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| B2 | 7 | 1 | 8 | 19 | 0 | 3 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 |
| B2 | 7 | 4 | 8 | 3 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B2 | 7 | 5 | 16 | 12 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 7 | 5 | 16 | 17 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 |
| B2 | 7 | 7 | 4 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 7 | 8 | 6 | 5 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 7 | 8 | 6 | 9 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B2 | 8 | 1 | 16 | 9 | 1 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 | 2 |
| B2 | 8 | 1 | 16 | 17 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 8 | 1 | 16 | 20 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| B2 | 8 | 4 | 10 | 10 | 4 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| B2 | 8 | 4 | 10 | 14 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 8 | 5 | 14 | 3 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| B2 | 8 | 5 | 14 | 6 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| B2 | 8 | 5 | 14 | 14 | 0 | 2 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 8 | 7 | 14 | 11 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| B2 | 8 | 7 | 14 | 14 | 0 | 2 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| B2 | 8 | 7 | 14 | 15 | 0 | 0 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| B2 | 8 | 8 | 14 | 4 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B2 | 8 | 8 | 14 | 11 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| B2 | 8 | 8 | 14 | 16 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 1 | 1 | 17 | 8 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 1 | 2 | 14 | 14 | 0 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 1 | 3 | 16 | 16 | 0 | 2 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 1 | 3 | 16 | 18 | 0 | 3 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 1 | 3 | 16 | 19 | 0 | 1 | 2 | 2 | 1 | 2 | 1 | 1 | 2 | 2 | 2 | 1 | 2 |
| C1 | 1 | 5 | 9 | 9 | 4 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 1 | 5 | 9 | 11 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| C1 | 1 | 5 | 9 | 13 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 1 | 5 | 9 | 20 | 4 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 1 | 6 | 14 | 14 | 4 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 1 | 7 | 5 | 2 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 1 | 7 | 5 | 8 | 0 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 1 | 8 | 7 | 1 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C1 | 2 | 1 | 16 | 17 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 0 |
| C1 | 2 | 3 | 4 | 6 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 2 | 4 | 4 | 1 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 2 | 4 | 4 | 2 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 2 | 4 | 4 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 2 | 4 | 4 | 11 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 2 | 5 | 8 | 2 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 2 | 5 | 8 | 8 | 1 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| C1 | 2 | 5 | 8 | 12 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| C1 | 2 | 5 | 8 | 17 | 1 | 1 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 3 | 3 | 3 |
| C1 | 2 | 8 | 5 | 4 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C1 | 2 | 8 | 5 | 8 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C1 | 2 | 8 | 5 | 15 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C1 | 3 | 1 | 10 | 10 | 0 | 1 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| C1 | 3 | 1 | 10 | 18 | 0 | 1 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 3 | 3 | 17 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C1 | 3 | 3 | 17 | 5 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| C1 | 3 | 3 | 17 | 12 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| C1 | 3 | 3 | 17 | 17 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 3 | 3 | 17 | 18 | 4 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 3 | 3 | 17 | 19 | 4 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 3 | 5 | 13 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C1 | 3 | 5 | 13 | 13 | 0 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 3 | 5 | 13 | 15 | 0 | 3 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| C1 | 3 | 7 | 6 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 3 | 7 | 6 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 3 | 7 | 6 | 10 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 3 | 8 | 4 | 1 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 3 | 8 | 4 | 2 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 3 | 8 | 4 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 3 | 8 | 4 | 6 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 3 | 8 | 4 | 7 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C1 | 3 | 8 | 4 | 13 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 3 |
| C1 | 4 | 1 | 15 | 6 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 4 | 1 | 15 | 7 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| C1 | 4 | 1 | 15 | 15 | 4 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 4 | 2 | 15 | 15 | 1 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 4 | 3 | 10 | 20 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 1 |
| C1 | 4 | 5 | 17 | 4 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| C1 | 4 | 5 | 17 | 17 | 1 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 4 | 5 | 17 | 18 | 1 | 1 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 4 | 5 | 17 | 20 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| C1 | 4 | 8 | 7 | 2 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C1 | 4 | 8 | 7 | 16 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 5 | 1 | 17 | 17 | 4 | 2 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| C1 | 5 | 3 | 10 | 11 | 0 | 0 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 5 | 4 | 5 | 5 | 0 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C1 | 5 | 5 | 14 | 1 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 5 | 5 | 14 | 6 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 5 | 7 | 8 | 2 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 6 | 1 | 17 | 17 | 0 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C1 | 6 | 2 | 15 | 15 | 0 | 2 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C1 | 6 | 3 | 15 | 1 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C1 | 6 | 3 | 15 | 3 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C1 | 6 | 3 | 15 | 12 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 6 | 4 | 11 | 8 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 6 | 4 | 11 | 11 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| C1 | 6 | 4 | 11 | 18 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C1 | 6 | 5 | 13 | 7 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| C1 | 6 | 5 | 13 | 15 | 0 | 3 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C1 | 6 | 5 | 13 | 16 | 0 | 2 | 0 | 0 | 2 | 0 | 2 | 2 | 0 | 0 | 0 | 2 | 0 |
| C1 | 6 | 7 | 3 | 8 | 1 | 2 | 1 | 2 | 2 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 |
| C1 | 6 | 8 | 12 | 4 | 4 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| C1 | 6 | 8 | 12 | 9 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 3 |
| C1 | 6 | 8 | 12 | 20 | 4 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 7 | 1 | 17 | 9 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| C1 | 7 | 1 | 17 | 19 | 0 | 3 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| C1 | 7 | 3 | 9 | 9 | 0 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C1 | 7 | 3 | 9 | 19 | 0 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 7 | 4 | 11 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| C1 | 7 | 4 | 11 | 11 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 7 | 5 | 15 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 7 | 5 | 15 | 5 | 0 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 1 |
| C1 | 7 | 5 | 15 | 12 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C1 | 7 | 5 | 15 | 20 | 0 | 1 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 3 |
| C1 | 7 | 8 | 7 | 16 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 8 | 1 | 10 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C1 | 8 | 1 | 10 | 4 | 0 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| C1 | 8 | 1 | 10 | 8 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| C1 | 8 | 1 | 10 | 17 | 0 | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | 8 | 3 | 17 | 17 | 4 | 2 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C1 | 8 | 4 | 11 | 12 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 |
| C1 | 8 | 4 | 11 | 15 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| C1 | 8 | 5 | 15 | 2 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C1 | 8 | 5 | 15 | 9 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C1 | 8 | 6 | 14 | 14 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| C1 | 8 | 7 | 10 | 10 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C1 | 8 | 8 | 14 | 5 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 1 | 1 | 12 | 12 | 4 | 3 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 1 | 4 | 5 | 19 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 1 | 5 | 9 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C2 | 1 | 5 | 9 | 3 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C2 | 1 | 5 | 9 | 6 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| C2 | 1 | 5 | 9 | 9 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 |
| C2 | 1 | 5 | 9 | 19 | 0 | 0 | 2 | 0 | 0 | 2 | 0 | 2 | 0 | 2 | 0 | 0 | 2 |
| C2 | 1 | 7 | 17 | 17 | 4 | 0 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 1 | 8 | 7 | 9 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| C2 | 1 | 8 | 7 | 16 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 1 |
| C2 | 2 | 1 | 16 | 3 | 1 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| C2 | 2 | 1 | 16 | 10 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 2 | 2 | 13 | 14 | 4 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| C2 | 2 | 3 | 17 | 1 | 0 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C2 | 2 | 3 | 17 | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| C2 | 2 | 4 | 6 | 3 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C2 | 2 | 4 | 6 | 6 | 1 | 3 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 2 | 4 | 6 | 7 | 1 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 2 | 4 | 6 | 8 | 1 | 3 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 2 | 4 | 6 | 10 | 1 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 2 | 4 | 6 | 14 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 2 | 4 | 6 | 16 | 1 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C2 | 2 | 4 | 6 | 20 | 1 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C2 | 2 | 5 | 16 | 9 | 4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 0 |
| C2 | 2 | 5 | 16 | 19 | 4 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| C2 | 2 | 7 | 17 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C2 | 2 | 7 | 17 | 2 | 0 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| C2 | 2 | 7 | 17 | 8 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 2 | 8 | 6 | 18 | 0 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 2 |
| C2 | 3 | 1 | 13 | 6 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| C2 | 3 | 1 | 13 | 10 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| C2 | 3 | 1 | 13 | 13 | 1 | 0 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 3 | 1 | 13 | 17 | 1 | 2 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 3 | 3 | 4 | 4 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 3 | 3 | 4 | 5 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 3 | 3 | 4 | 9 | 0 | 1 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 3 | 3 | 4 | 15 | 0 | 3 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 3 | 4 | 5 | 1 | 4 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 3 | 6 | 13 | 13 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 3 | 7 | 16 | 16 | 1 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 3 | 7 | 16 | 20 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 3 | 8 | 7 | 6 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C2 | 3 | 8 | 7 | 9 | 1 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 3 | 8 | 7 | 10 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 4 | 1 | 13 | 6 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 |
| C2 | 4 | 1 | 13 | 13 | 0 | 2 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| C2 | 4 | 1 | 13 | 14 | 0 | 2 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| C2 | 4 | 1 | 13 | 19 | 0 | 2 | 2 | 3 | 0 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 4 | 3 | 17 | 1 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| C2 | 4 | 4 | 12 | 8 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| C2 | 4 | 5 | 10 | 5 | 1 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 4 | 5 | 10 | 12 | 1 | 2 | 1 | 1 | 2 | 1 | 1 | 2 | 1 | 1 | 1 | 2 | 2 |
| C2 | 4 | 5 | 10 | 13 | 1 | 3 | 1 | 1 | 0 | 1 | 1 | 3 | 1 | 1 | 1 | 3 | 3 |
| C2 | 4 | 6 | 14 | 14 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 4 | 7 | 17 | 6 | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| C2 | 5 | 1 | 17 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C2 | 5 | 1 | 17 | 10 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C2 | 5 | 1 | 17 | 20 | 0 | 2 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 5 | 2 | 14 | 14 | 0 | 3 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 5 | 3 | 17 | 17 | 4 | 2 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| C2 | 5 | 4 | 7 | 7 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 |
| C2 | 5 | 7 | 17 | 20 | 1 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 3 |
| C2 | 5 | 8 | 11 | 9 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| C2 | 6 | 1 | 16 | 6 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 |
| C2 | 6 | 1 | 16 | 9 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| C2 | 6 | 1 | 16 | 16 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| C2 | 6 | 2 | 12 | 12 | 0 | 3 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 6 | 3 | 4 | 4 | 0 | 0 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 2 |
| C2 | 6 | 3 | 4 | 6 | 0 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 6 | 3 | 4 | 9 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 6 | 3 | 4 | 11 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| C2 | 6 | 4 | 6 | 2 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 6 | 4 | 6 | 6 | 0 | 1 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 6 | 5 | 14 | 1 | 4 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C2 | 6 | 5 | 14 | 17 | 4 | 1 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 1 | 1 |
| C2 | 6 | 7 | 17 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 6 | 7 | 17 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 6 | 8 | 4 | 1 | 0 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 1 |
| C2 | 6 | 8 | 4 | 2 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| C2 | 6 | 8 | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 7 | 1 | 14 | 8 | 4 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| C2 | 7 | 1 | 14 | 10 | 4 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 |
| C2 | 7 | 1 | 14 | 15 | 4 | 2 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 7 | 3 | 17 | 4 | 0 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| C2 | 7 | 4 | 11 | 10 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 2 |
| C2 | 7 | 5 | 17 | 17 | 0 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| C2 | 8 | 1 | 6 | 1 | 0 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 8 | 1 | 6 | 7 | 0 | 1 | 3 | 3 | 1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 8 | 1 | 6 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| C2 | 8 | 3 | 4 | 10 | 1 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 8 | 4 | 9 | 9 | 4 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 8 | 4 | 9 | 14 | 4 | 3 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 8 | 4 | 9 | 18 | 4 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 8 | 5 | 12 | 12 | 1 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| C2 | 8 | 5 | 12 | 16 | 1 | 1 | 3 | 1 | 2 | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 |
| C2 | 8 | 6 | 13 | 13 | 4 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | 8 | 7 | 15 | 1 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 |
| C2 | 8 | 7 | 15 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| C2 | 8 | 8 | 4 | 4 | 1 | 2 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| C2 | 8 | 8 | 4 | 5 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| C2 | 8 | 8 | 4 | 6 | 1 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |

</details>
