# 유형 신호를 믿어도 되는 조건과 공동 판독

2026년 12월 29일 · 309회차 · [사전 등록과 재현 절차](dory-experiment.md#공유-환경의-공동-판독과-잘못된-기억-연결의-차단) · [상세 표](dory-joint-routing-tables.md) · [이전 실험](dory-selective-operator.md)

**한 번만 다시 물어볼 수 있다면, 확인 결과에 따라 답을 바꿀 가능성이 큰 쪽을 고르는 편이 유리했다.** 학습한 관계를 쓰는 작은 신경망도 단순화할 수 있었다. 하지만 같은 관계를 직접 계산하는 강한 대조보다 정확도와 자원을 동시에 개선하지는 못했다.

## 무엇을 확인했나

예를 들어 두 장치의 보고가 같으면 어느 쪽을 믿어도 답이 같다. 다른 장치의 두 보고가 다르고 도구의 기록에 따라 답이 달라질 수 있다면 후자를 검사하는 편이 유용하다. 두 장치가 무엇을 요구하는지 똑같이 불확실해도 검사의 가치는 달라진다.

두 장치의 답이 모두 맞아야 성공으로 셌다. 각 칸의 두 숫자는 독립된 새 배선과 시드로 반복한 결과다. 같은 개입과 관측을 쓴 대조끼리 비교했다.

| 실험과 대조 | 배선별 묶음 수 | 동시 정답 차이 | 해석 |
|---|---:|---:|---|
| A 공유 환경을 고려한 공동 판독과 개별 판독 | 32,768 | +29 · +12 | 두 개별 답이 모두 엄격한 최빈값일 때 판독이 바뀐 경우는 4 · 2건 |
| B 동시 적중 목적과 신뢰가 약한 쪽 우선 | 49,152 | −10 · −33 | 새 문맥 검사는 유용했지만 대상 선택의 우위는 불확실 |
| C 훈련과 같은 분포에서 유형 불확실 우선 대비 | 8,192 | +42 · +52 | 확인이 최종 답에 미칠 영향을 계산한 효과 |
| C 유형 신호가 모두 누락될 때 같은 대조 대비 | 8,192 | +162 · +150 | 도구 정답은 늘고 일반 정답은 37 · 41개 감소 |
| D 두 은닉층에서 관계를 쓸 때와 제거할 때 | 65,536 | +2,592 · +2,695 | 기억이 도움이 됐지만 확률 직접 계산보다 160 · 613개 낮음 |
| F 대칭 두 뉴런과 같은 실험의 잔차 어댑터 | 65,536 | +237 · +323 | 한 조건씩 빼도 X·Y·동시가 모두 개선 |
| F 대칭 두 뉴런과 알려진 관측 법칙의 직접 계산 | 65,536 | 0 · +4 | 오차 범위 안이며 학습한 같은 계수를 직접 쓰면 완전 동점 |
| G 동료의 신뢰도를 전이하고 두 대상만 예외일 때, 전이 금지 대비 | 16,384 | −311 · −320 | 동료가 많은 환경에서도 대상 자체를 검증할 필요가 있음 |

## 계산을 줄이면 실제로 빨라지나

H에서 두 뉴런은 학습한 관계와 과제 유형을 결합해 어느 기호를 다음 층에 보낼지 고른다. 일반 유형이 확실하면 기억을 뒤집어도 답을 보존한다. 검사 선택은 두 후보만 비교하도록 줄였고 직접 계산과 잔차에도 같은 최적화를 적용했다. 다음은 로컬 CPU에서 배치 1,024묶음씩 여덟 조건을 처리한 세 번의 중앙값이다. 각 조건에서 관측, 확인, 정정, 철회, 재적용과 검산까지 수행했다.

| H의 경로 | 총시간 (ms) | 전체 피크 RSS (MiB) | 추가 피크 RSS (MiB) |
|---|---:|---:|---:|
| 대칭 두 뉴런 | 52.772 | 39.688 | 7.969 |
| 같은 학습 계수를 직접 비교 | 47.407 | 39.406 | 7.609 |
| 알려진 계수를 직접 비교 | 47.307 | 39.516 | 7.578 |
| 네 기호의 확률을 모두 계산 | 61.620 | 39.766 | 7.984 |
| 두 은닉층의 첫 층을 조절 | 68.767 | 42.281 | 10.375 |
| 첫 활성화 뒤 잔차를 더함 | 68.368 | 42.219 | 10.375 |

큰 배치에서는 두 뉴런이 잔차보다 세 번 모두 빠르고 두 피크도 낮았다. 배치 128에서는 세 지표가 모두 낮은 경우가 두 번이었다. 직접 부호 비교는 중간에 네 기호 점수 배열을 만들 필요가 없어 더 빨랐다. [측정표](dory-joint-routing-tables.md)에는 작은 배치, 훈련 포함 비용, p95와 동시 정답당 시간도 있다.

## 어디까지 일반화할 수 있나

이번 실험의 일반 질의는 공개 문맥에 따라 한 기호를 고르는 합성 문제다. F는 그 규칙과 기호 대칭을 구조에 넣었다. 실제 언어 모델의 일반 능력 보존이나 Dory 4B에서의 우위를 입증할 수 있는 결과는 아니다. E와 H에서 증거를 수정하고 철회·재적용했을 때 원래 상태와 답을 복원했다. 복원에 성공해도 처음의 증거가 사실이었다고 결론 내릴 수는 없다.

다음 검사는 동료가 같은 답을 반복한 경우와 독립적으로 확인한 경우를 구분한다. 그 뒤 두 관측에 없는 기호도 최적 답이 될 수 있는 도구로 옮겨, 이번 두 뉴런의 구조적 가정이 깨지는 곳을 확인한다.

## 독립 실행과 원본

아래 표는 위에서부터 두 줄씩 A~H에 대응한다. 각 첫 줄은 최초, 다음 줄은 새 배선과 관측으로 반복한 실행이다. 파일 링크로 구현과 원본 집계를 직접 열 수 있다. 이전 실험의 결과 파일은 필요하지 않다.

| 실행 | 사전 등록 | 구현 | 결과 고정 | 파일 |
|---|---|---|---|---|
| mistybankmartin | [302b4ea68](https://github.com/JDeun/relational-tool-memory/commit/302b4ea6804fe0c642a2650cad358b5ff5d51e23) | [a86d2ca13](https://github.com/JDeun/relational-tool-memory/commit/a86d2ca13faa1540f45f71c4bf902a5ecff0e4b0) | [854947532](https://github.com/JDeun/relational-tool-memory/commit/854947532f8cd6c9e286e0a4d03847a942078148) | [코드](../research/evaluations/rtm_repair_memodaydory_mistybankmartin.py) · [검사](../tests/test_repair_memodaydory_mistybankmartin.py) · [결과](../research/results/rtm-dory2-mistybankmartin-302b4ea68/mistybankmartin.json) |
| riverstoneeagle | [302b4ea68](https://github.com/JDeun/relational-tool-memory/commit/302b4ea6804fe0c642a2650cad358b5ff5d51e23) | [a86d2ca13](https://github.com/JDeun/relational-tool-memory/commit/a86d2ca13faa1540f45f71c4bf902a5ecff0e4b0) | [0301b20d2](https://github.com/JDeun/relational-tool-memory/commit/0301b20d20d720fb34e39992ba200663d96edce9) | [코드](../research/evaluations/rtm_repair_memodaydory_riverstoneeagle.py) · [검사](../tests/test_repair_memodaydory_riverstoneeagle.py) · [결과](../research/results/rtm-dory2-riverstoneeagle-302b4ea68/riverstoneeagle.json) |
| bluebarrowfinch | [954b7123b](https://github.com/JDeun/relational-tool-memory/commit/954b7123b8a744ee660745b582406ff86cb1595f) | [2a2075094](https://github.com/JDeun/relational-tool-memory/commit/2a207509419203b351388bdf3ad2086dd44095d4) | [4caf372e4](https://github.com/JDeun/relational-tool-memory/commit/4caf372e4800d181979f9e1a3687c7b3b3f389d0) | [코드](../research/evaluations/rtm_repair_memodaydory_bluebarrowfinch.py) · [검사](../tests/test_repair_memodaydory_bluebarrowfinch.py) · [결과](../research/results/rtm-dory2-bluebarrowfinch-954b7123b/bluebarrowfinch.json) |
| wintercliffdove | [954b7123b](https://github.com/JDeun/relational-tool-memory/commit/954b7123b8a744ee660745b582406ff86cb1595f) | [2a2075094](https://github.com/JDeun/relational-tool-memory/commit/2a207509419203b351388bdf3ad2086dd44095d4) | [3ae5966cb](https://github.com/JDeun/relational-tool-memory/commit/3ae5966cb8f14826e6ade7182ba6b0cd6b242395) | [코드](../research/evaluations/rtm_repair_memodaydory_wintercliffdove.py) · [검사](../tests/test_repair_memodaydory_wintercliffdove.py) · [결과](../research/results/rtm-dory2-wintercliffdove-954b7123b/wintercliffdove.json) |
| silverharrierjay | [57d276c4b](https://github.com/JDeun/relational-tool-memory/commit/57d276c4b6b5e187ecbff5563702f103cd5c7740) | [e505df592](https://github.com/JDeun/relational-tool-memory/commit/e505df592bbcfc77c25f7a97d8523138b0ee3857) | [391baf9ad](https://github.com/JDeun/relational-tool-memory/commit/391baf9adec48b1f928495e4c109b8072f9b1381) | [코드](../research/evaluations/rtm_repair_memodaydory_silverharrierjay.py) · [검사](../tests/test_repair_memodaydory_silverharrierjay.py) · [결과](../research/results/rtm-dory2-silverharrierjay-57d276c4b/silverharrierjay.json) |
| paleheathlark | [57d276c4b](https://github.com/JDeun/relational-tool-memory/commit/57d276c4b6b5e187ecbff5563702f103cd5c7740) | [e505df592](https://github.com/JDeun/relational-tool-memory/commit/e505df592bbcfc77c25f7a97d8523138b0ee3857) | [936237824](https://github.com/JDeun/relational-tool-memory/commit/936237824d5b24992571e5fb579054b25f59b26e) | [코드](../research/evaluations/rtm_repair_memodaydory_paleheathlark.py) · [검사](../tests/test_repair_memodaydory_paleheathlark.py) · [결과](../research/results/rtm-dory2-paleheathlark-57d276c4b/paleheathlark.json) |
| swiftbrookteal | [da5ff2f41](https://github.com/JDeun/relational-tool-memory/commit/da5ff2f4102dddadbcaec5ae4297b25edeb95520) | [02a0b67ee](https://github.com/JDeun/relational-tool-memory/commit/02a0b67ee17d00db584e4dc4f6b6148c6f7d5ff2) | [13db923b9](https://github.com/JDeun/relational-tool-memory/commit/13db923b9614ed3efa5baea095ad4b640dd6ee7f) | [코드](../research/evaluations/rtm_repair_memodaydory_swiftbrookteal.py) · [검사](../tests/test_repair_memodaydory_swiftbrookteal.py) · [결과](../research/results/rtm-dory2-swiftbrookteal-da5ff2f41/swiftbrookteal.json) |
| redwillowhawk | [da5ff2f41](https://github.com/JDeun/relational-tool-memory/commit/da5ff2f4102dddadbcaec5ae4297b25edeb95520) | [02a0b67ee](https://github.com/JDeun/relational-tool-memory/commit/02a0b67ee17d00db584e4dc4f6b6148c6f7d5ff2) | [338ab95c6](https://github.com/JDeun/relational-tool-memory/commit/338ab95c6c55d33f6f9d61593fd73430741d72e6) | [코드](../research/evaluations/rtm_repair_memodaydory_redwillowhawk.py) · [검사](../tests/test_repair_memodaydory_redwillowhawk.py) · [결과](../research/results/rtm-dory2-redwillowhawk-da5ff2f41/redwillowhawk.json) |
| amberplaintern | [71f77b9e0](https://github.com/JDeun/relational-tool-memory/commit/71f77b9e0a7aa4392bebf34e20511355203a1961) | [b41f1d124](https://github.com/JDeun/relational-tool-memory/commit/b41f1d124e754773e010a2841c534a2cf990ad1b) | [f37c587c1](https://github.com/JDeun/relational-tool-memory/commit/f37c587c1376c85696b4e4c43de3d1762da99311) | [코드](../research/evaluations/rtm_repair_memodaydory_amberplaintern.py) · [검사](../tests/test_repair_memodaydory_amberplaintern.py) · [결과](../research/results/rtm-dory2-amberplaintern-71f77b9e0/amberplaintern.json) |
| fernmeadowrail | [71f77b9e0](https://github.com/JDeun/relational-tool-memory/commit/71f77b9e0a7aa4392bebf34e20511355203a1961) | [b41f1d124](https://github.com/JDeun/relational-tool-memory/commit/b41f1d124e754773e010a2841c534a2cf990ad1b) | [b685224f4](https://github.com/JDeun/relational-tool-memory/commit/b685224f4b59dd3a8e80f553d979dfbf4ed2b794) | [코드](../research/evaluations/rtm_repair_memodaydory_fernmeadowrail.py) · [검사](../tests/test_repair_memodaydory_fernmeadowrail.py) · [결과](../research/results/rtm-dory2-fernmeadowrail-71f77b9e0/fernmeadowrail.json) |
| greyridgewagtail | [a2e16121f](https://github.com/JDeun/relational-tool-memory/commit/a2e16121f83a28038553c93e625ad95634eed134) | [232096f61](https://github.com/JDeun/relational-tool-memory/commit/232096f610221bb2571b88660489bee0368b20c4) | [d2af96055](https://github.com/JDeun/relational-tool-memory/commit/d2af960552ec5a0e8be664a2ddf2566a231bf7db) | [코드](../research/evaluations/rtm_repair_memodaydory_greyridgewagtail.py) · [검사](../tests/test_repair_memodaydory_greyridgewagtail.py) · [결과](../research/results/rtm-dory2-greyridgewagtail-a2e16121f/greyridgewagtail.json) |
| clovertiderobin | [a2e16121f](https://github.com/JDeun/relational-tool-memory/commit/a2e16121f83a28038553c93e625ad95634eed134) | [232096f61](https://github.com/JDeun/relational-tool-memory/commit/232096f610221bb2571b88660489bee0368b20c4) | [b0918d04d](https://github.com/JDeun/relational-tool-memory/commit/b0918d04d7a8d4dffde6da0208a863c2ebab20f3) | [코드](../research/evaluations/rtm_repair_memodaydory_clovertiderobin.py) · [검사](../tests/test_repair_memodaydory_clovertiderobin.py) · [결과](../research/results/rtm-dory2-clovertiderobin-a2e16121f/clovertiderobin.json) |
| rushvalleykite | [6eee2b594](https://github.com/JDeun/relational-tool-memory/commit/6eee2b594176193d9b8fe0d5a9788a1a185289ea) | [cc1a59b2a](https://github.com/JDeun/relational-tool-memory/commit/cc1a59b2aee5e073d6bfcd884aa19a73bcfc741f) | [45b379d86](https://github.com/JDeun/relational-tool-memory/commit/45b379d86de9d1adf5537100b71be41a99b17251) | [코드](../research/evaluations/rtm_repair_memodaydory_rushvalleykite.py) · [검사](../tests/test_repair_memodaydory_rushvalleykite.py) · [결과](../research/results/rtm-dory2-rushvalleykite-6eee2b594/rushvalleykite.json) |
| heatherpondwren | [6eee2b594](https://github.com/JDeun/relational-tool-memory/commit/6eee2b594176193d9b8fe0d5a9788a1a185289ea) | [cc1a59b2a](https://github.com/JDeun/relational-tool-memory/commit/cc1a59b2aee5e073d6bfcd884aa19a73bcfc741f) | [553d1ba8e](https://github.com/JDeun/relational-tool-memory/commit/553d1ba8e5f438405e78d4904227928706aecdcb) | [코드](../research/evaluations/rtm_repair_memodaydory_heatherpondwren.py) · [검사](../tests/test_repair_memodaydory_heatherpondwren.py) · [결과](../research/results/rtm-dory2-heatherpondwren-6eee2b594/heatherpondwren.json) |
| brightmarshquail | [759daa474](https://github.com/JDeun/relational-tool-memory/commit/759daa47458366a6c092dc59001077f0808adb9d) | [ae1259845](https://github.com/JDeun/relational-tool-memory/commit/ae125984502c37a671a34ec7c7d0418934beacfd) | [29d74439c](https://github.com/JDeun/relational-tool-memory/commit/29d74439c554aee09fdfd64d35ed4b27428de48b) | [코드](../research/evaluations/rtm_repair_memodaydory_brightmarshquail.py) · [검사](../tests/test_repair_memodaydory_brightmarshquail.py) · [결과](../research/results/rtm-dory2-brightmarshquail-759daa474/brightmarshquail.json) |
| sandpointeagle | [759daa474](https://github.com/JDeun/relational-tool-memory/commit/759daa47458366a6c092dc59001077f0808adb9d) | [ae1259845](https://github.com/JDeun/relational-tool-memory/commit/ae125984502c37a671a34ec7c7d0418934beacfd) | [92e6af4b4](https://github.com/JDeun/relational-tool-memory/commit/92e6af4b4a45d1bae85f59c230c36b66e806cc02) | [코드](../research/evaluations/rtm_repair_memodaydory_sandpointeagle.py) · [검사](../tests/test_repair_memodaydory_sandpointeagle.py) · [결과](../research/results/rtm-dory2-sandpointeagle-759daa474/sandpointeagle.json) |

[H CPU 48회](../research/results/rtm-dory2-brightmarshquail-cpu-759daa474/measurements.json) · [1da60e818](https://github.com/JDeun/relational-tool-memory/commit/1da60e818df0e38092edd343a782578a7af6672d) · SHA256 `5106d3b5e7f71fa00065be510328a9ddbe88a86bbcef03ecf1e234516ab5a7b7`

[E CPU 48회](../research/results/rtm-dory2-amberplaintern-cpu-71f77b9e0/measurements.json) · [ebbe4b582](https://github.com/JDeun/relational-tool-memory/commit/ebbe4b582348879955626f485e185d147cd7f947) · SHA256 `b34f9b3fde808b693c83516d23114dbb3d9ed221b19c537c00d8ece9cdf913a8`

<details>
<summary>16개 집계와 CPU 기록의 검산 명령</summary>

macOS에서 Python 3.13.13과 NumPy 2.5.5를 사용했다. 저장소 루트에서 실행한다. 같은 환경에서는 새 집계가 보관본과 한 바이트도 다르지 않아야 한다. 아래 명령은 CPU 시간과 메모리를 다시 재지 않고 보관된 측정값의 구조와 경로 간 일치를 검산한다.

```sh
set -eu
export PYTHONPATH=research/evaluations:tests PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
tmp=$(mktemp -d)
python3 research/evaluations/rtm_repair_memodaydory_mistybankmartin.py > "$tmp/mistybankmartin.json"
cmp "$tmp/mistybankmartin.json" research/results/rtm-dory2-mistybankmartin-302b4ea68/mistybankmartin.json
python3 research/evaluations/rtm_repair_memodaydory_riverstoneeagle.py > "$tmp/riverstoneeagle.json"
cmp "$tmp/riverstoneeagle.json" research/results/rtm-dory2-riverstoneeagle-302b4ea68/riverstoneeagle.json
python3 research/evaluations/rtm_repair_memodaydory_bluebarrowfinch.py > "$tmp/bluebarrowfinch.json"
cmp "$tmp/bluebarrowfinch.json" research/results/rtm-dory2-bluebarrowfinch-954b7123b/bluebarrowfinch.json
python3 research/evaluations/rtm_repair_memodaydory_wintercliffdove.py > "$tmp/wintercliffdove.json"
cmp "$tmp/wintercliffdove.json" research/results/rtm-dory2-wintercliffdove-954b7123b/wintercliffdove.json
python3 research/evaluations/rtm_repair_memodaydory_silverharrierjay.py > "$tmp/silverharrierjay.json"
cmp "$tmp/silverharrierjay.json" research/results/rtm-dory2-silverharrierjay-57d276c4b/silverharrierjay.json
python3 research/evaluations/rtm_repair_memodaydory_paleheathlark.py > "$tmp/paleheathlark.json"
cmp "$tmp/paleheathlark.json" research/results/rtm-dory2-paleheathlark-57d276c4b/paleheathlark.json
python3 research/evaluations/rtm_repair_memodaydory_swiftbrookteal.py > "$tmp/swiftbrookteal.json"
cmp "$tmp/swiftbrookteal.json" research/results/rtm-dory2-swiftbrookteal-da5ff2f41/swiftbrookteal.json
python3 research/evaluations/rtm_repair_memodaydory_redwillowhawk.py > "$tmp/redwillowhawk.json"
cmp "$tmp/redwillowhawk.json" research/results/rtm-dory2-redwillowhawk-da5ff2f41/redwillowhawk.json
python3 research/evaluations/rtm_repair_memodaydory_amberplaintern.py > "$tmp/amberplaintern.json"
cmp "$tmp/amberplaintern.json" research/results/rtm-dory2-amberplaintern-71f77b9e0/amberplaintern.json
python3 research/evaluations/rtm_repair_memodaydory_fernmeadowrail.py > "$tmp/fernmeadowrail.json"
cmp "$tmp/fernmeadowrail.json" research/results/rtm-dory2-fernmeadowrail-71f77b9e0/fernmeadowrail.json
python3 research/evaluations/rtm_repair_memodaydory_greyridgewagtail.py > "$tmp/greyridgewagtail.json"
cmp "$tmp/greyridgewagtail.json" research/results/rtm-dory2-greyridgewagtail-a2e16121f/greyridgewagtail.json
python3 research/evaluations/rtm_repair_memodaydory_clovertiderobin.py > "$tmp/clovertiderobin.json"
cmp "$tmp/clovertiderobin.json" research/results/rtm-dory2-clovertiderobin-a2e16121f/clovertiderobin.json
python3 research/evaluations/rtm_repair_memodaydory_rushvalleykite.py > "$tmp/rushvalleykite.json"
cmp "$tmp/rushvalleykite.json" research/results/rtm-dory2-rushvalleykite-6eee2b594/rushvalleykite.json
python3 research/evaluations/rtm_repair_memodaydory_heatherpondwren.py > "$tmp/heatherpondwren.json"
cmp "$tmp/heatherpondwren.json" research/results/rtm-dory2-heatherpondwren-6eee2b594/heatherpondwren.json
python3 research/evaluations/rtm_repair_memodaydory_brightmarshquail.py > "$tmp/brightmarshquail.json"
cmp "$tmp/brightmarshquail.json" research/results/rtm-dory2-brightmarshquail-759daa474/brightmarshquail.json
python3 research/evaluations/rtm_repair_memodaydory_sandpointeagle.py > "$tmp/sandpointeagle.json"
cmp "$tmp/sandpointeagle.json" research/results/rtm-dory2-sandpointeagle-759daa474/sandpointeagle.json
python3 research/evaluations/rtm_repair_memodaydory_brightmarshquail.py verify research/results/rtm-dory2-brightmarshquail-cpu-759daa474/measurements.json
python3 research/evaluations/rtm_repair_memodaydory_amberplaintern.py verify research/results/rtm-dory2-amberplaintern-cpu-71f77b9e0/measurements.json
```

</details>
