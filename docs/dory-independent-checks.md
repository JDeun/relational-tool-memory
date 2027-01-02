# 복제된 확인을 구별하고 보고 밖의 답을 찾는 방법

2026년 12월 29일 · 310회차 · [연구 기록과 수식](dory-experiment.md#독립-확인과-복제의-구별-및-두-보고-밖의-정답) · [상세 표](dory-independent-checks-tables.md) · [직전 실험](dory-joint-routing.md)

**과거 경험을 믿을지 판단할 때 현재 관측이 이전 규칙에 얼마나 잘 맞는지 따져 보는 것이 도움이 됐다.** 도구의 이름 체계가 함께 바뀌는 합성 실험에서, 과거 규칙을 계속 쓰거나 항상 버리는 두 방식보다 두 목표의 동시 정답률이 높았다. 두 도구가 따로 바뀌면 한쪽의 정보를 다른 쪽에 전달하는 방식이 손해를 봤다.

## 도구가 바뀌었다는 신호는 어디서 오나

가령 도구마다 0부터 7까지 여덟 기호를 다른 순서로 쓴다고 하자. 각 도구에 다음 기호를 일곱 번 물어보면 원래 순서를 복원할 수 있다. 하지만 그 뒤 도구가 기호에 새 이름을 붙이면 예전에 이웃이었던 두 기호가 이제는 멀리 떨어질 수 있다. 지금 나온 두 보고가 이전 순서에서는 거의 나올 수 없는 쌍이라면 이전 규칙을 덜 믿을 근거가 된다.

| 비교 | 최초 동시 정답 차이 | 반복 동시 정답 차이 |
|---|---:|---:|
| I에서 이름이 유지됐을 때 순서를 복원한 방식과 무시한 방식 | +1,776 | +1,646 |
| I에서 이름이 바뀌었을 때 같은 비교 | −1,188 | −1,253 |
| J에서 교체 가능성을 갱신한 방식과 이전 순서 유지 | +247 | +280 |
| J에서 교체 가능성을 갱신한 방식과 교체로 고정 | +382 | +381 |
| J에서 두 도구가 함께 바뀔 때 공동 갱신과 개별 갱신 | +27 | +49 |
| J에서 두 도구가 따로 바뀔 때 같은 비교 | −54 | −35 |

각 행은 배선별 32,768묶음이다. 이름 확인은 실제 API 대신 로컬 합성 도구를 사용했고, 도구별 조회 횟수는 기호 수에서 하나를 뺀 값으로 각 비교 방식에 똑같이 배정했다. I와 J는 별도 시험이며 J의 앞 세 행은 두 도구의 교체 여부가 같은 조건이다. 한 묶음은 서로 다른 두 대상의 답을 모두 맞혀야 성공이다. 각 배선은 별개의 네 시드를 썼다. 갱신을 하더라도 모든 유형이 개선되지는 않았다. J에서 이전 순서 유지 대비 일반 답은 340·369개 더 맞혔고 도구 답은 11·31개 덜 맞혔다.

## 기존 구조에서 무엇을 바꿨나

1. **복제된 확인을 구별했다.** A에서 두 신호가 74% 일치하는 두 환경을 만들었다. 과거 공개값을 뒤집어 넣으면 독립 확인은 주입값을 26%, 복제 경로는 74% 따라갔다. 장치마다 여덟 번 검사할 때 원래 값을 유지한 경우보다 8,192묶음에서 두 유형을 동시에 맞힌 수가 두 배선 모두 546개 늘었다. 새 사건에서 관계가 뒤집히면 오히려 849·855개 줄었다.
2. **두 보고 중 하나만 고르던 제약을 풀었다.** 0과 2를 보고한 두 장치가 각각 정답에서 한 칸 이내로만 틀리는 여섯 기호 도구라면 가능한 정답은 1뿐이다. D에서 보고 밖의 기호를 허용하자 여덟 조건 전부에서 X·Y·동시 적중이 개선됐다. 반면 그중 세 조건은 출처 기억을 지워도 단 한 건의 답도 바뀌지 않았다. 후보를 늘린 효과와 기억의 효과가 다르다.
3. **두 종류의 기억을 첫 연산에 함께 넣었다.** G에서 어느 쪽이 출처인지에 관한 기억을 끄면 65,536묶음의 동시 적중이 580·434개 줄었다. 과제가 일반인지 도구인지 알아내는 데 쓰는 기억을 끄면 592·571개 줄었다. 같은 계수를 직접 계산하면 답이 전부 같았다. 다른 학습법인 기대 빈도 직접 계산과의 차이는 +4·+7개였고 두 95% 구간 모두 0을 포함했다.

## 정확도와 비용이 함께 개선됐나

H에서는 원래 증거, 정정, 철회, 재적용을 순서대로 처리했다. 전체 4~12개 기호를 모두 계산하는 대신 가능한 후보를 최대 세 개로 줄여도 답과 복원이 보존됐다. 아래는 로컬 CPU에서 배치 1,024묶음씩 여덟 조건을 처리한 세 번의 중앙값이다.

| 경로 | 총시간 (ms) | 전체 피크 RSS (MiB) | 추가 피크 RSS (MiB) |
|---|---:|---:|---:|
| 세 칸 첫 층 | 65.984 | 52.359 | 19.922 |
| 전체 기호 첫 층 | 76.012 | 52.953 | 20.750 |
| 이력 전체 재생 | 84.935 | 53.063 | 20.672 |
| 세 칸 확률 직접 | 65.428 | 51.969 | 19.750 |
| 세 칸 질량 직접 | 65.460 | 52.141 | 19.734 |

전체 기호 첫 층과 이력 재생에 비해 세 번 모두 총시간과 두 피크가 작았다. 같은 축약을 적용한 직접 계산에 대해서는 이 기준을 통과하지 못했다. **입력 절약을 제외하고도 내부 구조 자체가 직접 계산보다 유리하다는 결론은 보류한다.** 이 시험의 일반 과제는 문맥에 따라 기호를 고르는 문제다. 실제 언어 모델의 일반 능력이나 Dory 4B에서의 성능 차이는 측정하지 않았다.

## 독립 재현과 결과 파일

표에서 두 줄씩 A~J 순서로 최초와 반복을 나타낸다. A~C는 확인의 독립성과 검사 배분, D~F는 새로운 오답 분포와 학습, G~H는 두 기억의 결합과 자원, I~J는 도구 이름의 교체를 다룬다.

| 실행 | 사전 등록 | 구현 | 결과 고정 | 파일 |
|---|---|---|---|---|
| plainsnowfinch | [b05a9cbb4](https://github.com/JDeun/relational-tool-memory/commit/b05a9cbb42c16e631d8eb342d4facd348cdf9dd1) | [f6739ef84](https://github.com/JDeun/relational-tool-memory/commit/f6739ef84bf1ed5322240514ac95c33b53d166f5) | [ffc7b81bc](https://github.com/JDeun/relational-tool-memory/commit/ffc7b81bc2d9cbe65ab1dd50c230a50b02d8d8ac) | [코드](../research/evaluations/rtm_repair_memodaydory_plainsnowfinch.py) · [검사](../tests/test_repair_memodaydory_plainsnowfinch.py) · [결과](../research/results/rtm-dory2-plainsnowfinch-b05a9cbb4/plainsnowfinch.json) |
| stormhavenauk | [b05a9cbb4](https://github.com/JDeun/relational-tool-memory/commit/b05a9cbb42c16e631d8eb342d4facd348cdf9dd1) | [f6739ef84](https://github.com/JDeun/relational-tool-memory/commit/f6739ef84bf1ed5322240514ac95c33b53d166f5) | [bdf700481](https://github.com/JDeun/relational-tool-memory/commit/bdf70048191c9dcc7104d4aac3df359349273faf) | [코드](../research/evaluations/rtm_repair_memodaydory_stormhavenauk.py) · [검사](../tests/test_repair_memodaydory_stormhavenauk.py) · [결과](../research/results/rtm-dory2-stormhavenauk-b05a9cbb4/stormhavenauk.json) |
| cypressdunlin | [4a838c562](https://github.com/JDeun/relational-tool-memory/commit/4a838c562d808f48fcc50d5a16f5fb40aeb368d3) | [3984f1bb4](https://github.com/JDeun/relational-tool-memory/commit/3984f1bb40eb9741df965c339905e77a2262a03a) | [20c5504e3](https://github.com/JDeun/relational-tool-memory/commit/20c5504e36d65640c62f6820c0dcc6dafbff2a4b) | [코드](../research/evaluations/rtm_repair_memodaydory_cypressdunlin.py) · [검사](../tests/test_repair_memodaydory_cypressdunlin.py) · [결과](../research/results/rtm-dory2-cypressdunlin-4a838c562/cypressdunlin.json) |
| northridgeprinia | [4a838c562](https://github.com/JDeun/relational-tool-memory/commit/4a838c562d808f48fcc50d5a16f5fb40aeb368d3) | [3984f1bb4](https://github.com/JDeun/relational-tool-memory/commit/3984f1bb40eb9741df965c339905e77a2262a03a) | [09ce74f5a](https://github.com/JDeun/relational-tool-memory/commit/09ce74f5acb3a2100798d74d125102aff8b5322e) | [코드](../research/evaluations/rtm_repair_memodaydory_northridgeprinia.py) · [검사](../tests/test_repair_memodaydory_northridgeprinia.py) · [결과](../research/results/rtm-dory2-northridgeprinia-4a838c562/northridgeprinia.json) |
| heathcliffheron | [f688b767f](https://github.com/JDeun/relational-tool-memory/commit/f688b767f69d2021b425e5c3726bd11fe34a4ea3) | [1533a123c](https://github.com/JDeun/relational-tool-memory/commit/1533a123c99fe8fafdd1d24e3da8444e29ddbafb) | [591b0c78e](https://github.com/JDeun/relational-tool-memory/commit/591b0c78ee06e69f0abdc0f20b9a044495a523f2) | [코드](../research/evaluations/rtm_repair_memodaydory_heathcliffheron.py) · [검사](../tests/test_repair_memodaydory_heathcliffheron.py) · [결과](../research/results/rtm-dory2-heathcliffheron-f688b767f/heathcliffheron.json) |
| silverbirchteal | [f688b767f](https://github.com/JDeun/relational-tool-memory/commit/f688b767f69d2021b425e5c3726bd11fe34a4ea3) | [1533a123c](https://github.com/JDeun/relational-tool-memory/commit/1533a123c99fe8fafdd1d24e3da8444e29ddbafb) | [f4ac43d95](https://github.com/JDeun/relational-tool-memory/commit/f4ac43d954432515ac5277e1c80f2c9c14abb4e8) | [코드](../research/evaluations/rtm_repair_memodaydory_silverbirchteal.py) · [검사](../tests/test_repair_memodaydory_silverbirchteal.py) · [결과](../research/results/rtm-dory2-silverbirchteal-f688b767f/silverbirchteal.json) |
| oakbaypipit | [15c129cfe](https://github.com/JDeun/relational-tool-memory/commit/15c129cfe2f4a250f74eaaab6690d1ac34073374) | [c88394f70](https://github.com/JDeun/relational-tool-memory/commit/c88394f702fad805b870fd07baf981d93e2eab2c) | [1c126dccf](https://github.com/JDeun/relational-tool-memory/commit/1c126dccf941843472bbe8bf59abc019db8afa3e) | [코드](../research/evaluations/rtm_repair_memodaydory_oakbaypipit.py) · [검사](../tests/test_repair_memodaydory_oakbaypipit.py) · [결과](../research/results/rtm-dory2-oakbaypipit-15c129cfe/oakbaypipit.json) |
| alpinewaterchat | [15c129cfe](https://github.com/JDeun/relational-tool-memory/commit/15c129cfe2f4a250f74eaaab6690d1ac34073374) | [c88394f70](https://github.com/JDeun/relational-tool-memory/commit/c88394f702fad805b870fd07baf981d93e2eab2c) | [624917bfc](https://github.com/JDeun/relational-tool-memory/commit/624917bfcdf582ca7c8a06d9cd9da1d2defc3493) | [코드](../research/evaluations/rtm_repair_memodaydory_alpinewaterchat.py) · [검사](../tests/test_repair_memodaydory_alpinewaterchat.py) · [결과](../research/results/rtm-dory2-alpinewaterchat-15c129cfe/alpinewaterchat.json) |
| firhavenrail | [2333f6d50](https://github.com/JDeun/relational-tool-memory/commit/2333f6d501cfbc6c1742b68643342219727d7f95) | [953cd26e1](https://github.com/JDeun/relational-tool-memory/commit/953cd26e1fe018f6c7498f8e5877c2b58e97a499) | [a14bbb06d](https://github.com/JDeun/relational-tool-memory/commit/a14bbb06dd75ddc338347d5269d42f409318a9a8) | [코드](../research/evaluations/rtm_repair_memodaydory_firhavenrail.py) · [검사](../tests/test_repair_memodaydory_firhavenrail.py) · [결과](../research/results/rtm-dory2-firhavenrail-2333f6d50/firhavenrail.json) |
| redstoneweaver | [2333f6d50](https://github.com/JDeun/relational-tool-memory/commit/2333f6d501cfbc6c1742b68643342219727d7f95) | [953cd26e1](https://github.com/JDeun/relational-tool-memory/commit/953cd26e1fe018f6c7498f8e5877c2b58e97a499) | [0daf2cae2](https://github.com/JDeun/relational-tool-memory/commit/0daf2cae2db25b73da61d711b1d5edf563b1ea7f) | [코드](../research/evaluations/rtm_repair_memodaydory_redstoneweaver.py) · [검사](../tests/test_repair_memodaydory_redstoneweaver.py) · [결과](../research/results/rtm-dory2-redstoneweaver-2333f6d50/redstoneweaver.json) |
| highgrovefinch | [d6fd376f5](https://github.com/JDeun/relational-tool-memory/commit/d6fd376f5361858e9b7f935f15e599395e85c028) | [890a4f3bf](https://github.com/JDeun/relational-tool-memory/commit/890a4f3bf68de1e0954ee9008b7f9ae9fd4a1206) | [f3a95a6c8](https://github.com/JDeun/relational-tool-memory/commit/f3a95a6c87fba639fb72fa8ae7ebc8d85c97d12d) | [코드](../research/evaluations/rtm_repair_memodaydory_highgrovefinch.py) · [검사](../tests/test_repair_memodaydory_highgrovefinch.py) · [결과](../research/results/rtm-dory2-highgrovefinch-d6fd376f5/highgrovefinch.json) |
| cloudharborhawk | [d6fd376f5](https://github.com/JDeun/relational-tool-memory/commit/d6fd376f5361858e9b7f935f15e599395e85c028) | [890a4f3bf](https://github.com/JDeun/relational-tool-memory/commit/890a4f3bf68de1e0954ee9008b7f9ae9fd4a1206) | [5b6954059](https://github.com/JDeun/relational-tool-memory/commit/5b6954059a376fb60a9829bab9c5878b69cc708e) | [코드](../research/evaluations/rtm_repair_memodaydory_cloudharborhawk.py) · [검사](../tests/test_repair_memodaydory_cloudharborhawk.py) · [결과](../research/results/rtm-dory2-cloudharborhawk-d6fd376f5/cloudharborhawk.json) |
| mosscoastowl | [3cb8423f9](https://github.com/JDeun/relational-tool-memory/commit/3cb8423f9beec1f99824ecaf0f39766dadf7769e) | [467ff1d8e](https://github.com/JDeun/relational-tool-memory/commit/467ff1d8e8aa537607775757175234be8346bd8e) | [4a16e02dd](https://github.com/JDeun/relational-tool-memory/commit/4a16e02dd7a11d8a15d670e4642a5a5830656aa5) | [코드](../research/evaluations/rtm_repair_memodaydory_mosscoastowl.py) · [검사](../tests/test_repair_memodaydory_mosscoastowl.py) · [결과](../research/results/rtm-dory2-mosscoastowl-3cb8423f9/mosscoastowl.json) |
| maplefordthrush | [3cb8423f9](https://github.com/JDeun/relational-tool-memory/commit/3cb8423f9beec1f99824ecaf0f39766dadf7769e) | [467ff1d8e](https://github.com/JDeun/relational-tool-memory/commit/467ff1d8e8aa537607775757175234be8346bd8e) | [f30d56916](https://github.com/JDeun/relational-tool-memory/commit/f30d56916b8e422be10d77f2a4453fe9417e2577) | [코드](../research/evaluations/rtm_repair_memodaydory_maplefordthrush.py) · [검사](../tests/test_repair_memodaydory_maplefordthrush.py) · [결과](../research/results/rtm-dory2-maplefordthrush-3cb8423f9/maplefordthrush.json) |
| lakewoodkite | [9b8ea4181](https://github.com/JDeun/relational-tool-memory/commit/9b8ea41810c4f5c5575412ea5d9bec148d06d6fd) | [a1c09ed17](https://github.com/JDeun/relational-tool-memory/commit/a1c09ed17e85c071949620a3b3ace11cd41fc636) | [1378f022a](https://github.com/JDeun/relational-tool-memory/commit/1378f022a22e1ffa5b0bc961d020498127cc4663) | [코드](../research/evaluations/rtm_repair_memodaydory_lakewoodkite.py) · [검사](../tests/test_repair_memodaydory_lakewoodkite.py) · [결과](../research/results/rtm-dory2-lakewoodkite-9b8ea4181/lakewoodkite.json) |
| ashfieldchat | [9b8ea4181](https://github.com/JDeun/relational-tool-memory/commit/9b8ea41810c4f5c5575412ea5d9bec148d06d6fd) | [a1c09ed17](https://github.com/JDeun/relational-tool-memory/commit/a1c09ed17e85c071949620a3b3ace11cd41fc636) | [4777b074e](https://github.com/JDeun/relational-tool-memory/commit/4777b074e46e8cc2852aba48711e74c5fdc4f29f) | [코드](../research/evaluations/rtm_repair_memodaydory_ashfieldchat.py) · [검사](../tests/test_repair_memodaydory_ashfieldchat.py) · [결과](../research/results/rtm-dory2-ashfieldchat-9b8ea4181/ashfieldchat.json) |
| pineplainfalcon | [b88a4640b](https://github.com/JDeun/relational-tool-memory/commit/b88a4640bb6fec00640e3da37d4de6431a7647cf) | [4d5f75b63](https://github.com/JDeun/relational-tool-memory/commit/4d5f75b6365e5cf1080c508bc21800423d7a6950) | [408836e65](https://github.com/JDeun/relational-tool-memory/commit/408836e654bc893554b79cc46c94734c54ff3419) | [코드](../research/evaluations/rtm_repair_memodaydory_pineplainfalcon.py) · [검사](../tests/test_repair_memodaydory_pineplainfalcon.py) · [결과](../research/results/rtm-dory2-pineplainfalcon-b88a4640b/pineplainfalcon.json) |
| whiteriverdove | [b88a4640b](https://github.com/JDeun/relational-tool-memory/commit/b88a4640bb6fec00640e3da37d4de6431a7647cf) | [4d5f75b63](https://github.com/JDeun/relational-tool-memory/commit/4d5f75b6365e5cf1080c508bc21800423d7a6950) | [3ab017b66](https://github.com/JDeun/relational-tool-memory/commit/3ab017b669b5e2419f21878681f55aec88a66895) | [코드](../research/evaluations/rtm_repair_memodaydory_whiteriverdove.py) · [검사](../tests/test_repair_memodaydory_whiteriverdove.py) · [결과](../research/results/rtm-dory2-whiteriverdove-b88a4640b/whiteriverdove.json) |
| rivergladejay | [a0afb5889](https://github.com/JDeun/relational-tool-memory/commit/a0afb58898bda5f2d2c7bccd45f7cca183493836) | [4cbce5a8c](https://github.com/JDeun/relational-tool-memory/commit/4cbce5a8ce244df805132de0db64432a096aea14) | [a6c98b42c](https://github.com/JDeun/relational-tool-memory/commit/a6c98b42c1748e1ca903dd7a0d4a90a648e94c3b) | [코드](../research/evaluations/rtm_repair_memodaydory_rivergladejay.py) · [검사](../tests/test_repair_memodaydory_rivergladejay.py) · [결과](../research/results/rtm-dory2-rivergladejay-a0afb5889/rivergladejay.json) |
| pineshorewren | [a0afb5889](https://github.com/JDeun/relational-tool-memory/commit/a0afb58898bda5f2d2c7bccd45f7cca183493836) | [4cbce5a8c](https://github.com/JDeun/relational-tool-memory/commit/4cbce5a8ce244df805132de0db64432a096aea14) | [859bc4db2](https://github.com/JDeun/relational-tool-memory/commit/859bc4db269031406ead1b6b7c8098da3f168cda) | [코드](../research/evaluations/rtm_repair_memodaydory_pineshorewren.py) · [검사](../tests/test_repair_memodaydory_pineshorewren.py) · [결과](../research/results/rtm-dory2-pineshorewren-a0afb5889/pineshorewren.json) |

[CPU 48회](../research/results/rtm-dory2-lakewoodkite-cpu-9b8ea4181/measurements.json) · [64efe1cbd](https://github.com/JDeun/relational-tool-memory/commit/64efe1cbd54b03bc548929bb84df42062b1264c6) · SHA256 `87cb73f92e746143a966045b293871c8bd8e7c9051c5fec9856fe9b6928ced8c`

<details>
<summary>동결한 집계 20개와 CPU 기록을 검산하는 방법</summary>

macOS에서 Python 3.13.13과 NumPy 2.5.5를 사용했다. 저장소 루트에서 실행한다. 같은 환경에서 집계 파일을 바이트 단위로 비교한다. 마지막 명령은 이미 기록된 CPU 수치의 구조와 동일 계산 경로의 일치를 확인한다.

```sh
set -eu
export PYTHONPATH=research/evaluations:tests PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
tmp=$(mktemp -d)
python3 research/evaluations/rtm_repair_memodaydory_plainsnowfinch.py > "$tmp/plainsnowfinch.json"
cmp "$tmp/plainsnowfinch.json" research/results/rtm-dory2-plainsnowfinch-b05a9cbb4/plainsnowfinch.json
python3 research/evaluations/rtm_repair_memodaydory_stormhavenauk.py > "$tmp/stormhavenauk.json"
cmp "$tmp/stormhavenauk.json" research/results/rtm-dory2-stormhavenauk-b05a9cbb4/stormhavenauk.json
python3 research/evaluations/rtm_repair_memodaydory_cypressdunlin.py > "$tmp/cypressdunlin.json"
cmp "$tmp/cypressdunlin.json" research/results/rtm-dory2-cypressdunlin-4a838c562/cypressdunlin.json
python3 research/evaluations/rtm_repair_memodaydory_northridgeprinia.py > "$tmp/northridgeprinia.json"
cmp "$tmp/northridgeprinia.json" research/results/rtm-dory2-northridgeprinia-4a838c562/northridgeprinia.json
python3 research/evaluations/rtm_repair_memodaydory_heathcliffheron.py > "$tmp/heathcliffheron.json"
cmp "$tmp/heathcliffheron.json" research/results/rtm-dory2-heathcliffheron-f688b767f/heathcliffheron.json
python3 research/evaluations/rtm_repair_memodaydory_silverbirchteal.py > "$tmp/silverbirchteal.json"
cmp "$tmp/silverbirchteal.json" research/results/rtm-dory2-silverbirchteal-f688b767f/silverbirchteal.json
python3 research/evaluations/rtm_repair_memodaydory_oakbaypipit.py > "$tmp/oakbaypipit.json"
cmp "$tmp/oakbaypipit.json" research/results/rtm-dory2-oakbaypipit-15c129cfe/oakbaypipit.json
python3 research/evaluations/rtm_repair_memodaydory_alpinewaterchat.py > "$tmp/alpinewaterchat.json"
cmp "$tmp/alpinewaterchat.json" research/results/rtm-dory2-alpinewaterchat-15c129cfe/alpinewaterchat.json
python3 research/evaluations/rtm_repair_memodaydory_firhavenrail.py > "$tmp/firhavenrail.json"
cmp "$tmp/firhavenrail.json" research/results/rtm-dory2-firhavenrail-2333f6d50/firhavenrail.json
python3 research/evaluations/rtm_repair_memodaydory_redstoneweaver.py > "$tmp/redstoneweaver.json"
cmp "$tmp/redstoneweaver.json" research/results/rtm-dory2-redstoneweaver-2333f6d50/redstoneweaver.json
python3 research/evaluations/rtm_repair_memodaydory_highgrovefinch.py > "$tmp/highgrovefinch.json"
cmp "$tmp/highgrovefinch.json" research/results/rtm-dory2-highgrovefinch-d6fd376f5/highgrovefinch.json
python3 research/evaluations/rtm_repair_memodaydory_cloudharborhawk.py > "$tmp/cloudharborhawk.json"
cmp "$tmp/cloudharborhawk.json" research/results/rtm-dory2-cloudharborhawk-d6fd376f5/cloudharborhawk.json
python3 research/evaluations/rtm_repair_memodaydory_mosscoastowl.py > "$tmp/mosscoastowl.json"
cmp "$tmp/mosscoastowl.json" research/results/rtm-dory2-mosscoastowl-3cb8423f9/mosscoastowl.json
python3 research/evaluations/rtm_repair_memodaydory_maplefordthrush.py > "$tmp/maplefordthrush.json"
cmp "$tmp/maplefordthrush.json" research/results/rtm-dory2-maplefordthrush-3cb8423f9/maplefordthrush.json
python3 research/evaluations/rtm_repair_memodaydory_lakewoodkite.py > "$tmp/lakewoodkite.json"
cmp "$tmp/lakewoodkite.json" research/results/rtm-dory2-lakewoodkite-9b8ea4181/lakewoodkite.json
python3 research/evaluations/rtm_repair_memodaydory_ashfieldchat.py > "$tmp/ashfieldchat.json"
cmp "$tmp/ashfieldchat.json" research/results/rtm-dory2-ashfieldchat-9b8ea4181/ashfieldchat.json
python3 research/evaluations/rtm_repair_memodaydory_pineplainfalcon.py > "$tmp/pineplainfalcon.json"
cmp "$tmp/pineplainfalcon.json" research/results/rtm-dory2-pineplainfalcon-b88a4640b/pineplainfalcon.json
python3 research/evaluations/rtm_repair_memodaydory_whiteriverdove.py > "$tmp/whiteriverdove.json"
cmp "$tmp/whiteriverdove.json" research/results/rtm-dory2-whiteriverdove-b88a4640b/whiteriverdove.json
python3 research/evaluations/rtm_repair_memodaydory_rivergladejay.py > "$tmp/rivergladejay.json"
cmp "$tmp/rivergladejay.json" research/results/rtm-dory2-rivergladejay-a0afb5889/rivergladejay.json
python3 research/evaluations/rtm_repair_memodaydory_pineshorewren.py > "$tmp/pineshorewren.json"
cmp "$tmp/pineshorewren.json" research/results/rtm-dory2-pineshorewren-a0afb5889/pineshorewren.json
python3 research/evaluations/rtm_repair_memodaydory_lakewoodkite.py verify research/results/rtm-dory2-lakewoodkite-cpu-9b8ea4181/measurements.json
```

</details>
