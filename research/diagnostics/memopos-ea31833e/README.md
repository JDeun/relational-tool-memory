# 위치 실험의 첫 실행 보존본

코드 `ea31833e6c1fe8a614ff4cd86d4e5ade6ab864b1`에서 GB10으로 얻은 두 모델의 채점 전 배열이다. 최초 메타데이터의 matched replay는 중립과 내부 경로에는 맞지만 외부 경로에는 적용되지 않았다. 외부 경로는 원래의 최종 상태에서 출발했다. [정정 사유](../../research-history/experience-trust-followup.md#r74897490-채점-전-구현-정정)와 함께 보존한다. 본 시험은 중립과 외부 판독이 같은 재계산 상태에서 출발하는 수정본의 결과로만 판정한다.

SHA-256 검증은 이 디렉터리에서 실행한다.

```sh
shasum -a 256 -c <<'HASH'
ca69a7138846bdd04ddeedf1e24bd5d6de048f966ee4849a8aca13cd860c0942  rtm-autoresearch-7489-prefix-repair-memopos-qwen.json
73c8c26e52abb4c7802b552182d8e2d4c60ef5a42cc061413c957eaf0e40ea20  rtm-autoresearch-7489-prefix-repair-memopos-qwen.npz
d34e7b8f42f42334c5d882358c777b7ff9b9d7d1f4d15dca7d0c6665e164ff31  rtm-autoresearch-7490-prefix-repair-memopos-gemma.json
a6eeb0b1bcbc68ea6215ad0fc0c57d3d313f7cc6e6a1e0f89c282d8c6f65b116  rtm-autoresearch-7490-prefix-repair-memopos-gemma.npz
HASH
```
