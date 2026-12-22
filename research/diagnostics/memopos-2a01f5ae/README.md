# 동일 특징에서 쓰기 신호 검사 실패

실행 코드 `2a01f5aea24222142999bb110ab47a538aebad65`로 GB10에서 얻었다. 중립 재계산과 외부 판독의 출발 상태는 같다. 정확히 같은 두 보기에서 내부 변화량이 0이라는 조건을 만족하지 못해 채점에서 제외했다. 새 특징의 7번 쌍(0부터 시작)에서 두 모델의 내부 로짓 최대 변화는 각각 0.00000190735였다. 학습 결과와 비동점 행을 대조할 수 있도록 전체 원본을 보존한다.

```sh
shasum -a 256 -c <<'HASH'
3322200e8572b9f98dc0c13ef0366ce979c56061b72ca6a2fa2301c3e369a71d  rtm-autoresearch-7489-prefix-repair-memopos-qwen.json
dd1d642059a93026de9e189ebe50a1856cef952327b823d15f2d4c7be50ec755  rtm-autoresearch-7489-prefix-repair-memopos-qwen.npz
abd163ed93adfe90f5dc13426a360cd95d4e7a4f9be15b42b3332159fd2006a3  rtm-autoresearch-7490-prefix-repair-memopos-gemma.json
0f8fedf3a6b379aed31e0e2f4ce991029aaeb87147496e62673bd19abc1d83e2  rtm-autoresearch-7490-prefix-repair-memopos-gemma.npz
HASH
```
