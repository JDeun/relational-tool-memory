# R8916 첫 실행 중단 기록

입력과 코드 [a26cc3e1](https://github.com/JDeun/relational-tool-memory/commit/a26cc3e1a057de3757669fe3c11bf13153ebc379)를 사용했다. Qwen은 진단까지 저장했다. Gemma는 선형 판독기 학습용 은닉 상태를 모을 때 다음 검사에서 종료 코드 1로 중단됐다. 출력 폴더는 비어 있었다. 원격 작업 폴더와 실행 로그는 그대로 보존했다.

```text
rtm_repair_memodaythin_layer.py, line 134, in finish
    raise ValueError("Block sequence changed")
ValueError: Block sequence changed
```

설치된 Gemma 구현은 KV를 공유하는 층에 들어갈 때 logits_to_keep가 1이면 열을 하나만 남긴다. 행별 마지막 실제 토큰이 서로 다르므로 오른쪽 패딩의 마지막 열을 사용하면 안 된다. 이 속성이 있는 모델의 조기 판독에 logits_to_keep=0을 주어 전체 열을 유지한다. 길이가 다른 두 행의 회귀 검사를 추가했다. 새 폴더에서 Gemma만 다시 실행하고, 앞서 끝난 Qwen의 원본을 해시로 대조한다. 숫자 직접 경로와 판정 기준은 그대로 둔다.
