# R7802 첫 채점 기각

[고정한 정책과 원래 채점기](https://github.com/JDeun/relational-tool-memory/commit/8a09cf0c2d22d1c2b897dd09f855a53eb126df71)에서 출발해 정책 해시와 커밋을 채워 실행한 [코드](first-score.py.txt), [메타데이터](rtm-autoresearch-7802-prefix-repair-memointentnoise-score.json)와 [수치 배열](rtm-autoresearch-7802-prefix-repair-memointentnoise-score.npz)을 보존했다. 이 배열은 채택 판정에서 제외했다. 메타데이터 SHA-256은 `76917abff5b328ec2922772f8fa65d593e2cc6aacb29a813295ffdbb1a48c7e5`다.

R7803이 과제군별 지표 57,600개 중 31,800개에서 차이를 찾아 중단했다. 최대 절대 차이는 0.1875였다. 오른쪽을 확인한 경우 왼쪽의 과거 판단을 유지해야 하는데 오른쪽 과거 판단을 읽었다. 반대 방향에서도 같은 오류가 있었다. 어느 쪽을 선택하든 과거 판단이 맞는 합성 예로는 이 오류를 탐지하지 못했다.

[수정한 채점기](../../../evaluations/rtm_repair_memointentnoise_score.py)는 양쪽을 각각 추적한다. [비대칭 입력 회귀 시험](../../../../tests/test_repair_memointentnoise_score.py)을 추가하고 원래의 독립 검산기를 그대로 적용했다. 선택과 기준은 바꾸지 않았다. [정정 결과](../../rtm-autoresearch-7802-prefix-repair-memointentnoise-score.json)는 R7803과 일치했다.
