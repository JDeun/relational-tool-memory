# R9307 첫 측정 중단 기록

무작위로 섞은 첫 회차에서 0번 방식이 실행되기 전에 다른 방식이 초기화되지 않은 출처 배열을 비교했다. 측정기는 첫 회차 도중 아래 검증 오류로 중단됐다. JSON 및 NPZ를 만들지 않았고 이 실행의 시간을 쓰지 않았다.

```text
Traceback (most recent call last):
  File "research/evaluations/rtm_repair_memodayreusefull_measure.py", line 274, in <module>
    main(*map(Path, sys.argv[1:]))
  File "research/evaluations/rtm_repair_memodayreusefull_measure.py", line 251, in main
    raw = measure(block)
          ^^^^^^^^^^^^^^
  File "research/evaluations/rtm_repair_memodayreusefull_measure.py", line 208, in measure
    raise ValueError("Unequal relation evidence")
ValueError: Unequal relation evidence
```

기준을 기록하는 조건을 `if not j and not arm`에서 `if j == 0 and arm == order[0]`으로 바꿨다. 첫 실행 경로를 기준으로 모든 시점의 출처를 저장하고 이후 모든 경로와 대조한다. 같은 등록 시드, 순서 및 채택 기준으로 빈 결과 폴더에서 다시 측정했다.
