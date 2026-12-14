# 가설 슬롯의 서비스 준비와 보정 복원

기존 선택형 실행기 판독은 처음 만나는 문맥에 대한 Qwen 확률 보정을 요청 처리 중에 만든다. 맥의 통제 리허설에서는 처음 요청이 10초 소켓 한도를 넘었다. 실행 355는 가설 기능을 승인한 스코프에서만 네 문맥의 보정을 준비 단계에서 계산하고, 체크포인트와 판독 구현 및 환경에 묶인 검증 자료를 재시작과 백업에서 사용한다. 값의 범위와 단조 증가 조건이 깨진 저장본은 재계산한다. [실행기 판독 계약과 구조](../docs/schema-discovery.md#실행기용-가설-판독) · [15분 부하 원본 데이터](../research/results/rtm-autoresearch-354.json)

| 실행 호스트 | 새 원장의 준비 시간 | 활성 원장 재기동 | 백업 준비 | 준비 뒤 첫 OpenAPI / MCP 판독 |
| --- | ---: | ---: | ---: | ---: |
| 맥 ARM64 | 74.90초 | 10.83초 | 9.68초 | 2.14초 / 2.30초 |
| GB10 ARM64 | 10.56초 | 4.03초 | 3.90초 | 0.39초 / 0.39초 |

각 호스트에서 처음 보정을 한 번 계산하고, 활성 원장과 백업에서 두 번 복원했다. 두 실제 전송의 42개 잠정 확률, 22개 실행 확인 판정과 22개 승인 밖 별칭 보류가 유지됐다. 강제 종료 뒤 현재 증거와 세 원장의 리비전을 재생했다. 시험은 첫 판독 10초 기준을 통과했다. 제품 예열 변경은 [PR 232](https://github.com/JDeun/relational-tool-memory/pull/232)에서 관리한다. 승인된 고객 표본은 0건이다. [맥 결과](../research/results/rtm-autoresearch-355-mac.json) · [GB10 결과](../research/results/rtm-autoresearch-355-gb10.json)

실행한 코드는 [d30ab1a](https://github.com/JDeun/relational-tool-memory/commit/d30ab1a)이고 별도 실행기는 [f207dcc](https://github.com/JDeun/relational-tool-memory/commit/f207dcc)다. 맥 결과 SHA-256은 5faf4b8b5a10a82e4b5a3a2f6a61104c92826ca8f597ba292c18ef55d7a48881, GB10 결과 SHA-256은 a9174774779602ae9f049207a83c5f1e8aad227d4e6cef0f1d052c0031a8be50이다.
