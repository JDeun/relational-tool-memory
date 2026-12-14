# 수정 SQLite를 포함한 ARM64 배포 이미지

## 실행 384 사전 등록

정책 조건부 실행의 단기 부하에서 시험한 SQLite 3.51.3을 별도 컨테이너 계층으로 재현한다. 기반 RTM 이미지는 기존 Dockerfile에서 빌드한다. 공급 파일의 공개 SHA3-256과 런타임 `sqlite_source_id()`를 대조한다. Mac의 Linux ARM64 런타임에서 새 이미지가 수정 버전을 동적으로 불러오는지와 수집 읽기·쓰기, 실행권 재발급 거부 및 그룹 커밋을 검증한다. 이 시험의 채택 범위는 배포 아티팩트와 기능 회귀이며, GB10의 전체 부하 기준은 별도 시험을 사용한다.

## 실행 384 결과

SQLite 배포 압축본과 공개 릴리스에 표시된 `sqlite3.c` 해시는 서로 다른 파일에 대한 값이다. 최초 빌드는 압축본을 C 소스 기준으로 검사해서 중단됐다. GB10에서 검증한 같은 압축본 해시와 공식 C 소스 해시를 각각 고정하고 다시 빌드했다. Docker 레지스트리의 메타데이터 응답이 지연돼, 기본 Dockerfile과 같은 다이제스트의 Python 레이어를 로컬 OCI 입력으로 사용했다. [공식 C 소스 해시 및 Source ID](https://sqlite.org/releaselog/3_51_3.html) · [Docker의 OCI 빌드 컨텍스트](https://docs.docker.com/reference/cli/docker/buildx/build/#additional-build-contexts---build-context)

Mac의 Linux ARM64 이미지에서 UID 10001로 서비스가 실행되고 고정 SQLite 3.51.3의 Source ID를 보고했다. 섀도 원장·실행권·실패 커밋 복구를 포함한 47개 검사와 서비스 계약 7개 검사가 통과했다. 임의 고객 입력이나 GB10 하드웨어의 성능 판정은 이 이미지 시험에 포함하지 않았다. [이미지 식별자와 집계](../research/results/rtm-autoresearch-384.json)
