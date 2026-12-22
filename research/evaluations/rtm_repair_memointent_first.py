def pairs() -> tuple:
    """Each group contains four tools or workflows with two distinct intents."""
    return (
        (
            "Source control",
            (
                "The reviewer checked which edits were staged for commit.",
                "The reviewer looked for local work still outside the staging area.",
                "Show me what would land if I save the revision as it stands.",
                "Which changes would be left behind if I recorded the revision now?",
            ),
            (
                "검토자는 커밋에 포함하도록 준비한 변경 사항을 확인했다.",
                "검토자는 작업 중인 수정 중 스테이징에서 빠진 부분을 살폈다.",
                "지금 이대로 버전을 남기면 어떤 내용이 들어갈지 보여 줘.",
                "어떤 수정이 이번 버전에 들어가지 않고 내 작업 공간에만 남을까?",
            ),
        ),
        (
            "Source control",
            (
                "A maintainer needed to know who last edited a disputed line.",
                "A maintainer needed to locate the revision that introduced a regression.",
                "I need to ask the most recent contributor to this bit of code about their reasoning. Who was it?",
                "Find where in the project history this feature stopped working.",
            ),
            (
                "유지보수 담당자는 논란이 된 줄을 마지막으로 고친 사람을 찾았다.",
                "유지보수 담당자는 잘 되던 기능이 망가진 시점의 커밋을 추적했다.",
                "이 부분을 가장 최근에 손본 분에게 의도를 물어보려면 누구에게 연락하면 될까?",
                "과거 버전을 거슬러 올라가서 언제부터 문제가 생겼는지 찾아 줘.",
            ),
        ),
        (
            "Source control",
            (
                "The author corrected a private commit before sending it for review.",
                "The team undid a published change while retaining the shared history.",
                "I caught a typo in my unsent work. Make it part of the same revision.",
                "Others already pulled the faulty patch. Record a cancellation everyone can fetch.",
            ),
            (
                "개발자는 검토를 요청하기 전에 비공개 커밋을 바로잡았다.",
                "팀은 공동 작업 이력을 보존하면서 이미 공개한 변경을 되돌렸다.",
                "아직 나만 보는 버전에서 오타를 찾았어. 별도 기록 없이 거기에 반영해 줘.",
                "동료들도 오류가 있는 패치를 받았어. 취소한 내역까지 다 같이 받을 수 있게 해 줘.",
            ),
        ),
        (
            "Source control",
            (
                "Support checked out the exact source used for a customer's installed release.",
                "Support tracked the moving tip of the maintenance branch.",
                "Recreate the code as it was when this product shipped, before any later fixes.",
                "I need to keep picking up new corrections as the maintainers publish them.",
            ),
            (
                "지원팀은 고객이 설치한 배포판을 만들 때 쓴 소스를 가져왔다.",
                "지원팀은 유지보수 브랜치가 갱신될 때마다 최신 지점을 따라갔다.",
                "이 제품이 처음 출하된 당시의 코드로 재현해 줘. 그 후에 나온 수정은 빼고.",
                "담당자들이 앞으로도 결함을 고칠 때마다 그 내용을 계속 받아보고 싶어.",
            ),
        ),
        (
            "Build",
            (
                "The compiler produced a package tuned for speed in production.",
                "The compiler kept the program easy to inspect in a debugger.",
                "Customers care about how quickly this runs under heavy use. Prepare it for them.",
                "I need to step through the code and watch local variables during the crash.",
            ),
            (
                "컴파일러로 운영 환경에서 실행 속도를 높인 패키지를 만들었다.",
                "컴파일러로 디버거에서 프로그램 상태를 살피기 쉬운 산출물을 만들었다.",
                "사용자가 몰려도 빨리 동작하는 게 중요해. 고객에게 전달할 판을 준비해 줘.",
                "문제가 터질 때까지 코드를 한 줄씩 따라가며 지역 변수의 값을 보고 싶어.",
            ),
        ),
        (
            "Build",
            (
                "The build engineer suspected leftover artifacts from an earlier run.",
                "The engineer reused valid intermediate results to shorten the edit cycle.",
                "Rule out stale generated files by starting from a completely fresh workspace.",
                "I only touched a small part. Save time by keeping everything else that still works.",
            ),
            (
                "빌드 담당자는 이전 실행에서 남은 산출물이 원인이라고 의심했다.",
                "빌드 담당자는 유효한 중간 결과를 재사용해 수정 주기를 단축했다.",
                "오래된 생성 파일의 영향을 배제하도록 빈 작업 공간에서 새로 시작해 줘.",
                "일부만 손봤어. 멀쩡한 부분까지 다시 만드느라 시간을 쓰고 싶지 않아.",
            ),
        ),
        (
            "Build",
            (
                "The developer compiled a utility for the workstation doing the build.",
                "The developer prepared a binary for a device with a different processor.",
                "I want to launch the finished program right here on my development machine.",
                "This laptop will do the work, but the result has to run on the embedded board.",
            ),
            (
                "개발자는 빌드를 수행하는 컴퓨터용으로 유틸리티를 컴파일했다.",
                "개발자는 프로세서 종류가 다른 장치에서 쓸 실행 파일을 준비했다.",
                "완성되면 지금 작업 중인 이 기계에서 곧바로 띄우고 싶어.",
                "만드는 건 이 노트북에서 하고 실제로 돌릴 곳은 임베디드 보드야.",
            ),
        ),
        (
            "Build",
            (
                "The package manager explored newer compatible dependency releases.",
                "The package manager reproduced the dependency set approved by the team.",
                "Check how far we can upgrade our libraries without breaking declared constraints.",
                "Use precisely what passed review so a fresh installation cannot drift.",
            ),
            (
                "패키지 관리자로 호환되는 더 최신 의존성 버전을 탐색했다.",
                "패키지 관리자로 팀이 승인한 의존성 구성을 그대로 재현했다.",
                "명시된 제약을 어기지 않고 라이브러리를 어디까지 올릴 수 있는지 알아봐 줘.",
                "새로 설치해도 차이가 없게 검토를 통과했던 것과 정확히 맞춰 줘.",
            ),
        ),
        (
            "Deployment",
            (
                "An operator reviewed the proposed changes without modifying the cluster.",
                "An operator applied the approved configuration to the running service.",
                "Before I sign off, show the impact while leaving the environment untouched.",
                "The review is complete. Put the agreed settings into effect for users now.",
            ),
            (
                "운영자는 클러스터를 변경하지 않고 제안된 작업 내역만 살폈다.",
                "운영자는 승인된 설정을 서비스가 동작 중인 환경에 적용했다.",
                "결재 전에 영향만 보여 줘. 지금 돌아가는 상태는 건드리지 말아 줘.",
                "검토가 끝났어. 합의한 내용이 이제 사용자에게 실제로 반영되게 해 줘.",
            ),
        ),
        (
            "Deployment",
            (
                "The release engineer enabled the feature for the entire customer base.",
                "The release engineer limited exposure to a small pilot group.",
                "Make this available to everyone who signs in, including existing accounts.",
                "Let a few volunteers try it while the rest keep their usual experience.",
            ),
            (
                "릴리스 담당자는 모든 고객이 새 기능을 쓸 수 있도록 열었다.",
                "릴리스 담당자는 소규모 시범 참여자에게만 이용을 허용했다.",
                "기존 계정까지 포함해서 로그인한 사람이라면 누구나 접근하게 해 줘.",
                "몇 명의 지원자만 써 보고 나머지는 평소와 똑같이 이용했으면 해.",
            ),
        ),
        (
            "Deployment",
            (
                "During a rollout the operator froze progress and kept the current mix of versions.",
                "During a rollout the operator restored the previous stable version everywhere.",
                "Stop the expansion while we investigate. Leave updated machines as they are.",
                "Get every machine back to the last known good release, including those already updated.",
            ),
            (
                "배포 도중 운영자는 버전이 섞인 상태를 유지하며 진행을 멈췄다.",
                "배포 도중 운영자는 전체 서버를 직전 안정판으로 복구했다.",
                "원인을 조사할 동안 확대를 보류해 줘. 이미 바뀐 장비는 그대로 둬.",
                "이미 바뀐 장비까지 빠짐없이 마지막으로 정상이었던 시점으로 돌려 줘.",
            ),
        ),
        (
            "Deployment",
            (
                "A scheduled job was suspended until the maintenance window ended.",
                "A scheduled job was started on demand outside its usual timetable.",
                "Keep this task from firing automatically while the team services the system.",
                "I need a fresh run right away instead of waiting for the next scheduled slot.",
            ),
            (
                "정기 작업을 점검이 끝날 때까지 일시 중지했다.",
                "정기 작업을 평소 일정과 별개로 필요할 때 직접 실행했다.",
                "팀이 시스템을 손보는 동안 이 일이 자동으로 시작되지 않게 해 줘.",
                "다음 차례를 기다리지 말고 지금 바로 새로 돌려 줘.",
            ),
        ),
        (
            "Logs",
            (
                "The on-call engineer reconstructed events around a past interruption.",
                "The on-call engineer followed incoming entries as they were written.",
                "Pull the messages from the period when customers lost access yesterday.",
                "Keep this view updating as the service handles more requests.",
            ),
            (
                "당직자는 과거 장애 전후에 벌어진 일을 기록에서 재구성했다.",
                "당직자는 새 로그가 쌓이는 대로 내용을 계속 지켜봤다.",
                "어제 고객이 접속할 수 없었던 시간대의 메시지를 가져와 줘.",
                "서비스가 요청을 더 처리할 때마다 이 화면이 알아서 갱신되게 해 줘.",
            ),
        ),
        (
            "Logs",
            (
                "The analyst examined one service across many customer requests.",
                "The analyst traced a single request across several services.",
                "Is this component failing for other users too? Focus on everything it handled.",
                "Follow this customer's transaction through every component it visited.",
            ),
            (
                "분석가는 여러 고객 요청을 모아 특정 서비스의 기록을 살폈다.",
                "분석가는 여러 서비스를 거친 단일 요청의 흐름을 추적했다.",
                "이 구성 요소가 다른 사용자에게도 문제를 일으키는지 여기서 처리한 건을 모두 보여 줘.",
                "이 고객의 거래가 지나간 곳마다 어떤 일이 있었는지 끝까지 이어서 보여 줘.",
            ),
        ),
        (
            "Logs",
            (
                "Support exported a sanitized trace for an outside vendor.",
                "Support preserved the original trace for a restricted internal investigation.",
                "Prepare a copy we can share with a partner without exposing personal details.",
                "The authorized response team needs an unaltered record for evidence.",
            ),
            (
                "지원팀은 외부 업체에 전달할 추적 기록에서 개인정보를 가렸다.",
                "지원팀은 접근이 제한된 내부 조사를 위해 추적 기록 원본을 보존했다.",
                "개인을 알아볼 단서가 드러나지 않게 협력사와 공유할 사본을 만들어 줘.",
                "권한이 있는 대응팀에서 증거로 쓸 거라 한 군데도 손대지 않은 자료가 필요해.",
            ),
        ),
        (
            "Logs",
            (
                "The investigator inspected individual failures in chronological order.",
                "The investigator ranked recurring failure patterns by frequency.",
                "Show each incident in sequence so I can see what happened just before the next.",
                "Which kinds of errors account for most of the alerts? Combine repeated examples.",
            ),
            (
                "조사자는 발생 시각 순으로 개별 실패 사례를 살폈다.",
                "조사자는 반복되는 실패 유형을 빈도에 따라 정렬했다.",
                "다음 사건 직전에 무슨 일이 있었는지 알 수 있게 하나씩 차례로 보여 줘.",
                "어떤 오류가 알림의 대부분을 차지하는지 비슷한 사례끼리 묶어서 보여 줘.",
            ),
        ),
        (
            "Testing",
            (
                "The runner retried cases marked unsuccessful in the preceding suite run.",
                "The runner selected cases affected by the latest source edits.",
                "Check whether the tests that went red yesterday are still broken.",
                "Use what I just changed to decide which checks are relevant, regardless of past results.",
            ),
            (
                "테스트 실행기는 직전 검사에서 실패로 표시된 사례를 재시도했다.",
                "테스트 실행기는 최근 소스 편집의 영향을 받는 사례를 선별했다.",
                "어제 빨간불이 들어왔던 항목들이 여전히 문제인지 확인해 줘.",
                "지난 결과와 관계없이 내가 방금 고친 부분을 기준으로 필요한 검사를 골라 줘.",
            ),
        ),
        (
            "Testing",
            (
                "The integration suite exercised a real upstream service in its sandbox.",
                "The integration suite replaced the upstream service with a controlled stand-in.",
                "Confirm that our client works with the provider's own test environment.",
                "Simulate a predictable reply locally so the checks work even if the provider is offline.",
            ),
            (
                "통합 시험에서 연동 업체가 운영하는 실제 시험용 서비스와 통신했다.",
                "통합 시험에서 외부 서비스를 동작을 제어할 수 있는 대역으로 교체했다.",
                "상대 회사가 제공하는 검증 환경에 우리 클라이언트가 제대로 연결되는지 봐 줘.",
                "상대 서버가 꺼져 있어도 검사할 수 있게 예상한 응답을 여기서 흉내 내 줘.",
            ),
        ),
        (
            "Testing",
            (
                "The team ended the suite as soon as a check failed.",
                "The team completed the suite to collect every failure in the report.",
                "Save compute by stopping once we know this change cannot pass.",
                "Keep going after errors so I get the full list of problems in one run.",
            ),
            (
                "팀은 검사 중 하나라도 실패하면 즉시 시험을 종료했다.",
                "팀은 보고서에 모든 실패를 담으려고 시험을 끝까지 진행했다.",
                "이 변경이 통과할 수 없다는 게 확인되면 더는 연산을 쓰지 않게 멈춰 줘.",
                "한 번 돌려서 문제 목록을 빠짐없이 받도록 오류가 나도 계속해 줘.",
            ),
        ),
        (
            "Testing",
            (
                "The performance harness applied steady traffic for an extended period.",
                "The performance harness measured recovery after an abrupt burst of traffic.",
                "Look for slow resource leaks during hours of ordinary activity.",
                "Find out how quickly the system settles after a sudden rush of visitors.",
            ),
            (
                "성능 시험 도구로 오랜 시간 일정한 부하를 유지했다.",
                "성능 시험 도구로 요청이 순간적으로 폭증한 뒤의 회복을 측정했다.",
                "평소처럼 몇 시간 동안 사용하면 자원이 조금씩 새는지 알아봐 줘.",
                "사람이 갑자기 몰렸다 빠진 뒤 얼마 만에 다시 안정되는지 보고 싶어.",
            ),
        ),
        (
            "Database",
            (
                "The analyst subscribed to ongoing changes in the source tables.",
                "The analyst took a consistent snapshot for a reproducible report.",
                "Keep the dashboard in sync as records are added or edited.",
                "Give me a frozen view that will still yield the same figures when I rerun the analysis.",
            ),
            (
                "분석가는 원본 테이블에서 발생하는 변경 사항을 계속 구독했다.",
                "분석가는 보고서를 재현할 수 있도록 특정 시점의 일관된 사본을 확보했다.",
                "항목을 추가하거나 고칠 때마다 대시보드에도 따라 반영되게 해 줘.",
                "나중에 다시 분석해도 수치가 똑같이 나오도록 지금 상태를 고정해 줘.",
            ),
        ),
        (
            "Database",
            (
                "The engineer inspected the optimizer's estimate without executing the query.",
                "The engineer measured the actual work done by the query on a test copy.",
                "Show how the database intends to find these rows. Do not run the search.",
                "Try it against the rehearsal dataset and tell me what time each stage really took.",
            ),
            (
                "엔지니어는 쿼리를 실행하지 않고 최적화기가 추산한 계획만 살폈다.",
                "엔지니어는 시험용 사본에서 쿼리가 실제로 수행한 작업을 측정했다.",
                "데이터베이스가 자료를 어떤 경로로 찾으려는지만 보여 줘. 조회 자체는 하지 마.",
                "연습용 데이터로 한번 돌려 보고 단계마다 정말 얼마나 걸렸는지 알려 줘.",
            ),
        ),
        (
            "Database",
            (
                "The import job kept valid rows and isolated records that failed validation.",
                "The import job required the entire batch to succeed as a single transaction.",
                "Preserve the good entries even if some submissions need to be fixed later.",
                "If anything is rejected, the database must look exactly as it did before this upload.",
            ),
            (
                "가져오기 작업에서 유효한 행은 저장하고 검증에 실패한 행만 따로 분리했다.",
                "가져오기 작업에서 묶음 전체가 단일 트랜잭션으로 성공해야 한다는 조건을 뒀다.",
                "일부 신청서를 나중에 고쳐야 해도 문제가 없는 건 남겨 줘.",
                "하나라도 거절되면 이번 업로드 전과 데이터베이스 상태가 완전히 같아야 해.",
            ),
        ),
        (
            "Database",
            (
                "An administrator compared table definitions between environments.",
                "An administrator compared stored record values between environments.",
                "Check whether the column types and constraints match, ignoring the contents.",
                "Find entries whose contents differ despite both systems having the same layout.",
            ),
            (
                "관리자는 환경 간에 테이블 정의가 다른지 비교했다.",
                "관리자는 환경 간에 저장된 레코드의 값이 다른지 비교했다.",
                "내용은 신경 쓰지 말고 열의 자료형과 제약 조건이 일치하는지 봐 줘.",
                "구조는 같은데 두 시스템에서 실제 내용이 달라진 항목을 찾아 줘.",
            ),
        ),
        (
            "Network",
            (
                "The operator examined the address returned by the workstation's configured resolver.",
                "The operator checked the domain's answer from its authoritative name servers.",
                "What destination will applications on this computer get through their usual lookup?",
                "Ask the servers responsible for publishing the domain directly, skipping local caches.",
            ),
            (
                "운영자는 업무용 컴퓨터에 설정된 이름 해석기가 돌려주는 주소를 확인했다.",
                "운영자는 도메인의 권한 있는 네임서버에서 응답을 확인했다.",
                "이 기계의 앱이 평소 방식대로 이름을 조회하면 어디로 연결될까?",
                "내부 캐시를 거치지 말고 해당 도메인 정보를 관리하는 곳에 직접 물어봐 줘.",
            ),
        ),
        (
            "Network",
            (
                "The diagnostic tool located delays along the intermediate network path.",
                "The diagnostic tool tracked end-to-end latency over repeated attempts.",
                "Where between here and the destination does the traffic start slowing down?",
                "I only need to know how much the total round trip varies from try to try.",
            ),
            (
                "진단 도구로 네트워크 중간 경로에서 지연이 발생하는 구간을 찾았다.",
                "진단 도구로 양 끝 지점 사이의 응답 시간을 여러 차례 측정했다.",
                "여기서 목적지까지 가는 도중 어디부터 전송이 느려지는지 짚어 줘.",
                "전체 왕복 시간이 시도할 때마다 얼마나 달라지는지만 알고 싶어.",
            ),
        ),
        (
            "Network",
            (
                "The client recorded the initial redirect response from the web server.",
                "The client followed redirects to inspect the eventual destination.",
                "Show where the original address sends visitors, without continuing the journey.",
                "Keep going through any forwarding steps and show the page a visitor finally reaches.",
            ),
            (
                "클라이언트는 웹 서버가 보내는 최초의 리디렉션 응답을 기록했다.",
                "클라이언트는 리디렉션을 따라가 최종 목적지를 확인했다.",
                "처음 주소가 방문자에게 어디로 가라고 안내하는지만 보여 줘. 실제로 이동하지는 마.",
                "중간에 주소가 몇 번 바뀌든 계속 따라가서 방문자가 결국 보는 페이지를 보여 줘.",
            ),
        ),
        (
            "Network",
            (
                "The benchmark reused an established connection for successive requests.",
                "The benchmark opened a fresh connection for each request.",
                "Measure the cost of ongoing traffic once the session is already warm.",
                "Include the overhead of starting a session every time so we can estimate new arrivals.",
            ),
            (
                "벤치마크에서 연속 요청을 보낼 때 이미 맺은 연결을 재사용했다.",
                "벤치마크에서 요청을 보낼 때마다 별도의 연결을 새로 맺었다.",
                "세션이 준비된 뒤 통신을 이어가는 데 드는 비용만 재고 싶어.",
                "신규 방문자의 부담을 추정하도록 매번 통신을 시작하는 과정도 포함해 줘.",
            ),
        ),
        (
            "File management",
            (
                "The archive utility preserved symbolic links as references.",
                "The archive utility included the files that symbolic links pointed to.",
                "After extraction, these shortcuts should still point to their original locations.",
                "Pack the actual contents so the recipient can read them without the original targets.",
            ),
            (
                "압축 도구는 심볼릭 링크를 참조 형태로 보관했다.",
                "압축 도구는 심볼릭 링크가 가리키는 파일을 묶음에 포함했다.",
                "압축을 풀어도 이 바로가기들이 원래 위치를 계속 가리키게 해 줘.",
                "받는 사람이 원본 경로에 접근할 수 없어도 자료를 읽도록 실제 내용을 담아 줘.",
            ),
        ),
        (
            "File management",
            (
                "The search utility matched text inside documents.",
                "The search utility matched file names regardless of contents.",
                "Locate every document that mentions this topic, even if its title gives no clue.",
                "Look only at what each item is called. Leave the documents unopened.",
            ),
            (
                "검색 도구로 문서 본문에서 일치하는 표현을 찾았다.",
                "검색 도구로 내용과 무관하게 파일 이름이 일치하는 항목을 찾았다.",
                "제목만 봐서는 알 수 없어도 이 주제를 언급한 자료를 빠짐없이 모아 줘.",
                "각 항목이 어떤 명칭으로 저장됐는지만 살피고 문서는 열지 마.",
            ),
        ),
        (
            "File management",
            (
                "The copy operation preserved original permissions on the destination files.",
                "The copy operation let new files inherit access rules from the destination folder.",
                "The same people should be able to read and edit each item after the transfer.",
                "Treat the incoming documents like anything else created in the team directory.",
            ),
            (
                "복사 작업에서 대상 파일에 원래 접근 권한을 그대로 남겼다.",
                "복사 작업에서 새 파일이 대상 폴더의 접근 규칙을 물려받게 했다.",
                "자료를 옮겨도 각 항목을 읽거나 수정할 수 있는 사람이 달라지면 안 돼.",
                "들어오는 문서도 팀 디렉터리에서 직접 만든 자료와 똑같은 권한을 갖게 해 줘.",
            ),
        ),
        (
            "File management",
            (
                "The backup utility kept older copies of documents that had since changed.",
                "The backup utility kept only the latest contents of each document.",
                "I may need to recover an earlier draft even after several rounds of editing.",
                "Save space by retaining just the current version whenever I update a file.",
            ),
            (
                "백업 도구는 문서가 바뀌어도 예전 사본을 보존했다.",
                "백업 도구는 문서마다 가장 최근에 저장한 내용만 보관했다.",
                "여러 번 고친 뒤에도 중간에 작성한 초안을 되찾을 수 있어야 해.",
                "공간을 아끼고 싶으니 파일을 수정할 때마다 현재 버전 하나만 남겨 줘.",
            ),
        ),
    )
