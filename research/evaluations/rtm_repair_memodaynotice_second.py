"""Bilingual reports on software and workplace tasks."""

ROWS = (
    (
        (
            "Did the latest completed build of the desktop app succeed?",
            "The latest desktop app build finished successfully.",
            "The latest desktop app build ended in failure.",
            "The most recent desktop build was a success.",
            "The latest attempt to build the desktop app failed.",
        ),
        (
            "가장 최근에 완료된 데스크톱 앱 빌드는 성공했나요?",
            "최근 데스크톱 앱 빌드가 성공적으로 끝났습니다.",
            "최근 데스크톱 앱 빌드는 실패로 끝났습니다.",
            "가장 최근의 데스크톱 앱 빌드는 성공이었습니다.",
            "데스크톱 앱을 빌드하려던 가장 최근의 시도가 실패했습니다.",
        ),
    ),
    (
        (
            "Is the invoice export missing from the downloads folder?",
            "The downloads folder does not contain the exported invoice.",
            "The exported invoice is in the downloads folder.",
            "The exported invoice is absent from the downloads folder.",
            "The downloads folder holds the invoice export.",
        ),
        (
            "다운로드 폴더에 내보낸 청구서 파일이 빠져 있나요?",
            "다운로드 폴더에 내보낸 청구서 파일이 없습니다.",
            "내보낸 청구서 파일은 다운로드 폴더에 있습니다.",
            "다운로드 폴더에서 내보낸 청구서 파일이 누락된 상태입니다.",
            "다운로드 폴더에 청구서 내보내기 파일이 들어 있습니다.",
        ),
    ),
    (
        (
            "Is automatic retry enabled for the nightly import?",
            "The nightly import retries automatically after a failure.",
            "Automatic retries are disabled for the nightly import.",
            "Automatic retry is turned on for the nightly import.",
            "The nightly import will not retry automatically upon failure.",
        ),
        (
            "야간 가져오기 작업에 자동 재시도가 설정되어 있나요?",
            "야간 가져오기 작업은 실패하면 자동으로 다시 시도합니다.",
            "야간 가져오기 작업의 자동 재시도 기능은 꺼져 있습니다.",
            "야간 가져오기 작업에 자동 재시도 기능이 켜져 있습니다.",
            "야간 가져오기 작업은 실패해도 자동으로 재시도하지 않습니다.",
        ),
    ),
    (
        (
            "Does the saved draft include the revised headline?",
            "The revised headline appears in the saved draft.",
            "The revised headline is missing from the saved draft.",
            "The saved draft retains the change to the headline.",
            "The saved draft does not include the headline revision.",
        ),
        (
            "저장된 초안에 수정한 제목이 반영되어 있나요?",
            "저장된 초안에 수정한 제목이 보입니다.",
            "저장된 초안에서 수정한 제목이 빠져 있습니다.",
            "저장된 초안에 제목을 바꾼 내용이 그대로 남아 있습니다.",
            "저장된 초안에는 제목 수정 사항이 반영되지 않았습니다.",
        ),
    ),
    (
        (
            "Is syncing paused for the project folder?",
            "Synchronization of the project folder is temporarily paused.",
            "The project folder is actively syncing right now.",
            "The project folder shows a paused sync status.",
            "Syncing for the project folder is not paused.",
        ),
        (
            "프로젝트 폴더의 동기화가 일시 중지된 상태인가요?",
            "프로젝트 폴더 동기화가 잠시 멈춰 있습니다.",
            "지금 프로젝트 폴더를 동기화하는 중입니다.",
            "프로젝트 폴더의 동기화 상태가 일시 중지로 표시됩니다.",
            "프로젝트 폴더의 동기화는 일시 중지된 상태가 아닙니다.",
        ),
    ),
    (
        (
            "Is screen sharing disabled for the current meeting?",
            "The current meeting settings do not allow screen sharing.",
            "Screen sharing is enabled in the current meeting.",
            "Screen sharing is switched off for this meeting.",
            "The settings for this meeting permit screen sharing.",
        ),
        (
            "현재 회의에서 화면 공유 기능이 비활성화되어 있나요?",
            "현재 회의 설정에서는 화면 공유를 허용하지 않습니다.",
            "현재 회의에서 화면 공유 기능이 활성화되어 있습니다.",
            "이번 회의에는 화면 공유 기능이 꺼져 있습니다.",
            "이번 회의 설정상 화면 공유가 허용됩니다.",
        ),
    ),
    (
        (
            "Does the published chart display its legend?",
            "The legend is visible on the published chart.",
            "The published chart hides its legend.",
            "The published version of the chart shows the legend.",
            "The legend does not appear on the published chart.",
        ),
        (
            "게시된 차트에 범례가 표시되나요?",
            "게시된 차트에서 범례를 볼 수 있습니다.",
            "게시된 차트에서는 범례가 숨겨져 있습니다.",
            "차트의 게시 버전에 범례가 표시됩니다.",
            "게시된 차트에 범례가 나타나지 않습니다.",
        ),
    ),
    (
        (
            "Is the daily digest subscription active on this account?",
            "This account is subscribed to the daily digest.",
            "The daily digest subscription on this account is inactive.",
            "The account has an active subscription to the daily digest.",
            "This account is not subscribed to the daily digest.",
        ),
        (
            "이 계정의 일일 요약 메일 구독이 활성화되어 있나요?",
            "이 계정은 일일 요약 메일을 구독 중입니다.",
            "이 계정의 일일 요약 메일 구독은 비활성 상태입니다.",
            "이 계정에서는 일일 요약 메일 구독이 활성화되어 있습니다.",
            "이 계정은 일일 요약 메일을 구독하고 있지 않습니다.",
        ),
    ),
    (
        (
            "Is the export queue empty right now?",
            "There is nothing in the export queue right now.",
            "Jobs are waiting in the export queue.",
            "The export queue is currently empty.",
            "The export queue still contains pending work.",
        ),
        (
            "지금 내보내기 대기열이 비어 있나요?",
            "지금 내보내기 대기열에 아무 작업도 없습니다.",
            "내보내기 대기열에 작업들이 대기 중입니다.",
            "현재 내보내기 대기열은 비어 있습니다.",
            "내보내기 대기열에 처리할 작업이 아직 남아 있습니다.",
        ),
    ),
    (
        (
            "Are archived projects included in the current search scope?",
            "The current search covers archived projects as well.",
            "Archived projects fall outside the current search scope.",
            "Archived projects are part of the current search scope.",
            "The current search excludes all archived projects.",
        ),
        (
            "현재 검색 범위에 보관 처리한 프로젝트가 포함되나요?",
            "현재 검색은 보관 처리한 프로젝트까지 대상으로 합니다.",
            "보관 처리한 프로젝트는 현재 검색 범위 밖에 있습니다.",
            "보관 처리한 프로젝트도 현재 검색 범위에 들어갑니다.",
            "현재 검색에서는 보관 처리한 프로젝트를 모두 제외합니다.",
        ),
    ),
    (
        (
            "Do the slide margins differ from the template margins?",
            "The slide margins do not match the template margins.",
            "The slide uses exactly the same margins as the template.",
            "The slide and the template have different margins.",
            "The margins on the slide match the template perfectly.",
        ),
        (
            "슬라이드의 여백이 서식 파일의 여백과 다른가요?",
            "슬라이드 여백이 서식 파일의 여백과 일치하지 않습니다.",
            "슬라이드와 서식 파일의 여백이 정확히 같습니다.",
            "슬라이드와 서식 파일은 서로 다른 여백을 사용합니다.",
            "슬라이드의 여백은 서식 파일과 완전히 일치합니다.",
        ),
    ),
    (
        (
            "Is the review thread still marked as unresolved?",
            "The review thread still carries the unresolved label.",
            "The review thread is now marked as resolved.",
            "The status of the review thread remains unresolved.",
            "The unresolved label has been removed from the review thread.",
        ),
        (
            "검토 대화가 아직 미해결로 표시되나요?",
            "검토 대화에 아직 미해결 표시가 붙어 있습니다.",
            "이제 검토 대화가 해결됨으로 표시됩니다.",
            "검토 대화의 상태는 여전히 미해결입니다.",
            "검토 대화는 더 이상 미해결로 표시되지 않습니다.",
        ),
    ),
    (
        (
            "Does the current calendar view show weekends?",
            "Weekends are visible in the current calendar view.",
            "The current calendar view hides weekends.",
            "The calendar displays weekends in this view.",
            "Weekend dates do not appear in this calendar view.",
        ),
        (
            "현재 달력 보기에서 주말이 보이나요?",
            "현재 달력 보기에서 주말을 볼 수 있습니다.",
            "현재 달력 보기에서는 주말을 숨깁니다.",
            "이 보기에서는 달력에 주말이 표시됩니다.",
            "이 달력 보기에는 주말 날짜가 나타나지 않습니다.",
        ),
    ),
    (
        (
            "Is the due date field for this task blank?",
            "The due date field on this task is empty.",
            "This task has a date in its due date field.",
            "Nothing is entered in the due date field for this task.",
            "The due date field for this task is filled in.",
        ),
        (
            "이 작업의 마감일 입력란이 비어 있나요?",
            "이 작업의 마감일 칸은 비어 있습니다.",
            "이 작업의 마감일 칸에 날짜가 들어 있습니다.",
            "이 작업의 마감일 입력란에는 아무것도 적혀 있지 않습니다.",
            "이 작업의 마감일 입력란은 채워져 있습니다.",
        ),
    ),
    (
        (
            "Is the presenter's microphone muted right now?",
            "The presenter currently has the microphone on mute.",
            "The presenter's microphone is unmuted right now.",
            "Mute is enabled on the presenter's microphone.",
            "The mute setting on the presenter's microphone is off.",
        ),
        (
            "지금 발표자의 마이크가 음소거 상태인가요?",
            "현재 발표자가 마이크를 음소거한 상태입니다.",
            "지금 발표자의 마이크는 음소거가 해제되어 있습니다.",
            "발표자 마이크의 음소거 기능이 켜져 있습니다.",
            "발표자의 마이크에서 음소거 설정이 꺼져 있습니다.",
        ),
    ),
    (
        (
            "Did the latest spreadsheet import preserve the original row order?",
            "The imported rows follow the original spreadsheet order.",
            "The latest import changed the order of the spreadsheet rows.",
            "The latest spreadsheet import did not change the row order.",
            "The imported rows are arranged differently from the original spreadsheet.",
        ),
        (
            "최근 스프레드시트 가져오기에서 원본의 행 순서가 유지됐나요?",
            "가져온 행들은 원본 스프레드시트의 순서를 따릅니다.",
            "최근 가져오기 작업으로 스프레드시트의 행 순서가 바뀌었습니다.",
            "최근 스프레드시트를 가져올 때 행 순서가 그대로 유지됐습니다.",
            "가져온 행들은 원본 스프레드시트와 다른 순서로 배열되어 있습니다.",
        ),
    ),
)
