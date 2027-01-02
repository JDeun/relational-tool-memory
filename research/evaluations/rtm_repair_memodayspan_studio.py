"""Booking and production rules at a fictional podcast studio."""

ROWS = (
    (
        (
            "Can a recording session start at quarter past the hour?",
            "Sessions can begin at any quarter-hour mark.",
            "Recording starts are restricted to the hour and half hour.",
            "The studio offers start times at 00, 15, 30 and 45 minutes past each hour.",
            "Every session starts on the hour.",
        ),
        (
            "매시 15분에 녹음을 시작할 수 있나요?",
            "녹음은 매시 정각부터 15분 간격으로 시작할 수 있습니다.",
            "녹음 시작 시각은 매시 정각과 30분으로 한정됩니다.",
            "스튜디오에서 선택할 수 있는 시작 시각은 매시 0분, 15분, 30분, 45분입니다.",
            "모든 녹음은 정각에 시작합니다.",
        ),
    ),
    (
        (
            "Can I set up a recurring booking for every other Wednesday?",
            "The booking calendar supports a two-week repeat on Wednesdays.",
            "Wednesday bookings must be entered one date at a time.",
            "One reservation can cover a series of alternate Wednesdays.",
            "The sole repeat option for Wednesday sessions is every week.",
        ),
        (
            "격주 수요일로 반복 예약을 설정할 수 있나요?",
            "예약 달력에서 수요일을 골라 2주 간격으로 반복할 수 있습니다.",
            "수요일 녹음은 날짜마다 따로 예약해야 합니다.",
            "한 번의 예약으로 격주 수요일 일정을 잡을 수 있습니다.",
            "수요일 녹음의 반복 주기는 매주만 선택할 수 있습니다.",
        ),
    ),
    (
        (
            "Can we record two episodes in a single session?",
            "Teams may split a session between two episodes.",
            "Each episode needs its own studio session.",
            "The studio allows two episodes back to back within one time slot.",
            "A session is limited to one episode, even if time remains.",
        ),
        (
            "한 번의 녹음 일정에 두 회차를 녹음해도 되나요?",
            "제작진은 녹음 시간을 두 회차에 나눠 쓸 수 있습니다.",
            "회차마다 스튜디오 녹음 일정을 따로 잡아야 합니다.",
            "스튜디오에서는 한 시간대에 두 편을 연달아 녹음해도 됩니다.",
            "시간이 남아도 한 번에 한 회차만 녹음할 수 있습니다.",
        ),
    ),
    (
        (
            "Does replacing a guest cancel the original booking?",
            "Changing the guest voids the existing reservation.",
            "A substitute guest can use the original booking.",
            "The studio drops the old booking when a new guest takes over.",
            "The reservation stays valid through a guest change.",
        ),
        (
            "게스트를 교체하면 기존 예약이 취소되나요?",
            "게스트를 바꾸면 현재 예약은 무효가 됩니다.",
            "대체 게스트가 기존 예약을 그대로 쓸 수 있습니다.",
            "스튜디오에서는 새 게스트로 교체하면 원래 예약을 취소합니다.",
            "게스트가 바뀌어도 예약은 유효합니다.",
        ),
    ),
    (
        (
            "Does microphone setup count against my booked time?",
            "The booking clock runs while staff adjust the microphones.",
            "Staff finish microphone setup before the booked period begins.",
            "Microphone adjustments use the first part of your reserved slot.",
            "The session timer starts once the microphones are ready.",
        ),
        (
            "마이크를 세팅하는 시간도 예약 시간에서 차감되나요?",
            "직원이 마이크를 조정하는 동안에도 예약 시간이 흘러갑니다.",
            "직원은 예약 시간이 시작되기 전에 마이크 세팅을 마칩니다.",
            "예약 시간의 앞부분을 마이크 조정에 씁니다.",
            "마이크 준비가 끝나야 녹음실 이용 시간 측정이 시작됩니다.",
        ),
    ),
    (
        (
            "Do remote guests join the rehearsal with the host?",
            "Guests on a call rehearse alongside the host.",
            "Remote guests connect for the first time after rehearsal ends.",
            "The host runs through the script with remote guests during rehearsal.",
            "Only people in the booth take part in rehearsal.",
        ),
        (
            "원격 게스트도 진행자와 함께 리허설에 참여하나요?",
            "통화로 연결된 게스트도 진행자와 같이 예행연습을 합니다.",
            "원격 게스트는 리허설이 끝난 뒤 처음 연결됩니다.",
            "리허설 때 진행자는 원격 게스트와 함께 대본을 맞춰 봅니다.",
            "녹음 부스 안에 있는 사람들만 리허설에 참여합니다.",
        ),
    ),
    (
        (
            "Does the host hear the countdown through headphones?",
            "The engineer counts down over the host's headphone feed.",
            "The host gets a silent countdown on a display only.",
            "A recorded countdown plays in the presenter's headphones.",
            "The producer signals the countdown solely with hand gestures.",
        ),
        (
            "진행자는 헤드폰으로 카운트다운을 듣나요?",
            "엔지니어가 진행자의 헤드폰으로 남은 초를 세어 줍니다.",
            "진행자에게는 화면에 숫자만 표시하는 무음 카운트다운을 제공합니다.",
            "미리 녹음한 카운트다운이 진행자의 헤드폰에서 재생됩니다.",
            "프로듀서는 손짓으로만 카운트다운을 알려 줍니다.",
        ),
    ),
    (
        (
            "Can guests adjust their own listening volume?",
            "Each guest has a personal volume dial for the headphones.",
            "The engineer alone controls the guests' listening levels.",
            "Guests can turn their monitor levels up or down at their seats.",
            "Guest headphone volume is locked at a preset level.",
        ),
        (
            "게스트가 직접 자신이 듣는 음량을 조절할 수 있나요?",
            "각 게스트에게 헤드폰 음량을 조절하는 개인용 다이얼이 있습니다.",
            "게스트가 듣는 소리의 크기는 엔지니어만 조정합니다.",
            "게스트가 자기 자리에서 모니터 음량을 높이거나 낮출 수 있습니다.",
            "게스트용 헤드폰의 음량은 미리 설정한 값으로 고정됩니다.",
        ),
    ),
    (
        (
            "Is each speaker recorded on a separate track?",
            "The recorder assigns one track to each voice.",
            "All voices are captured together on a single track.",
            "The host and every guest get individual audio tracks.",
            "The studio records just one combined track for the whole panel.",
        ),
        (
            "출연자마다 별도 트랙에 목소리를 녹음하나요?",
            "녹음기는 화자별로 트랙을 하나씩 배정합니다.",
            "모든 목소리를 하나의 트랙에 함께 녹음합니다.",
            "진행자와 게스트 각자의 오디오 트랙이 따로 있습니다.",
            "스튜디오에서는 출연진 전체의 목소리를 합친 트랙 하나만 녹음합니다.",
        ),
    ),
    (
        (
            "Is a hand clap required to mark a retake?",
            "The speaker must clap once before repeating a line.",
            "Saying the take number alone is enough to flag a retake.",
            "Studio rules require a clap to signal each new attempt.",
            "Clapping is optional when recording a line again.",
        ),
        (
            "재녹음 표시로 반드시 손뼉을 쳐야 하나요?",
            "대사를 다시 말하기 전에 출연자는 손뼉을 한 번 쳐야 합니다.",
            "테이크 번호를 말하는 것만으로도 재녹음 표시가 됩니다.",
            "스튜디오 규정상 다시 시도할 때마다 박수로 신호를 보내야 합니다.",
            "대사를 다시 녹음할 때 손뼉을 칠지는 자유입니다.",
        ),
    ),
    (
        (
            "Is the first review copy delivered as a WAV file?",
            "The initial review file uses WAV format.",
            "The first review copy comes as an MP3 only.",
            "Editors send the first cut for review as a WAV recording.",
            "The studio supplies the first preview exclusively in FLAC format.",
        ),
        (
            "첫 검토본을 WAV 파일로 보내 주나요?",
            "최초 검토용 파일의 형식은 WAV입니다.",
            "첫 검토본은 MP3로만 전달됩니다.",
            "편집자는 처음 편집한 음원을 검토용으로 WAV 파일에 담아 보냅니다.",
            "스튜디오는 첫 미리 듣기 파일을 FLAC 형식으로만 제공합니다.",
        ),
    ),
    (
        (
            "Must every edit request include a timestamp?",
            "Editors require a time reference for each requested change.",
            "Quoting the affected sentence is sufficient even without a time code.",
            "Every revision note must specify the minute and second.",
            "Timestamps on editing notes are optional.",
        ),
        (
            "편집 요청마다 음원의 몇 분 몇 초인지 적어야 하나요?",
            "편집자는 수정 요청마다 해당 구간의 시간을 명시하도록 요구합니다.",
            "시간 표시가 없어도 해당 문장을 인용하면 충분합니다.",
            "모든 수정 메모에 몇 분 몇 초인지 적어야 합니다.",
            "편집 메모의 타임스탬프는 선택 사항입니다.",
        ),
    ),
    (
        (
            "Does the editor add chapter marks to the final episode?",
            "The editor inserts chapter markers into the finished episode.",
            "The final episode goes out as a single unmarked segment.",
            "Part of the editor's final pass is marking the chapter boundaries.",
            "Studio editors leave all chapter marking to the client.",
        ),
        (
            "편집자가 최종 회차에 챕터 표시를 넣나요?",
            "편집자가 완성된 회차에 챕터 마커를 삽입합니다.",
            "최종 회차는 구간 표시 없이 한 덩어리로 나갑니다.",
            "마지막 편집 과정에서 편집자는 챕터 경계를 표시합니다.",
            "스튜디오 편집자는 챕터 표시 작업을 전부 의뢰인에게 맡깁니다.",
        ),
    ),
    (
        (
            "Does the transcript retain filler sounds like um?",
            "The transcript includes hesitations such as um and uh.",
            "Transcribers strip out verbal fillers.",
            "Every filler sound remains in the written transcript.",
            "Staff remove hesitation sounds when preparing the transcript.",
        ),
        (
            "녹취록에 ‘음’ 같은 추임새도 그대로 남기나요?",
            "녹취록에는 ‘음’이나 ‘어’ 같은 머뭇거리는 소리도 들어갑니다.",
            "녹취 담당자는 말 사이를 채우는 추임새를 걷어 냅니다.",
            "말 사이에 넣는 추임새까지 모두 녹취록에 적습니다.",
            "직원은 녹취록을 작성하면서 머뭇거리는 소리를 삭제합니다.",
        ),
    ),
    (
        (
            "Can the producer request a second mix with the music removed?",
            "Producers may order an extra version with all music muted.",
            "The only mix available to producers includes the music.",
            "The studio offers producers an additional music-free mix on request.",
            "Staff decline requests for alternate mixes without music.",
        ),
        (
            "프로듀서가 음악을 뺀 믹스를 추가로 요청할 수 있나요?",
            "프로듀서는 음악을 모두 음소거한 버전을 추가로 주문할 수 있습니다.",
            "프로듀서에게 제공하는 믹스는 음악이 들어간 버전 하나뿐입니다.",
            "스튜디오는 프로듀서가 요청하면 음악 없는 믹스도 따로 제공합니다.",
            "직원은 음악을 제외한 별도 믹스 제작 요청을 거절합니다.",
        ),
    ),
    (
        (
            "Does final approval automatically publish the episode?",
            "The episode goes live automatically upon final approval.",
            "After approval the producer must press Publish to release the episode.",
            "Final sign-off triggers immediate publication on its own.",
            "Approved episodes stay private until a staff member releases them.",
        ),
        (
            "최종 승인하면 해당 회차가 자동으로 공개되나요?",
            "최종 승인이 나면 해당 회차가 자동으로 공개됩니다.",
            "승인 뒤 프로듀서가 게시 버튼을 눌러야 회차가 공개됩니다.",
            "최종 결재와 동시에 별도 조작 없이 회차가 게시됩니다.",
            "승인된 회차도 담당자가 공개할 때까지 비공개로 유지됩니다.",
        ),
    ),
)
