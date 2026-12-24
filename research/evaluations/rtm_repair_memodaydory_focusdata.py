"""Eight fictional tool contexts. Each language has two questions followed by
four reports in YY, YN, NY, NN order.
"""

ROWS = (
    (
        (
            "Does the camera save photos to card 1?",
            "Does the camera save videos to card 2?",
            "The camera saves photos only to card 1 and videos only to card 2.",
            "The camera saves photos only to card 1 and videos only to card 1.",
            "The camera saves photos only to card 2 and videos only to card 2.",
            "The camera saves photos only to card 2 and videos only to card 1.",
        ),
        (
            "카메라가 사진을 1번 카드에 저장하나요?",
            "카메라가 동영상을 2번 카드에 저장하나요?",
            "카메라는 사진을 1번 카드에만, 동영상을 2번 카드에만 저장합니다.",
            "카메라는 사진을 1번 카드에만, 동영상을 1번 카드에만 저장합니다.",
            "카메라는 사진을 2번 카드에만, 동영상을 2번 카드에만 저장합니다.",
            "카메라는 사진을 2번 카드에만, 동영상을 1번 카드에만 저장합니다.",
        ),
    ),
    (
        (
            "Does the sprinkler water the east bed for over five minutes?",
            "Does it water the west bed for under five minutes?",
            "The sprinkler waters the west bed for 3 minutes and the east bed for 8.",
            "The sprinkler waters the west bed for 7 minutes and the east bed for 8.",
            "The sprinkler waters the west bed for 3 minutes and the east bed for 4.",
            "The sprinkler waters the west bed for 7 minutes and the east bed for 4.",
        ),
        (
            "스프링클러가 동쪽 화단에 5분 넘게 물을 주나요?",
            "서쪽 화단에 물을 주는 시간은 5분 미만인가요?",
            "스프링클러는 서쪽 화단에 3분간, 동쪽 화단에 8분간 물을 줍니다.",
            "스프링클러는 서쪽 화단에 7분간, 동쪽 화단에 8분간 물을 줍니다.",
            "스프링클러는 서쪽 화단에 3분간, 동쪽 화단에 4분간 물을 줍니다.",
            "스프링클러는 서쪽 화단에 7분간, 동쪽 화단에 4분간 물을 줍니다.",
        ),
    ),
    (
        (
            "Will the robot visit the cafe before the bank?",
            "Will the robot visit the pharmacy before the bank?",
            "The robot visits the cafe, pharmacy and bank in that order.",
            "The robot visits the cafe, bank and pharmacy in that order.",
            "The robot visits the pharmacy, bank and cafe in that order.",
            "The robot visits the bank, cafe and pharmacy in that order.",
        ),
        (
            "로봇이 은행보다 카페에 먼저 들르나요?",
            "로봇이 은행보다 약국에 먼저 들르나요?",
            "로봇은 카페, 약국, 은행 순으로 들릅니다.",
            "로봇은 카페, 은행, 약국 순으로 들릅니다.",
            "로봇은 약국, 은행, 카페 순으로 들릅니다.",
            "로봇은 은행, 카페, 약국 순으로 들릅니다.",
        ),
    ),
    (
        (
            "Does the left switch lower the sewing needle?",
            "Does the right switch raise the presser foot?",
            "The right switch raises the presser foot. The left lowers the needle.",
            "The right switch lowers the presser foot. The left lowers the needle.",
            "The right switch raises the presser foot. The left raises the needle.",
            "The right switch lowers the presser foot. The left raises the needle.",
        ),
        (
            "왼쪽 스위치를 누르면 재봉틀 바늘이 내려가나요?",
            "오른쪽 스위치를 누르면 노루발이 올라가나요?",
            "오른쪽 스위치는 노루발을 올리고 왼쪽 스위치는 바늘을 내립니다.",
            "오른쪽 스위치는 노루발을 내리고 왼쪽 스위치는 바늘을 내립니다.",
            "오른쪽 스위치는 노루발을 올리고 왼쪽 스위치는 바늘을 올립니다.",
            "오른쪽 스위치는 노루발을 내리고 왼쪽 스위치는 바늘을 올립니다.",
        ),
    ),
    (
        (
            "Is the crate heavier than the bag?",
            "Do the crate and bag together weigh over 10 kg?",
            "The scale reads 8 kg for the crate and 4 kg for the bag.",
            "The scale reads 5 kg for the crate and 3 kg for the bag.",
            "The scale reads 4 kg for the crate and 8 kg for the bag.",
            "The scale reads 3 kg for the crate and 5 kg for the bag.",
        ),
        (
            "상자가 가방보다 무겁나요?",
            "상자와 가방의 무게를 합하면 10kg이 넘나요?",
            "저울로 재니 상자는 8kg, 가방은 4kg입니다.",
            "저울로 재니 상자는 5kg, 가방은 3kg입니다.",
            "저울로 재니 상자는 4kg, 가방은 8kg입니다.",
            "저울로 재니 상자는 3kg, 가방은 5kg입니다.",
        ),
    ),
    (
        (
            "Does the backup start before 9 a.m.?",
            "Does the backup run for more than an hour?",
            "The backup runs for 90 minutes starting at 8 a.m.",
            "The backup runs for 30 minutes starting at 8 a.m.",
            "The backup runs for 90 minutes starting at 10 a.m.",
            "The backup runs for 30 minutes starting at 10 a.m.",
        ),
        (
            "백업이 오전 9시 전에 시작되나요?",
            "백업에 한 시간 넘게 걸리나요?",
            "백업은 90분 동안 진행되며 오전 8시에 시작합니다.",
            "백업은 30분 동안 진행되며 오전 8시에 시작합니다.",
            "백업은 90분 동안 진행되며 오전 10시에 시작합니다.",
            "백업은 30분 동안 진행되며 오전 10시에 시작합니다.",
        ),
    ),
    (
        (
            "Does the editor export German subtitles?",
            "Is the exported audio in stereo?",
            "The editor exports only German subtitles and stereo audio.",
            "The editor exports only German subtitles and mono audio.",
            "The editor exports only Italian subtitles and stereo audio.",
            "The editor exports only Italian subtitles and mono audio.",
        ),
        (
            "편집기가 독일어 자막을 내보내나요?",
            "내보낸 오디오가 스테레오인가요?",
            "자막은 독일어로만, 오디오는 스테레오로 내보냅니다.",
            "자막은 독일어로만, 오디오는 모노로 내보냅니다.",
            "자막은 이탈리아어로만, 오디오는 스테레오로 내보냅니다.",
            "자막은 이탈리아어로만, 오디오는 모노로 내보냅니다.",
        ),
    ),
    (
        (
            "Does the scanner process over 30 pages per minute?",
            "Can the feeder hold 30 sheets at once?",
            "The feeder holds up to 40 sheets. The scanner processes 35 pages per minute.",
            "The feeder holds up to 20 sheets. The scanner processes 35 pages per minute.",
            "The feeder holds up to 40 sheets. The scanner processes 25 pages per minute.",
            "The feeder holds up to 20 sheets. The scanner processes 25 pages per minute.",
        ),
        (
            "스캐너가 1분에 30쪽 넘게 처리하나요?",
            "급지함에 종이 30장을 한 번에 넣을 수 있나요?",
            "급지함에는 최대 40장이 들어갑니다. 스캐너는 분당 35쪽을 처리합니다.",
            "급지함에는 최대 20장이 들어갑니다. 스캐너는 분당 35쪽을 처리합니다.",
            "급지함에는 최대 40장이 들어갑니다. 스캐너는 분당 25쪽을 처리합니다.",
            "급지함에는 최대 20장이 들어갑니다. 스캐너는 분당 25쪽을 처리합니다.",
        ),
    ),
)
