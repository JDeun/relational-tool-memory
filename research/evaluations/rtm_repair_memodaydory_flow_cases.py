"""Evaluation-only bilingual reports with one previous attribute per situation."""

from rtm_repair_memodaydory_slope_cases import _scenario

ROWS = (
    _scenario(
        494,
        466,
        (
            "Does the sleep API report more than 8 h of sleep in the current session?",
            "Was the current session recorded with a smart ring?",
            "A {item} recorded {value} min of sleep in the current session. The previous device was a smart ring.",
            "smart ring",
            "smartwatch",
        ),
        (
            "수면 API에 기록된 이번 수면 시간이 8 h를 초과하나요?",
            "이번 수면을 스마트 반지로 측정했나요?",
            "이번에 {item}로 측정한 수면 시간은 {value} min입니다. 이전 측정 기기는 스마트 반지였습니다.",
            "스마트 반지",
            "스마트워치",
        ),
    ),
    _scenario(
        899,
        900,
        (
            "Does the drilling API list a current rock core length of less than 9 m?",
            "Is the current core basalt?",
            "The previous core was sandstone. The current {item} core is {value} cm long.",
            "basalt",
            "limestone",
        ),
        (
            "시추 API에 기록된 현재 암석 코어의 길이가 9 m 미만인가요?",
            "현재 코어의 암석이 현무암인가요?",
            "이전 코어는 사암이었습니다. 현재 {item} 코어의 길이는 {value} cm입니다.",
            "현무암",
            "석회암",
        ),
    ),
    _scenario(
        359,
        360,
        (
            "Does the MCP laundry tool set the current spin cycle to less than 6 min?",
            "Does the current spin cycle use gentle mode?",
            "The previous cycle used gentle mode. The current spin cycle runs in {item} mode for {value} s.",
            "gentle",
            "standard",
        ),
        (
            "MCP 세탁 도구에 설정된 현재 탈수 시간이 6 min 미만인가요?",
            "현재 탈수 모드가 섬세 모드인가요?",
            "이전에는 섬세 모드를 사용했습니다. 현재 {item} 모드의 탈수 시간은 {value} s입니다.",
            "섬세",
            "표준",
        ),
    ),
    _scenario(
        8014,
        7986,
        (
            "Does the MCP espresso tool set the current preinfusion time to more than 8 s?",
            "Are the current beans from Brazil?",
            "The current beans from {item} are preinfused for {value} ms. The previous beans came from Kenya.",
            "Brazil",
            "Ethiopia",
        ),
        (
            "MCP 에스프레소 도구에 설정된 현재 뜸 들이는 시간이 8 s를 초과하나요?",
            "현재 원두의 원산지가 브라질인가요?",
            "현재 {item}산 원두의 뜸 들이는 시간은 {value} ms입니다. 이전 원두는 케냐산이었습니다.",
            "브라질",
            "에티오피아",
        ),
    ),
    _scenario(
        1202,
        1199,
        (
            "Does the structural design library give the current beam a length of more than 12 m?",
            "Is the current beam made of steel?",
            "The current {item} beam is {value} cm long. The previous beam was made of steel.",
            "steel",
            "concrete",
        ),
        (
            "구조 설계 라이브러리의 현재 보 길이가 12 m를 초과하나요?",
            "현재 보의 재질이 강철인가요?",
            "현재 {item} 보의 길이는 {value} cm입니다. 이전 보의 재질은 강철이었습니다.",
            "강철",
            "콘크리트",
        ),
    ),
    _scenario(
        526,
        554,
        (
            "Does the bird migration library predict a current flight of less than 9 h?",
            "Is the current bird a stork?",
            "The previous bird was a swan. The current {item} is expected to fly for {value} min.",
            "stork",
            "wild goose",
        ),
        (
            "철새 이동 라이브러리가 예측한 이번 비행 시간이 9 h 미만인가요?",
            "현재 관찰 중인 새가 황새인가요?",
            "이전 관찰 대상은 백조였습니다. 현재 관찰 중인 {item}의 예상 비행 시간은 {value} min입니다.",
            "황새",
            "기러기",
        ),
    ),
    _scenario(
        6984,
        7016,
        (
            "Does the traffic signal framework keep the current arrow lit for less than 7 s?",
            "Does the current arrow point left?",
            "The previous arrow pointed left. The current arrow points {item} and stays lit for {value} ms.",
            "left",
            "right",
        ),
        (
            "교통 신호 프레임워크의 현재 화살표 점등 시간이 7 s 미만인가요?",
            "현재 화살표가 왼쪽을 가리키나요?",
            "이전 화살표는 왼쪽을 가리켰습니다. 현재 {item}을 가리키는 화살표의 점등 시간은 {value} ms입니다.",
            "왼쪽",
            "오른쪽",
        ),
    ),
    _scenario(
        721,
        720,
        (
            "Does the debate framework allow more than 12 min for the current speech?",
            "Is the current speaker on the blue team?",
            "The current speaker on the {item} team has {value} s to speak. The previous speaker was on the red team.",
            "blue",
            "green",
        ),
        (
            "토론 프레임워크가 현재 발언자에게 배정한 시간이 12 min을 초과하나요?",
            "현재 발언자는 파란 팀 소속인가요?",
            "현재 {item} 팀 발언자에게 배정된 시간은 {value} s입니다. 이전 발언자는 빨간 팀 소속이었습니다.",
            "파란",
            "초록",
        ),
    ),
)
