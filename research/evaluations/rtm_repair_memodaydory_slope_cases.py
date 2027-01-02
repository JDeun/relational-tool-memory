"""Two disjoint bilingual panels with one fixed historical fact per report."""


def _scenario(yes_value, no_value, english, korean):
    """Expand the two measurements and attributes in YY, YN, NY, NN order."""
    rows = []
    for numeric, category, statement, yes, no in (english, korean):
        reports = tuple(
            statement.format(value=value, item=item)
            for value in (yes_value, no_value)
            for item in (yes, no)
        )
        rows.append((numeric, category, *reports))
    return tuple(rows)


TRAIN = (
    _scenario(
        494,
        466,
        (
            "Does the coach API list a current trip of more than 8 h?",
            "Is the current destination Porto?",
            "The old destination was Lisbon. The current trip to {item} takes {value} min.",
            "Porto",
            "Riga",
        ),
        (
            "버스 API에 표시된 현재 운행 시간이 8 h를 초과하나요?",
            "현재 목적지가 포르투인가요?",
            "이전 목적지는 리스본이었습니다. 현재 {item}행 소요 시간은 {value} min입니다.",
            "포르투",
            "리가",
        ),
    ),
    _scenario(
        899,
        900,
        (
            "Does the sailboat API list a current mast height of less than 9 m?",
            "Is the current mast made of carbon fiber?",
            "The current {item} mast is {value} cm tall. The old mast was cedar.",
            "carbon fiber",
            "aluminum",
        ),
        (
            "요트 API에 기록된 현재 돛대 높이가 9 m 미만인가요?",
            "현재 돛대 재질이 탄소 섬유인가요?",
            "현재 {item} 돛대의 높이는 {value} cm입니다. 이전 돛대는 삼나무였습니다.",
            "탄소 섬유",
            "알루미늄",
        ),
    ),
    _scenario(
        359,
        360,
        (
            "Does the MCP concert tool list a current piece of less than 6 min?",
            "Is the current piece a bassoon solo?",
            "The previous solo was for bassoon. The current {item} solo lasts {value} s.",
            "bassoon",
            "oboe",
        ),
        (
            "MCP 연주회 도구에 표시된 현재 곡의 길이가 6 min 미만인가요?",
            "현재 곡이 바순 독주곡인가요?",
            "이전 곡은 바순 독주곡이었습니다. 현재 {item} 독주곡의 길이는 {value} s입니다.",
            "바순",
            "오보에",
        ),
    ),
    _scenario(
        8014,
        7986,
        (
            "Does the MCP video tool show the current title for more than 8 s?",
            "Is the current title in Danish?",
            "The current {item} title appears for {value} ms. The old title was in Italian.",
            "Danish",
            "Swedish",
        ),
        (
            "MCP 동영상 도구의 현재 제목 표시 시간이 8 s를 초과하나요?",
            "현재 제목이 덴마크어인가요?",
            "현재 {item} 제목은 {value} ms 동안 표시됩니다. 이전 제목은 이탈리아어였습니다.",
            "덴마크어",
            "스웨덴어",
        ),
    ),
    _scenario(
        1202,
        1199,
        (
            "Does the floor plan library give the current corridor a length of more than 12 m?",
            "Is the current floor made of slate?",
            "The old floor was granite. The current corridor has {item} flooring and is {value} cm long.",
            "slate",
            "marble",
        ),
        (
            "평면도 라이브러리에 표시된 현재 복도 길이가 12 m를 초과하나요?",
            "현재 바닥재가 점판암인가요?",
            "이전 바닥재는 화강암이었습니다. 현재 {item} 바닥 복도의 길이는 {value} cm입니다.",
            "점판암",
            "대리석",
        ),
    ),
    _scenario(
        526,
        554,
        (
            "Does the roster library assign a current shift of less than 9 h?",
            "Is the current shift in cardiology?",
            "The current {item} shift lasts {value} min. The previous shift was in cardiology.",
            "cardiology",
            "neurology",
        ),
        (
            "근무표 라이브러리에 배정된 현재 근무 시간이 9 h 미만인가요?",
            "현재 근무 부서가 심장내과인가요?",
            "현재 {item} 근무 시간은 {value} min입니다. 이전 근무 부서는 심장내과였습니다.",
            "심장내과",
            "신경과",
        ),
    ),
    _scenario(
        6984,
        7016,
        (
            "Does the access framework hold the current gate open for less than 7 s?",
            "Is the current gate the north gate?",
            "The previous gate was the north gate. The current {item} gate opens for {value} ms.",
            "north",
            "west",
        ),
        (
            "출입 관리 프레임워크에서 현재 출입문이 열려 있는 시간이 7 s 미만인가요?",
            "현재 출입문이 북문인가요?",
            "이전 출입문은 북문이었습니다. 현재 {item}은 {value} ms 동안 열려 있습니다.",
            "북문",
            "서문",
        ),
    ),
    _scenario(
        721,
        720,
        (
            "Does the recipe framework set the current roast time to more than 12 min?",
            "Is the current recipe for parsnips?",
            "The current recipe roasts {item} for {value} s. The old recipe used parsnips.",
            "parsnips",
            "carrots",
        ),
        (
            "요리 프레임워크의 현재 굽는 시간이 12 min을 초과하나요?",
            "현재 조리법의 재료가 파스닙인가요?",
            "현재 조리법은 {item}을 {value} s 동안 굽습니다. 이전 조리법은 파스닙을 썼습니다.",
            "파스닙",
            "당근",
        ),
    ),
)


VALIDATION = (
    _scenario(
        646,
        674,
        (
            "Does the tram API list a current wait of less than 11 min?",
            "Is the current stop Linden?",
            "The current wait at {item} is {value} s. The previous stop was Linden.",
            "Linden",
            "Briar",
        ),
        (
            "노면전차 API의 현재 대기 시간이 11 min 미만인가요?",
            "현재 정류장이 린덴인가요?",
            "현재 {item} 정류장의 대기 시간은 {value} s입니다. 이전 정류장은 린덴이었습니다.",
            "린덴",
            "브라이어",
        ),
    ),
    _scenario(
        1016,
        984,
        (
            "Does the arena API list a current banner width of more than 10 m?",
            "Does the current banner depict a falcon?",
            "The old banner depicted a falcon. The current banner depicts a {item} and spans {value} cm.",
            "falcon",
            "lynx",
        ),
        (
            "경기장 API의 현재 현수막 너비가 10 m를 초과하나요?",
            "현재 현수막에 매가 그려져 있나요?",
            "이전 현수막에는 매가 그려져 있었습니다. 현재 {item} 그림 현수막의 너비는 {value} cm입니다.",
            "매",
            "스라소니",
        ),
    ),
    _scenario(
        8999,
        9000,
        (
            "Does the MCP animation tool run the current effect for less than 9 s?",
            "Is the current effect a ripple?",
            "The current {item} effect lasts {value} ms. The previous effect was a glow.",
            "ripple",
            "swirl",
        ),
        (
            "MCP 애니메이션 도구의 현재 효과 지속 시간이 9 s 미만인가요?",
            "현재 효과가 물결 효과인가요?",
            "현재 {item} 효과는 {value} ms 동안 지속됩니다. 이전 효과는 발광 효과였습니다.",
            "물결",
            "소용돌이",
        ),
    ),
    _scenario(
        437,
        403,
        (
            "Does the MCP observatory tool reserve the current telescope for more than 7 h?",
            "Is the current target Venus?",
            "The old target was Titan. The current reservation for observing {item} lasts {value} min.",
            "Venus",
            "Mars",
        ),
        (
            "MCP 천문대 도구의 현재 망원경 예약 시간이 7 h를 초과하나요?",
            "현재 관측 대상이 금성인가요?",
            "이전 관측 대상은 타이탄이었습니다. 현재 {item} 관측 예약 시간은 {value} min입니다.",
            "금성",
            "화성",
        ),
    ),
    _scenario(
        781,
        780,
        (
            "Does the language library set the current lesson to more than 13 min?",
            "Is Russian the current subject?",
            "The current {item} lesson lasts {value} s. The old lesson was in Greek.",
            "Russian",
            "Romanian",
        ),
        (
            "어학 라이브러리의 현재 수업 시간이 13 min을 초과하나요?",
            "현재 수업 과목이 러시아어인가요?",
            "현재 {item} 수업 시간은 {value} s입니다. 이전 과목은 그리스어였습니다.",
            "러시아어",
            "루마니아어",
        ),
    ),
    _scenario(
        399,
        400,
        (
            "Does the track library give the current lane a width of less than 4 m?",
            "Is the current lane surfaced with rubber?",
            "The previous lane had a rubber surface. The current {item} lane is {value} cm wide.",
            "rubber",
            "asphalt",
        ),
        (
            "트랙 라이브러리의 현재 주로 너비가 4 m 미만인가요?",
            "현재 주로의 바닥재가 고무인가요?",
            "이전 주로의 바닥재는 고무였습니다. 현재 {item} 주로의 너비는 {value} cm입니다.",
            "고무",
            "아스팔트",
        ),
    ),
    _scenario(
        10002,
        9999,
        (
            "Does the kiosk framework show the current logo for more than 10 s?",
            "Does the current logo show a heron?",
            "The current {item} logo appears for {value} ms. The old logo showed a heron.",
            "heron",
            "crane",
        ),
        (
            "키오스크 프레임워크의 현재 로고 표시 시간이 10 s를 초과하나요?",
            "현재 로고에 왜가리가 그려져 있나요?",
            "현재 {item} 로고는 {value} ms 동안 표시됩니다. 이전 로고에는 왜가리가 그려져 있었습니다.",
            "왜가리",
            "두루미",
        ),
    ),
    _scenario(
        703,
        737,
        (
            "Does the queue framework retain the current task for less than 12 h?",
            "Is the current task tagged cobalt?",
            "The previous tag was coral. The current task tagged {item} is retained for {value} min.",
            "cobalt",
            "amber",
        ),
        (
            "대기열 프레임워크의 현재 작업 보관 시간이 12 h 미만인가요?",
            "현재 작업의 태그가 코발트인가요?",
            "이전 태그는 산호색이었습니다. 현재 {item} 태그가 붙은 작업은 {value} min 동안 보관됩니다.",
            "코발트",
            "호박색",
        ),
    ),
)
