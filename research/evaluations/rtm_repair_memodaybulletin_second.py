"""Paired English and Korean reports on publishing, performance and media."""

ROWS = (
    (
        (
            "Is this edition of the novel a hardcover?",
            "This edition of the novel is a hardback.",
            "This edition of the novel is a paperback.",
            "The publisher bound this edition of the novel in hardback.",
            "The publisher issued this edition in paperback form.",
        ),
        (
            "이 소설의 이번 판은 양장본인가요?",
            "이 소설의 이번 판은 양장본입니다.",
            "이 소설의 이번 판은 페이퍼백입니다.",
            "출판사는 이 소설의 이번 판을 양장본으로 제본했습니다.",
            "출판사는 이번 판을 페이퍼백 형태로 펴냈습니다.",
        ),
    ),
    (
        (
            "Does the foreword precede the table of contents in this book?",
            "The foreword comes before the contents page in this book.",
            "The contents page comes before the foreword in this book.",
            "In this book, the table of contents follows the foreword.",
            "Readers reach the foreword after the table of contents.",
        ),
        (
            "이 책에서는 머리말이 목차보다 먼저 나오나요?",
            "이 책에서는 머리말이 목차 앞에 나옵니다.",
            "이 책에서는 목차가 머리말보다 먼저 나옵니다.",
            "이 책은 머리말 다음에 목차가 이어집니다.",
            "독자는 목차를 지나서 머리말을 읽게 됩니다.",
        ),
    ),
    (
        (
            "Does the magazine's front cover have a matte finish?",
            "The front cover of the magazine has a matte coating.",
            "The magazine has a glossy front cover.",
            "The printer used a matte finish on the magazine's front cover.",
            "The printer gave the front cover a high gloss finish.",
        ),
        (
            "잡지 앞표지가 무광으로 마감되어 있나요?",
            "잡지 앞표지에 무광 코팅이 되어 있습니다.",
            "잡지 앞표지는 유광입니다.",
            "인쇄소에서 잡지 앞표지를 무광으로 마감했습니다.",
            "인쇄소에서 앞표지를 광택이 강하게 나도록 마감했습니다.",
        ),
    ),
    (
        (
            "Has the editor approved the final proof of the poetry collection?",
            "The editor has signed off on the poetry collection's final proof.",
            "The poetry collection's final proof still awaits editorial approval.",
            "The final proof of the poetry collection has the editor's approval.",
            "The editor has yet to approve the collection's final proof.",
        ),
        (
            "편집자가 시집의 최종 교정쇄를 승인했나요?",
            "편집자가 시집의 최종 교정쇄에 승인 서명을 했습니다.",
            "시집의 최종 교정쇄는 아직 편집자의 승인을 기다리고 있습니다.",
            "시집의 최종 교정쇄가 편집자의 승인을 받았습니다.",
            "편집자는 아직 시집의 최종 교정쇄를 승인하지 않았습니다.",
        ),
    ),
    (
        (
            "Is the concert currently on the radio being broadcast live?",
            "The station is broadcasting the concert as it happens.",
            "The station is playing a recording of an earlier concert.",
            "The concert on the radio right now is a live broadcast.",
            "The concert airing now was recorded in advance.",
        ),
        (
            "지금 라디오에서 나오는 연주회는 생중계인가요?",
            "방송국에서 연주회를 실시간으로 중계하고 있습니다.",
            "방송국에서 이전 연주회의 녹음본을 틀고 있습니다.",
            "지금 라디오에서 나오는 연주회는 생방송입니다.",
            "지금 방송 중인 연주회는 미리 녹음한 것입니다.",
        ),
    ),
    (
        (
            "Does the flute play the opening solo in this overture?",
            "The overture opens with a flute solo.",
            "A clarinet plays the opening solo in this overture.",
            "The score assigns the opening solo to the flute.",
            "The score gives the opening solo to the clarinet.",
        ),
        (
            "이 서곡의 도입부 독주는 플루트가 맡나요?",
            "이 서곡은 플루트 독주로 시작합니다.",
            "이 서곡의 도입부 독주는 클라리넷이 연주합니다.",
            "악보에서 도입부 독주는 플루트에 배정되어 있습니다.",
            "악보상 도입부 독주는 클라리넷이 맡습니다.",
        ),
    ),
    (
        (
            "Is the lead vocal centered in the final stereo mix?",
            "The lead vocal sits in the center of the final stereo mix.",
            "The final stereo mix places the lead vocal left of center.",
            "The engineer panned the lead vocal dead center in the final mix.",
            "The lead vocal is panned to the left in the final mix.",
        ),
        (
            "최종 스테레오 믹스에서 주 보컬이 정중앙에 있나요?",
            "최종 스테레오 믹스에서 주 보컬이 중앙에 자리합니다.",
            "최종 스테레오 믹스에서는 주 보컬이 중앙보다 왼쪽에 있습니다.",
            "엔지니어가 최종 믹스에서 주 보컬을 정중앙에 배치했습니다.",
            "최종 믹스에서 주 보컬은 왼쪽으로 치우쳐 있습니다.",
        ),
    ),
    (
        (
            "Did the author narrate the entire audiobook personally?",
            "The author read the audiobook from beginning to end.",
            "A voice actor read the entire audiobook in place of the author.",
            "The author's own voice narrates the entire audiobook.",
            "An actor other than the author narrated the whole audiobook.",
        ),
        (
            "저자가 오디오북 전체를 직접 낭독했나요?",
            "저자가 오디오북을 처음부터 끝까지 읽었습니다.",
            "저자 대신 성우가 오디오북 전체를 낭독했습니다.",
            "오디오북 전체에 저자가 직접 낭독한 목소리가 담겼습니다.",
            "저자가 아닌 배우가 오디오북을 전부 낭독했습니다.",
        ),
    ),
    (
        (
            "Does tonight's play begin with the stage curtain raised?",
            "The curtain is already up when tonight's play begins.",
            "Tonight's play starts with the stage curtain down.",
            "The stage curtain rises before tonight's play starts and stays up.",
            "The stage curtain stays lowered as tonight's play begins.",
        ),
        (
            "오늘 저녁 연극은 무대 막이 올라간 상태에서 시작하나요?",
            "오늘 저녁 연극이 시작될 때는 막이 이미 올라가 있습니다.",
            "오늘 저녁 연극은 무대 막이 내려진 상태에서 시작합니다.",
            "무대 막은 오늘 저녁 연극 시작 전에 올라가서 그 상태로 유지됩니다.",
            "오늘 저녁 연극이 시작될 때도 무대 막은 내려가 있습니다.",
        ),
    ),
    (
        (
            "Does tonight's ballet include an intermission?",
            "Tonight's ballet has a scheduled break between acts.",
            "Tonight's ballet runs straight through without an intermission.",
            "The program lists an intermission during tonight's ballet.",
            "Tonight's ballet is performed in a continuous stretch without a break.",
        ),
        (
            "오늘 저녁 발레 공연에 중간 휴식 시간이 있나요?",
            "오늘 저녁 발레 공연에는 막 사이에 휴식 시간이 예정되어 있습니다.",
            "오늘 저녁 발레 공연은 중간 휴식 없이 진행됩니다.",
            "오늘 저녁 발레 공연 순서에 중간 휴식 시간이 적혀 있습니다.",
            "오늘 저녁 발레 공연은 쉬는 시간 없이 연속으로 진행됩니다.",
        ),
    ),
    (
        (
            "Has the cast finished the dress rehearsal for the premiere?",
            "The cast has completed the dress rehearsal for the premiere.",
            "The cast is midway through the dress rehearsal for the premiere.",
            "The dress rehearsal for the premiere is over.",
            "The dress rehearsal for the premiere is still in progress.",
        ),
        (
            "출연진이 초연을 위한 의상 리허설을 마쳤나요?",
            "출연진이 초연을 위한 의상 리허설을 끝냈습니다.",
            "출연진은 초연을 위한 의상 리허설을 절반쯤 진행했습니다.",
            "초연을 위한 의상 리허설이 끝났습니다.",
            "초연을 위한 의상 리허설이 아직 진행 중입니다.",
        ),
    ),
    (
        (
            "Does the screenplay set the final scene inside a train station?",
            "The screenplay places the final scene inside a railway station.",
            "The screenplay sets the final scene inside a farmhouse.",
            "The story ends in the main hall of a train station.",
            "The closing scene takes place in a farmhouse kitchen.",
        ),
        (
            "시나리오에서 마지막 장면의 배경은 기차역 내부인가요?",
            "시나리오에서 마지막 장면은 기차역 안에서 펼쳐집니다.",
            "시나리오에서 마지막 장면의 배경은 농가 내부입니다.",
            "이야기는 기차역의 중앙 홀에서 끝납니다.",
            "마지막 장면은 농가의 부엌에서 펼쳐집니다.",
        ),
    ),
    (
        (
            "Was the documentary's opening shot filmed with a handheld camera?",
            "The operator held the camera by hand throughout the opening shot.",
            "The camera was fixed to a tripod throughout the opening shot.",
            "The documentary opens with footage from a handheld camera.",
            "The crew shot the documentary's opening from a stationary tripod.",
        ),
        (
            "다큐멘터리의 첫 장면은 카메라를 손에 들고 촬영했나요?",
            "촬영 기사가 카메라를 손에 들고 첫 장면을 찍었습니다.",
            "첫 장면을 찍는 내내 카메라는 삼각대에 고정되어 있었습니다.",
            "다큐멘터리는 카메라를 손에 들고 찍은 영상으로 시작합니다.",
            "제작진은 다큐멘터리의 첫 장면을 고정된 삼각대에서 촬영했습니다.",
        ),
    ),
    (
        (
            "Is the festival version of the film entirely in black and white?",
            "Every scene in the festival version is in black and white.",
            "The festival version of the film includes scenes in color.",
            "The festival cut contains nothing but black and white footage.",
            "The festival cut switches to color during the closing scene.",
        ),
        (
            "영화제 상영본은 전체가 흑백인가요?",
            "영화제 상영본의 모든 장면은 흑백입니다.",
            "영화제 상영본에 컬러 장면이 포함되어 있습니다.",
            "영화제 상영본에는 흑백 영상만 들어 있습니다.",
            "영화제 상영본은 마지막 장면에서 컬러로 전환됩니다.",
        ),
    ),
    (
        (
            "Can viewers switch off the subtitles in this video release?",
            "Viewers can hide the subtitles in the playback settings.",
            "The subtitles are permanently embedded in the video image.",
            "This release lets viewers turn the subtitles off.",
            "Viewers cannot disable the subtitles in this release.",
        ),
        (
            "이번에 공개된 영상에서 시청자가 자막을 끌 수 있나요?",
            "시청자가 재생 설정에서 자막을 숨길 수 있습니다.",
            "자막이 영상 화면에 고정된 채로 삽입되어 있습니다.",
            "이번 공개본에서는 시청자가 자막을 끌 수 있습니다.",
            "시청자는 이번 공개본의 자막을 끌 수 없습니다.",
        ),
    ),
    (
        (
            "Is the interview the final segment of this podcast episode?",
            "This podcast episode ends with the interview.",
            "A listener mail segment follows the interview in this episode.",
            "The interview closes out this episode of the podcast.",
            "The interview comes before the closing segment on listener mail.",
        ),
        (
            "이번 팟캐스트 에피소드에서 인터뷰가 마지막 순서인가요?",
            "이번 팟캐스트 에피소드는 인터뷰로 끝납니다.",
            "이번 에피소드에서는 인터뷰 뒤에 청취자 사연 순서가 이어집니다.",
            "인터뷰로 이번 팟캐스트 에피소드를 마무리합니다.",
            "인터뷰는 마지막 순서인 청취자 사연 소개 전에 나옵니다.",
        ),
    ),
)
