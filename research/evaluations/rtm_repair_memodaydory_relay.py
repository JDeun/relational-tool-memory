"""Bilingual requests to four fictional printing, audio, packing and slideshow tools."""

ROWS = (
    (
        (
            "If smaller job numbers print first, will Jun's badge print before Mira's?",
            "The badge printer assigned job 42 to Mira and job 24 to Jun. Every badge has a silver border.",
            "The badge printer assigned job 24 to Mira and job 42 to Jun. Every badge has a silver border.",
        ),
        (
            "작업 번호가 작을수록 먼저 인쇄된다면 준의 명찰이 미라의 명찰보다 먼저 나오나요?",
            "명찰 인쇄기는 미라에게 42번을, 준에게 24번을 배정했습니다. 모든 명찰에는 은색 테두리가 있습니다.",
            "명찰 인쇄기는 미라에게 24번을, 준에게 42번을 배정했습니다. 모든 명찰에는 은색 테두리가 있습니다.",
        ),
    ),
    (
        (
            "Does the badge with the blue stripe also carry the square seal?",
            "Both badges have clips. The printer paired the blue stripe with a square and the yellow stripe with a circle.",
            "Both badges have clips. The printer paired the blue stripe with a circle and the yellow stripe with a square.",
        ),
        (
            "파란 줄이 있는 명찰에 네모난 도장도 찍혀 있나요?",
            "두 명찰 모두 집게가 달려 있습니다. 인쇄기는 파란 줄에는 네모 도장을, 노란 줄에는 동그라미 도장을 찍었습니다.",
            "두 명찰 모두 집게가 달려 있습니다. 인쇄기는 파란 줄에는 동그라미 도장을, 노란 줄에는 네모 도장을 찍었습니다.",
        ),
    ),
    (
        (
            "Will the audio relay send the host's voice to the terrace?",
            "The host uses channel two, which feeds only the terrace while channel one feeds the lobby. Both channels are recorded.",
            "The host uses channel two, which feeds only the lobby while channel one feeds the terrace. Both channels are recorded.",
        ),
        (
            "음성 중계기가 진행자의 목소리를 테라스로 보내나요?",
            "진행자가 쓰는 2번 채널은 테라스로만 연결되고 1번 채널은 로비로 연결됩니다. 두 채널 모두 녹음됩니다.",
            "진행자가 쓰는 2번 채널은 로비로만 연결되고 1번 채널은 테라스로 연결됩니다. 두 채널 모두 녹음됩니다.",
        ),
    ),
    (
        (
            "If the relay mutes only the quieter microphone, will the guest stay audible?",
            "The cables are three meters long. The guest's microphone is louder than the presenter's.",
            "The cables are three meters long. The presenter's microphone is louder than the guest's.",
        ),
        (
            "중계기가 소리가 더 작은 마이크만 끈다면 초대 손님의 목소리는 계속 들리나요?",
            "케이블 길이는 3미터입니다. 초대 손님의 마이크 소리가 진행자의 마이크 소리보다 큽니다.",
            "케이블 길이는 3미터입니다. 진행자의 마이크 소리가 초대 손님의 마이크 소리보다 큽니다.",
        ),
    ),
    (
        (
            "Can the packing machine fill two gift boxes with two pears and one apple each?",
            "The machine has exactly four pears and two apples left. The boxes have paper lids.",
            "The machine has exactly two pears and four apples left. The boxes have paper lids.",
        ),
        (
            "포장기에 남은 과일로 선물 상자 두 개에 각각 배 두 개와 사과 한 개를 담을 수 있나요?",
            "포장기에는 배 네 개와 사과 두 개만 남았습니다. 상자 뚜껑은 종이로 만들었습니다.",
            "포장기에는 배 두 개와 사과 네 개만 남았습니다. 상자 뚜껑은 종이로 만들었습니다.",
        ),
    ),
    (
        (
            "Does the lighter fruit crate go to the hotel?",
            "Both crates are wooden. The packer labeled the three-kilogram crate for the hotel and the five-kilogram crate for the cafe.",
            "Both crates are wooden. The packer labeled the five-kilogram crate for the hotel and the three-kilogram crate for the cafe.",
        ),
        (
            "과일 상자 두 개 중 더 가벼운 쪽이 호텔로 가나요?",
            "두 상자 모두 나무로 만들었습니다. 포장기는 3kg짜리 상자에 호텔행 표시를, 5kg짜리 상자에 카페행 표시를 붙였습니다.",
            "두 상자 모두 나무로 만들었습니다. 포장기는 5kg짜리 상자에 호텔행 표시를, 3kg짜리 상자에 카페행 표시를 붙였습니다.",
        ),
    ),
    (
        (
            "If the slideshow skips the first and last slides, will it still show the map?",
            "The three slides are a title, a map and a portrait, in that order. All use the same background.",
            "The three slides are a title, a portrait and a map, in that order. All use the same background.",
        ),
        (
            "슬라이드 쇼에서 첫 장과 마지막 장을 건너뛰어도 지도가 나오나요?",
            "슬라이드 세 장은 제목, 지도, 인물 사진 순서입니다. 세 장 모두 배경이 같습니다.",
            "슬라이드 세 장은 제목, 인물 사진, 지도 순서입니다. 세 장 모두 배경이 같습니다.",
        ),
    ),
    (
        (
            "Will the slideshow finish within a minute if each slide stays up for eight seconds?",
            "The screen faces the courtyard. The player runs seven slides once each with instant transitions.",
            "The screen faces the courtyard. The player runs eight slides once each with instant transitions.",
        ),
        (
            "한 장에 8초씩 보여 주면 슬라이드 쇼가 1분 안에 끝나나요?",
            "화면은 안뜰을 향합니다. 재생기는 일곱 장을 한 번씩 보여 주며 화면은 지체 없이 전환됩니다.",
            "화면은 안뜰을 향합니다. 재생기는 여덟 장을 한 번씩 보여 주며 화면은 지체 없이 전환됩니다.",
        ),
    ),
)

ALTERNATES = (
    (
        (
            "The badge printer assigned job 42 to Mira and job 24 to Jun. Every badge has a gold border.",
            "The badge printer assigned job 24 to Mira and job 42 to Jun. Every badge has a gold border.",
        ),
        (
            "명찰 인쇄기는 미라에게 42번을, 준에게 24번을 배정했습니다. 모든 명찰에는 금색 테두리가 있습니다.",
            "명찰 인쇄기는 미라에게 24번을, 준에게 42번을 배정했습니다. 모든 명찰에는 금색 테두리가 있습니다.",
        ),
    ),
    (
        (
            "Both badges lack clips. The printer paired the blue stripe with a square and the yellow stripe with a circle.",
            "Both badges lack clips. The printer paired the blue stripe with a circle and the yellow stripe with a square.",
        ),
        (
            "두 명찰 모두 집게가 달려 있지 않습니다. 인쇄기는 파란 줄에는 네모 도장을, 노란 줄에는 동그라미 도장을 찍었습니다.",
            "두 명찰 모두 집게가 달려 있지 않습니다. 인쇄기는 파란 줄에는 동그라미 도장을, 노란 줄에는 네모 도장을 찍었습니다.",
        ),
    ),
    (
        (
            "The host uses channel two, which feeds only the terrace while channel one feeds the lobby. Neither channel is recorded.",
            "The host uses channel two, which feeds only the lobby while channel one feeds the terrace. Neither channel is recorded.",
        ),
        (
            "진행자가 쓰는 2번 채널은 테라스로만 연결되고 1번 채널은 로비로 연결됩니다. 어느 채널도 녹음되지 않습니다.",
            "진행자가 쓰는 2번 채널은 로비로만 연결되고 1번 채널은 테라스로 연결됩니다. 어느 채널도 녹음되지 않습니다.",
        ),
    ),
    (
        (
            "The cables are five meters long. The guest's microphone is louder than the presenter's.",
            "The cables are five meters long. The presenter's microphone is louder than the guest's.",
        ),
        (
            "케이블 길이는 5미터입니다. 초대 손님의 마이크 소리가 진행자의 마이크 소리보다 큽니다.",
            "케이블 길이는 5미터입니다. 진행자의 마이크 소리가 초대 손님의 마이크 소리보다 큽니다.",
        ),
    ),
    (
        (
            "The machine has exactly four pears and two apples left. The boxes have plastic lids.",
            "The machine has exactly two pears and four apples left. The boxes have plastic lids.",
        ),
        (
            "포장기에는 배 네 개와 사과 두 개만 남았습니다. 상자 뚜껑은 플라스틱으로 만들었습니다.",
            "포장기에는 배 두 개와 사과 네 개만 남았습니다. 상자 뚜껑은 플라스틱으로 만들었습니다.",
        ),
    ),
    (
        (
            "Both crates are metal. The packer labeled the three-kilogram crate for the hotel and the five-kilogram crate for the cafe.",
            "Both crates are metal. The packer labeled the five-kilogram crate for the hotel and the three-kilogram crate for the cafe.",
        ),
        (
            "두 상자 모두 금속으로 만들었습니다. 포장기는 3kg짜리 상자에 호텔행 표시를, 5kg짜리 상자에 카페행 표시를 붙였습니다.",
            "두 상자 모두 금속으로 만들었습니다. 포장기는 5kg짜리 상자에 호텔행 표시를, 3kg짜리 상자에 카페행 표시를 붙였습니다.",
        ),
    ),
    (
        (
            "The three slides are a title, a map and a portrait, in that order. Each has a different background.",
            "The three slides are a title, a portrait and a map, in that order. Each has a different background.",
        ),
        (
            "슬라이드 세 장은 제목, 지도, 인물 사진 순서입니다. 세 장 모두 배경이 다릅니다.",
            "슬라이드 세 장은 제목, 인물 사진, 지도 순서입니다. 세 장 모두 배경이 다릅니다.",
        ),
    ),
    (
        (
            "The screen faces the street. The player runs seven slides once each with instant transitions.",
            "The screen faces the street. The player runs eight slides once each with instant transitions.",
        ),
        (
            "화면은 거리를 향합니다. 재생기는 일곱 장을 한 번씩 보여 주며 화면은 지체 없이 전환됩니다.",
            "화면은 거리를 향합니다. 재생기는 여덟 장을 한 번씩 보여 주며 화면은 지체 없이 전환됩니다.",
        ),
    ),
)
