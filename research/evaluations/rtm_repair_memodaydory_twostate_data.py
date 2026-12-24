"""Eight fictional tool observations in English and Korean.

Each pair of questions is followed by reports in YY, YN, NY, NN order.
"""

ROWS = (
    (
        (
            "Is the crane hook rising?",
            "Is the crane trolley moving left?",
            "The hook is rising and the trolley is moving left.",
            "The hook is rising and the trolley is moving right.",
            "The hook is descending and the trolley is moving left.",
            "The hook is descending and the trolley is moving right.",
        ),
        (
            "크레인 갈고리가 올라가고 있나요?",
            "크레인 트롤리가 왼쪽으로 움직이고 있나요?",
            "갈고리는 올라가고 트롤리는 왼쪽으로 움직입니다.",
            "갈고리는 올라가고 트롤리는 오른쪽으로 움직입니다.",
            "갈고리는 내려가고 트롤리는 왼쪽으로 움직입니다.",
            "갈고리는 내려가고 트롤리는 오른쪽으로 움직입니다.",
        ),
    ),
    (
        (
            "Is the sales chart a pie chart?",
            "Does the chart show amounts in euros?",
            "Sales are shown in euros on a pie chart.",
            "Sales are shown in dollars on a pie chart.",
            "Sales are shown in euros on a bar chart.",
            "Sales are shown in dollars on a bar chart.",
        ),
        (
            "매출 차트가 원형 차트인가요?",
            "차트의 금액 단위가 유로인가요?",
            "매출을 유로 단위로 원형 차트에 표시합니다.",
            "매출을 달러 단위로 원형 차트에 표시합니다.",
            "매출을 유로 단위로 막대 차트에 표시합니다.",
            "매출을 달러 단위로 막대 차트에 표시합니다.",
        ),
    ),
    (
        (
            "Is the coffee machine set to brew above 90°C?",
            "Is the serving size under 200 ml?",
            "The machine is set to brew at 95°C and serve 150 ml per cup.",
            "The machine is set to brew at 95°C and serve 250 ml per cup.",
            "The machine is set to brew at 85°C and serve 150 ml per cup.",
            "The machine is set to brew at 85°C and serve 250 ml per cup.",
        ),
        (
            "커피 머신의 추출 온도가 90°C보다 높게 설정돼 있나요?",
            "한 잔의 용량이 200ml 미만인가요?",
            "추출 온도는 95°C로, 한 잔의 용량은 150ml로 설정돼 있습니다.",
            "추출 온도는 95°C로, 한 잔의 용량은 250ml로 설정돼 있습니다.",
            "추출 온도는 85°C로, 한 잔의 용량은 150ml로 설정돼 있습니다.",
            "추출 온도는 85°C로, 한 잔의 용량은 250ml로 설정돼 있습니다.",
        ),
    ),
    (
        (
            "Is the upper conveyor belt moving west?",
            "Is the lower conveyor belt moving east?",
            "The lower belt moves east and the upper belt moves west.",
            "The lower belt moves west and the upper belt moves west.",
            "The lower belt moves east and the upper belt moves east.",
            "The lower belt moves west and the upper belt moves east.",
        ),
        (
            "위쪽 컨베이어 벨트가 서쪽으로 움직이나요?",
            "아래쪽 컨베이어 벨트가 동쪽으로 움직이나요?",
            "아래쪽 벨트는 동쪽으로, 위쪽 벨트는 서쪽으로 움직입니다.",
            "아래쪽 벨트는 서쪽으로, 위쪽 벨트는 서쪽으로 움직입니다.",
            "아래쪽 벨트는 동쪽으로, 위쪽 벨트는 동쪽으로 움직입니다.",
            "아래쪽 벨트는 서쪽으로, 위쪽 벨트는 동쪽으로 움직입니다.",
        ),
    ),
    (
        (
            "Does the inbox show the newest messages first?",
            "Is the preview pane below the message list?",
            "Messages are sorted newest first. The preview is below the list.",
            "Messages are sorted newest first. The preview is to the right of the list.",
            "Messages are sorted oldest first. The preview is below the list.",
            "Messages are sorted oldest first. The preview is to the right of the list.",
        ),
        (
            "받은편지함에서 최신 메일이 맨 위에 나오나요?",
            "미리보기 창이 메일 목록 아래에 있나요?",
            "최신 메일이 맨 위에 나오고 미리보기 창은 목록 아래에 있습니다.",
            "최신 메일이 맨 위에 나오고 미리보기 창은 목록 오른쪽에 있습니다.",
            "가장 오래된 메일이 맨 위에 나오고 미리보기 창은 목록 아래에 있습니다.",
            "가장 오래된 메일이 맨 위에 나오고 미리보기 창은 목록 오른쪽에 있습니다.",
        ),
    ),
    (
        (
            "Is the greenhouse cooler than 20°C?",
            "Is the humidity above 60%?",
            "The sensor reads 70% humidity and 18°C.",
            "The sensor reads 50% humidity and 18°C.",
            "The sensor reads 70% humidity and 24°C.",
            "The sensor reads 50% humidity and 24°C.",
        ),
        (
            "온실 온도가 20°C보다 낮나요?",
            "습도가 60%를 넘나요?",
            "센서에 표시된 습도는 70%, 온도는 18°C입니다.",
            "센서에 표시된 습도는 50%, 온도는 18°C입니다.",
            "센서에 표시된 습도는 70%, 온도는 24°C입니다.",
            "센서에 표시된 습도는 50%, 온도는 24°C입니다.",
        ),
    ),
    (
        (
            "Is the route drawn in red?",
            "Does the map use miles for distance?",
            "The route is red and distances are in miles.",
            "The route is red and distances are in kilometers.",
            "The route is blue and distances are in miles.",
            "The route is blue and distances are in kilometers.",
        ),
        (
            "경로가 빨간색으로 표시되나요?",
            "지도의 거리 단위가 마일인가요?",
            "경로는 빨간색이고 거리 단위는 마일입니다.",
            "경로는 빨간색이고 거리 단위는 킬로미터입니다.",
            "경로는 파란색이고 거리 단위는 마일입니다.",
            "경로는 파란색이고 거리 단위는 킬로미터입니다.",
        ),
    ),
    (
        (
            "Does the vending machine have at least five cans of green tea left?",
            "Does a can of green tea cost less than 900 won?",
            "Green tea costs 800 won per can. Six cans remain.",
            "Green tea costs 1,000 won per can. Six cans remain.",
            "Green tea costs 800 won per can. Three cans remain.",
            "Green tea costs 1,000 won per can. Three cans remain.",
        ),
        (
            "자판기에 녹차가 다섯 캔 이상 남아 있나요?",
            "녹차 한 캔에 900원 미만인가요?",
            "녹차는 한 캔에 800원이고 여섯 캔 남았습니다.",
            "녹차는 한 캔에 1,000원이고 여섯 캔 남았습니다.",
            "녹차는 한 캔에 800원이고 세 캔 남았습니다.",
            "녹차는 한 캔에 1,000원이고 세 캔 남았습니다.",
        ),
    ),
)
