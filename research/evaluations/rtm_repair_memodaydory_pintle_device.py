"""PINTLE. Separate lexical inputs, calibration, unary calls, probes and targets.

Every row refers to the same two local tool modes. The final instruction
acts on the post-policy state. Setting a state overrides both earlier steps.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_bridle as bridle

_TABLES = (bridle.A, bridle.XOR)

# Each tool has independent English and Korean wording. In each language the
# fields are name, two requests, two policy choices, then four final edits.
_TRAIN = (
    (
        (
            "Arlin",
            "Disable the alarm.",
            "Enable the alarm.",
            "Skip the stored policy.",
            "Apply the stored policy.",
            "Keep the resulting setting.",
            "Reverse the resulting setting.",
            "In any case, leave the alarm disabled.",
            "In any case, leave the alarm enabled.",
        ),
        (
            "알린",
            "경보를 비활성화하세요.",
            "경보를 활성화하세요.",
            "저장된 정책을 건너뛰세요.",
            "저장된 정책을 적용하세요.",
            "결과를 그대로 유지하세요.",
            "결과를 반대로 바꾸세요.",
            "어떤 경우든 경보를 비활성화하세요.",
            "어떤 경우든 경보를 활성화하세요.",
        ),
    ),
    (
        (
            "Benor",
            "Stop the pump.",
            "Start the pump.",
            "Ignore the saved rule.",
            "Use the saved rule.",
            "No further changes are needed.",
            "Switch the outcome to its opposite.",
            "The pump must end up stopped.",
            "The pump must end up running.",
        ),
        (
            "베노르",
            "펌프를 정지하세요.",
            "펌프를 가동하세요.",
            "저장해 둔 규칙은 무시하세요.",
            "저장해 둔 규칙을 사용하세요.",
            "추가 변경은 필요 없습니다.",
            "마지막에 반대 상태로 전환하세요.",
            "최종적으로 펌프는 정지 상태여야 합니다.",
            "최종적으로 펌프는 가동 상태여야 합니다.",
        ),
    ),
    (
        (
            "Cevia",
            "Mute the speakers.",
            "Unmute the speakers.",
            "Leave the preset rule out.",
            "Include the preset rule.",
            "Accept that result.",
            "Invert that result.",
            "Override everything and mute the speakers.",
            "Override everything and unmute the speakers.",
        ),
        (
            "세비아",
            "스피커를 음소거하세요.",
            "스피커의 음소거를 해제하세요.",
            "미리 지정한 규칙을 제외하세요.",
            "미리 지정한 규칙을 포함하세요.",
            "그 결과를 받아들이세요.",
            "그 결과를 뒤집으세요.",
            "다른 지시보다 우선해서 스피커를 음소거하세요.",
            "다른 지시보다 우선해서 스피커의 음소거를 해제하세요.",
        ),
    ),
    (
        (
            "Dorun",
            "Close the valve.",
            "Open the valve.",
            "Bypass the configured policy.",
            "Follow the configured policy.",
            "Leave the outcome as it stands.",
            "Change the outcome to the opposite position.",
            "Regardless of the outcome, close the valve.",
            "Regardless of the outcome, open the valve.",
        ),
        (
            "도룬",
            "밸브를 닫으세요.",
            "밸브를 여세요.",
            "설정된 정책은 생략하세요.",
            "설정된 정책을 따르세요.",
            "그 상태로 두세요.",
            "반대 위치로 바꿔 주세요.",
            "앞선 결과와 관계없이 밸브를 닫으세요.",
            "앞선 결과와 관계없이 밸브를 여세요.",
        ),
    ),
    (
        (
            "Elvia",
            "Disconnect the relay.",
            "Connect the relay.",
            "Do not consult the local rule.",
            "Consult and apply the local rule.",
            "Preserve the final state.",
            "Flip the final state.",
            "My final instruction is to disconnect the relay.",
            "My final instruction is to connect the relay.",
        ),
        (
            "엘비아",
            "릴레이 연결을 끊으세요.",
            "릴레이를 연결하세요.",
            "로컬 규칙을 참조하지 마세요.",
            "로컬 규칙을 참조해 적용하세요.",
            "최종 상태를 보존하세요.",
            "최종 상태를 반전시키세요.",
            "최종 지시는 릴레이 연결을 끊는 것입니다.",
            "최종 지시는 릴레이를 연결하는 것입니다.",
        ),
    ),
    (
        (
            "Faril",
            "Suspend recording.",
            "Resume recording.",
            "Omit the default policy.",
            "Enforce the default policy.",
            "Make no edits to the outcome.",
            "Do the opposite of the outcome.",
            "Recording must be suspended no matter what.",
            "Recording must be active no matter what.",
        ),
        (
            "파릴",
            "녹화를 일시 정지하세요.",
            "녹화를 재개하세요.",
            "기본 정책은 빼 주세요.",
            "기본 정책을 시행하세요.",
            "결과를 수정하지 마세요.",
            "결과와 반대로 처리하세요.",
            "무조건 녹화는 일시 정지 상태로 두세요.",
            "무조건 녹화가 진행되게 하세요.",
        ),
    ),
    (
        (
            "Garen",
            "Deactivate the sensor.",
            "Activate the sensor.",
            "Set aside the stored instruction.",
            "Obey the stored instruction.",
            "That outcome is fine as is.",
            "I want the reverse of that outcome.",
            "Make the sensor inactive in all cases.",
            "Make the sensor active in all cases.",
        ),
        (
            "가렌",
            "센서를 작동 중지 상태로 두세요.",
            "센서를 작동시키세요.",
            "저장된 지침은 제쳐 두세요.",
            "저장된 지침을 준수하세요.",
            "그 결과 그대로면 됩니다.",
            "그 결과의 반대를 원합니다.",
            "항상 센서를 작동 중지 상태로 두세요.",
            "항상 센서를 작동 상태로 두세요.",
        ),
    ),
    (
        (
            "Hedra",
            "Block access.",
            "Allow access.",
            "Disregard the standing rule.",
            "Honor the standing rule.",
            "Keep the decision unchanged.",
            "Reverse the decision.",
            "Access is forbidden regardless of earlier steps.",
            "Access is granted regardless of earlier steps.",
        ),
        (
            "헤드라",
            "접근을 차단하세요.",
            "접근을 허용하세요.",
            "기존 규칙을 고려하지 마세요.",
            "기존 규칙에 맞춰 처리하세요.",
            "결정을 바꾸지 마세요.",
            "결정을 반대로 해 주세요.",
            "앞선 절차와 무관하게 접근을 금지합니다.",
            "앞선 절차와 무관하게 접근을 허가합니다.",
        ),
    ),
)

_VALIDATION = (
    (
        (
            "Ivara",
            "Turn the light off.",
            "Turn the light on.",
            "Proceed without the saved policy.",
            "Proceed under the saved policy.",
            "The calculated state should stand.",
            "Choose the other state instead.",
            "The light must be off in the end.",
            "The light must be on in the end.",
        ),
        (
            "이바라",
            "조명을 꺼 주세요.",
            "조명을 켜 주세요.",
            "저장한 정책 없이 진행하세요.",
            "저장한 정책에 따라 진행하세요.",
            "계산된 상태대로 마무리하세요.",
            "대신 나머지 한 상태를 선택하세요.",
            "마지막에는 조명이 반드시 꺼져야 합니다.",
            "마지막에는 조명이 반드시 켜져야 합니다.",
        ),
    ),
    (
        (
            "Jorel",
            "Power down the terminal.",
            "Power up the terminal.",
            "Run this without the preset policy.",
            "Run this with the preset policy.",
            "Leave the computed choice alone.",
            "Swap the computed choice for its opposite.",
            "Whatever the choice, the terminal must have no power.",
            "Whatever the choice, the terminal must have power.",
        ),
        (
            "조렐",
            "단말기 전원을 내리세요.",
            "단말기 전원을 올리세요.",
            "사전 정책을 적용하지 않고 실행하세요.",
            "사전 정책을 적용해서 실행하세요.",
            "산출한 선택을 그대로 확정하세요.",
            "산출한 선택과 반대되는 쪽을 택하세요.",
            "어느 쪽을 택했든 단말기 전원을 내리세요.",
            "어느 쪽을 택했든 단말기 전원을 올리세요.",
        ),
    ),
    (
        (
            "Kavon",
            "Lock the gate.",
            "Unlock the gate.",
            "Pass over the usual policy.",
            "Implement the usual policy.",
            "Stick with the resulting position.",
            "Take the opposite of the resulting position.",
            "The gate must finish locked.",
            "The gate must finish unlocked.",
        ),
        (
            "카본",
            "문을 잠그세요.",
            "문의 잠금을 푸세요.",
            "평소 정책은 넘겨 주세요.",
            "평소 정책을 반영해 주세요.",
            "정해진 상태를 고수하세요.",
            "정해진 상태와 정반대로 하세요.",
            "결국 문은 잠겨 있어야 합니다.",
            "결국 문은 잠금이 풀려 있어야 합니다.",
        ),
    ),
    (
        (
            "Lerio",
            "Hide the status panel.",
            "Show the status panel.",
            "Exclude the display rule.",
            "Apply the display rule.",
            "Retain the visibility just determined.",
            "Toggle the visibility just determined.",
            "The panel should be hidden even if earlier steps disagree.",
            "The panel should be visible even if earlier steps disagree.",
        ),
        (
            "레리오",
            "상태 패널을 숨기세요.",
            "상태 패널을 표시하세요.",
            "표시 규칙은 이번에 쓰지 마세요.",
            "표시 규칙을 이번에 쓰세요.",
            "방금 정한 표시 상태가 맞습니다.",
            "방금 정한 표시 상태를 반대로 해 주세요.",
            "앞선 단계가 달라도 패널은 숨겨야 합니다.",
            "앞선 단계가 달라도 패널은 보여야 합니다.",
        ),
    ),
    (
        (
            "Mavor",
            "Disarm the detector.",
            "Arm the detector.",
            "Leave the prior rule unused.",
            "Put the prior rule into effect.",
            "Confirm the state you obtained.",
            "Replace the state you obtained with its inverse.",
            "Disarm the detector as an unconditional override.",
            "Arm the detector as an unconditional override.",
        ),
        (
            "마보르",
            "감지기의 경비를 해제하세요.",
            "감지기의 경비를 설정하세요.",
            "기존 지침을 사용하지 않은 채로 두세요.",
            "기존 지침을 실행에 옮기세요.",
            "얻은 상태로 확정합니다.",
            "얻은 상태를 반대 상태로 교체합니다.",
            "다른 조건과 무관하게 감지기의 경비를 해제하세요.",
            "다른 조건과 무관하게 감지기의 경비를 설정하세요.",
        ),
    ),
    (
        (
            "Neril",
            "Halt the conveyor.",
            "Run the conveyor.",
            "Leave out the automation rule.",
            "Process the request using the automation rule.",
            "The result needs no adjustment.",
            "Change the result to its inverse.",
            "In the end the conveyor must be stationary.",
            "In the end the conveyor must be moving.",
        ),
        (
            "네릴",
            "컨베이어를 멈추세요.",
            "컨베이어를 돌리세요.",
            "자동화 규칙은 빼고 처리하세요.",
            "자동화 규칙으로 처리하세요.",
            "결과에 손댈 필요가 없습니다.",
            "결과와 반대되는 동작으로 수정하세요.",
            "결국 컨베이어는 멈춰 있어야 합니다.",
            "결국 컨베이어는 움직여야 합니다.",
        ),
    ),
    (
        (
            "Ostin",
            "Cut the supply.",
            "Restore the supply.",
            "Keep the standard policy out of this request.",
            "Handle this request according to the standard policy.",
            "Stay with the outcome from the preceding step.",
            "Select the opposite of the result from the previous step.",
            "End with the supply cut, overriding prior decisions.",
            "End with the supply restored, overriding prior decisions.",
        ),
        (
            "오스틴",
            "공급을 중단하세요.",
            "공급을 복구하세요.",
            "이번 요청에서는 표준 정책을 배제하세요.",
            "이번 요청은 표준 정책에 맞게 수행하세요.",
            "직전 단계의 결과를 따릅니다.",
            "직전 단계와 반대인 결과를 택합니다.",
            "이전 결정에 우선해 공급 중단으로 마무리하세요.",
            "이전 결정에 우선해 공급 복구로 마무리하세요.",
        ),
    ),
    (
        (
            "Pelun",
            "Detach the module.",
            "Attach the module.",
            "Do this without using the previously saved rule.",
            "Abide by the previously saved rule.",
            "No change to that outcome, please.",
            "Please toggle the resulting state.",
            "My final decision is to leave the module detached.",
            "My final decision is to leave the module attached.",
        ),
        (
            "펠룬",
            "모듈을 분리하세요.",
            "모듈을 장착하세요.",
            "지난번에 저장한 규칙은 건너뛰어 주세요.",
            "지난번에 저장한 규칙대로 해 주세요.",
            "그 결과에서 더 바꾸지 말아 주세요.",
            "결과로 나온 상태를 한 번 뒤집어 주세요.",
            "마지막 요청으로 모듈은 반드시 분리해 두세요.",
            "마지막 요청으로 모듈은 반드시 장착해 두세요.",
        ),
    ),
)


def _shuffle(key, domain, values):
    """Reproducible permutation, scoped to one independent experimental factor."""
    out = list(values)
    for i in range(len(out) - 1, 0, -1):
        n = i + 1
        limit = (1 << 64) - ((1 << 64) % n)
        count = 0
        while True:
            tag = f"{domain}/{i}/{count}".encode("ascii")
            word = int.from_bytes(hmac.digest(key, tag, "sha256")[:8], "big")
            if word < limit:
                j = word % n
                break
            count += 1
        out[i], out[j] = out[j], out[i]
    return out


def _modes(key):
    traits = _shuffle(key, "traits", list(product((0, 1), repeat=2)) * 2)
    return [
        [[r, s, w] for r in _shuffle(key, f"mode/{t}", (0, 1))]
        for t, (s, w) in enumerate(traits)
    ]


def _observe(key, tools, modes):
    events, refs = [], []
    for t, group in enumerate(modes):
        histories, calibrations = [], []
        for m, (f, s, weak) in enumerate(group):
            domain = f"history/{t}/{m}"
            inverted = _shuffle(key, domain + "/direction", (0, 1))[0]
            measurements = []
            for j in range(4):
                paired = bridle.intervene(
                    _TABLES[f], s, 6 if weak else 1, inverted, (j,)
                )
                measurements.extend(
                    map(list, _shuffle(key, f"{domain}/pairs/{j}", paired))
                )
            histories.append(measurements)
            ref = _shuffle(key, domain + "/reference", bridle.calibrate(inverted))
            calibrations.append(list(map(list, ref)))
        events.append(histories)
        refs.append(calibrations)
    return {"tools": tools, "events": events, "refs": refs}


def _mask(key, domain, count):
    return _shuffle(key, domain, [1] * count + [0] * (16 - count))


def _current(key, tool, mode, weak, probe):
    domain = f"current/{tool}/{mode}"
    drift = _mask(key, domain + "/drift", 6 if weak else 1)
    if not probe:
        return drift
    errors = _mask(key, domain + "/reference", 4)
    return [d ^ e for d, e in zip(drift, errors, strict=True)]


def _validate(secret, train, phase):
    if type(secret) is not bytes or len(secret) != 32:
        raise ValueError("Expected a device-local 32-byte seed")
    if type(train) is not bool or phase not in (
        ("visible", "train") if train else ("visible", "probes", "targets")
    ):
        raise ValueError("Invalid split or observation channel")


def _render(train, t, ko, a, n, c):
    frame = (_TRAIN if train else _VALIDATION)[t][ko]
    name = (f"Device {frame[0]}.", f"장치 {frame[0]}.")[ko]
    return [name, " " + frame[1 + a], " " + frame[3 + n], " " + frame[5 + c]]


def _edit(c, state):
    if c < 2:
        return state ^ c
    return c - 2


def _actuate(a, n, c, r):
    return _edit(c, _TABLES[r][2 * a + n])


def _training(a, n, c, group):
    # Probe each primitive in isolation, including both forced input states.
    return [bridle.A[2 * a], bridle.B[n], _edit(c, 0), _edit(c, 1)], [
        _actuate(a, n, c, r) for r, _, _ in group
    ]


def build(secret: bytes, train: bool, phase: str):
    """Build one split. Only the requested privileged channel is materialized."""
    _validate(secret, train, phase)
    domain = b"pintle-v1/train" if train else b"pintle-v1/validation"
    key = hmac.digest(secret, domain, "sha256")
    modes = _modes(key)
    situations = tuple(product((0, 1), (0, 1), range(4)))
    indices = _shuffle(key, "rows", product(range(8), range(16), (0, 1)))
    history = _observe(key, [t for t, _, _ in indices], modes)
    prompts = []
    extra = None
    if phase == "train":
        extra = {"parts": [], "observed": []}
    if phase in ("targets", "probes"):
        probe = phase == "probes"
        current = [
            [_current(key, t, m, weak, probe) for m, (_, _, weak) in enumerate(group)]
            for t, group in enumerate(modes)
        ]
        extra = {"signal": []} if probe else {"meta": [], "modes": modes, "actual": []}
    for t, i, ko in indices:
        a, n, c = situations[i]
        prompts.append(_render(train, t, ko, a, n, c))
        if phase == "train":
            parts, observed = _training(a, n, c, modes[t])
            extra["parts"].append(parts)
            extra["observed"].append(observed)
        elif phase == "probes":
            extra["signal"].append([mask[i] for mask in current[t]])
        elif phase == "targets":
            extra["meta"].append([t, a, n, c, ko])
            extra["actual"].append(
                [
                    _actuate(a, n, c, r) ^ s ^ current[t][m][i]
                    for m, (r, s, _) in enumerate(modes[t])
                ]
            )
    return prompts, history, extra
