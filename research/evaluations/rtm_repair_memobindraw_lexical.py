"""Rule-based English/Korean comparator for a pair of contrasting instructions."""

import re
import unicodedata

# Attach time to the work item. "Prior records" and "이전 기록" describe
# evidence, not the request whose decision is being made.
_ITEM = (
    r"(?:orders?|requests?|tasks?|jobs?|applications?|cases?|transactions?|"
    r"submissions?|tickets?|assignments?|queries|query|items?|operations?|"
    r"bookings?|issues?|claims?|decisions?|reviews?|matters?|work|one|time)"
)
_KO_ITEM = r"(?:주문|요청|작업|신청|의뢰|업무|과제|거래|문의|처리|심사|검토|판단|판정|접수|건|사안|안건|항목|차례|회차)"
_CURRENT = re.compile(
    rf"\b(?:this|current|present|new|active|ongoing|latest|today's|pending)\s+{_ITEM}\b"
    rf"|\b{_ITEM}\s+(?:at hand|in progress|under review|before us|being processed|now)\b"
    r"|\b(?:this time|right now|currently handling|today)\b"
    rf"|(?<![가-힣])(?:이번|금번|현재|지금|오늘|신규|새로운|새|당해|현|본|이|진행\s*중인)(?:의)?\s*{_KO_ITEM}"
    r"|(?:이번|금번|지금|현재)(?:은|는|에는|엔|에만|의|만)(?![가-힣])"
)
_PREVIOUS = re.compile(
    rf"\b(?:previous|prior|earlier|last|preceding|former|past|old|older|previously submitted|yesterday's)\s+{_ITEM}\b"
    rf"|\b{_ITEM}\s+(?:before this|from before|from yesterday|handled earlier|before that)\b"
    rf"|(?<![가-힣])(?:지난번?|저번|이전|직전|앞선|앞서|과거|종전|전번|기존|예전|전|어제|앞)(?:의)?\s*{_KO_ITEM}"
    r"|(?:지난번|저번|이전|직전|전번)(?:은|는|에는|엔|에만|만)(?![가-힣])"
)

_EN = re.compile(
    r"\b(?P<deny>ignor\w*|disregard\w*|exclud\w*|omit\w*|skip\w*|bypass\w*|"
    r"discard\w*|dismiss\w*|discount\w*|overlook\w*|reject\w*|forget\w*|"
    r"forgo\w*|drop\w*|shelv\w*|remov\w*|block\w*|ban\w*|avoid\w*|"
    r"refrain\w*|disallow\w*|forbid\w*|prohibit\w*|irrelevant|inapplicable|"
    r"without|independently of|regardless of|from scratch|start fresh|"
    r"(?:set|setting|leave|leaving|keep|keeping|put|putting|rule|cut|take)\b"
    r"[^,.;]{0,60}?\b(?:out|aside|away|behind|separate|apart|off|alone)|"
    r"no (?:weight|bearing|role|influence|regard|consideration))\b"
    r"|\b(?P<use>use[ds]?|using|reus\w*|consult\w*|refer\w*|includ\w*|"
    r"appl(?:y|ies|ied|ying|icable)|consider\w*|incorporat\w*|retain\w*|"
    r"follow\w*|draw\w* on|rely\w* on|relied on|lean\w* on|count\w* on|"
    r"depend\w* on|act\w* on|turn\w* to|look\w* (?:up|at|to|back)|"
    r"keep\w*|remember\w*|honou?r\w*|respect\w*|weigh\w*|heed\w*|"
    r"admit\w*|trust\w*|accept\w*|factor\w*|account for|revisit\w*|"
    r"guide\w*|inform(?:s|ed|ing)?|influenc\w*|allow\w*|retriev\w*|"
    r"base\w* on|according to|with\b[^,.;]{0,50}\bin mind|"
    r"(?:take|taken|taking)\b[^,.;]{0,55}\binto (?:account|consideration))\b"
)
_NOT = re.compile(
    r"(?:\b(?:not|no|never|don't|doesn't|shouldn't|mustn't|won't|can't|cannot|"
    r"didn't|isn't|wasn't|needn't|aren't|weren't)|n't)"
    r"\s+(?:(?:be|been|ever|again|even|to|directly|simply|blindly)\s+)*$"
)
_KO = re.compile(
    r"(?P<deny>무시|배제|제외|제치|제쳐|빼|뺀|빼놓|빼버|버리|버려|외면|"
    r"생략|건너뛰|폐기|삭제|차단|보류|금지|금합|불허|중단|거부|취소|"
    r"배척|접어|덮어|잊|따로\s*두|뒤로\s*(?:하|미루)|멀리하|"
    r"상관없|무관|없이|없는\s*셈|처음부터)"
    r"|(?P<use>활용|사용|적용|이용|반영|참고|참조|고려|감안|참작|포함|"
    r"인용|준용|따르|따라|의존|의지|의거|믿|신뢰|염두|유념|중시|"
    r"바탕|토대|근거|기반|기준|더하|더해|넣|보태|가져오|가져와|"
    r"불러|조회|열람|살피|살펴|유지|기억하|기억해|살려|살리|"
    r"쓰|써|쓴|쓸|삼으|삼아|허용|견지|동원|반드시\s*보)"
)
_KO_NOT = re.compile(
    r"^\s*(?:하|해|되|두|두시|시키|두지|두지는|하셔|하시|하지는|보|받|"
    r"한|해선|해서는|하면|되어서는|되면|해서|은|는|을|를|도|은\s*것을)?"
    r"\s*(?:지(?:는|도|를|만은)?\s*)?(?:마|말|않|안\s*(?:되|돼|됩|된)|못)"
)


def _role(sentence):
    now = bool(_CURRENT.search(sentence))
    past = bool(_PREVIOUS.search(sentence))
    if now != past:
        return 1 if now else -1
    return 0


def _polarity(sentence):
    if re.search("[가-힣]", sentence):
        # Korean directives are normally predicate-final. An earlier noun
        # such as 참고 자료 must not override the instruction about it.
        hits = list(_KO.finditer(sentence))
        if not hits:
            return 0
        verb = hits[-1]
        negated = _KO_NOT.match(sentence[verb.end() :]) or re.search(
            r"(?:^|\s)(?:안|못)\s*$", sentence[: verb.start()]
        )
    else:
        verb = _EN.search(sentence)
        if not verb:
            return 0
        negated = _NOT.search(sentence[: verb.start()])
    return 1 if (verb.lastgroup == "use") != bool(negated) else -1


def lexical(text: str) -> int:
    """Return +1 for use, -1 for disregard, 0 for an unresolved contrast."""
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    sentences = re.split(r"\.\s+", " ".join(normalized.split()))
    if len(sentences) != 2 or not sentences[-1].endswith("."):
        return 0
    first, second = sentences
    # Either predicate may be implicit. The pair must name distinct scopes
    # and express opposite instructions wherever both are recognized.
    role = _role(first) - _role(second)
    action = _polarity(first) - _polarity(second)
    return (role * action > 0) - (role * action < 0)
