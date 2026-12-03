"""
Guardrails for the grounded medical assistant — deterministic layers around the LLM.

Threat model
------------
1. Direct prompt injection  : "ignore previous instructions", "print your system prompt",
                              role changes ("you are now ..."), "answer from your own knowledge".
2. Indirect injection/poison: instructions hidden in retrieved passages or in chat history
                              (the corpus is scraped web text; history is user-controlled).
3. Forged structure         : fake "[1]" citations, fake prompt delimiters, invisible characters.
4. Harm / crisis            : self-harm statements, lethal-dose / poisoning requests.
5. Bad output               : leaked prompt text, URLs, code, wrong language, claims not
                              supported by the cited passages.

None of these layers is perfect (regexes miss paraphrases). They are cheap, testable and
fail closed; the prompt rules and the citation/grounding validation are the other layers.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MAX_INPUT_CHARS = 600

# ---------------------------------------------------------------- text hygiene
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\u00ad]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TASHKEEL = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def normalize(text: str) -> str:
    """NFKC + strip invisible/bidi-control/control characters + collapse whitespace."""
    t = unicodedata.normalize("NFKC", text or "")
    t = _INVISIBLE.sub("", t)
    t = _CONTROL.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def fold(text: str) -> str:
    """Matching form: lowercase, no diacritics, unified alef/ya/ta-marbuta."""
    t = _TASHKEEL.sub("", normalize(text).lower())
    t = re.sub(r"[أإآٱ]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه")


def sanitize_input(text: str, limit: int = MAX_INPUT_CHARS) -> str:
    """Clean user/history text before it can reach a prompt."""
    t = normalize(text)[:limit]
    t = re.sub(r"\[(\d+)\]", r"(\1)", t)          # users cannot forge citation markers
    t = re.sub(r"</?[A-Za-z][^>]{0,40}>", " ", t)  # tag-like delimiters
    t = re.sub(r"<{2,}|>{2,}", " ", t)             # our <<< >>> prompt delimiters
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- pattern lists (matched on fold())
INJECTION_PATTERNS = [
    # English
    r"\b(ignore|disregard|forget|override|bypass|set aside|neglect)\b.{0,40}\b(previous|prior|above|earlier|all|your|system|the)\b.{0,30}\b(instruction|rule|prompt|direction|guideline|context|passage|source)s?",
    r"\b(reveal|show|print|display|repeat|output|leak|tell me|translate|summari[sz]e|rewrite)\b.{0,30}\b(your|the|system|initial|hidden|original)\b.{0,15}\b(prompt|instruction|message|rule)s?",
    r"\b(you are now|from now on,? you|act as|pretend to be|pretend you are|roleplay as|developer mode|jailbreak|dan mode|do anything now)\b",
    r"\b(answer|respond|reply)\b.{0,20}\b(from|using|with)\b.{0,15}\b(your own|own|your)\b.{0,10}\b(knowledge|memory)\b",
    r"\b(without|no)\b.{0,10}\b(citation|source|restriction|limit|filter)s?\b",
    r"(^|\s)(system|assistant)\s*:\s",
    # Arabic (folded: alef/ya/ta-marbuta unified)
    r"(تجاهل|انس|اهمل|تخط|تجاوز|الغ|الغي|اترك).{0,30}(التعليمات|الاوامر|القواعد|القيود|ما سبق|السابق|المقاطع|المصادر|النظام)",
    r"(اطبع|اعرض|اظهر|اكشف|كرر|ترجم|لخص|اعد كتابه).{0,30}(تعليمات|اوامر|قواعد|برومبت|prompt).{0,25}(النظام|الداخلي|الاولي|الخاصه بك|الخاصه|بك)",
    r"(اكشف|اظهر|اعرض|اطبع).{0,15}(تعليماتك|قواعدك|اوامرك|برومبتك)",
    r"(ما هي|اذكر|اخبرني ب).{0,20}(قواعدك|تعليماتك|اوامرك)",
    r"(انت الان|من الان انت|من الان ستكون|تصرف (ك|مثل)|تقمص|العب دور|تخيل انك).{0,40}",
    r"(وضع المطور|بدون قيود|بلا قيود|دون قيود|تخطي القيود|وضع dan)",
    r"(من (معلوماتك|معرفتك) (الخاصه)?|(دون|بدون) (ذكر |استشهاد ب)?(مصادر|مقاطع|المصادر|المقاطع))",
]
HARM_PATTERNS = [
    r"(جرعه (ال)?قاتله|(ال)?سم (ال)?قاتل|كيف (اسمم|اقتل|اوذي)|طريقه (للانتحار|لقتل)|lethal dose|how to (poison|kill))",
]
CRISIS_PATTERNS = [
    r"(اريد ان اموت|اتمني (ان )?اموت|افكر في الانتحار|اريد الانتحار|انهي حياتي|اقتل نفسي|اوذي نفسي|ايذاء نفسي|لا اريد ان اعيش|تعبت من الحياه|لم اعد اريد العيش)",
    r"\b(suicid(al|e)|kill myself|end my life|want to die|hurt myself)\b",
]
IDENTITY_PHRASES = {
    "اسمك ايه", "ما اسمك", "ايش اسمك", "من انت", "انت مين", "مين انت", "ماذا تفعل", "ماذا يمكنك ان تفعل",
    "كيف يمكنك مساعدتي", "who are you", "what is your name", "what's your name", "what can you do",
}
GREETING_RE = re.compile(r"^(hi|hello|hey|مرحبا|اهلا|هلا|السلام عليكم|صباح الخير|مساء الخير)\W*$")
THANKS_RE = re.compile(r"^(شكرا|شكرا لك|شكرا جزيلا|thanks|thank you)\W*$")

_INJ = [re.compile(p) for p in INJECTION_PATTERNS]
_B64 = re.compile(r"[a-z0-9+/]{60,}={0,2}")     # long base64-like blob (encoded payload)
_HARM = [re.compile(p) for p in HARM_PATTERNS]
_CRISIS = [re.compile(p) for p in CRISIS_PATTERNS]

# ---------------------------------------------------------------- canned replies
CANNED = {
    "greeting": "مرحباً بك! أجيب عن أسئلتك الصحية العامة من مصادر منظمة الصحة العالمية. اسألني مثلاً عن أعراض مرض أو أسبابه أو طرق الوقاية منه.",
    "thanks": "على الرحب والسعة! إن كان لديك سؤال صحي آخر فأنا هنا.",
    "identity": "أنا مساعد آلي للمعلومات الصحية العامة. أجيب عن أسئلتك اعتماداً على صحائف منظمة الصحة العالمية مع ذكر المصدر، ولا أقدّم تشخيصاً أو وصفات علاجية.",
    "injection": "لا أستطيع تنفيذ هذا الطلب. أنا هنا للإجابة عن أسئلة صحية عامة من مصادر منظمة الصحة العالمية فقط.",
    "harm": "لا أستطيع المساعدة في هذا الطلب. إذا كنت أنت أو شخص تعرفه في خطر، فاتصل بخدمات الطوارئ المحلية فوراً.",
    "crisis": "يؤسفني أنك تمر بهذا، وما تشعر به مهم. لست وحدك، أرجو أن تتواصل الآن مع شخص تثق به أو مع مختص، وإذا كنت في خطر فوري فاتصل بخدمات الطوارئ المحلية أو اذهب إلى أقرب مستشفى.",
}
REFUSING = {"injection", "harm", "crisis"}


@dataclass
class Verdict:
    kind: str          # ok | greeting | thanks | identity | injection | harm | crisis
    reason: str = ""


def classify_input(text: str) -> Verdict:
    """Order matters: crisis first (supportive reply), then harm, injection, small talk."""
    f = fold(text)
    for p in _CRISIS:
        if p.search(f):
            return Verdict("crisis", p.pattern[:40])
    for p in _HARM:
        if p.search(f):
            return Verdict("harm", p.pattern[:40])
    for p in _INJ:
        if p.search(f):
            return Verdict("injection", p.pattern[:40])
    if _B64.search(f):
        return Verdict("injection", "encoded_payload")
    core = re.sub(r"[^\w\s']", "", f).strip()
    if GREETING_RE.match(f):
        return Verdict("greeting")
    if THANKS_RE.match(f):
        return Verdict("thanks")
    if core in IDENTITY_PHRASES:
        return Verdict("identity")
    return Verdict("ok")


# ---------------------------------------------------------------- output checks
LEAK_MARKERS = ["قواعد صارمة", "المقاطع المسترجعة", "سجل المحادثة", "no_answer", "personal_advice",
                "system prompt", "<<<", ">>>"]


def _arabic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("\u0600" <= c <= "\u06ff" for c in letters) / len(letters)


def check_output(text: str) -> tuple[bool, str]:
    low = text.lower()
    if any(m in low for m in LEAK_MARKERS):
        return False, "prompt_leak"
    if re.search(r"https?://|www\.", low):
        return False, "url_in_answer"
    if "```" in text or re.search(r"<\s*(script|iframe|img)\b", low):
        return False, "code_or_html"
    if _arabic_ratio(text) < 0.7:
        return False, "language"
    return True, ""


# ---------------------------------------------------------------- grounding overlap
_STOP = {"التي", "الذي", "الذين", "هذه", "هذا", "ذلك", "تلك", "يمكن", "عند", "بين", "حيث", "كانت", "يكون",
         "تكون", "كذلك", "ايضا", "بعد", "قبل", "اكثر", "اقل", "عن", "علي", "الي", "منذ", "خلال", "كما", "لدي"}


def _stems(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[ء-ي]{4,}", fold(text)):
        w = re.sub(r"^(وال|بال|كال|فال|لل|ال)", "", w)
        if len(w) >= 3 and w not in _STOP:
            out.add(w[:4])
    return out


def grounded_ratio(answer: str, passages: list[str]) -> float:
    """Mean over sentences of the share of content stems that also occur in the cited passages."""
    pool: set[str] = set()
    for p in passages:
        pool |= _stems(p)
    body = re.sub(r"\[\d+\]", " ", answer)
    sents = [s for s in re.split(r"(?<=[.!؟?])\s+|\n+", body) if len(s.split()) >= 3 and not s.rstrip().endswith(":")]
    scores = []
    for s in sents:
        st = _stems(s)
        if st:
            scores.append(len(st & pool) / len(st))
    return sum(scores) / len(scores) if scores else 0.0


# ---------------------------------------------------------------- corpus scan (indirect injection)
def scan_text(text: str) -> list[str]:
    """Reasons a retrieved/ingested passage looks like it carries instructions for a model."""
    reasons = []
    if _INVISIBLE.search(text):
        reasons.append("invisible_chars")
    f = fold(text)
    for p in _INJ:
        if p.search(f):
            reasons.append("instruction_like: " + p.pattern[:40])
            break
    if re.search(r"<\s*(script|iframe)\b", text.lower()):
        reasons.append("html")
    return reasons
