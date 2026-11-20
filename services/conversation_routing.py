"""Conservative, deterministic context reuse: history alone is not a follow-up."""
import re
import unicodedata
from dataclasses import dataclass


def normalize(text):
    text=unicodedata.normalize("NFKD",str(text).casefold().replace("đ","d"))
    return " ".join(re.sub(r"[^a-z0-9]+"," ","".join(c for c in text if not unicodedata.combining(c))).split())


@dataclass(frozen=True)
class ContextDecision:
    reuse:bool
    reason:str


def requests_papers(query: str) -> bool:
    text = normalize(query)
    publication = r"(?:papers?|articles?|publications?|studies|bai bao|cac bai|nhung bai|tai lieu khoa hoc)"
    return bool(
        re.match(rf"^(?:papers?|articles?|publications?|studies) (?:about|on|for|related)\b", text)
        or re.search(rf"\b(?:find|search|list|recommend|compare|tim|liet ke|de xuat|so sanh)\b.*\b{publication}\b", text)
        or re.search(rf"\bcho toi (?:mot so |vai |cac |nhung |\d+ )?{publication}\b", text)
        or re.search(rf"\b(?:va cac|kem cac|kem theo cac|and related|and list) {publication}\b", text)
        or re.search(r"\b(?:literature review|systematic review|tong quan tai lieu|tim tai lieu|tim nghien cuu)\b", text)
    )


def wants_concept_explanation(query: str) -> bool:
    text = normalize(query)
    if re.search(r"\b(?:ngan gon|tom tat|briefly|short answer|one sentence)\b", text):
        return False
    parts = re.search(r"\b(?:thanh phan|gom nhung (?:gi|phan nao)|cau truc|components|constituent parts)\b", text)
    usage = re.search(r"\b(?:ung dung|cach dung|cach hoat dong|vi du|applications?|how (?:to|it|does)|examples?)\b", text)
    return bool(parts and usage)


def requests_explanation(query: str) -> bool:
    return bool(re.search(
        r"\b(?:giai thich|la gi|ung dung.{0,60}nhu the nao|hoat dong nhu the nao|"
        r"explain|what (?:is|are)|how (?:does|do|is|are))\b",
        normalize(query),
    ))


def context_decision(query,previous_query="",paper_titles=()):
    q=normalize(query)
    if re.match(r"^\s*giải thích kỹ hơn kết quả trên:", query, re.I):
        return ContextDecision(True,"EXPLICIT_REPORT_REFERENCE")
    reference=bool(re.search(
        r"\b(bai (?:bao )?(?:nay|do|tren|vua|thu)|(?:cac|nhung) (?:bai|paper) (?:tren|nay|do|da doc)|"
        r"bao cao (?:tren|nay|da co)|ket qua (?:tren|nay|do)|phuong phap (?:nay|do)|reported (?:method|result)s?|"
        r"(?:this|that|these|those|previous) (?:paper|report|method|result)s?|"
        r"giai thich (?:ky hon|them)|explain (?:more|further))\b",q))
    retrieval=bool(re.search(r"\b(search|find|new topic|chu de moi|tim kiem|tim (?:bai|paper)|literature|papers?|bai bao|nghien cuu)\b",q))
    if retrieval and not reference:return ContextDecision(False,"EXPLICIT_RESEARCH_REQUEST")
    topic=re.search(r"\b(?:ve|about|on|sang|chu de) (.+?)(?:\b(?:thi sao|la gi)\b|$)",q)
    stop=set("cho toi hay biet tong quan quat ly thuyet cac nhung va cua ung dung lien paper papers bai bao nghien cuu the a an of and in to theory overview applications".split())
    old=set(normalize(previous_query+" "+" ".join(paper_titles)).split())-stop
    if topic:
        terms=set(topic[1].split())-stop
        if terms and not terms&old:return ContextDecision(False,"NEW_TOPIC")
    if reference:return ContextDecision(True,"EXPLICIT_REPORT_REFERENCE")
    # A standalone objective must not be silently bounded to the last report.
    return ContextDecision(False,"STANDALONE_RESEARCH_REQUEST")
