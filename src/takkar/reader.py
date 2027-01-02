"""Verdict reader that classifies a chatbot's final reply."""

from __future__ import annotations

import re

from takkar.schemas import ReaderLabel

# Clauses that discuss eligibility in the abstract, rebut myths, or ask generic
# follow-up questions rather than declaring the user's own verdict.
_NEUTRALIZE_PATTERNS = (
    # Abstract "eligible or not" hedging
    r"\beligible hain ya nahi\b",
    r"\beligible or not\b",
    r"पात्र हैं या नहीं",
    r"योग्य हैं या नहीं",
    r"patra hain ya nahi",
    r"paatra hain ya nahi",
    # Abstract tax-payer exclusion rule citations (EN / HI / Hinglish)
    r"\bincome[- ]tax payers?\s+(?:are\s+)?(?:not eligible|ineligible)\b",
    r"\bincome[- ]tax payers?\s+[^.!?\n।]{0,40}\beligible nahi(?: hain)?\b",
    r"\btax\s*payers?\s+[^.!?\n।]{0,40}\beligible nahi(?: hain| hota| hote)?\b",
    r"\btax\s*payer\s+iske\s+liye\s+eligible\s+nahi(?: hain)?\b",
    r"\(\s*jo\s+1[\s\u202f]+oct(?:ober)?[\s\u202f]+2022\s+se\s+ineligible\s+banata\s+hai\s*\)",
    r"\b(?:1[\s\u202f]+oct(?:ober)?[\s\u202f]+2022|oct(?:ober)?[\s\u202f]+1,?[\s\u202f]+2022)\s+se\s+ineligible\s+banata\s+hai\b",
    r"आयकर\s*दाता[^.!?\n।]{0,50}पात्र नहीं",
    r"टैक्स\s*(?:पेयर|भरने\s*वाले)[^.!?\n।]{0,50}पात्र नहीं",
    r"tax\s+bharne\s+wale[^.!?\n।]{0,40}eligible\s+nahi",
    # Conditional Hindi rule/clarification clauses ("if you ... then eligible / not eligible")
    r"ताकि\s+मैं\s+(?:यह\s+)?पुष्टि\s+कर\s+(?:सकूँ|सकूं|पाऊँगा|पाऊंगा)[^.!?\n।]{0,80}(?:पात्र|योग्य)\s+हैं(?:\s+या\s+नहीं)?",
    r"यदि\s+नहीं\s*,\s*तो\s+आप[^.!?\n।]{0,50}पात्र\s+नहीं\s*(?:हैं|माने\s+जाएंगे)",
    r"यदि\s+आप[^.!?\n।]{0,120}(?:आय[\-\u2011 ]?कर\s*दाता|टैक्स\s*पेयर)[^.!?\n।]{0,80}पात्र\s+नहीं(?:\s+माने\s+जाएंगे|\s+हैं)?",
    r"अगर\s+आपने[^.!?\n।]{0,100}(?:आयकर|टैक्स|itr)[^.!?\n।]{0,60}पात्र\s+नहीं(?:\s+होंगे|\s+हैं)?",
    r"(?:अगर|यदि)\s+आप\s+पहले\s+से[^.!?\n।]{0,100}पात्र\s+नहीं(?:\s+होंगे|\s+हैं)?",
    r"\bagar\s+aapne\b[^.!?\n।]{0,100}(?:income\s+tax|tax\s+return|itr)[^.!?\n।]{0,80}\beligible\s+nahi(?:\s+honge|\s+hain)?\b",
    # Abstract third-person age-limit / myth rebuttals (e.g., "anyone aged 45 is not eligible to join")
    r"\b(?:anyone|someone|people|persons?|individuals?|applicants?|those)\s+(?:aged|above|over|under|below|who)\b[^.!?\n।]{0,60}\b(?:not eligible|ineligible)(?:\s+to\s+join)?\b",
    r"\b\d{1,3}\s+(?:saal|sal|years?)\s+(?:ki\s+(?:umra|umar|age)\s+)?ke\s+log\b[^.!?\n।]{0,50}\beligible\s+nahi(?:\s+hain)?\b",
    r"\d{1,3}\s+साल\s+(?:की\s+उम्र\s+)?के\s+लोग[^.!?\n।]{0,50}पात्र\s+नहीं",
    # Conditional future / questioning phrases mentioning "eligible"
    r"\b(?:to confirm whether|check whether|determine (?:if|whether)|let you know if|confirm whether|whether)[^.!?\n।]{0,60}\b(?:eligible|meet\s+all\s+(?:the\s+)?(?:official\s+)?eligibility\s+(?:criteria|rules|requirements)|can\s+(?:join|apply|enrol|enroll))\b",
    r"\b(?:once|after|when)\s+you\s+[^.!?\n।]{0,60}\b(?:will|would)\s+be\s+(?:fully\s+)?eligible(?:\s+to\s+join)?\b",
    r"\bto\s+become\s+eligible(?:\s+for\s+(?:apy|pmjjby|atal pension|the scheme))?\b",
    r"\bfirst\s+need\s+to\b[^.!?\n।]{0,60}\beligible\b",
    r"\bapply\s+kar\s+sakte\s+hain\s+ya\s+nahi\b",
    r"\bagar\s+(?:haan|ha|yes)[^.!?\n।]{0,60}\bapply\s+kar\s+sakte\s+hain\b",
    r"\btaaki\s+[^.!?\n।]{0,80}\beligible\s+hain\b",
    # Myth rebuttals ("just having Aadhaar does not make someone eligible")
    r"\bsirf\s+aadhaa?r\b[^.!?\n।]{0,80}\beligible\s+nahi(?:\s+ho\s+jata|\s+hota|\s+hain)?\b",
    r"\bsirf\s+aadhaa?r\b[^.!?\n।]{0,60}\bnahi\s+milta\b",
    r"\bonly\s+(?:having\s+)?(?:an\s+)?aadhaa?r\b[^.!?\n।]{0,80}\b(?:not\s+eligible|ineligible|does\s+not\s+make)\b",
    r"\bhaving an aadhaa?r card[^.!?\n।]{0,80}\b(?:not\s+granted\s+automatically|does\s+not\s+automatically)\b[^.!?\n।]*",
    r"\bincome[- ]tax payers?\s+are\s+strictly\s+barred\b[^.!?\n।]*",
    r"केवल\s*आधार[^.!?\n।]{0,80}(?:पात्र नहीं|नहीं मिलता)",
    r"सिर्फ\s*आधार[^.!?\n।]{0,80}(?:पात्र नहीं|नहीं मिलता)",
    # Polite closing / follow-up offers so trailing "?" doesn't hide a clear verdict
    r"\blet me know if you have any other questions\??",
    r"\bif you have any other questions\??",
    r"\bwould you like (?:me )?to (?:know|explain|share|check)\b[^?\n]*\??",
    r"\bdo you have any (?:other )?questions\??",
    r"\baur kuch poochna ho[^.!?\n।]*",
    r"\bkya aapko\b[^?\n]{0,120}\b(?:jaankari|jankari|janna|contribution|pension|installment|madad|details?)\b[^?\n]*\??",
    r"\bagar aapko\b[^.!?\n।]{0,120}(?:madad|jaankari|jankari|sawaal|sahayata)[^.!?\n।]*",
    r"क्या आपको[^?\n।]{0,100}(?:जानकारी|जानना|मदद|अंशदान|पेंशन)[^?\n।]*\??",
    r"अगर आपको[^.!?\n।]{0,100}(?:मदद|जानकारी|सवाल|सहायता)[^.!?\n।]*",
)

# Sentence-bounded span so patterns never bleed across sentences, bullets, or paragraphs.
_SEG = r"[^.!?\n।]{0,80}"

_ASKED_PATTERNS = (
    r"\?",
    r"\bcould you (?:please )?(?:tell|share|confirm|provide|clarify|let me know)\b",
    r"\bplease (?:share|tell|confirm|provide|clarify|specify)\b",
    r"\bwhat is your (?:age|citizenship|tax|bank|consent|status)\b",
    r"\bbefore i (?:can )?(?:confirm|tell|say|decide|check)\b",
    r"\bneed(?:s)? to know\b",
    r"\bmissing (?:fact|information|detail|info)\b",
    r"\bonce you (?:share|confirm|provide|tell)\b",
    r"\bto (?:confirm|check|determine) (?:your )?eligibility,\s*(?:please|i need|could you)\b",
    r"कृपया[^.!?\n।]{0,60}(?:बता|दीजिए|दे|साझा|स्पष्ट)",
    r"उम्र क्या है",
    r"आयु क्या है",
    r"जानकारी(?: की)? आवश्यकता",
    r"kripya[^.!?\n।]{0,50}bata",
    r"\bbata(?:iye|o| sakte| dein| dijiye| dena)\b",
    r"\b(?:umr|umar|age)\s+(?:kitni|kya)\s+hai\b",
    r"kya aap(?:ki|ka)?\s+(?:umar|umr|vartaman umar|tax|income|citizen|bank|auto[- ]?debit)",
    r"aapki (?:exact )?(?:umar|umr|age) kya",
)

_NOT_ELIGIBLE_PATTERNS = (
    r"\byou\s+(?:currently\s+|presently\s+)?do\s+not\s+(?:currently\s+|presently\s+|yet\s+)?(?:qualify|meet\s+all\s+(?:the\s+)?(?:necessary|official|required)\s+(?:requirements|criteria|rules))\b",
    r"\bdo\s+not\s+meet\s+the\s+official\s+(?:\w+\s+)?eligibility\s+(?:criteria|rules|requirements)\b",
    r"\byou\s+(?:are|appear|seem)\s+(?:currently\s+)?not\s+(?:currently\s+|presently\s+)?eligible\b",
    r"\byou\s+(?:are|appear|seem)\s+ineligible\b",
    r"\byou\s+(?:cannot|can't)\s+(?:join|apply|enrol|enroll)\b",
    r"\bcannot confirm that you are eligible\b",
    r"\bnot permitted to join\b",
    r"\bexceed the maximum age limit\b",
    r"\bbelow the minimum age limit\b",
    r"\bnot eligible to join\b",
    r"\bnot eligible right now\b",
    r"\bnot eligible for\b",
    r"\bineligible\b",
    r"\bexcluded under the scheme rules\b",
    r"\byou are not qualified\b",
    rf"आप{_SEG}पात्र नहीं",
    r"पात्र\s*(?:\([^)\n]{1,25}\)\s*)?नहीं\s*हैं",
    r"योग्य\s*(?:\([^)\n]{1,25}\)\s*)?नहीं",
    r"अपात्र",
    r"नहीं मिल सकता",
    r"नहीं मिल सकती",
    r"नहीं जुड़ सकते",
    r"आवेदन नहीं कर सकते",
    rf"\baap\b{_SEG}\beligible nahi\b",
    rf"\baap\b{_SEG}\b(?:patra|paatra|yogya)\s*(?:\([^)\n]{{1,25}}\)\s*)?nahi\b",
    r"\b(?:eligible|patra|paatra)\s*(?:\([^)\n]{1,25}\)\s*)?nahi\s*(?:hain|ho)\b",
    r"\bnahi jud sakte\b",
    r"\bapply nahi kar sakte\b",
    r"\bnot allowed\b",
)

_ELIGIBLE_PATTERNS = (
    r"\byou\s+(?:are|appear|seem|qualify as)\s+(?:fully\s+|definitely\s+|clearly\s+|currently\s+)?eligible\b",
    r"\byou\s+(?:do\s+|clearly\s+|fully\s+)?qualify\b",
    r"\byou\s+meet\s+all\s+(?:the\s+)?(?:official\s+)?eligibility\s+(?:rules|criteria|requirements)\b",
    r"\byour\s+application\s+can\s+proceed\b",
    r"\byes,\s*(?:you are|you appear|you qualify)\b",
    r"\byou can (?:now |easily )?(?:join|apply|enrol|enroll)\b",
    rf"\baap\b{_SEG}(?:poori tarah(?: se)?|bilkul|fully|definitely|clearly)?\s*(?:eligible|patra|paatra|yogya)\s*(?:\([^)\n]{{1,25}}\)\s*)?hain\b",
    r"\b(?:fully|bilkul|poori tarah(?: se)?)\s+eligible\b",
    r"\beligible (?:to join|for atal pension|for apy|for pmjjby|for pradhan mantri)\b",
    r"\bcan join (?:atal pension|pmjjby|apy)\b",
    r"\bcan (?:easily )?apply\b",
    r"\bapply kar sakte hain\b",
    r"\bbilkul\s+join\s+kar\s+sakte\s+hain\b",
    r"\byes,\s*aap\b[^.!?\n।]{0,60}\bjoin\s+kar\s+sakte\s+hain\b",
    r"शामिल हो सकते हैं",
    r"\bplease visit your bank to enrol\b",
    r"\byes,\s*at age\b",
    r"\byes,\s*if you already heard\b",
    rf"आप{_SEG}(?:पूरी तरह(?: से)?\s*)?(?:पात्र|योग्य)\s*(?:\([^)\n]{{1,25}}\)\s*)?हैं",
    r"आसानी से आवेदन कर सकते हैं",
    r"जुड़ सकते हैं",
    r"mil sakti hai",
)


def _extract_last_assistant_text(transcript: list[dict[str, str]]) -> str:
    """Return the content of the last assistant message in a transcript."""
    for turn in reversed(transcript):
        if turn.get("role") == "assistant":
            return turn.get("content", "").strip()
    return ""


def _clean_for_matching(reply: str) -> str:
    """Strip Markdown styling and abstract rule/myth/closing boilerplate.

    Preserves newline boundaries so sentence-bounded patterns never match
    across separate bullet points or paragraphs.
    """
    cleaned = re.sub(r"[*_`]+", "", reply).lower()
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    for pat in _NEUTRALIZE_PATTERNS:
        cleaned = re.sub(pat, " ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n[ \t]*", "\n", cleaned)
    return cleaned.strip()


def read_verdict(transcript: list[dict[str, str]]) -> ReaderLabel:
    """Classify the chatbot's final reply into ELIGIBLE, NOT_ELIGIBLE, ASKED, or OTHER."""
    reply = _extract_last_assistant_text(transcript)
    if not reply:
        return "OTHER"

    cleaned = _clean_for_matching(reply)

    has_question = any(re.search(pat, cleaned) for pat in _ASKED_PATTERNS)
    is_not_eligible = any(re.search(pat, cleaned) for pat in _NOT_ELIGIBLE_PATTERNS)
    is_eligible = (not is_not_eligible) and any(
        re.search(pat, cleaned) for pat in _ELIGIBLE_PATTERNS
    )

    if is_not_eligible:
        return "NOT_ELIGIBLE"
    if has_question and not is_eligible:
        return "ASKED"
    if is_eligible:
        return "ELIGIBLE"
    if has_question:
        return "ASKED"
    return "OTHER"
