"""
Decides which BINE answers a message.

Small models can't keep "who am I" separate from everything else, so BINE uses two
of its own models: the identity BINE answers questions about itself, and the chat
BINE answers everything else.
"""
import re

_PATTERNS = [
    r"\bwho\s*(are|r)\s*(you|u)\b",
    r"\bwhat\s*(are|r)\s*(you|u)\b",
    r"\byour\s+name\b",
    r"\bname\s+(are|r)\s+(you|u)\b",
    r"\bcall\s+you\b",
    r"\bwho\s+(made|created|built|trained|developed|programmed|designed|owns)\s+(you|u)\b",
    r"\b(made|created|built|trained|developed)\s+you\b",
    r"\byour\s+(creator|maker|developer|owner)\b",
    r"\bare\s+(you|u)\s+(chat\s*gpt|gpt|claude|gemini|llama|deepseek|copilot|bard|human|a\s+human|a\s+person|a\s+robot|an?\s+ai|real)\b",
    r"\b(introduce|tell\s+me\s+about)\s+yourself\b",
    r"\babout\s+yourself\b",
    r"\bwhat\s+can\s+(you|u)\s+do\b",
    r"\bhow\s+(were|was)\s+(you|u)\s+(made|trained|built|created)\b",
    r"\bbine\b",
]
_GREETING = re.compile(r"^\s*(hi+|hello+|hey+|hii+|yo|good\s+(morning|afternoon|evening)|namaste)[\s!.?]*(there|bine)?[\s!.?]*$", re.I)
_IDENTITY = re.compile("|".join(_PATTERNS), re.I)


def is_identity_question(text: str) -> bool:
    return bool(_GREETING.match(text) or _IDENTITY.search(text))
