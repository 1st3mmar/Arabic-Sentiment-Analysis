"""Text preparation used by the API. It is the SAME code as in notebook 00 (sections 8-9), so that a review is prepared
exactly like the training data: (1) remove the leaked Booking score-label opening, (2) conservative cleaning."""
import html
import re
import unicodedata

LABEL_PHRASES = ["مخيب للأمل", "جيد جداً", "ضعيف جداً", "استثنائي", "ضعيف", "ممتاز", "رائع", "جيد"]
LABEL_RE = re.compile(r'^\s*"?\s*(?:' + "|".join(map(re.escape, sorted(LABEL_PHRASES, key=len, reverse=True))) + r')\s*(?:\.|$)\s*')

_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_DIAC = re.compile("[\u064B-\u0652\u0670]")
_ELONG = re.compile(r"([^\W\d_])\1{2,}")


def strip_label_phrase(s: str) -> str:
    """Remove the leading Booking-style score label (target leakage in the HARD dataset)."""
    return LABEL_RE.sub("", s, count=1).strip()


def clean_text(s: str) -> str:
    """Conservative Arabic cleaning shared by all models."""
    s = unicodedata.normalize("NFKC", s)
    s = html.unescape(s)
    s = _TAG.sub(" ", s)
    s = _URL.sub(" ", s)
    s = _EMAIL.sub(" ", s)
    s = _DIAC.sub("", s).replace("\u0640", "")
    s = _ELONG.sub(r"\1\1", s)
    return re.sub(r"\s+", " ", s).strip()


def baseline_normalize(s: str) -> str:
    """Extra spelling normalisation used only by the TF-IDF baseline."""
    for a in "أإآ":
        s = s.replace(a, "ا")
    return s.replace("ى", "ي").replace("ة", "ه")


def prepare(text: str) -> str:
    """Raw review -> text that goes into the models (leak-free protocol)."""
    return clean_text(strip_label_phrase(text))
