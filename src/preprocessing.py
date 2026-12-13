import re
import unicodedata

HTML_TAG_PATTERN = r"<[^>]+>"
TOKEN_PATTERN = r"[a-z0-9]+(?:'[a-z]+)?|[!?]"

_html_re = re.compile(HTML_TAG_PATTERN)
_token_re = re.compile(TOKEN_PATTERN)

_APOSTROPHES = {
    0x2018: "'",
    0x2019: "'",
    0x00B4: "'"
}


def clean_text(text):
    """Clean review text using the project's training preprocessing."""
    text = str(text).lower()
    text = _html_re.sub(" ", text)
    text = text.translate(_APOSTROPHES)
    text = unicodedata.normalize("NFKD", text).encode(
        "ascii", "ignore"
    ).decode("ascii")
    return " ".join(_token_re.findall(text))
