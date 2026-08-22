"""Text normalisation used by every text pipeline."""
import re


def strip_own_name(text, name):
    """Character names appear in ~91% of the bios and carry no dere signal.

    Replacing them with a placeholder stops the linear models from memorising
    individual characters and keeps pronoun statistics intact.
    """
    text = str(text)
    parts = [p for p in re.split(r"[^A-Za-z]+", str(name)) if len(p) > 2]
    for p in sorted(parts, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(p)}(?:'s)?\b", "PERSON", text)
    return text


def clean(text):
    text = re.sub(r"\s+", " ", str(text))
    return text.strip()
