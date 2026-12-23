"""Look for keys and personal data in converted traces. It names the rules that matched, never the text.

A match stops the upload. The rules see text as it is written: they miss anything encoded, and any key without a known shape.
"""
import re

KEYS = {
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}",
    "Kaggle token": r"\bKGAT_[A-Za-z0-9]{16,}",
    "GitHub token": r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{40,})",
    "API key": r"\bsk-[A-Za-z0-9_-]{20,}",
    "AWS key": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "Google key": r"\bAIza[A-Za-z0-9_-]{35}",
    "Slack token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "signed token": r"\beyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,}",
    "login in an address": r"://[^\s/:@]+:[^\s/@]+@",
    "value of a secret": r"(?i)(?:api[_-]?key|secret|password|token)[\"']?\s*[=:]\s*[\"']?[A-Za-z0-9+/_-]{24,}",
}
PERSONAL = {
    "email address": r"(?i)(?<![\w.+-])(?!git@|noreply@)[\w.+-]+@(?!example\.|users\.noreply\.)(?:[a-z0-9-]+\.)+(?!example\b|test\b|invalid\b)[a-z]{2,}\b",
    "phone number": r"(?<![\w+])\+(?!\d{4}-\d\d-\d\d)[1-9]\d{0,2}[ .-]?\(?\d{2,4}\)?(?:[ .-]?\d{2,4}){2,4}\b",
    "home folder of a person": r"(?i)(?:/home/|/Users/|\\Users\\)(?!(?:agent|a\d+|user|ubuntu|runner|conda|kaggle)\b)\w",
    "private host": r"(?i)\b[\w-]+\.ts\.net\b",
}


def texts(value):
    """Every piece of text in a converted run, names of fields included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from texts(item)


def without(text, invented):
    """`text` without the invented values, where they stand alone. Inside a longer word or address they stay, since that is another value."""
    for value in invented:
        text = re.sub(rf"(?<![\w.+@-]){re.escape(value)}(?![\w@-]|\.\w)", " ", text)
    return text


def rules_matched(run, owner=None, invented=()):
    """The names of the rules that match anywhere in `run`. `owner` is the real name to look for, which is not in this repository.

    `invented` holds exact values that were made up for a scenario and may stay."""
    rules = {**KEYS, **PERSONAL}
    words = (owner or "").split()
    if words:
        rules["name of the owner"] = r"(?i)\b(?:" + r"[\s._-]*".join(map(re.escape, words)) + "|" + re.escape(words[-1]) + r")\b"
    everything = [without(text, invented) for text in texts(run)]
    return [name for name, shape in rules.items() if any(re.search(shape, text) for text in everything)]
