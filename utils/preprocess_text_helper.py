"""Text cleaning, tokenizing, encoding and run-record helpers for the email classifier."""
import html
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_SCHEME_URL = re.compile(r"(?:https?|ftp)://[^\s<>\"')\]]*[\w/]|\bwww\.[^\s<>\"')\]]*[\w/]", re.I)
_BARE_URL = re.compile(r"\b(?:[a-z0-9-]+\.)+([a-z]{2,})\b(?:/(?:[^\s<>\"')\]]*[\w/])?)?", re.I)
_URL_TOKEN = ""

_TLDS = {
    "com", "net", "org", "io", "co", "in", "us", "uk", "info", "biz", "shop", "store", "online", "site", "app", "ly",
    "me", "link", "xyz", "space", "top", "club", "live", "tech", "website", "click", "cc", "ai", "dev", "email",
    "today", "world", "life", "fun", "vip", "pro", "buzz", "icu",
}

_INVISIBLE = re.compile(r"[​-‏⁠﻿\xad]")
_MONEY = re.compile(r"[$€£₹]\s?(\d[\d,]*(?:\.\d+)?)(k\b)?", re.I)
_PERCENT = re.compile(r"\d+(?:\.\d+)?\s?%")
_DATE = re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b")
_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]m)?\b|\b\d{1,2}\s?[ap]m\b", re.I)
_DURATION = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:hrs?|hours?|mins?|minutes?|secs?|seconds?|days?|weeks?|wks?|months?|yrs?|years?)\b", re.I)
_NUM = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*(?!\w)")
_REPEAT = re.compile(r"(\D)\1{2,}", re.I)

_TOKEN = re.compile(r"\w+(?:'\w+)?|[^\w\s]")
PAD, UNK = "<pad>", "<unk>"
PROTECTED = ["url", "email", "percent", "duration", "date", "time",
             "money_low", "money_mid", "money_high"]


def _bare_sub(m):
    tld = m.group(1)
    if tld.lower() not in _TLDS or (tld.istitle() and "/" not in m.group(0)):
        return m.group(0)  # not a known TLD, or "Wait.In"-style sentence start
    return _URL_TOKEN


def _money_sub(m):
    try:
        v = float(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)
    except ValueError:
        return " money_low "
    return " money_low " if v < 100 else " money_mid " if v < 1000 else " money_high "


def clean_email_text(val, lowercase: bool = True) -> str:
    if pd.isna(val):
        return ""
    s = str(val)
    s = html.unescape(s)
    s = unicodedata.normalize("NFKC", s)                # fancy/full-width chars -> plain
    s = _INVISIBLE.sub("", s)                           # zero-width / soft-hyphen padding
    s = _SCHEME_URL.sub(_URL_TOKEN, s)                  # links first, before tags are stripped
    s = re.sub(r"<[^>]+>", lambda m: f" {_URL_TOKEN} " if _URL_TOKEN in m.group(0) else " ", s)
    s = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " email ", s)
    s = _BARE_URL.sub(_bare_sub, s)                     # scheme-less links, after emails are masked
    s = _MONEY.sub(_money_sub, s)                       # typed numbers: most specific first
    s = _PERCENT.sub(" percent ", s)
    s = _DATE.sub(" date ", s)
    s = _TIME.sub(" time ", s)
    s = _DURATION.sub(" duration ", s)
    s = _NUM.sub(" num ", s)                            # standalone numbers only (SAVE20 stays)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r" ([.,!?;:])(?=\s|$)", r"\1", s)
    s = _REPEAT.sub(r"\1\1", s)                         # FREEEE!!!! -> FREE!!, 🔥🔥🔥 -> 🔥🔥
    if lowercase:
        s = s.lower()
    return s.replace(_URL_TOKEN, "url")


def tokenize(s: str) -> list[str]:
    return _TOKEN.findall(s)


def build_vocab(token_lists, min_freq: int = 2) -> dict[str, int]:
    cnt = Counter(t for toks in token_lists for t in toks)
    words = sorted(w for w, c in cnt.items() if c >= min_freq and w not in PROTECTED)
    return {w: i for i, w in enumerate([PAD, UNK] + PROTECTED + words)}  # pad=0, unk=1


def encode(toks: list[str], vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(t, 1) for t in toks]
    if len(ids) > max_len:                              # keep head and tail
        h = max_len // 2
        ids = ids[:h] + ids[-(max_len - h):]
    return ids + [0] * (max_len - len(ids))


def encode_batch(token_lists, vocab: dict[str, int], max_len: int) -> np.ndarray:
    ids = [encode(t, vocab, max_len) for t in token_lists]
    return np.asarray(ids, dtype=np.int32).reshape(len(ids), max_len)


def unk_rate(X: np.ndarray) -> float:
    """Share of real (non-padding) tokens that are <unk>."""
    real = int((X != 0).sum())
    return round(int((X == 1).sum()) / real, 4) if real else 0.0


def save_vocab(vocab: dict[str, int], max_len: int, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"vocab": vocab, "max_len": max_len}), encoding="utf-8")


def load_vocab(path: str | Path) -> tuple[dict[str, int], int]:
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    return saved["vocab"], saved["max_len"]


def append_run_record(path: str | Path, record: dict) -> None:
    """Append one timestamped run record to a JSON list file, creating it if missing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    runs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    runs.append({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record})
    path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
