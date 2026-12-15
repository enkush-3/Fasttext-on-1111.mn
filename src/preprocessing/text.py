"""Verified raw text normalization and label helpers."""

import html
from pathlib import Path
import re
from typing import Any
import unicodedata

import pandas as pd

REPLACEMENT_MARKER_PATTERNS = (
    re.compile(r"ã¯â¿â½", re.IGNORECASE),
    re.compile(r"Ã¯Â¿Â½", re.IGNORECASE),
    re.compile(r"ï¿½", re.IGNORECASE),
)

EXTENDED_LATIN_RUN_RE = re.compile(r"[\u00A0-\u00FF]+")

CYRILLIC_RE = re.compile(r"[А-Яа-яЁёӨөҮүІіЄєЇї]")

CYRILLIC_O_STROKE_RE = re.compile(r"(?<=[А-Яа-яЁёӨөҮүІі])ø|ø(?=[А-Яа-яЁёӨөҮүІі])")

CYRILLIC_O_STROKE_UPPER_RE = re.compile(r"(?<=[А-Яа-яЁёӨөҮүІі])Ø|Ø(?=[А-Яа-яЁёӨөҮүІі])")

UNDEFINED_CP1251_BYTE_MAP = {0xBF: "ү"}

LEGACY_CYRILLIC_MAP = str.maketrans({"є": "ө", "Є": "Ө", "ї": "ү", "Ї": "Ү"})

CONTROL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")

ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200D\u2060\uFEFF]")

UNRECOGNIZED_LEGACY_PATTERN_RE = re.compile(r"(?:пү½|гүвүв½)", re.IGNORECASE)

INITIAL_RE = re.compile(r"(?P<char>[\u00A0-\u00FF])(?=\s*\.\s*[\u00A0-\u00FFА-ЯЁӨҮ])")

HTML_TAG_RE = re.compile(r"<[^>]*>")

URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)

EMAIL_RE = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")

PHONE_RE = re.compile(r"\+?\d[\d\s().-]{5,}\d")

NUMBER_RE = re.compile(r"\d+")

NON_MONGOLIAN_RE = re.compile(r"[^а-яёөү\s]")

SPACE_RE = re.compile(r"\s+")

def read_csv_safely(path: str | Path) -> tuple[pd.DataFrame, str]:
    """Read raw CSV with encoding fallback without altering raw string values."""
    csv_path = Path(path)
    errors: list[str] = []
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        for engine in ("c", "python"):
            try:
                frame = pd.read_csv(
                    csv_path,
                    encoding=encoding,
                    engine=engine,
                    dtype=str,
                    keep_default_na=False,
                )
                return frame, encoding
            except (UnicodeDecodeError, pd.errors.ParserError, OSError, ValueError) as exc:
                errors.append(f"{encoding}/{engine}: {exc}")
    raise RuntimeError(f"Failed to read CSV {csv_path}:\n" + "\n".join(errors))

def _decode_cp1251_bytewise(fragment: str) -> str | None:
    try:
        raw = fragment.encode("cp1252", errors="strict")
    except UnicodeEncodeError:
        return None
    chars: list[str] = []
    for byte in raw:
        if byte in UNDEFINED_CP1251_BYTE_MAP:
            chars.append(UNDEFINED_CP1251_BYTE_MAP[byte])
            continue
        try:
            chars.append(bytes([byte]).decode("cp1251", errors="strict"))
        except UnicodeDecodeError:
            return None
    return "".join(chars).translate(LEGACY_CYRILLIC_MAP)

def _is_cyrillic_candidate(value: str) -> bool:
    letters = [ch for ch in value if ch.isalpha()]
    if len(letters) < 2:
        return False
    cyrillic_letters = sum(bool(CYRILLIC_RE.fullmatch(ch)) for ch in letters)
    return cyrillic_letters / len(letters) >= 0.90

def repair_encoding(value: Any, max_unrecoverable_ratio: float = 0.03) -> tuple[str, bool, int]:
    """Repair CP1251/CP1252 mojibake and Mongolian legacy glyphs; flag severely broken rows."""
    if value is None or pd.isna(value):
        return "", True, 0

    text = unicodedata.normalize("NFC", str(value))
    repairs = 0

    for pattern in REPLACEMENT_MARKER_PATTERNS:
        text = pattern.sub("\uFFFD", text)

    extended_matches = list(EXTENDED_LATIN_RUN_RE.finditer(text))
    has_clear_mojibake = any(
        len(match.group(0)) >= 2
        and _is_cyrillic_candidate(_decode_cp1251_bytewise(match.group(0)) or "")
        for match in extended_matches
    )
    if extended_matches:
        rebuilt: list[str] = []
        cursor = 0
        for match in extended_matches:
            start, end = match.span()
            fragment = match.group(0)
            rebuilt.append(text[cursor:start])
            if all(ch in "öüÖÜ" for ch in fragment):
                rebuilt.append(fragment)
                cursor = end
                continue
            candidate = _decode_cp1251_bytewise(fragment)
            is_initial = (
                len(fragment) == 1
                and has_clear_mojibake
                and bool(INITIAL_RE.match(text[start:]))
                and bool(candidate)
                and bool(CYRILLIC_RE.fullmatch(candidate))
            )
            if candidate and ((_is_cyrillic_candidate(candidate) and len(fragment) >= 2) or is_initial):
                rebuilt.append(candidate)
                repairs += 1
            else:
                rebuilt.append(fragment)
            cursor = end
        rebuilt.append(text[cursor:])
        text = "".join(rebuilt)

    text, lower_o = CYRILLIC_O_STROKE_RE.subn("ө", text)
    text, upper_o = CYRILLIC_O_STROKE_UPPER_RE.subn("Ө", text)
    repairs += int(bool(lower_o or upper_o))

    replacement_count = text.count("\uFFFD")
    if replacement_count:
        text = text.replace("\uFFFD", " ")

    text, control_count = CONTROL_RE.subn(" ", text)
    text = ZERO_WIDTH_RE.sub("", text)
    text, legacy_count = UNRECOGNIZED_LEGACY_PATTERN_RE.subn(" ", text)

    text = unicodedata.normalize("NFC", text)
    text = SPACE_RE.sub(" ", text).strip()

    meaningful_chars = sum(ch.isalnum() for ch in text)
    unrecoverable_count = replacement_count + control_count + legacy_count
    ratio = unrecoverable_count / max(meaningful_chars + unrecoverable_count, 1)
    has_text = bool(re.search(r"\w", text, flags=re.UNICODE))
    has_cyrillic = bool(CYRILLIC_RE.search(text))
    has_latin = bool(re.search(r"[A-Za-z]", text))
    is_latin_only = has_latin and not has_cyrillic

    discard = (not has_text) or (
        (not is_latin_only) and unrecoverable_count >= 3 and ratio >= max_unrecoverable_ratio
    )
    return text, discard, repairs

def _strip_markup(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = ZERO_WIDTH_RE.sub(" ", text)
    text = "".join(
        " " if unicodedata.category(ch) in {"Cc", "Cf"} and ch not in {"\n", "\r", "\t"} else ch
        for ch in text
    )
    return SPACE_RE.sub(" ", text).strip()

def detect_script(text: str) -> str:
    """Classify text script as cyrillic, mixed, latin_only, or other."""
    has_latin = False
    has_cyrillic = False
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if "LATIN" in name:
            has_latin = True
        elif "CYRILLIC" in name:
            has_cyrillic = True
        if has_latin and has_cyrillic:
            return "mixed"
    if has_latin:
        return "latin_only"
    if has_cyrillic:
        return "cyrillic"
    return "other"

def _normalize_mongolian(text: str) -> str:
    text = text.casefold()
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = PHONE_RE.sub(" ", text)
    text = NUMBER_RE.sub(" ", text)
    text = NON_MONGOLIAN_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()

def clean_label(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return SPACE_RE.sub(" ", unicodedata.normalize("NFC", str(value))).strip()

def binary_labels(labels: pd.Series, settings: dict) -> pd.Series:
    excluded = {clean_label(value) for value in settings.get("exclude_labels", [])}
    mapping = {clean_label(key): clean_label(value) for key, value in settings["label_map"].items()}
    return labels.where(~labels.isin(excluded)).map(mapping)

def feedback_year(date: pd.Series) -> pd.Series:
    # Prefer the calendar year in the recorded offset over the converted UTC year.
    parsed = pd.to_datetime(date, format="mixed", errors="coerce", utc=True)
    recorded = date.str.extract(r"^\s*(\d{4})(?=\D)", expand=False)
    return recorded.fillna(parsed.dt.year.astype("Int64").astype("string")).where(parsed.notna(), "unknown")
