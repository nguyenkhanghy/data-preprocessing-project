"""Text helpers shared by the Text notebooks (11-17).

Phase 6 (notebooks 11 and 12):

* ``eda_tokens``: minimal word tokenizer used only for exploratory statistics;
* ``normalize_text`` / ``normalize_corpus``: the normalization pipeline with
  switchable steps (the steps kept for notebooks 13-17 are decided in
  notebook 12 and stored in ``config.NORMALIZATION_STEPS``);
* ``zipf_fit``: least-squares fit of the rank-frequency law in log-log scale;
* ``draw_word_cloud``: word cloud drawn with matplotlib only;
* ``overlap_key``: key used to detect near-identical texts.
"""
from __future__ import annotations

import html as _html
import re
import unicodedata

import numpy as np

from . import config

# --------------------------------------------------------------------------- #
# Tokenizer for exploratory statistics
# --------------------------------------------------------------------------- #
# A tag is "<" or "</" followed by a letter, then at most 200 characters without
# "<" or ">" and a closing ">". The bound avoids deleting a long span because of
# a stray "<" in the text (for example "<3" or "a < b ... c > d").
_TAG_RE = re.compile(r"</?[A-Za-z][^<>]{0,200}>")
_WORD_RE = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*")


def eda_tokens(text: str) -> list[str]:
    """Lower-cased alphabetic words (apostrophes inside a word are kept).

    HTML tags are removed first. Digits and punctuation are ignored. This is a
    *counting* tokenizer for Text EDA; it is not the normalization pipeline.
    """
    return _WORD_RE.findall(_TAG_RE.sub(" ", text).lower())


# --------------------------------------------------------------------------- #
# Normalization pipeline
# --------------------------------------------------------------------------- #
NORMALIZATION_ORDER = ("html", "lower", "url", "mention", "hashtag", "special", "numbers", "whitespace")

_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_MENTION_RE = re.compile(r"(?<![\w@])@\w+")
# A hashtag must start with a letter or underscore, so that "#1" (a ranking) is not removed.
_HASHTAG_RE = re.compile(r"(?<![\w#])#[A-Za-z_]\w*")
_APOSTROPHE_EDGE_RE = re.compile(r"(?<![A-Za-z])'|'(?![A-Za-z])")
# A number is a whole whitespace-delimited token made of digits (optionally "7.5" or "1,000").
_NUMBER_RE = re.compile(r"(?<!\S)\d+(?:[.,]\d+)*(?!\S)")
_SPACES_RE = re.compile(r"\s+")
_SPECIAL_CACHE: dict[str, re.Pattern] = {}
_APOSTROPHE_VARIANTS = {"\u2019": "'", "\u2018": "'", "\u00b4": "'", "`": "'"}


def _special_pattern(keep_punct: str) -> re.Pattern:
    if keep_punct not in _SPECIAL_CACHE:
        _SPECIAL_CACHE[keep_punct] = re.compile(r"[^A-Za-z0-9\s'" + re.escape(keep_punct) + "]")
    return _SPECIAL_CACHE[keep_punct]


def _remove_special(text: str, keep_punct: str) -> str:
    """Remove special characters under explicit conditions.

    * typographic apostrophes are mapped to "'" and an apostrophe is kept only
      between two letters (contractions such as "don't");
    * accented letters are folded to ASCII (NFKD, combining marks dropped);
    * every other character that is not a letter, digit or whitespace becomes a
      space, except the characters listed in ``keep_punct``, which are kept as
      separate tokens.
    """
    for src, dst in _APOSTROPHE_VARIANTS.items():
        text = text.replace(src, dst)
    if not text.isascii():
        decomposed = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    for ch in keep_punct:
        text = text.replace(ch, f" {ch} ")
    text = _special_pattern(keep_punct).sub(" ", text)
    return _APOSTROPHE_EDGE_RE.sub(" ", text)


def normalize_text(text: str, steps=None, keep_punct: str = "") -> str:
    """Apply the selected normalization steps, always in the canonical order.

    ``steps`` is an iterable of names from ``NORMALIZATION_ORDER`` (``None`` =
    all of them). Steps: ``html`` (remove tags, then unescape entities),
    ``lower``, ``url``, ``mention``, ``hashtag`` (letters only), ``special``
    (see ``_remove_special``), ``numbers`` (standalone numbers only) and
    ``whitespace`` (collapse and strip).
    """
    active = set(NORMALIZATION_ORDER if steps is None else steps)
    unknown = active - set(NORMALIZATION_ORDER)
    if unknown:
        raise ValueError(f"Unknown steps {sorted(unknown)}; choose from {NORMALIZATION_ORDER}.")
    if "html" in active:
        text = _html.unescape(_TAG_RE.sub(" ", text))
    if "lower" in active:
        text = text.lower()
    if "url" in active:
        text = _URL_RE.sub(" ", text)
    if "mention" in active:
        text = _MENTION_RE.sub(" ", text)
    if "hashtag" in active:
        text = _HASHTAG_RE.sub(" ", text)
    if "special" in active:
        text = _remove_special(text, keep_punct)
    if "numbers" in active:
        text = _NUMBER_RE.sub(" ", text)
    if "whitespace" in active:
        text = _SPACES_RE.sub(" ", text).strip()
    return text


def normalize_corpus(texts, steps=None, keep_punct: str = "") -> list[str]:
    """``normalize_text`` applied to every text of an iterable."""
    return [normalize_text(t, steps, keep_punct) for t in texts]


def resolve_spec(spec=None) -> tuple[tuple, str]:
    """Return ``(steps, keep_punct)`` from a spec dict or ``config.NORMALIZATION_STEPS``."""
    spec = spec if spec is not None else config.NORMALIZATION_STEPS
    if spec is None:
        raise RuntimeError(
            "config.NORMALIZATION_STEPS is None. Run notebook 12 and paste the printed "
            "NORMALIZATION_STEPS line into src/config.py, then restart the kernel."
        )
    return tuple(spec["steps"]), spec.get("keep_punct", "")


def get_normalized(texts, spec=None) -> list[str]:
    """Normalize ``texts`` with the pipeline decided in notebook 12."""
    steps, keep_punct = resolve_spec(spec)
    return normalize_corpus(texts, steps, keep_punct)


# --------------------------------------------------------------------------- #
# Overlap detection
# --------------------------------------------------------------------------- #
def overlap_key(text: str) -> str:
    """Key for near-identical texts: tags removed, lower-cased, letters and digits only."""
    return re.sub(r"[^a-z0-9]+", " ", _html.unescape(_TAG_RE.sub(" ", text)).lower()).strip()


# --------------------------------------------------------------------------- #
# Zipf's law
# --------------------------------------------------------------------------- #
def zipf_fit(counts, r_min: int = 1, r_max: int | None = None) -> dict:
    """Least-squares line of log10(frequency) against log10(rank) for ranks r_min..r_max.

    Zipf's law states f(r) ~ C r^(-s) with s close to 1, i.e. a straight line of
    slope -s in log-log scale.
    """
    freq = np.sort(np.asarray(counts, dtype=float))[::-1]
    freq = freq[freq > 0]
    r_max = len(freq) if r_max is None else min(r_max, len(freq))
    rank = np.arange(r_min, r_max + 1)
    x, y = np.log10(rank), np.log10(freq[r_min - 1:r_max])
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"slope": float(slope), "exponent_s": float(-slope), "intercept": float(intercept),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "r_min": int(r_min), "r_max": int(r_max), "n_points": int(len(rank))}


# --------------------------------------------------------------------------- #
# Word cloud (matplotlib only; the "wordcloud" package is not allowed)
# --------------------------------------------------------------------------- #
def draw_word_cloud(ax, freqs: dict, max_words: int = 100, seed: int = config.SEED,
                    cmap: str = "viridis", min_size: float = 8.0, max_size: float = 70.0) -> dict:
    """Draw a word cloud on ``ax`` and return ``{word: font size}`` of the placed words.

    Font size grows with the square root of the frequency. Words are placed on
    a spiral around the centre; a word is accepted when its bounding box
    overlaps no word already placed, otherwise its font is shrunk. The layout is
    computed in points, so call this after the figure size and the position of
    ``ax`` are final (do not call ``tight_layout`` afterwards).
    """
    import matplotlib
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    rng = np.random.default_rng(seed)
    pos = ax.get_position()
    fig_w, fig_h = ax.figure.get_size_inches()
    width, height = fig_w * 72.0 * pos.width, fig_h * 72.0 * pos.height
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    items = sorted(freqs.items(), key=lambda kv: -kv[1])[:max_words]
    if not items:
        return {}
    f_max, f_min = items[0][1], items[-1][1]
    prop = FontProperties(weight="bold")
    colors = matplotlib.colormaps[cmap]
    placed, boxes, pad = {}, [], 3.0
    for word, freq in items:
        scale = ((freq - f_min) / (f_max - f_min)) ** 0.5 if f_max > f_min else 1.0
        size = min_size + (max_size - min_size) * scale
        for _ in range(12):  # shrink the font until the word fits
            ext = TextPath((0, 0), word, size=size, prop=prop).get_extents()
            w, h = ext.width + 2 * pad, ext.height + 2 * pad
            if w < width and h < height:
                theta, found = rng.uniform(0, 2 * np.pi), None
                for step in range(1500):
                    radius = 0.9 * step
                    cx = width / 2 + radius * np.cos(theta + 0.35 * step) * 1.6
                    cy = height / 2 + radius * np.sin(theta + 0.35 * step)
                    x0, y0 = cx - w / 2, cy - h / 2
                    if x0 < 0 or y0 < 0 or x0 + w > width or y0 + h > height:
                        continue
                    if all(x0 >= bx1 or x0 + w <= bx0 or y0 >= by1 or y0 + h <= by0 for bx0, by0, bx1, by1 in boxes):
                        found = (cx, cy, x0, y0)
                        break
                if found:
                    cx, cy, x0, y0 = found
                    boxes.append((x0, y0, x0 + w, y0 + h))
                    ax.text(cx, cy, word, fontsize=size, fontproperties=prop,
                            color=colors(rng.uniform(0.0, 0.85)), ha="center", va="center")
                    placed[word] = size
                    break
            size *= 0.88
    return placed
