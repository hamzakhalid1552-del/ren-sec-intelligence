"""Item 1A: Risk Factors extractor.

10-K filings are 30–80 pages of legalese with iXBRL tags, navigation, page
headers and boilerplate disclaimers. This module locates the Risk Factors
section and strips the noise that would otherwise drown out the LLM.

Strategy (in order):
1. Strip iXBRL inline tags (keep their text content).
2. Render the HTML to a plain-text shape that preserves paragraph breaks.
3. Locate Item 1A — prefer the *second* occurrence in document order (the
   TOC entry usually comes first), and stop at "Item 1B" or "Item 2".
4. Strip boilerplate: forward-looking-statement preamble, the "other risks
   not currently known" closer, and SEC-required generic disclaimers.
5. Normalize whitespace and validate a minimum length.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

# iXBRL filings are technically XML; BS4's HTML parser handles them correctly
# for our purposes (we strip the tags either way). Silence the informational
# warning to keep logs clean.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# A real Risk Factors section is dense — small extractions are almost certainly
# extraction failures (e.g. we matched only the TOC entry).
_MIN_SECTION_CHARS = 2_000

# Strict heading regex: matches the actual section heading in the body and the
# TOC entry, but rejects cross-references like "Item 1A of this Form 10-K under
# the heading 'Risk Factors'" because too much text intervenes.
_ITEM_1A_HEADING_RE = re.compile(
    r"item\s*1a\.?[\s:.\-–—]{0,15}risk\s*factors",
    re.IGNORECASE,
)
# Loose fallback for legacy filings whose heading omits the "Risk Factors" suffix.
_ITEM_1A_LOOSE_RE = re.compile(
    r"item\s*1a\.?\s*[:\-–—]?",
    re.IGNORECASE,
)
# Stop at the next sibling section. Filings post-2005 always use 1B (unresolved
# staff comments); a few older ones jump straight to Item 2.
_NEXT_SECTION_RE = re.compile(
    r"item\s*(?:1b|2)\.?\s*[:\-–—]?",
    re.IGNORECASE,
)

_FORWARD_LOOKING_RE = re.compile(
    r"(?:cautionary|forward[-\s]looking)\s+statements?[\s\S]{0,3000}?"
    r"(?=\n\s*\n|item\s*1a)",
    re.IGNORECASE,
)
_OTHER_RISKS_CLOSER_RE = re.compile(
    r"(?:other\s+risks\s+(?:not\s+currently\s+known|and\s+uncertainties)"
    r"[^.]{0,400}\.)",
    re.IGNORECASE,
)


class ExtractionError(RuntimeError):
    """Raised when Item 1A cannot be located or is implausibly short."""


@dataclass(slots=True)
class ExtractionResult:
    text: str
    source_chars: int
    cleaned_chars: int
    method: str  # "anchor" | "regex"


def extract_item_1a(html: str, min_chars: int = _MIN_SECTION_CHARS) -> ExtractionResult:
    """Locate and clean the Item 1A: Risk Factors section.

    Args:
        html: raw 10-K HTML.
        min_chars: minimum acceptable cleaned-section length. Below this we
            assume extraction failed (e.g. matched only a TOC entry). Tests
            use a smaller threshold against synthetic fixtures.

    Raises:
        ExtractionError: if the section can't be located or is too short to
            be plausibly the real Risk Factors body.
    """
    soup = BeautifulSoup(html, "lxml")
    _strip_ixbrl(soup)
    _strip_invisible(soup)

    # Anchor path: filings often expose `id="item1a"` or `name="item1a"`.
    anchor_text = _extract_via_anchor(soup)
    method = "anchor"
    if anchor_text is None or len(anchor_text) < min_chars:
        # Regex fallback against the rendered text.
        full_text = _html_to_text(soup)
        anchor_text = _extract_via_regex(full_text)
        method = "regex"

    if anchor_text is None:
        raise ExtractionError("Item 1A section not found in filing")

    cleaned = _strip_boilerplate(anchor_text)
    cleaned = _normalize_whitespace(cleaned)

    if len(cleaned) < min_chars:
        raise ExtractionError(
            f"Item 1A section too short after cleaning ({len(cleaned)} chars); "
            f"likely extraction failure"
        )

    return ExtractionResult(
        text=cleaned,
        source_chars=len(anchor_text),
        cleaned_chars=len(cleaned),
        method=method,
    )


# --- internals --------------------------------------------------------------


def _strip_ixbrl(soup: BeautifulSoup) -> None:
    """Unwrap all inline-XBRL tags so their text remains but the markup is gone."""
    for tag in soup.find_all(lambda t: t.name and ":" in t.name):
        # `unwrap` keeps children, drops the tag itself.
        tag.unwrap()


def _strip_invisible(soup: BeautifulSoup) -> None:
    """Remove script/style and elements that render to nothing."""
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()


def _html_to_text(soup: BeautifulSoup) -> str:
    """Render HTML to plain text with paragraph breaks preserved."""
    # Use a sentinel that survives whitespace normalization later.
    return soup.get_text(separator="\n", strip=False)


def _extract_via_anchor(soup: BeautifulSoup) -> str | None:
    """Attempt to locate Item 1A using HTML id/name anchors."""
    candidates = []
    for attr in ("id", "name"):
        candidates.extend(
            soup.find_all(attrs={attr: re.compile(r"item[_-]?1a", re.IGNORECASE)})
        )
    if not candidates:
        return None

    # Walk forward from the first plausible anchor, stop at next item heading.
    start = candidates[0]
    chunks: list[str] = []
    for node in _walk_forward(start):
        text = node if isinstance(node, str) else node.get_text(" ", strip=False)
        if not text:
            continue
        if _NEXT_SECTION_RE.search(text):
            # Cut at the boundary inside this chunk.
            head = _NEXT_SECTION_RE.split(text, maxsplit=1)[0]
            if head.strip():
                chunks.append(head)
            break
        chunks.append(text)
    body = "\n".join(chunks).strip()
    return body or None


def _walk_forward(start) -> list:
    """Yield this node and every following node in document order."""
    nodes: list = []
    cur = start
    while cur is not None:
        nodes.append(cur)
        # Prefer descending into the current subtree, then siblings.
        nxt = cur.find_next() if not isinstance(cur, NavigableString) else cur.next_element
        cur = nxt
    return nodes


def _extract_via_regex(text: str) -> str | None:
    """Locate Item 1A by regex on rendered text.

    Real filings contain many "Item 1A" occurrences: a cross-reference in
    the cautionary statement, the TOC entry, the actual section heading,
    and back-references later in the document. The same is true of "Item 1B".

    The robust strategy is to bracket the document by Item 1B/2 boundaries
    and, within each bracket, take the *earliest* Item 1A. That gives the
    correct start of the section relative to its terminator. Among all
    brackets, we pick the one whose span is largest — TOC pairs produce
    spans of a few hundred characters, the real Risk Factors section
    produces tens of thousands.
    """
    # Prefer strict heading matches (skip cross-references); fall back to loose.
    starts = [m.end() for m in _ITEM_1A_HEADING_RE.finditer(text)]
    if not starts:
        starts = [m.end() for m in _ITEM_1A_LOOSE_RE.finditer(text)]
    if not starts:
        return None

    boundaries = [m.start() for m in _NEXT_SECTION_RE.finditer(text)]
    if not boundaries:
        # Older filings without an Item 1B section: take from last 1A onward.
        return text[starts[-1]:].strip() or None

    best: str = ""
    prev_boundary = -1
    for b in boundaries:
        in_bracket = [s for s in starts if prev_boundary < s < b]
        if in_bracket:
            span = text[in_bracket[0] : b].strip()
            if len(span) > len(best):
                best = span
        prev_boundary = b
    return best or None


def _strip_boilerplate(text: str) -> str:
    """Drop forward-looking-statements preamble and 'other risks' closer."""
    # Forward-looking statements often appear before Item 1A; if they leak in,
    # strip them. Run multiple passes since some filings repeat the block.
    text = _FORWARD_LOOKING_RE.sub("", text)
    text = _OTHER_RISKS_CLOSER_RE.sub("", text)

    # Strip page-footer artifacts that survived text rendering.
    text = re.sub(r"\n\s*\d+\s*\n", "\n", text)  # bare page numbers
    text = re.sub(
        r"(?im)^\s*(?:table of contents|page \d+|form 10-?k)\s*$",
        "",
        text,
    )
    return text


def _normalize_whitespace(text: str) -> str:
    """Collapse whitespace and dedupe blank lines into paragraph breaks."""
    # Convert non-breaking spaces, soft hyphens, etc. to regular spaces.
    text = text.replace("\xa0", " ").replace("­", "")
    # Collapse runs of spaces/tabs.
    text = re.sub(r"[ \t]+", " ", text)
    # Trim each line.
    text = "\n".join(line.strip() for line in text.splitlines())
    # Collapse 3+ blank lines to a single blank (paragraph break).
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
