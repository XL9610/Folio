"""Find the figures in a PDF and render each one to a JPEG.

Two kinds of figure:
  * captioned — a "Figure 3.2" / "Example 11.5" caption with graphics next to
    it. The graphics may be an embedded image or vector drawing (music
    examples, charts), so the region is rendered from the page rather than
    pulled out as an image object.
  * uncaptioned embedded images that are large enough to be content (hand-drawn
    diagrams in books that never caption them).

Cheap rules drop the obvious non-figures here (tiny, repeated on many pages,
full-page scans). Decorative photos are left for the captioning model to flag.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import fitz

logger = logging.getLogger(__name__)

# A label ("Figure", "Example", ...), its number, then the caption text.
CAPTION_RE = re.compile(
    r"^\s*(?i:figure|fig\.|example|ex\.|table|plate|illustration|diagram|chart|map|图|表|例)\s*"
    r"(?:\d[\w.\-–:]*|[A-Z]{1,3}[.\-]?\d[\w.\-–]*|[IVXLC]+(?![A-Za-z]))[\s.:—–-]*(?P<rest>.*)",
    re.DOTALL,
)
_SENTENCE_RE = re.compile(r"[a-z]{2,}(?![A-Za-z])")


def is_caption(text: str) -> bool:
    """A caption, not a sentence that mentions a figure: "Figure 1-2 shows these
    two types..." continues in lower case, a caption does not."""
    m = CAPTION_RE.match(text)
    return bool(m) and len(text) < 600 and not _SENTENCE_RE.match(m["rest"])


MIN_W, MIN_H = 90.0, 60.0          # points; smaller graphics are icons and rules
REPEAT_PAGES = 4                   # same image on this many pages = page furniture
BODY_TEXT_CHARS = 280              # a text block this long is running text, not a label
MAX_PER_PAGE = 8
MAX_GAP = 60.0                     # points between a caption and its graphics
RENDER_DPI = 130
MAX_SIDE_PX = 1200


@dataclass
class ExtractedFigure:
    page: int            # 1-based
    caption: str
    path: Path
    width: int
    height: int


def _graphics(page: fitz.Page, repeated: set[bytes]) -> list[fitz.Rect]:
    """Rects of embedded images and vector-drawing clusters big enough to matter."""
    rects: list[fitz.Rect] = []
    page_area = abs(page.rect)
    for info in page.get_image_info(hashes=True):
        r = fitz.Rect(info["bbox"]) & page.rect
        if info.get("digest") in repeated or r.is_empty:
            continue
        if abs(r) > 0.85 * page_area:      # full-page scan or background
            continue
        rects.append(r)
    try:
        rects += [fitz.Rect(r) & page.rect for r in page.cluster_drawings()]
    except Exception as exc:  # noqa: BLE001 — malformed drawings must not stop the import
        logger.debug("cluster_drawings failed on page %d: %s", page.number + 1, exc)
    return [r for r in rects if not r.is_empty]


def _region_for_caption(cap: fitz.Rect, graphics: list[fitz.Rect], barriers: list[fitz.Rect]) -> fitz.Rect | None:
    """The graphics that belong to a caption: a box drawn around it, else the
    run directly below it, else the run directly above, stopping at running
    text or another caption."""
    centre = fitz.Point((cap.x0 + cap.x1) / 2, (cap.y0 + cap.y1) / 2)
    boxes = [g for g in graphics if centre in g and g.height >= MIN_H and g.width >= MIN_W]
    if boxes:
        return max(boxes, key=abs)
    for below in (True, False):
        if below:
            stops = [b.y0 for b in barriers if b.y0 >= cap.y1 - 1]
            limit = min(stops, default=float("inf"))
            run = sorted((g for g in graphics if g.y0 >= cap.y1 - 4 and g.y1 <= limit + 4), key=lambda g: g.y0)
        else:
            stops = [b.y1 for b in barriers if b.y1 <= cap.y0 + 1]
            limit = max(stops, default=float("-inf"))
            run = sorted((g for g in graphics if g.y1 <= cap.y0 + 4 and g.y0 >= limit - 4), key=lambda g: -g.y1)
        region, edge = None, (cap.y1 if below else cap.y0)
        for g in run:
            gap = (g.y0 - edge) if below else (edge - g.y1)
            if gap > MAX_GAP:
                break
            region = fitz.Rect(g) if region is None else region | g
            edge = max(edge, g.y1) if below else min(edge, g.y0)
        if region is not None and region.width >= MIN_W and region.height >= MIN_H / 2:
            return region | cap
    return None


def looks_scanned(pdf_path: str | Path) -> bool:
    """Most pages are one page-sized image: a scan, where a figure cannot be
    told apart from the page it is printed on."""
    doc = fitz.open(str(pdf_path))
    try:
        pages = [doc[i] for i in range(0, len(doc), max(1, len(doc) // 40))]
        full = sum(
            1 for p in pages
            if any(abs(fitz.Rect(i["bbox"]) & p.rect) > 0.85 * abs(p.rect) for i in p.get_image_info())
        )
        return full > len(pages) / 2
    finally:
        doc.close()


def extract_figures(pdf_path: str | Path, out_dir: str | Path, max_figures: int = 2000) -> list[ExtractedFigure]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    try:
        # Images that recur across pages are logos and ornaments.
        seen: Counter[bytes] = Counter()
        for page in doc:
            for digest in {i.get("digest") for i in page.get_image_info(hashes=True)}:
                seen[digest] += 1
        repeated = {d for d, n in seen.items() if n >= REPEAT_PAGES}

        figures: list[ExtractedFigure] = []
        for page in doc:
            if len(figures) >= max_figures:
                break
            blocks = [(fitz.Rect(b[:4]), b[4].strip()) for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
            captions = [(r, t) for r, t in blocks if is_caption(t)]
            images = [fitz.Rect(i["bbox"]) & page.rect for i in page.get_image_info(hashes=True)
                      if i.get("digest") not in repeated]
            images = [r for r in images if r.width >= MIN_W and r.height >= MIN_H
                      and abs(r) <= 0.85 * abs(page.rect)]
            if not captions and not images:
                continue

            regions: list[tuple[fitz.Rect, str]] = []
            if captions:
                graphics = _graphics(page, repeated)
                body = [r for r, t in blocks if len(t) >= BODY_TEXT_CHARS and not is_caption(t)]
                for cap, text in captions:
                    others = [r for r, _ in captions if r != cap]
                    region = _region_for_caption(cap, graphics, body + others)
                    if region is not None:
                        regions.append((region, " ".join(text.split())[:400]))
            # Uncaptioned images, unless a captioned region already covers them.
            # The cover (page 1) is never content.
            for img in images:
                if page.number == 0 or any(abs(img & r) > 0.5 * abs(img) for r, _ in regions):
                    continue
                regions.append((img, ""))

            for region, caption in regions[:MAX_PER_PAGE]:
                clip = (region + (-6, -6, 6, 6)) & page.rect
                dpi = min(RENDER_DPI, int(72 * MAX_SIDE_PX / max(clip.width, clip.height)))
                pix = page.get_pixmap(clip=clip, dpi=max(dpi, 50))
                if pix.alpha or pix.colorspace is None or pix.colorspace.n not in (1, 3):
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                path = out_dir / f"p{page.number + 1:04d}-{len(figures):04d}.jpg"
                pix.save(str(path), jpg_quality=82)
                figures.append(ExtractedFigure(page.number + 1, caption, path, pix.width, pix.height))
        return figures
    finally:
        doc.close()
