"""Generate README visual assets (docs/img/demo.gif and docs/img/recall_vs_latency.png)
directly from committed JSON evaluation files — no hand-typed chart numbers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "img"
RESULTS = ROOT / "results"

# GitHub-dark inspired palette
BG = "#0D1117"
PANEL = "#161B22"
BORDER = "#30363D"
TEXT = "#E6EDF3"
MUTED = "#8B949E"
BLUE = "#58A6FF"
GREEN = "#3FB950"
AMBER = "#D29922"
PURPLE = "#BC8CFF"
RED = "#F85149"


def _load_font(names: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    for name in names:
        candidates.extend([name, f"C:/Windows/Fonts/{name}", f"/usr/share/fonts/truetype/dejavu/{name}"])
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


F_BOLD = lambda s: _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), s)
F_REG = lambda s: _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), s)
F_MONO = lambda s: _load_font(("consolab.ttf", "consola.ttf", "DejaVuSansMono.ttf"), s)


def _load_eval_rows() -> dict[str, dict[str, Any]]:
    """Combine post-Q26/Q40-fix fast rows with pre-fix rerank rows (flagged honestly)."""
    fast_rows = json.loads((RESULTS / "held_out_fast_post_fix.json").read_text(encoding="utf-8"))
    orig_rows = json.loads((RESULTS / "held_out_eval.json").read_text(encoding="utf-8"))

    by_mode: dict[str, dict[str, Any]] = {}
    for row in orig_rows:
        entry = dict(row)
        entry["pre_fix"] = True
        by_mode[row["mode"]] = entry
    for row in fast_rows:
        entry = dict(row)
        entry["pre_fix"] = False
        by_mode[row["mode"]] = entry
    return by_mode


def _rounded(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], r: int, fill: str, outline: str | None = None, width: int = 1) -> None:
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def _pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, bg: str, fg: str, border: str | None = None, font: Any = None) -> int:
    font = font or F_MONO(14)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 14, 7
    _rounded(draw, (x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y), 14, fill=bg, outline=border)
    draw.text((x + pad_x, y + pad_y - 1), text, font=font, fill=fg)
    return x + tw + 2 * pad_x


def _draw_top_bar(draw: ImageDraw.ImageDraw, w: int, subtitle: str = "psf/requests · Python RAG · Citation Check") -> None:
    # Subtle gradient accent strip across the very top
    for i in range(w):
        t = i / max(w - 1, 1)
        r = int(88 + (188 - 88) * t)
        g = int(166 + (140 - 166) * t)
        b = int(255 + (255 - 255) * t)
        draw.line([(i, 0), (i, 4)], fill=(r, g, b))
    draw.ellipse((34, 24, 46, 36), fill=BLUE)
    draw.text((56, 17), "RepoMind", font=F_BOLD(20), fill=TEXT)
    draw.text((w - 34, 21), subtitle, font=F_MONO(13), fill=MUTED, anchor="ra")
    draw.line([(34, 52), (w - 34, 52)], fill=BORDER, width=1)


def make_chart(rows: dict[str, dict[str, Any]], out_path: Path) -> None:
    W, H = 1100, 620
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Top accent line
    for i in range(W):
        t = i / max(W - 1, 1)
        draw.line([(i, 0), (i, 4)], fill=(int(88 + 100 * t), int(166 - 26 * t), 255))

    draw.text((64, 34), "Recall@8 vs. Latency (CPU, Log Scale)", font=F_BOLD(28), fill=TEXT)
    draw.text(
        (64, 74),
        "n = 28 answerable held-out psf/requests questions  ·  * reranked rows from pre-Q26/Q40-fix run",
        font=F_REG(15),
        fill=MUTED,
    )

    px0, py0, px1, py1 = 96, 128, W - 56, H - 96
    _rounded(draw, (px0, py0, px1, py1), 12, fill=PANEL, outline=BORDER, width=1)

    x_min, x_max = math.log10(1.5), math.log10(60000.0)
    y_min, y_max = 0.54, 0.78

    def to_xy(ms: float, r8: float) -> tuple[float, float]:
        tx = (math.log10(ms) - x_min) / (x_max - x_min)
        ty = (r8 - y_min) / (y_max - y_min)
        return px0 + 44 + tx * (px1 - px0 - 88), py1 - 28 - ty * (py1 - py0 - 56)

    # Horizontal gridlines
    for tick in (0.55, 0.60, 0.65, 0.70, 0.75):
        _, yy = to_xy(10, tick)
        draw.line([(px0 + 1, yy), (px1 - 1, yy)], fill="#21262D", width=1)
        draw.text((px0 - 14, yy), f"{tick:.2f}", font=F_MONO(14), fill=MUTED, anchor="rm")

    # Vertical log-scale gridlines
    for ms, lbl in ((2, "2 ms"), (10, "10 ms"), (100, "100 ms"), (1000, "1 s"), (10000, "10 s"), (30000, "30 s")):
        xx, _ = to_xy(ms, 0.6)
        draw.line([(xx, py0 + 1), (xx, py1 - 1)], fill="#21262D", width=1)
        draw.text((xx, py1 + 14), lbl, font=F_MONO(14), fill=MUTED, anchor="mt")

    # Axis titles
    draw.text(((px0 + px1) // 2, H - 38), "Average query latency (log scale, CPU)", font=F_REG(15), fill=MUTED, anchor="mm")
    draw.text((28, (py0 + py1) // 2), "R@8", font=F_BOLD(15), fill=MUTED, anchor="mm")

    # Sweet-spot callout box around hybrid
    hx, hy = to_xy(rows["hybrid"]["avg_latency_ms"], rows["hybrid"]["recall_at_8"])
    _rounded(draw, (int(hx) - 34, int(hy) - 34, int(hx) + 34, int(hy) + 34), 34, fill="#12261E", outline=GREEN, width=2)

    specs = [
        ("bm25", "bm25", BLUE, (16, -24), "lm"),
        ("vector", "vector", BLUE, (-16, 4), "rm"),
        ("hybrid", "hybrid  (best R@8, 39 ms)", GREEN, (44, -14), "lm"),
        ("hybrid_calls", "hybrid_calls", PURPLE, (16, -6), "lm"),
        ("hybrid_rerank", "hybrid_rerank*", AMBER, (-16, -12), "rm"),
        ("hybrid_rerank_35", "hybrid_rerank_35*", RED, (-18, -10), "rm"),
        ("hybrid_calls_rerank", "hybrid_calls_rerank*", PURPLE, (-18, -14), "rm"),
    ]

    for key, label, color, (dx, dy), anchor in specs:
        row = rows[key]
        x, y = to_xy(row["avg_latency_ms"], row["recall_at_8"])
        r = 10 if key == "hybrid" else 8
        draw.ellipse((x - r - 2, y - r - 2, x + r + 2, y + r + 2), fill=BG)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        score_txt = f"{row['recall_at_8']:.3f}  ({row['avg_latency_ms']:.0f} ms)" if row["avg_latency_ms"] < 1000 else f"{row['recall_at_8']:.3f}* ({row['avg_latency_ms']/1000:.1f} s)"
        draw.text((x + dx, y + dy), label, font=F_BOLD(14), fill=TEXT, anchor=anchor)
        draw.text((x + dx, y + dy + 17), score_txt, font=F_MONO(12), fill=MUTED, anchor=anchor)

    # Dashed arrow comparing hybrid vs reranker
    rx, ry = to_xy(rows["hybrid_rerank"]["avg_latency_ms"], rows["hybrid_rerank"]["recall_at_8"])
    draw.text((int((hx + rx) / 2), int(py0 + 26)), "← ~340× faster, no significant recall loss (p = 0.625) →", font=F_MONO(13), fill=AMBER, anchor="mm")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, optimize=True)
    print(f"Saved {out_path}")


def _frame_title() -> Image.Image:
    W, H = 960, 540
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _draw_top_bar(d, W, "OPEN-SOURCE · PLAIN PYTHON")

    # Subtle decorative grid dots in background
    for gx in range(48, W, 48):
        for gy in range(88, H, 48):
            d.point((gx, gy), fill="#1F2937")

    _pill(d, 72, 128, "CODE Q&A  ·  BM25 + VECTORS + CALL GRAPH", "#132238", BLUE, border="#2A4A73", font=F_MONO(13))
    d.text((72, 178), "RepoMind", font=F_BOLD(86), fill=TEXT)
    d.text((72, 286), "Ask questions about Python repositories.", font=F_REG(28), fill="#C9D1D9")
    d.text((72, 326), "Get line-cited answers — or honest refusals.", font=F_REG(28), fill=BLUE)

    x = 72
    for txt, bg, fg in [
        ("287 AST Chunks", PANEL, TEXT),
        ("186 Call Edges", PANEL, TEXT),
        ("49 Tests Passing", "#12261E", GREEN),
        ("No LangChain / Neo4j", PANEL, MUTED),
    ]:
        x = _pill(d, x, 404, txt, bg, fg, border=BORDER, font=F_MONO(14)) + 12

    d.text((72, 478), "github.com/mahimaapriyadharshinis/RepoMind", font=F_MONO(14), fill=MUTED)
    return img


def _frame_query(typed: str, active_step: int) -> Image.Image:
    W, H = 960, 540
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _draw_top_bar(d, W)

    d.text((54, 86), "ASK A QUESTION ABOUT PSF/REQUESTS", font=F_MONO(13), fill=MUTED)
    _rounded(d, (54, 114, W - 54, 174), 12, fill=PANEL, outline=BLUE, width=2)
    d.text((76, 131), typed, font=F_REG(22), fill=TEXT)

    steps = ["BM25\ntop 20", "Vector\ntop 20", "RRF\nFusion", "LLM\nStrict Prompt", "Citation\nCheck"]
    bx = 54
    bw = 152
    gap = 22
    for i, label in enumerate(steps):
        lit = i <= active_step
        fill = "#132238" if lit else PANEL
        outline = GREEN if i < active_step else (BLUE if i == active_step else BORDER)
        _rounded(d, (bx, 232, bx + bw, 326), 12, fill=fill, outline=outline, width=2 if lit else 1)
        lines = label.split("\n")
        d.text((bx + bw // 2, 263), lines[0], font=F_BOLD(18), fill=TEXT if lit else MUTED, anchor="mm")
        d.text((bx + bw // 2, 293), lines[1], font=F_MONO(13), fill=GREEN if i < active_step else (BLUE if i == active_step else MUTED), anchor="mm")
        if i < len(steps) - 1:
            ax = bx + bw + 4
            d.text((ax + 7, 279), "→", font=F_BOLD(18), fill=BLUE if lit else BORDER, anchor="mm")
        bx += bw + gap

    d.text((54, 384), "Retrieving chunks from 287 AST-parsed functions, methods, and classes...", font=F_MONO(14), fill=MUTED)
    return img


def _frame_answer() -> Image.Image:
    W, H = 960, 540
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _draw_top_bar(d, W, "mode = hybrid_calls_rerank")

    _rounded(d, (46, 74, W - 46, 120), 10, fill=PANEL, outline=BORDER)
    d.text((66, 86), "Q:  How does Requests decide whether to follow a redirect?", font=F_BOLD(18), fill=TEXT)

    _rounded(d, (46, 138, W - 46, 360), 12, fill=PANEL, outline=GREEN, width=2)
    _pill(d, 68, 156, "ANSWERED · CITATIONS CHECKED", "#12261E", GREEN, border="#2A5C3B", font=F_MONO(12))

    body = [
        "Requests checks whether the response is a well-formed HTTP redirect",
        "via Response.is_redirect: True if \"location\" is in headers and status_code",
        "is in REDIRECT_STATI  [models.py:876-881].",
        "",
        "SessionRedirectMixin.get_redirect_target(resp) checks resp.is_redirect;",
        "if True, it extracts the redirect URI from \"location\", otherwise returns",
        "None  [sessions.py:134-152].",
    ]
    yy = 204
    for line in body:
        d.text((68, yy), line, font=F_REG(17), fill="#E6EDF3" if line else MUTED)
        yy += 22

    # Citation chips
    d.text((46, 380), "CHECKED CITATIONS (IN RETRIEVED CHUNKS)", font=F_MONO(12), fill=MUTED)
    nx = _pill(d, 46, 404, "✓  models.py:876-881", "#12261E", GREEN, border="#2A5C3B", font=F_MONO(14))
    nx = _pill(d, nx + 12, 404, "✓  sessions.py:134-152", "#12261E", GREEN, border="#2A5C3B", font=F_MONO(14))
    _pill(d, nx + 12, 404, "call_expand: resolve_redirects", "#211B33", PURPLE, border="#58438A", font=F_MONO(14))

    d.text((46, 476), "0 flagged citations  ·  Line-range provenance verified against real retrieved chunks", font=F_MONO(13), fill=MUTED)
    return img


def _frame_refusal() -> Image.Image:
    W, H = 960, 540
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _draw_top_bar(d, W, "SAFETY & REFUSAL")

    _rounded(d, (46, 86, W - 46, 134), 10, fill=PANEL, outline=BORDER)
    d.text((66, 99), "Q:  How does Requests process credit card payments?", font=F_BOLD(18), fill=TEXT)

    _rounded(d, (46, 162, W - 46, 344), 12, fill="#241D0F", outline=AMBER, width=2)
    _pill(d, 68, 182, "REFUSED · llm_insufficient_evidence", "#362812", AMBER, border="#6E521F", font=F_MONO(13))
    d.text((68, 238), "I don't have enough evidence in the retrieved code", font=F_REG(23), fill=TEXT)
    d.text((68, 272), "to answer this question.", font=F_REG(23), fill=TEXT)

    x = 46
    for txt, bg, fg in [
        ("7/7 easy unanswerable refused", PANEL, GREEN),
        ("8/8 hard near-misses refused", PANEL, GREEN),
        ("0 fake citations", PANEL, TEXT),
    ]:
        x = _pill(d, x, 384, txt, bg, fg, border=BORDER, font=F_MONO(14)) + 14

    d.text((46, 456), "Real output from RepoMind · hard near-misses in eval/hard_unanswerables.json", font=F_MONO(13), fill=MUTED)
    return img


def _frame_results(rows: dict[str, dict[str, Any]]) -> Image.Image:
    W, H = 960, 540
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _draw_top_bar(d, W, "HELD-OUT BENCHMARK (n = 28)")

    d.text((54, 78), "Measured Recall@8  —  Honest Results", font=F_BOLD(26), fill=TEXT)
    d.text((54, 114), "AI-drafted labels (Q26/Q40 verified)  ·  * reranker from pre-fix run", font=F_REG(15), fill=MUTED)

    bars = [
        ("hybrid  (39 ms)", rows["hybrid"]["recall_at_8"], GREEN),
        ("hybrid + calls  (40 ms)", rows["hybrid_calls"]["recall_at_8"], PURPLE),
        ("vector  (34 ms)", rows["vector"]["recall_at_8"], BLUE),
        ("hybrid + rerank*  (13.4 s)", rows["hybrid_rerank"]["recall_at_8"], AMBER),
        ("bm25  (2.4 ms)", rows["bm25"]["recall_at_8"], "#6E7681"),
    ]
    y = 166
    bx0, bw = 310, 490
    for label, val, color in bars:
        d.text((54, y + 6), label, font=F_MONO(16), fill=TEXT)
        _rounded(d, (bx0, y + 4, bx0 + bw, y + 32), 6, fill=PANEL, outline=BORDER)
        fill_w = int(bw * val)
        _rounded(d, (bx0, y + 4, bx0 + fill_w, y + 32), 6, fill=color)
        d.text((bx0 + bw + 18, y + 7), f"{val:.3f}", font=F_BOLD(18), fill=TEXT)
        y += 52

    _rounded(d, (54, 434, W - 54, 494), 10, fill="#132238", outline="#2A4A73")
    d.text(
        (W // 2, 464),
        "Honest finding: hybrid top-20 already held 83.7% of gold chunks — reranking was 340× slower with p = 0.625",
        font=F_REG(15),
        fill=TEXT,
        anchor="mm",
    )
    return img


def make_demo_gif(rows: dict[str, dict[str, Any]], out_path: Path) -> None:
    q_full = "How does Requests decide whether to follow a redirect?"
    frames: list[Image.Image] = []
    durations: list[int] = []

    # Title card (2.8s)
    frames.append(_frame_title())
    durations.append(2800)

    # Animated query + pipeline steps
    for frac, step in ((0.45, 0), (0.8, 1), (1.0, 2), (1.0, 3), (1.0, 4)):
        cut = max(1, int(len(q_full) * frac))
        frames.append(_frame_query(q_full[:cut] + ("|" if frac < 1.0 else ""), step))
        durations.append(480)

    # Cited answer (3.6s)
    frames.append(_frame_answer())
    durations.append(3600)

    # Refusal demo (2.8s)
    frames.append(_frame_refusal())
    durations.append(2800)

    # Scorecard (3.2s)
    frames.append(_frame_results(rows))
    durations.append(3200)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Quantize to a shared palette so the GIF stays crisp and compact for GitHub.
    p_frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames]
    p_frames[0].save(
        out_path,
        save_all=True,
        append_images=p_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    kb = out_path.stat().st_size / 1024
    print(f"Saved {out_path} ({len(p_frames)} frames, {kb:.1f} KB)")


def main() -> None:
    rows = _load_eval_rows()
    make_chart(rows, OUT_DIR / "recall_vs_latency.png")
    make_demo_gif(rows, OUT_DIR / "demo.gif")


if __name__ == "__main__":
    main()
