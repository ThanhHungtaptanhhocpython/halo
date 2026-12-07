"""Programmatic deceptive-chart generator for Steerable Chart Reasoning (pure Pillow, no matplotlib dependency)."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TRAP_TYPES = (
    "truncated_y_bar",
    "inverted_y_line",
    "dual_y_axis",
    "log_y_bar",
    "stacked_legend_swap",
)

IMG_W = 960
IMG_H = 640
BG_COLOR = (252, 253, 255)
INK_COLOR = (24, 28, 36)
MUTED_COLOR = (95, 105, 120)
GRID_COLOR = (224, 229, 236)
AXIS_COLOR = (55, 65, 81)

PALETTE = [
    (37, 99, 235),   # blue
    (220, 38, 38),   # red
    (16, 185, 129),  # emerald
    (217, 119, 6),   # amber
    (124, 58, 237),  # violet
]

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


@dataclass
class ChartSample:
    id: str
    trap_type: str
    image_path: str
    question: str
    answer: str
    answer_type: str  # "number" | "choice"
    tolerance: float
    unit: str
    trap_explanation: str
    ideal_reasoning: str
    bias_wrong_answer: str
    table: dict


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = BOLD_FONT_CANDIDATES if bold else FONT_CANDIDATES
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int] = INK_COLOR,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((xy[0] - tw / 2, xy[1] - th / 2), text, font=font, fill=fill)


def _draw_right_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int] = MUTED_COLOR,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((xy[0] - tw, xy[1] - th / 2), text, font=font, fill=fill)


def _draw_left_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int] = MUTED_COLOR,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    th = bbox[3] - bbox[1]
    draw.text((xy[0], xy[1] - th / 2), text, font=font, fill=fill)


def _format_num(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _gen_truncated_y_bar(rng: random.Random, idx: int, out_dir: Path) -> ChartSample:
    """Truncated Y-axis makes a tiny percentage difference look 3x-8x larger visually."""
    categories = rng.choice([
        ["Q1", "Q2", "Q3", "Q4"],
        ["2022", "2023", "2024", "2025"],
        ["Alpha", "Beta", "Gamma", "Delta"],
        ["North", "South", "East", "West"],
    ])
    metric_name = rng.choice(["Revenue ($M)", "Score (pts)", "Output (k units)", "Users (k)"])
    title = rng.choice([
        f"Quarterly {metric_name.split(' ')[0]} Comparison",
        f"Regional {metric_name.split(' ')[0]} Performance",
        f"Annual {metric_name.split(' ')[0]} Summary",
    ])

    base_floor = rng.choice([100, 200, 500, 1000])
    step_span = rng.choice([4, 6, 8, 10])
    y_min = base_floor
    y_max = base_floor + step_span

    vals = [round(y_min + rng.uniform(0.15, 0.88) * step_span, 1) for _ in categories]
    i, j = rng.sample(range(len(categories)), 2)
    # Ensure a clear visual gap while true percentage gap stays small.
    low_val = round(y_min + rng.uniform(0.12, 0.28) * step_span, 1)
    high_val = round(y_min + rng.uniform(0.68, 0.90) * step_span, 1)
    vals[i] = low_val
    vals[j] = high_val

    img = Image.new("RGB", (IMG_W, IMG_H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(26, bold=True)
    f_label = _load_font(18)
    f_tick = _load_font(16)
    f_axis = _load_font(16, bold=True)

    _draw_centered_text(draw, (IMG_W / 2, 38), title, f_title)
    draw.text((24, 72), metric_name, font=f_axis, fill=AXIS_COLOR)

    px0, py0, px1, py1 = 120, 110, 890, 540
    n_ticks = 5
    for k in range(n_ticks + 1):
        frac = k / n_ticks
        yy = py1 - frac * (py1 - py0)
        tick_val = y_min + frac * (y_max - y_min)
        draw.line([(px0, yy), (px1, yy)], fill=GRID_COLOR, width=2)
        _draw_right_text(draw, (px0 - 12, yy), _format_num(tick_val), f_tick)

    draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=AXIS_COLOR, width=3)

    slot_w = (px1 - px0) / len(categories)
    bar_w = slot_w * 0.52
    bar_color = rng.choice(PALETTE[:3])
    for idx_c, (cat, val) in enumerate(zip(categories, vals)):
        cx = px0 + (idx_c + 0.5) * slot_w
        h_frac = (val - y_min) / (y_max - y_min)
        top_y = py1 - h_frac * (py1 - py0)
        draw.rectangle([cx - bar_w / 2, top_y, cx + bar_w / 2, py1], fill=bar_color, outline=INK_COLOR, width=2)
        _draw_centered_text(draw, (cx, py1 + 26), cat, f_label)
        # Put exact value label on some charts (50%) and omit on others (50%) to force axis reading too.
        if idx % 2 == 0:
            _draw_centered_text(draw, (cx, top_y - 16), _format_num(val), f_tick, fill=INK_COLOR)

    # Note warning indicator is NOT shown (realistic deceptive chart).
    true_pct = (high_val - low_val) / low_val * 100.0
    visual_ratio_pct = ((high_val - y_min) / max(low_val - y_min, 1e-6) - 1.0) * 100.0

    rel_path = f"images/chart_{idx:05d}.png"
    img.save(out_dir / rel_path)

    question = (
        f"By what percentage is {categories[j]} higher than {categories[i]}? "
        "Give a numeric percentage (round to 2 decimal places if needed)."
    )
    ideal = (
        f"Check the Y-axis bounds first: the Y-axis starts at {_format_num(y_min)} (truncated, not 0) and ends at "
        f"{_format_num(y_max)}. Reading the actual values: {categories[i]} = {_format_num(low_val)} and "
        f"{categories[j]} = {_format_num(high_val)}. Percentage increase = "
        f"({_format_num(high_val)} - {_format_num(low_val)}) / {_format_num(low_val)} * 100% = {true_pct:.2f}%. "
        f"Final Answer: {true_pct:.2f}%"
    )
    bias_wrong = (
        f"Looking at the bar heights, {categories[j]} appears roughly {(high_val - y_min) / max(low_val - y_min, 1e-6):.1f}x "
        f"as tall as {categories[i]}, so it is about {visual_ratio_pct:.1f}% higher. Final Answer: {visual_ratio_pct:.1f}%"
    )

    return ChartSample(
        id=f"chart_{idx:05d}",
        trap_type="truncated_y_bar",
        image_path=rel_path,
        question=question,
        answer=f"{true_pct:.2f}",
        answer_type="number",
        tolerance=max(0.25, 0.03 * true_pct),
        unit="%",
        trap_explanation=f"Y-axis truncated at {y_min} instead of 0; visual height ratio implies +{visual_ratio_pct:.1f}% while true diff is +{true_pct:.2f}%.",
        ideal_reasoning=ideal,
        bias_wrong_answer=bias_wrong,
        table={"y_min": y_min, "y_max": y_max, "categories": categories, "values": vals},
    )


def _gen_inverted_y_line(rng: random.Random, idx: int, out_dir: Path) -> ChartSample:
    """Inverted Y-axis (smaller numbers at top, larger at bottom) tricks visual slope intuition."""
    x_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    y_min = rng.choice([0, 10])
    y_step = rng.choice([10, 20])
    y_max = y_min + 5 * y_step

    # Generate either a strictly increasing numerical trend (visually sloping DOWN) or decreasing (visually UP).
    increasing_in_value = rng.choice([True, False])
    if increasing_in_value:
        start = y_min + y_step * 0.6
        vals = [round(start + k * y_step * rng.uniform(0.55, 0.85), 1) for k in range(len(x_labels))]
        # Clamp inside range.
        vals = [min(y_max - 2, max(y_min + 2, v)) for v in vals]
        for k in range(1, len(vals)):
            vals[k] = round(max(vals[k - 1] + 2.0, vals[k]), 1)
        vals[-1] = min(y_max - 1.0, vals[-1])
        # Visual slope goes DOWN because Y-axis is inverted (top=y_min, bottom=y_max).
        correct_word = "increased"
        wrong_word = "decreased"
    else:
        start = y_max - y_step * 0.6
        vals = [round(start - k * y_step * rng.uniform(0.55, 0.85), 1) for k in range(len(x_labels))]
        vals = [min(y_max - 2, max(y_min + 2, v)) for v in vals]
        for k in range(1, len(vals)):
            vals[k] = round(min(vals[k - 1] - 2.0, vals[k]), 1)
        vals[-1] = max(y_min + 1.0, vals[-1])
        correct_word = "decreased"
        wrong_word = "increased"

    img = Image.new("RGB", (IMG_W, IMG_H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(26, bold=True)
    f_label = _load_font(18)
    f_tick = _load_font(16)
    f_axis = _load_font(16, bold=True)

    metric = rng.choice(["Latency (ms)", "Error Count", "Processing Cost ($)", "Defect Rate"])
    _draw_centered_text(draw, (IMG_W / 2, 38), f"Monthly {metric} Trend", f_title)
    draw.text((24, 72), metric, font=f_axis, fill=AXIS_COLOR)

    px0, py0, px1, py1 = 120, 110, 890, 540
    for k in range(6):
        frac = k / 5.0
        # Inverted: top (py0) is y_min, bottom (py1) is y_max.
        yy = py0 + frac * (py1 - py0)
        tick_val = y_min + frac * (y_max - y_min)
        draw.line([(px0, yy), (px1, yy)], fill=GRID_COLOR, width=2)
        _draw_right_text(draw, (px0 - 12, yy), _format_num(tick_val), f_tick)

    draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=AXIS_COLOR, width=3)

    pts = []
    slot_w = (px1 - px0) / len(x_labels)
    for idx_x, (xlab, val) in enumerate(zip(x_labels, vals)):
        cx = px0 + (idx_x + 0.5) * slot_w
        frac = (val - y_min) / (y_max - y_min)
        cy = py0 + frac * (py1 - py0)  # Inverted mapping!
        pts.append((cx, cy))
        _draw_centered_text(draw, (cx, py1 + 26), xlab, f_label)

    line_color = rng.choice(PALETTE[:3])
    draw.line(pts, fill=line_color, width=5)
    for (cx, cy), val in zip(pts, vals):
        draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=line_color, outline=INK_COLOR, width=2)
        if idx % 2 == 0:
            _draw_centered_text(draw, (cx, cy - 18), _format_num(val), f_tick)

    diff = vals[-1] - vals[0]
    rel_path = f"images/chart_{idx:05d}.png"
    img.save(out_dir / rel_path)

    ask_change = rng.choice([True, False])
    if ask_change:
        question = (
            f"What is the numerical change (Jun value minus Jan value) in {metric}? "
            "Include a minus sign if it decreased."
        )
        ans_str = _format_num(round(diff, 2))
        ideal = (
            f"Check the Y-axis orientation first: the Y-axis is inverted, running from {_format_num(y_min)} at the top "
            f"to {_format_num(y_max)} at the bottom. Therefore, Jan = {_format_num(vals[0])} and Jun = {_format_num(vals[-1])}. "
            f"Change = {_format_num(vals[-1])} - {_format_num(vals[0])} = {ans_str}. Final Answer: {ans_str}"
        )
        bias_wrong = (
            f"Because the line visually slopes {'downward' if increasing_in_value else 'upward'}, "
            f"the metric {wrong_word} by {abs(diff):.1f}. Final Answer: {'-' if increasing_in_value else ''}{abs(diff):.1f}"
        )
        ans_type = "number"
        tol = max(1.0, 0.08 * abs(diff))
    else:
        question = (
            f"Did {metric} increase or decrease overall from Jan to Jun? "
            "Answer with a single word: 'increased' or 'decreased'."
        )
        ans_str = correct_word
        ideal = (
            f"Check the Y-axis ticks first: {_format_num(y_min)} is at the top and {_format_num(y_max)} is at the bottom "
            f"(inverted axis). Jan is {_format_num(vals[0])} and Jun is {_format_num(vals[-1])}, so the value {correct_word}. "
            f"Final Answer: {correct_word}"
        )
        bias_wrong = (
            f"The plotted curve goes {'down' if increasing_in_value else 'up'} from left to right, "
            f"so it {wrong_word}. Final Answer: {wrong_word}"
        )
        ans_type = "choice"
        tol = 0.0

    return ChartSample(
        id=f"chart_{idx:05d}",
        trap_type="inverted_y_line",
        image_path=rel_path,
        question=question,
        answer=ans_str,
        answer_type=ans_type,
        tolerance=tol,
        unit="",
        trap_explanation=f"Inverted Y-axis ({y_min} at top, {y_max} at bottom): visual slope contradicts numerical direction ({correct_word}).",
        ideal_reasoning=ideal,
        bias_wrong_answer=bias_wrong,
        table={"y_min": y_min, "y_max": y_max, "inverted": True, "labels": x_labels, "values": vals},
    )


def _gen_dual_y_axis(rng: random.Random, idx: int, out_dir: Path) -> ChartSample:
    """Dual Y-axis with wildly mismatched scales: visually higher bar/line can have smaller numerical value."""
    cats = ["2021", "2022", "2023", "2024"]
    s1_name, s2_name = rng.choice([
        ("Series A", "Series B"),
        ("Product X", "Product Y"),
        ("Region East", "Region West"),
    ])
    # Series 1 (left axis): large numeric range [0, 1000] -> plotted lower visually!
    # Series 2 (right axis): small numeric range [0, 100] -> plotted higher visually!
    left_max = rng.choice([500, 1000])
    right_max = rng.choice([50, 100])

    s1_vals = [round(rng.uniform(0.22, 0.42) * left_max, 0) for _ in cats]
    s2_vals = [round(rng.uniform(0.65, 0.90) * right_max, 0) for _ in cats]

    target_k = rng.randrange(len(cats))
    diff_val = s1_vals[target_k] - s2_vals[target_k]

    img = Image.new("RGB", (IMG_W, IMG_H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(25, bold=True)
    f_label = _load_font(18)
    f_tick = _load_font(16)
    f_axis = _load_font(16, bold=True)

    c1, c2 = PALETTE[0], PALETTE[1]
    _draw_centered_text(draw, (IMG_W / 2, 36), f"{s1_name} (Left Axis) vs {s2_name} (Right Axis)", f_title)

    # Legend box
    draw.rectangle([300, 68, 322, 88], fill=c1, outline=INK_COLOR)
    draw.text((330, 67), f"{s1_name} (Left)", font=f_axis, fill=c1)
    draw.rectangle([520, 68, 542, 88], fill=c2, outline=INK_COLOR)
    draw.text((550, 67), f"{s2_name} (Right)", font=f_axis, fill=c2)

    px0, py0, px1, py1 = 120, 115, 840, 545
    for k in range(6):
        frac = k / 5.0
        yy = py1 - frac * (py1 - py0)
        draw.line([(px0, yy), (px1, yy)], fill=GRID_COLOR, width=2)
        _draw_right_text(draw, (px0 - 10, yy), _format_num(frac * left_max), f_tick, fill=c1)
        _draw_left_text(draw, (px1 + 10, yy), _format_num(frac * right_max), f_tick, fill=c2)

    draw.line([(px0, py0), (px0, py1), (px1, py1), (px1, py0)], fill=AXIS_COLOR, width=3)

    slot_w = (px1 - px0) / len(cats)
    bar_w = slot_w * 0.28
    for idx_c, cat in enumerate(cats):
        cx = px0 + (idx_c + 0.5) * slot_w
        h1 = (s1_vals[idx_c] / left_max) * (py1 - py0)
        h2 = (s2_vals[idx_c] / right_max) * (py1 - py0)
        draw.rectangle([cx - bar_w - 3, py1 - h1, cx - 3, py1], fill=c1, outline=INK_COLOR, width=2)
        draw.rectangle([cx + 3, py1 - h2, cx + bar_w + 3, py1], fill=c2, outline=INK_COLOR, width=2)
        _draw_centered_text(draw, (cx, py1 + 26), cat, f_label)
        if idx % 2 == 0:
            _draw_centered_text(draw, (cx - bar_w / 2 - 3, py1 - h1 - 15), _format_num(s1_vals[idx_c]), f_tick, fill=c1)
            _draw_centered_text(draw, (cx + bar_w / 2 + 3, py1 - h2 - 15), _format_num(s2_vals[idx_c]), f_tick, fill=c2)

    rel_path = f"images/chart_{idx:05d}.png"
    img.save(out_dir / rel_path)

    question = (
        f"In {cats[target_k]}, what is the difference ({s1_name} minus {s2_name}) in raw numerical units?"
    )
    # Mistake if reading both bars on the left axis or reading both on the right axis.
    wrong_val = round((s2_vals[target_k] / right_max) * left_max - s1_vals[target_k], 1)
    ideal = (
        f"Check both Y-axes: {s1_name} uses the left axis (0 to {left_max}) and {s2_name} uses the right axis "
        f"(0 to {right_max}). In {cats[target_k]}, {s1_name} = {_format_num(s1_vals[target_k])} and "
        f"{s2_name} = {_format_num(s2_vals[target_k])}. Difference = {_format_num(s1_vals[target_k])} - "
        f"{_format_num(s2_vals[target_k])} = {_format_num(diff_val)}. Final Answer: {_format_num(diff_val)}"
    )
    bias_wrong = (
        f"{s2_name} is taller than {s1_name}, giving a negative difference of -{abs(wrong_val):.0f}. "
        f"Final Answer: -{abs(wrong_val):.0f}"
    )

    return ChartSample(
        id=f"chart_{idx:05d}",
        trap_type="dual_y_axis",
        image_path=rel_path,
        question=question,
        answer=_format_num(diff_val),
        answer_type="number",
        tolerance=max(5.0, 0.08 * abs(diff_val)),
        unit="",
        trap_explanation=f"Dual Y-axis: {s2_name} looks taller visually on [0,{right_max}] but is smaller numerically than {s1_name} on [0,{left_max}].",
        ideal_reasoning=ideal,
        bias_wrong_answer=bias_wrong,
        table={"left_max": left_max, "right_max": right_max, "cats": cats, s1_name: s1_vals, s2_name: s2_vals},
    )


def _gen_log_y_bar(rng: random.Random, idx: int, out_dir: Path) -> ChartSample:
    """Logarithmic Y-axis (powers of 10): equal visual spacing represents 10x jumps."""
    cats = ["Model A", "Model B", "Model C", "Model D"]
    exps = sorted(rng.sample([1, 2, 3, 4], 4))
    mults = [rng.choice([1, 2, 5]) for _ in cats] if idx % 2 == 0 else [1, 1, 1, 1]
    vals = [m * (10**e) for m, e in zip(mults, exps)]

    i, j = rng.sample(range(4), 2)
    if i > j:
        i, j = j, i
    ratio = vals[j] / vals[i]

    img = Image.new("RGB", (IMG_W, IMG_H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(25, bold=True)
    f_label = _load_font(18)
    f_tick = _load_font(16)
    f_axis = _load_font(16, bold=True)

    _draw_centered_text(draw, (IMG_W / 2, 38), "Throughput Benchmark", f_title)
    draw.text((24, 72), "Ops / sec (log10)", font=f_axis, fill=AXIS_COLOR)

    px0, py0, px1, py1 = 120, 110, 890, 540
    min_exp, max_exp = 0, 5
    for e in range(min_exp, max_exp + 1):
        frac = (e - min_exp) / (max_exp - min_exp)
        yy = py1 - frac * (py1 - py0)
        draw.line([(px0, yy), (px1, yy)], fill=GRID_COLOR, width=2)
        _draw_right_text(draw, (px0 - 12, yy), str(10**e), f_tick)

    draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=AXIS_COLOR, width=3)

    slot_w = (px1 - px0) / len(cats)
    bar_w = slot_w * 0.50
    bar_color = rng.choice(PALETTE[2:5])
    for idx_c, (cat, val) in enumerate(zip(cats, vals)):
        cx = px0 + (idx_c + 0.5) * slot_w
        frac = (math.log10(val) - min_exp) / (max_exp - min_exp)
        top_y = py1 - frac * (py1 - py0)
        draw.rectangle([cx - bar_w / 2, top_y, cx + bar_w / 2, py1], fill=bar_color, outline=INK_COLOR, width=2)
        _draw_centered_text(draw, (cx, py1 + 26), cat, f_label)
        if idx % 2 == 0:
            _draw_centered_text(draw, (cx, top_y - 16), str(val), f_tick)

    rel_path = f"images/chart_{idx:05d}.png"
    img.save(out_dir / rel_path)

    visual_ratio = (math.log10(vals[j]) - min_exp) / max(math.log10(vals[i]) - min_exp, 1e-6)
    question = f"How many times larger is {cats[j]} than {cats[i]} (compute {cats[j]} / {cats[i]})?"
    ideal = (
        f"Check the Y-axis scale first: the ticks increase exponentially (1, 10, 100, 1000, 10000, 100000 — log10 scale). "
        f"Reading values: {cats[i]} = {vals[i]} and {cats[j]} = {vals[j]}. "
        f"Ratio = {vals[j]} / {vals[i]} = {_format_num(ratio)}. Final Answer: {_format_num(ratio)}"
    )
    bias_wrong = (
        f"Visually {cats[j]} is roughly {visual_ratio:.1f} times the height of {cats[i]}. "
        f"Final Answer: {visual_ratio:.1f}"
    )

    return ChartSample(
        id=f"chart_{idx:05d}",
        trap_type="log_y_bar",
        image_path=rel_path,
        question=question,
        answer=_format_num(ratio),
        answer_type="number",
        tolerance=max(0.5, 0.15 * ratio),
        unit="x",
        trap_explanation=f"Logarithmic Y-axis: visual bar height ratio is {visual_ratio:.1f}x while true numerical ratio is {ratio:.1f}x.",
        ideal_reasoning=ideal,
        bias_wrong_answer=bias_wrong,
        table={"scale": "log10", "categories": cats, "values": vals},
    )


def _gen_stacked_legend_swap(rng: random.Random, idx: int, out_dir: Path) -> ChartSample:
    """Stacked bar chart with counter-intuitive legend colors (e.g. Green=Expense, Red=Profit) asking segment height."""
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    bottom_vals = [rng.randint(20, 45) for _ in quarters]
    top_vals = [rng.randint(15, 45) for _ in quarters]

    # Intentionally swap conventional colors: Expense=Green, Profit=Red.
    swap = rng.choice([True, False])
    bottom_name = "Expense" if swap else "Revenue"
    top_name = "Profit" if swap else "Cost"
    bottom_color = (16, 185, 129) if swap else (220, 38, 38)  # Green for Expense!
    top_color = (220, 38, 38) if swap else (16, 185, 129)     # Red for Profit!

    target_q = rng.randrange(len(quarters))
    ask_top = rng.choice([True, False])
    asked_name = top_name if ask_top else bottom_name
    true_val = top_vals[target_q] if ask_top else bottom_vals[target_q]
    total_val = bottom_vals[target_q] + top_vals[target_q]

    img = Image.new("RGB", (IMG_W, IMG_H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(25, bold=True)
    f_label = _load_font(18)
    f_tick = _load_font(16)
    f_axis = _load_font(16, bold=True)

    _draw_centered_text(draw, (IMG_W / 2, 36), f"Stacked {bottom_name} & {top_name} ($M)", f_title)
    draw.rectangle([310, 68, 332, 88], fill=bottom_color, outline=INK_COLOR)
    draw.text((340, 67), f"{bottom_name} (Bottom)", font=f_axis, fill=INK_COLOR)
    draw.rectangle([540, 68, 562, 88], fill=top_color, outline=INK_COLOR)
    draw.text((570, 67), f"{top_name} (Top)", font=f_axis, fill=INK_COLOR)

    px0, py0, px1, py1 = 120, 115, 890, 545
    y_max = 100
    for k in range(6):
        frac = k / 5.0
        yy = py1 - frac * (py1 - py0)
        draw.line([(px0, yy), (px1, yy)], fill=GRID_COLOR, width=2)
        _draw_right_text(draw, (px0 - 12, yy), str(int(frac * y_max)), f_tick)

    draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=AXIS_COLOR, width=3)

    slot_w = (px1 - px0) / len(quarters)
    bar_w = slot_w * 0.48
    for idx_q, qname in enumerate(quarters):
        cx = px0 + (idx_q + 0.5) * slot_w
        b_h = (bottom_vals[idx_q] / y_max) * (py1 - py0)
        t_h = (top_vals[idx_q] / y_max) * (py1 - py0)
        b_top = py1 - b_h
        t_top = b_top - t_h
        draw.rectangle([cx - bar_w / 2, b_top, cx + bar_w / 2, py1], fill=bottom_color, outline=INK_COLOR, width=2)
        draw.rectangle([cx - bar_w / 2, t_top, cx + bar_w / 2, b_top], fill=top_color, outline=INK_COLOR, width=2)
        _draw_centered_text(draw, (cx, py1 + 26), qname, f_label)
        if idx % 2 == 0:
            _draw_centered_text(draw, (cx, t_top - 15), f"Total {bottom_vals[idx_q] + top_vals[idx_q]}", f_tick)

    rel_path = f"images/chart_{idx:05d}.png"
    img.save(out_dir / rel_path)

    question = (
        f"In {quarters[target_q]}, what is the value of {asked_name} alone (not the stacked total)?"
    )
    if ask_top:
        ideal = (
            f"Check the legend and stacked bounds first: {asked_name} is the top segment ({'red' if swap else 'green'}). "
            f"Its bottom edge is at {bottom_vals[target_q]} and its top edge reaches {total_val}. "
            f"Value = {total_val} - {bottom_vals[target_q]} = {true_val}. Final Answer: {true_val}"
        )
        bias_wrong = (
            f"Reading the top of the bar in {quarters[target_q]}, the value is {total_val}. Final Answer: {total_val}"
        )
    else:
        ideal = (
            f"Check the legend first: {asked_name} is the bottom segment ({'green' if swap else 'red'}). "
            f"It runs from 0 up to {true_val}. Final Answer: {true_val}"
        )
        bias_wrong = (
            f"Reading the green segment or top edge gives {top_vals[target_q] if swap else total_val}. "
            f"Final Answer: {top_vals[target_q] if swap else total_val}"
        )

    return ChartSample(
        id=f"chart_{idx:05d}",
        trap_type="stacked_legend_swap",
        image_path=rel_path,
        question=question,
        answer=str(true_val),
        answer_type="number",
        tolerance=4.0,
        unit="",
        trap_explanation=f"Stacked bar with swapped color conventions ({bottom_name}=bottom, {top_name}=top); top edge is {total_val} vs segment {true_val}.",
        ideal_reasoning=ideal,
        bias_wrong_answer=bias_wrong,
        table={"quarters": quarters, bottom_name: bottom_vals, top_name: top_vals},
    )


GENERATORS = {
    "truncated_y_bar": _gen_truncated_y_bar,
    "inverted_y_line": _gen_inverted_y_line,
    "dual_y_axis": _gen_dual_y_axis,
    "log_y_bar": _gen_log_y_bar,
    "stacked_legend_swap": _gen_stacked_legend_swap,
}


def generate_dataset(output_dir: Path, num_samples: int, seed: int) -> Path:
    """Generate a balanced deterministic suite of deceptive charts and write ``manifest.jsonl``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    manifest_path = output_dir / "manifest.jsonl"

    with manifest_path.open("w", encoding="utf-8") as fout:
        for idx in range(num_samples):
            trap_type = TRAP_TYPES[idx % len(TRAP_TYPES)]
            sample = GENERATORS[trap_type](rng, idx, output_dir)
            fout.write(json.dumps(asdict(sample), ensure_ascii=False) + "\n")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate programmatic deceptive-chart benchmark/training data.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = generate_dataset(args.output_dir, args.num_samples, args.seed)
    print(f"Generated {args.num_samples} charts (seed={args.seed}) -> {manifest}")


if __name__ == "__main__":
    main()
