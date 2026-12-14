"""Rebuild the validation curve directly from the two adapter histories, using the stdlib."""

from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
BLUE = "#1958b7"
TEAL = "#007767"
INK = "#162c45"
MUTED = "#546779"
GRID = "#dce4ec"


def render():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="476" viewBox="0 0 1120 476" role="img">',
        "<title>Ошибка на отложенных задачах по шагам обучения</title>",
        "<desc>Слева вся эпоха, справа последние четыре проверки в увеличенном масштабе. Чем ниже NLL, тем лучше.</desc>",
        '<rect width="1120" height="476" rx="14" fill="#ffffff"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]
    add = svg.append

    def text(x, y, label, size=16, color=MUTED, weight=400, anchor="start"):
        add(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}" font-weight="{weight}">{label}</text>'
        )

    def line(x1, y1, x2, y2, color=GRID, width=1):
        add(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def dot(x, y, arm, color, best=False):
        if best:
            add(f'<circle cx="{x}" cy="{y}" r="11" fill="white" stroke="{color}" stroke-width="2"/>')
        if arm == "one":
            add(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="white" stroke-width="1.5"/>')
        else:
            add(
                f'<path d="M{x - 6.5} {y} l6.5 -6.5 6.5 6.5 -6.5 6.5 Z" fill="{color}" stroke="white" stroke-width="1.5"/>'
            )

    def fmt(x, n):
        return f"{x:.{n}f}".replace(".", ",")

    text(32, 43, "Ошибка на валидации", 28, INK, 700)
    text(32, 70, "Средняя NLL на 1 489 токенах ответа и EOS. Ниже лучше.", 17)
    specs = [("one", "1 блок", BLUE), ("three", "3 блока", TEAL)]
    for i, (arm, title, color) in enumerate(specs):
        x = 786 + 146 * i
        line(x, 42, x + 42, 42, color, 3)
        dot(x + 21, 42, arm, color)
        text(x + 53, 48, title, 18, INK, 600)

    for zoom in (False, True):
        left = 655 if zoom else 84
        right = 1068 if zoom else 508
        top = 146
        bottom = 366
        start = 160 if zoom else 0
        low, high = (1.82, 1.90) if zoom else (1.8, 2.8)
        text(left, 113, "Шаги 160–640 крупнее" if zoom else "Полная эпоха", 20, INK, 700)

        def x(t):
            return round(left + (right - left) * (t - start) / (640 - start), 1)

        def y(v):
            return round(bottom - (v - low) * (bottom - top) / (high - low), 1)

        ticks = [1.82, 1.84, 1.86, 1.88, 1.90] if zoom else [1.8, 2.0, 2.2, 2.4, 2.6, 2.8]
        for v in ticks:
            line(left, y(v), right, y(v))
            text(left - 14, y(v) + 5, fmt(v, 2 if zoom else 1), 16, anchor="end")
        for t in [160, 320, 480, 640] if zoom else [0, 32, 160, 320, 480, 640]:
            line(x(t), bottom, x(t), bottom + 6)
            anchor = "start" if t == 32 else "end" if t == 0 else "middle"
            text(x(t), bottom + 27, str(t), 16, anchor=anchor)
        for arm, _, color in specs:
            data = json.loads((HERE / "results" / arm / "history.json").read_bytes())
            series = [(r["step"], r["nll"]) for r in data["validation"] if r["step"] >= start]
            if not zoom:
                series.insert(0, (0, data["initial_nll"]))
            coords = " ".join(f"{x(t)},{y(v)}" for t, v in series)
            add(
                f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3.3" stroke-linejoin="round"/>'
            )
            for t, v in series:
                best = t == data["best_step"] and zoom
                dot(x(t), y(v), arm, color, best)
                if best:
                    text(
                        x(t) + 16 if arm == "three" else x(t) + 36,
                        y(v) + 24 if arm == "three" else y(v) + 23,
                        fmt(v, 3),
                        18,
                        color,
                        700,
                        "start" if arm == "three" else "middle",
                    )
    line(562, 94, 562, 400)
    line(32, 419, 1088, 419)
    text(32, 452, "По горизонтали — шаг AdamW. Кольцом отмечен выбранный минимум каждого запуска.", 17)
    add("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    (HERE / "validation.svg").write_text(render())
