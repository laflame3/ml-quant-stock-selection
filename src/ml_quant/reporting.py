from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_equity_svg(portfolio: pd.DataFrame, benchmark: pd.DataFrame, path: str | Path) -> None:
    """Write a dependency-free equity comparison chart."""
    width, height, padding = 800, 360, 45
    portfolio_equity = (1 + portfolio["net_return"]).cumprod()
    benchmark_equity = (1 + benchmark["net_return"]).cumprod()
    values = pd.concat([portfolio_equity, benchmark_equity], ignore_index=True)
    low, high = float(values.min()), float(values.max())
    span = high - low or 1.0

    def points(series: pd.Series) -> str:
        return " ".join(
            f"{padding + index * (width - 2 * padding) / max(len(series) - 1, 1):.1f},"
            f"{height - padding - (float(value) - low) * (height - 2 * padding) / span:.1f}"
            for index, value in enumerate(series)
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#fff"/>
<text x="{padding}" y="24" font-family="sans-serif" font-size="16">Out-of-sample equity (market sample)</text>
<line x1="{padding}" y1="{height - padding}" x2="{width - padding}" y2="{height - padding}" stroke="#999"/>
<polyline points="{points(portfolio_equity)}" fill="none" stroke="#0b6efd" stroke-width="2"/>
<polyline points="{points(benchmark_equity)}" fill="none" stroke="#f59f00" stroke-width="2"/>
<text x="{width - 220}" y="24" font-family="sans-serif" font-size="12" fill="#0b6efd">Top-N</text>
<text x="{width - 145}" y="24" font-family="sans-serif" font-size="12" fill="#f59f00">Equal weight</text>
</svg>"""
    Path(path).write_text(svg, encoding="utf-8")
