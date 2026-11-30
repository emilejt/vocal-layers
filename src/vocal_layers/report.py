"""Markdown tables for the results files written by the scripts."""

import numpy as np
import pandas as pd


def md_table(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    """Floats formatted with fmt, NaN as an empty cell, everything else as str."""
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for row in df.itertuples(index=False):
        cells = [("" if np.isnan(v) else fmt.format(v)) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
