"""Small helpers shared by every script that writes a Markdown report.

Each report in reports/ mixes two kinds of text:
  * numbers and tables that a script computes (these must be re-creatable), and
  * the analysis written by hand in the author's own words.

To keep both safe, a script only ever rewrites the text between a pair of
markers such as

    <!-- BEGIN AUTO:cleaning_log -->
    ...generated table...
    <!-- END AUTO:cleaning_log -->

Everything outside the markers is left untouched, so hand-written analysis is
never overwritten when a script is re-run.
"""
from pathlib import Path

import pandas as pd


def md_table(df: pd.DataFrame, index: bool = False, floatfmt: str = "{:.4f}") -> str:
    """Return a DataFrame as a GitHub Markdown table (no extra dependency).

    Floats are formatted with `floatfmt`; everything else is turned into text.
    """
    if index:
        df = df.reset_index()
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_auto_section(report_path: str, name: str, content: str) -> None:
    """Replace (or append) the generated block called `name` inside a report.

    If the file or the block does not exist yet, the block is appended at the
    end of the file so the author can later move it to the right place.
    """
    path = Path(report_path)
    begin, end = f"<!-- BEGIN AUTO:{name} -->", f"<!-- END AUTO:{name} -->"
    block = f"{begin}\n{content.strip()}\n{end}"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if begin in text and end in text:
        before = text.split(begin)[0]
        after = text.split(end, 1)[1]
        text = before + block + after
    else:
        text = text.rstrip() + ("\n\n" if text else "") + block + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
