"""Assemble notebooks/dere.ipynb from the `# %%`-delimited source parts.

Keeping the notebook in plain .py parts makes it reviewable in git and lets the whole
thing be regenerated and re-executed with one command.
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
PARTS = ["_source.py", "_source_2.py", "_source_3.py", "_source_35.py",
         "_source_4.py", "_source_5.py", "_source_6.py"]


def parse(text):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if not body.strip():
            return
        if kind == "markdown":
            body = "\n".join(l[2:] if l.startswith("# ") else l[1:] if l == "#" else l
                             for l in body.split("\n"))
            cells.append(nbf.v4.new_markdown_cell(body))
        else:
            cells.append(nbf.v4.new_code_cell(body))

    for line in text.split("\n"):
        if line.startswith("# %% [markdown]"):
            flush(); kind, buf = "markdown", []
        elif line.startswith("# %%"):
            flush(); kind, buf = "code", []
        else:
            buf.append(line)
    flush()
    return cells


def main():
    cells = []
    for p in PARTS:
        f = NB / p
        if not f.exists():
            print(f"  (skipping missing {p})")
            continue
        cells += parse(f.read_text(encoding="utf-8"))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": sys.version.split()[0]},
    }
    out = NB / "dere.ipynb"
    nbf.write(nb, out)
    print(f"wrote {out}  ({len(cells)} cells: "
          f"{sum(c.cell_type == 'code' for c in cells)} code, "
          f"{sum(c.cell_type == 'markdown' for c in cells)} markdown)")


if __name__ == "__main__":
    main()
