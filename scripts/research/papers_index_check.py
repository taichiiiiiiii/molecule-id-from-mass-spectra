#!/usr/bin/env python3
"""
Issue #405: docs/research の論文の出典が、すべて docs/research/papers-index.md（読んだ論文の台帳）にあるかを確かめる。

拾うもの（docs/research/*.md、papers-index.md 自身は除く）:
- arXiv 番号（`arxiv.org/abs/…`・`arXiv:…`・`10.48550/arXiv.…`・前後が数字でない `YYMM.NNNNN`）
- DOI（`10.NNNN/…`。全角の括弧・句読点で切る。bioRxiv〈10.1101・10.64898〉の版の `v1` などは外す。
  `10.48550/arXiv.X` は arXiv 番号 X に寄せる）
- PMC 番号（`PMC1234567`）

台帳の側は表の行の arXiv 列と DOI 列だけから同じ関数で拾い（理由の欄・本文の文中は数えない）、docs の出典が
すべて台帳に現れれば終了コード 0、欠けがあれば一覧を出して 1。
台帳の「除外した出典」の節に書いた DOI（論文でないもの）も「台帳にある」と数え、件数を別に出す。

    python scripts/research/papers_index_check.py [--docs docs/research] [--index docs/research/papers-index.md]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX_NAME = "papers-index.md"
EXCLUDED_HEADING = "## 除外した出典"

_ARXIV_URL = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|arXiv[:\s]*|10\.48550/arXiv\.)(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
_ARXIV_BARE = re.compile(r"(?<![\d./])(2\d{3}\.\d{5})(?![\d.])")
_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s)\]>\"'、。，,`|*（）(]+)")
_PMC = re.compile(r"\bPMC(\d{5,})\b")


def norm_doi(d: str) -> str | None:
    """DOI を小文字にそろえ、末尾の句読点と bioRxiv の版を外す。arXiv の DOI は None（arXiv 番号で数える）。"""
    d = d.rstrip(".;:").lower()
    if d.startswith("10.48550/arxiv."):
        return None
    if d.startswith(("10.1101/", "10.64898/")):
        d = re.sub(r"v\d+$", "", d)
    return d


def extract_refs(text: str) -> set[str]:
    """本文から 'arxiv:XXXX.XXXXX'・'doi:…'・'pmc:PMCnnn' の集合を返す。"""
    out: set[str] = set()
    for line in text.splitlines():
        for m in _ARXIV_URL.finditer(line):
            out.add("arxiv:" + m.group(1))
        for m in _ARXIV_BARE.finditer(line):
            out.add("arxiv:" + m.group(1))
        for m in _DOI.finditer(line):
            d = norm_doi(m.group(1))
            if d:
                out.add("doi:" + d)
        for m in _PMC.finditer(line):
            out.add("pmc:PMC" + m.group(1))
    return out


def excluded_refs(index_text: str) -> set[str]:
    """台帳の「除外した出典」の節（次の ## まで）にある出典。"""
    i = index_text.find(EXCLUDED_HEADING)
    if i < 0:
        return set()
    rest = index_text[i + len(EXCLUDED_HEADING):]
    j = rest.find("\n## ")
    return extract_refs(rest if j < 0 else rest[:j])


_ROW = re.compile(r"^\|\s*\d+\s*\|")
_ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}")


def listed_refs(index_text: str) -> set[str]:
    """台帳の表の行（`| 番号 | arXiv | DOI（ほかの番号） | …`）の arXiv 列と DOI 列だけから拾う。
    理由の欄や FACET の節の文中にだけ出る番号は「台帳にある」と数えない。"""
    out: set[str] = set()
    for line in index_text.splitlines():
        if not _ROW.match(line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        out |= {"arxiv:" + a for a in _ARXIV_ID.findall(cells[1])}
        out |= extract_refs(cells[2])
    return out


def check(docs_dir: Path, index_path: Path) -> dict:
    cited: dict[str, list[str]] = {}
    for f in sorted(docs_dir.glob("*.md")):
        if f.name == INDEX_NAME:
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for r in extract_refs(line):
                cited.setdefault(r, []).append(f"{f.name}:{i}")
    index_text = index_path.read_text(encoding="utf-8")
    excl = excluded_refs(index_text)
    listed = listed_refs(index_text) | excl
    missing = sorted(r for r in cited if r not in listed)
    return dict(
        n_cited_ids=len(cited),
        n_cited_arxiv=sum(r.startswith("arxiv:") for r in cited),
        n_cited_doi=sum(r.startswith("doi:") for r in cited),
        n_cited_pmc=sum(r.startswith("pmc:") for r in cited),
        n_excluded_non_paper=len(excl & set(cited)),
        excluded_non_paper=sorted(excl & set(cited)),
        n_missing=len(missing),
        missing={r: cited[r][:3] for r in missing},
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=str(ROOT / "docs" / "research"))
    ap.add_argument("--index", default=str(ROOT / "docs" / "research" / INDEX_NAME))
    a = ap.parse_args(argv)
    res = check(Path(a.docs), Path(a.index))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res["n_missing"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
