"""Issue #405: papers_index_check の拾い方と欠けの判定（合成の文書で）。"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("papers_index_check", ROOT / "scripts" / "research" / "papers_index_check.py")
pic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pic)


def test_extract_forms():
    t = ("https://arxiv.org/abs/2611.28096v2 と arXiv:1708.02002、doi:10.48550/arXiv.2603.10950、"
         "bioRxiv doi:10.64898/2026.03.12.711424v1（2026-03-16）、doi:10.1021/acs.analchem.6c01937（PMC13629163 ほか）。"
         "番号だけ 2610.02249 も。版 1.2.3 や 12.34567.8 は拾わない")
    r = pic.extract_refs(t)
    assert r == {"arxiv:2611.28096", "arxiv:1708.02002", "arxiv:2603.10950", "arxiv:2610.02249",
                 "doi:10.64898/2026.03.12.711424", "doi:10.1021/acs.analchem.6c01937", "pmc:PMC13629163"}


def test_doi_trailing_punct_and_case():
    assert pic.extract_refs("DOI 10.1038/NBT.3597.") == {"doi:10.1038/nbt.3597"}
    assert pic.extract_refs("(10.1101/2022.12.30.522318v1)") == {"doi:10.1101/2022.12.30.522318"}


def test_check_missing_and_excluded(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "a.md").write_text("x arXiv:2611.01352\ny doi:10.5281/zenodo.1\nz PMC1234567\n", encoding="utf-8")
    (d / "b.md").write_text("w https://doi.org/10.1038/s41592-021-01331-z\n", encoding="utf-8")
    idx = d / "papers-index.md"
    idx.write_text("| # | arXiv | DOI | 題名 |\n|---|---|---|---|\n"
                   "| 1 | 2611.01352 | 10.48550/arXiv.2611.01352 | FACET |\n"
                   "| 2 | — | 10.1038/s41592-021-01331-z PMC:PMC1234567 | entropy |\n\n"
                   "## 除外した出典（論文でない DOI）\n\n- 10.5281/zenodo.1\n",
                   encoding="utf-8")
    res = pic.check(d, idx)
    assert res["n_missing"] == 0 and res["n_cited_ids"] == 4 and res["n_excluded_non_paper"] == 1
    (d / "c.md").write_text("new arXiv:2612.00001\n", encoding="utf-8")
    res = pic.check(d, idx)
    assert res["n_missing"] == 1 and list(res["missing"]) == ["arxiv:2612.00001"]
    assert res["missing"]["arxiv:2612.00001"] == ["c.md:1"]


def test_prose_only_id_is_not_listed(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "a.md").write_text("x arXiv:2611.01352 と doi:10.1038/nbt.3597 と arXiv:1306.2597\n", encoding="utf-8")
    idx = d / "papers-index.md"
    idx.write_text("| 1 | 2611.01352 | 10.48550/arXiv.2611.01352 | FACET。理由に 10.1038/nbt.3597 とだけ書いた |\n"
                   "| 2 | 1306.2597 | 10.48550/arXiv.1306.2597 | LETOR 4.0 |\n\n## FACET の節\n\n本文に arXiv:2612.00002\n",
                   encoding="utf-8")
    res = pic.check(d, idx)
    assert list(res["missing"]) == ["doi:10.1038/nbt.3597"]
    assert pic.listed_refs(idx.read_text(encoding="utf-8")) == {"arxiv:2611.01352", "arxiv:1306.2597"}
