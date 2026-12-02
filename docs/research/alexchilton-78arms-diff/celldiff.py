"""Cell-level diff of a pulled public notebook against the TTP baseline copy (#363).

usage: python celldiff.py <base.ipynb> <base-metadata.json> <other.ipynb> <other-metadata.json> [<label>=<ipynb> ...] > cells.json

Per code/markdown cell: index, type, sha1 of the joined source (first 10 hex), length, first line, and the index of the
byte-identical baseline cell (None = new or changed). Extra notebooks (label=path) report how many of their code cells
are byte-identical to the other notebook's code cells. Reads only the files given; no network, no labels.
"""
import hashlib
import json
import sys


def cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    out = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        out.append(dict(i=i, type=c["cell_type"], sha1=hashlib.sha1(src.encode()).hexdigest()[:10],
                        n=len(src), first=src.strip().split("\n")[0][:100]))
    return out


def main(argv):
    base_nb, base_md, oth_nb, oth_md = argv[1:5]
    b, o = cells(base_nb), cells(oth_nb)
    bmap = {c["sha1"]: c["i"] for c in b}
    for c in o:
        c["base_i"] = bmap.get(c["sha1"])
    omap = {c["sha1"] for c in o}
    bm, om = json.load(open(base_md)), json.load(open(oth_md))
    res = dict(
        base=dict(path=base_nb, cells=len(b), docker=bm.get("docker_image")),
        other=dict(path=oth_nb, id=om.get("id"), cells=len(o), docker=om.get("docker_image")),
        datasets_added=sorted(set(om["dataset_sources"]) - set(bm["dataset_sources"])),
        datasets_removed=sorted(set(bm["dataset_sources"]) - set(om["dataset_sources"])),
        kernels_added=sorted(set(om.get("kernel_sources", [])) - set(bm.get("kernel_sources", []))),
        kernels_removed=sorted(set(bm.get("kernel_sources", [])) - set(om.get("kernel_sources", []))),
        other_cells=o,
        base_cells_not_in_other=[c for c in b if c["sha1"] not in omap],
        extra={},
    )
    ocode = {c["sha1"] for c in o if c["type"] == "code"}
    for arg in argv[5:]:
        label, path = arg.split("=", 1)
        x = [c for c in cells(path) if c["type"] == "code"]
        res["extra"][label] = dict(code_cells=len(x), identical_to_other=sum(c["sha1"] in ocode for c in x),
                                   not_in_other=[c for c in x if c["sha1"] not in ocode])
    json.dump(res, sys.stdout, indent=1, ensure_ascii=False)
    print()


if __name__ == "__main__":
    main(sys.argv)
