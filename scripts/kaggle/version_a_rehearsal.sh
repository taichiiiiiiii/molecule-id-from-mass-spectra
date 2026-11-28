#!/bin/bash
# Issue #308: 版 A のノートの手元の rehearsal。生成したノートの塊を scratch に展開し、ノートのセットアップのセルと同じ
# 配置のリンクを張って、scripts/kaggle/version_a.py を見える test の先頭 N 分子で CPU で通す（GLACIER は device cpu、
# 入れ済みの site）。クローンの outputs/ には書かない。
#   /bin/bash scripts/kaggle/version_a_rehearsal.sh <scratch の作業 dir> [N=2]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ORIG="/Users/taichi/コンペティション/Kaggle/Molecule ID From Mass Spectra"
PY="${ORIG}/.venv/bin/python"
W="${1:?work dir}"
N="${2:-2}"
RK="${ROOT}/outputs/local_eval/ranker/submit_version_a_308"
R64="${ROOT}/outputs/local_eval/ranker/submit_e2e_274"
GLP="${ROOT}/outputs/local_eval/glacier_l60/env/pkg"
GLS="${ROOT}/outputs/local_eval/glacier_l60/env/site"
rm -rf "${W}"
mkdir -p "${W}"
"$PY" "${ROOT}/scripts/kaggle/make_version_a_kernel.py" --out-dir "${W}/kernel" > "${W}/gen.json"
"$PY" - "${W}" <<'EOF'
import json, sys
from pathlib import Path
w = Path(sys.argv[1])
nb = json.loads((w / "kernel/notebook.ipynb").read_text())
src = "".join(nb["cells"][1]["source"])
blob = src.split('BLOB = "', 1)[1].split('"', 1)[0]
import base64, io, lzma, zipfile
with zipfile.ZipFile(io.BytesIO(lzma.decompress(base64.b85decode(blob)))) as z:
    for n in z.namelist():
        p = w / "repo" / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(z.read(n))
print("unpacked", len(z.namelist()))
EOF
RR="${W}/repo"
mkdir -p "${RR}/data/ext/pop" "${RR}/data/ext/foldsafe" "${RR}/outputs/local_eval/np_likeness"
ln -s "${ORIG}/data/train.parquet" "${RR}/data/train.parquet"
ln -s "${ORIG}/data/ext/v4g" "${RR}/data/ext/v4g"
ln -s "${ORIG}/data/ext/pop/pool_popularity.csv" "${RR}/data/ext/pop/pool_popularity.csv"
ln -s "${ORIG}/data/ext/pubchem_tier" "${RR}/data/ext/pubchem_tier"
ln -s "${ORIG}/data/ext/foldsafe/fpnet_fold0.pt" "${RR}/data/ext/foldsafe/fpnet_fold0.pt"
ln -s "${ROOT}/outputs/local_eval/np_likeness/model_fold0.txt" "${RR}/outputs/local_eval/np_likeness/model_fold0.txt"
export NUMBA_CACHE_DIR="${W}/numba_cache" PYTHONPYCACHEPREFIX="${W}/pycache"
cd "${RR}"
"$PY" -u scripts/kaggle/version_a.py --test "${ORIG}/data/test.parquet" --sample "${ORIG}/data/sample_submission.csv" \
  --ranker64 "${R64}/ranker_submit.txt" --features64 "${R64}/features.json" \
  --ranker-a "${RK}/ranker_version_a.txt" --features-a "${RK}/features_version_a.json" \
  --out-dir "${W}/out" --device cpu --limit "${N}" --pubchem-workers 1 \
  --gl-pkg "${GLP}" --gl-site "${GLS}" --no-gl-install
echo "rehearsal rc=$?"
