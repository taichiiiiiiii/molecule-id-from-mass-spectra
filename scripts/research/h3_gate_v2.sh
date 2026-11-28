#!/bin/bash
# H3（#296）のメモリの直しの後の一致の確認と関門の測り直し（issuecomment-7240754442 の §2・§3）。1 本ずつ順に、
# 各本は memguard（MIN_FREE_PCT=15、中で /usr/bin/time -l）の下。最初に共通の起動条件（start_gate.sh、最大 1 h）。
#   /bin/bash scripts/research/h3_gate_v2.sh <log_dir>
# 1. 一致: --subset 5000 --chunk 2000 の b8_f1_b_t10 → parts_pfs_check_sub5000_memfix/（sha256 を d723fcd4… と比べる）
# 2. 実の 10,000・20,000 構造（塊 10,000、表は前回と同じ dev_b8_cc_gl2_n1）の b8_f1_b_t10 → parts_pfs_gate{10000,20000}_v2/
#    （出力の sha256 は前回の 8d7bb09d…・24e7798c… と同じはず。値が変わっていない確認の足し）
# 3. 合成の表の段: 20,000 構造の大きさと全 train の大きさ（前回 h3-pfs-gate20000.json と同じ引数）
# 値（MRR・ラベル）は作らない。止まったら（rc ≠ 0）そこで終える。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="/Users/taichi/コンペティション/Kaggle/Molecule ID From Mass Spectra/.venv/bin/python"
MG="/Users/taichi/.hermes/profiles/massspec/skills/kaggle-improvement-loop/scripts/memguard_run.sh"
LOGDIR="${1:?log dir}"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/h3_gate_v2.log"
export NUMBA_CACHE_DIR=/Users/taichi/.hermes/profiles/massspec/cache/scratch/numba
export PYTHONPYCACHEPREFIX=/Users/taichi/.hermes/profiles/massspec/cache/scratch/pyc
cd "$ROOT"
FE=outputs/local_eval/features
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
say "start pid=$$ ppid=${PPID} head=$(git rev-parse HEAD) branch=$(git branch --show-current) dirty=$(git status --porcelain | grep -v '^??' | wc -l | tr -d ' ')"
if ! /bin/bash scripts/ranker/start_gate.sh 3600 >> "$LOG" 2>&1; then say "stopped: 起動条件を 1 h 満たさない"; exit 3; fi
run() {   # name cmd...
  local name="$1"; shift
  say "begin ${name}"
  MIN_FREE_PCT=15 /bin/bash "$MG" "$LOGDIR/${name}.log" "$@"
  local rc=$?
  say "end ${name} rc=${rc}"
  [ "$rc" -eq 0 ] || { say "stopped at ${name}"; exit 1; }
}
run sub5000 "$PY" scripts/features/add_fragment_stats.py --set b8_f1_b_t10 --subset 5000 --chunk 2000 \
  --table "$FE/dev_b8.parquet" --out "$FE/parts_pfs_check_sub5000_memfix/b8_f1_b_t10.parquet"
say "sha256 sub5000: $(shasum -a 256 "$FE/parts_pfs_check_sub5000_memfix/b8_f1_b_t10.parquet" | cut -d' ' -f1)"
for n in 10000 20000; do
  run "subset${n}" "$PY" scripts/features/add_fragment_stats.py --set b8_f1_b_t10 --subset "$n" --chunk 10000 \
    --table "$FE/dev_b8_cc_gl2_n1.parquet" --out "$FE/parts_pfs_gate${n}_v2/b8_f1_b_t10.parquet"
  say "sha256 subset${n}: $(shasum -a 256 "$FE/parts_pfs_gate${n}_v2/b8_f1_b_t10.parquet" | cut -d' ' -f1)"
done
run synth20000 "$PY" scripts/research/h3_counts_mem_bench.py --records 1333970 --names 278038 --structs 20000 --chunks 2 \
  --out "$LOGDIR/synth20000.json"
run synth275810 "$PY" scripts/research/h3_counts_mem_bench.py --records 18396000 --names 3834000 --structs 275810 \
  --chunks 28 --out "$LOGDIR/synth275810.json"
say "done"
