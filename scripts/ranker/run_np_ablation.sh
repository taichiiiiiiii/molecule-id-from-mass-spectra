#!/bin/bash
# F2-0（Issue #310）: 版 A の候補の組（exp016〜018 の 81 列）から np 群 7 列を抜いた 74 列の 3 seed の当てはめ
# exp025〜exp027。表・学習の除外・評価の一覧・追加の列は exp016〜018 と同じ。1 本ずつ順に、各本の前に起動条件
# （start_gate.sh、満たさなければ 1 h で起動せず止める）、memguard の下で。評価（evaluate.py）は別に回す。
#   /bin/bash scripts/ranker/run_np_ablation.sh <log_dir>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="/Users/taichi/コンペティション/Kaggle/Molecule ID From Mass Spectra/.venv/bin/python"
MG="/Users/taichi/.hermes/profiles/massspec/skills/kaggle-improvement-loop/scripts/memguard_run.sh"
APPROVAL="https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/228#issuecomment-7167884263"
TAB="$ROOT/outputs/local_eval/features/dev_b8_cc_gl2_n1.parquet"
EXCL="$ROOT/docs/experiments/msg1_exclude.csv"
EVAL="$ROOT/docs/experiments/msg0_eval.csv"
GL="gl_cos_mean,gl_cos_max,gl_ent_mean,gl_ent_max,has_gl,gl_cos_mean_dmean,gl_cos_mean_z,gl_cos_mean_dmax,gl_cos_mean_softmax,gl_cos_mean_sd,gl_ent_mean_dmean,gl_ent_mean_z,gl_ent_mean_dmax,gl_ent_mean_softmax,gl_ent_mean_sd"
N1="nbr_ms_mean,nbr_tani_mean"
NP_DROP="np_score,has_np,np_score_dmean,np_score_z,np_score_dmax,np_score_softmax,np_score_sd"
EXCLUDE="prior_unverified_pop,${NP_DROP}"
EXTRA="cc,cc_z,${GL},${N1}"
LOGDIR="${1:?log dir}"
mkdir -p "$LOGDIR"
cd "$ROOT"
RUNS=(
  "exp025 0"
  "exp026 1"
  "exp027 2"
)
for r in "${RUNS[@]}"; do
  read -r e seed <<<"$r"
  if [ -f "outputs/local_eval/ranker/lambdarank/$e/meta.json" ]; then echo "skip ${e}（meta.json あり）"; continue; fi
  if [ -d "outputs/local_eval/ranker/lambdarank/$e" ]; then echo "止める: ${e} の dir があるが meta.json が無い"; exit 1; fi
  /bin/bash scripts/ranker/start_gate.sh 3600 || { echo "止める: ${e} の起動条件を 1 h で満たさない"; exit 3; }
  echo "start ${e} seed=${seed} $(date '+%F %T') swap: $(sysctl -n vm.swapusage)"
  set +e   # rc 99 = memguard の停止
  MIN_FREE_PCT=15 /bin/bash "$MG" "$LOGDIR/${e}.log" "$PY" scripts/ranker/lambdarank_oof.py \
    --table "$TAB" --exp-id "$e" --seed "$seed" --approval "$APPROVAL" --rows all \
    --exclude-features "$EXCLUDE" --extra-features "$EXTRA" \
    --exclude-train-molecules "$EXCL" --eval-molecules "$EVAL"
  rc=$?
  set -e
  echo "end ${e} rc=${rc} $(date '+%F %T') swap: $(sysctl -n vm.swapusage)"
  [ "$rc" -eq 0 ] && [ -f "outputs/local_eval/ranker/lambdarank/$e/meta.json" ] || { echo "止める: ${e} rc=${rc}"; exit 1; }
done
echo "all done"
