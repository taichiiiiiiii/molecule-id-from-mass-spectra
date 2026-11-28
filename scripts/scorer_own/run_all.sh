#!/bin/bash
# Sequential own training: prepare (once) -> fold 0..4 -> full. Each unit under memguard; stops on memguard (rc 99)
# or any failure. Re-running resumes: finished units (training_result.json with wall_seconds) are skipped, a partial
# unit dir is moved aside and that unit restarts from scratch (kit train.run refuses existing checkpoints).
set -u
S=/Users/taichi/.hermes/profiles/massspec/cache/scratch/scorer_train
W=/Users/taichi/.hermes/profiles/massspec/cache/scratch/wt_scorer/scripts/scorer_own
PY=/Users/taichi/work/molecule-id-dev/.venv/bin/python
MG=/Users/taichi/.hermes/profiles/massspec/skills/kaggle-improvement-loop/scripts/memguard_run.sh
export PYTHONPATH=$S/rdkit202603 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 MIN_FREE_PCT=15
cd "$S"; mkdir -p logs
echo "$(date '+%F %T') loop start pid=$$"
if [ ! -f cache_v80/data_audit.json ]; then
  rm -rf cache_v80
  /bin/bash "$MG" logs/prepare.log $PY $W/train_fold.py prepare; rc=$?
  echo "$(date '+%F %T') prepare rc=$rc"; [ $rc -ne 0 ] && { echo "$(date '+%F %T') stopped"; exit $rc; }
fi
for F in 0 1 2 3 4 full; do
  TAG=fold$F; D=models/$TAG
  if [ -f $D/training_result.json ] && grep -q wall_seconds $D/training_result.json; then echo "skip $TAG"; continue; fi
  [ -d $D ] && mv $D $D.partial.$(date +%s)
  echo "$(date '+%F %T') start $TAG"
  /bin/bash "$MG" logs/$TAG.log $PY $W/train_fold.py train --fold $F --tag $TAG; rc=$?
  echo "$(date '+%F %T') $TAG rc=$rc"; [ $rc -ne 0 ] && { echo "$(date '+%F %T') stopped"; exit $rc; }
done
echo "$(date '+%F %T') ALL_DONE"
