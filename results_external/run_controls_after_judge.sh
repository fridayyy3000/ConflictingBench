#!/bin/zsh
# Waits for the previous chain to finish, then runs the two new Nemotron
# controls (closed-book few-shot CoT, hybrid BM25+dense RAG) on both datasets,
# one process at a time.
cd "$(dirname "$0")/../docresolve" || exit 1
PY=/opt/anaconda3/bin/python3
M=nvidia/nemotron-3.5-super-vl-120b-a12b
R=../results_external
export EMBED_DEVICE=cpu
until [ -f $R/progress_judge3_done.txt ]; do sleep 60; done
rm -f $R/progress_controls_done.txt
for ds in ramdocs conflicts; do
  for mode in closedbook hybrid; do
    $PY evaluate_external.py --dataset $ds --mode $mode --workers 3 --generation-model $M > $R/progress_${ds}_${mode}.out 2>&1
  done
done
echo "CONTROLS DONE $(date)" > $R/progress_controls_done.txt
