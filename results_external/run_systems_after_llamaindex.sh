#!/bin/zsh
# Runs the two stock-system baselines (Rankify monoT5+basic-rag, Open WebUI document chat)
# on both datasets once the LlamaIndex chain has finished. Each run gets a lower-concurrency
# retry pass for items the rate limiter defeated.
cd "$(dirname "$0")/../docresolve" || exit 1
PY=/opt/anaconda3/bin/python3
M=nvidia/nemotron-3.5-super-vl-120b-a12b
R=../results_external
export EMBED_DEVICE=cpu
until [ -f $R/progress_llamaindex_done.txt ]; do sleep 60; done
rm -f $R/progress_systems_done.txt
for ds in ramdocs conflicts; do
  for mode in rankify openwebui; do
    $PY evaluate_external.py --dataset $ds --mode $mode --workers 3 --generation-model $M > $R/progress_${ds}_${mode}.out 2>&1
    $PY evaluate_external.py --dataset $ds --mode $mode --workers 2 --generation-model $M > $R/progress_${ds}_${mode}_retry.out 2>&1
  done
done
echo "SYSTEMS DONE $(date)" > $R/progress_systems_done.txt
