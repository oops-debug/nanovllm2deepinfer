set -euo pipefail
cd /local/liujiale/ch55-v2/src
stack=$HOME/nanovllm2deepinfer-ch2.1/out
export PYTHONPATH=$PWD:$stack/hf/lib/python3.10/site-packages OMP_NUM_THREADS=1
for size in 1 2 4 8; do
  ref=()
  if [[ $size != 1 ]]; then ref=(--reference ../results/size-1); fi
  "$stack/venv/bin/python" -m torch.distributed.run --nproc-per-node "$size" --master-port 24960 -m bench.cp_v2_prefill --model /local/liujiale/ch3-model --lengths 2048 65536 --output "../results/size-$size" "${ref[@]}"
done
