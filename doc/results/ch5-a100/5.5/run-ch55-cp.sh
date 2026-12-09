set -euo pipefail
cd /local/liujiale/ch51-a100/src
stack=$HOME/nanovllm2deepinfer-ch2.1/out
export PYTHONPATH=$PWD:$stack/hf/lib/python3.10/site-packages OMP_NUM_THREADS=1
for size in 1 2 4 8; do
  timeout 180 "$stack/venv/bin/python" -m torch.distributed.run --nproc-per-node "$size" --master-port 24792 \
    -m bench.cp_attention --length 65536 --output "../results/cp-attention/size-$size"
done
