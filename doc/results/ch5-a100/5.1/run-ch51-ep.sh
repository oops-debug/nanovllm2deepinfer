set -euo pipefail
cd /local/liujiale/ch51-a100/src
stack=$HOME/nanovllm2deepinfer-ch2.1/out
export PYTHONPATH=$PWD:$stack/hf/lib/python3.10/site-packages OMP_NUM_THREADS=1
py=$stack/venv/bin/python
model=/local/liujiale/ch3-model
out=../results
"$py" -m torch.distributed.run --nproc-per-node 8 --master-port 24752 -m bench.dp_ep --model "$model" --expert-parallel-size 8 --output "$out/ep8" >"$out/ep8.log" 2>&1
CUDA_VISIBLE_DEVICES=0 NANOVLLM_RENDEZVOUS=tcp://127.0.0.1:24760 "$py" -m bench.dp_ep --model "$model" --output "$out/ep1" >"$out/ep1.log" 2>&1
