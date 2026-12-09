set -euo pipefail
base=/local/liujiale/ch51-a100
cd "$base/src"
stack=$HOME/nanovllm2deepinfer-ch2.1/out
export PYTHONPATH=$PWD:$stack/hf/lib/python3.10/site-packages OMP_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv > ../results/hardware.csv
nvidia-smi topo -m > ../results/topology.txt
pids=()
for rank in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$rank PROBE_RANK=$rank NANOVLLM_RENDEZVOUS=tcp://127.0.0.1:$((24710 + rank)) \
    "$stack/venv/bin/python" -m bench.moe_routes --model /local/liujiale/ch3-model \
    --output ../results/rank-$rank.json > ../results/rank-$rank.log 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
printf '%s\n' "$status" > ../results/probe.exit
exit "$status"
