set -euo pipefail
cd /local/liujiale/ch51-a100/src
stack=$HOME/nanovllm2deepinfer-ch2.1/out
export PYTHONPATH=$PWD:$stack/hf/lib/python3.10/site-packages OMP_NUM_THREADS=1
out=../results/pd-handoff
mkdir -p "$out"
run() { CUDA_VISIBLE_DEVICES=$1 NANOVLLM_RENDEZVOUS=tcp://127.0.0.1:$2 "$stack/venv/bin/python" -m bench.pd_handoff --model /local/liujiale/ch3-model --mode "$3" --output "$out" >"$out/$3.log" 2>&1; }
run 0 24801 prompt & p=$!
run 1 24802 completion & d=$!
run 2 24803 normal & n=$!
status=0
for pid in "$p" "$d" "$n"; do wait "$pid" || status=1; done
printf '%s\n' "$status" >"$out/status"
exit "$status"
