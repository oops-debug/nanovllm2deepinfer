set -euo pipefail
cd /local/liujiale/ch51-a100/src
stack=$HOME/nanovllm2deepinfer-ch2.1/out
export PYTHONPATH=$PWD:$stack/hf/lib/python3.10/site-packages OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=2,3
nsys=$(find "$stack/nsys-new-Cdmpod" -path '*/target-linux-x64/nsys' -type f -print -quit)
out=../results/nsys-ep
mkdir -p "$out"
"$nsys" profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --output="$out/ep2" "$stack/venv/bin/python" -m torch.distributed.run --nproc-per-node 2 --master-port 24788 -m bench.ep_reference --model /local/liujiale/ch3-model --profile
"$nsys" stats --report cuda_gpu_kern_sum --format csv --output . "$out/ep2.nsys-rep"
