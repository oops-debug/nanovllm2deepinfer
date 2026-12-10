import argparse, io, json, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from nanovllm import LLM, SamplingParams
from nanovllm.engine.pd_state import prefill_request, try_admit_completion

PROMPTS = [[11 + i for i in range(512 + 128 * i)] for i in range(4)]
PARAMS = SamplingParams(temperature=0., max_tokens=12, ignore_eos=True)

def packet_encode(first, state):
    buf=io.BytesIO(); torch.save({'first': first, 'state': state}, buf); return buf.getvalue()

def packet_decode(data): return torch.load(io.BytesIO(data), weights_only=True)

class Handler(BaseHTTPRequestHandler):
    engine=None; role=None
    def reply(self, code, payload, content_type='application/json', extra_headers=None):
        raw=payload if isinstance(payload,bytes) else json.dumps(payload).encode()
        self.send_response(code); self.send_header('Content-Type',content_type); self.send_header('Content-Length',str(len(raw)))
        for key,value in (extra_headers or {}).items(): self.send_header(key,value)
        self.end_headers(); self.wfile.write(raw)
    def do_POST(self):
        n=int(self.headers.get('Content-Length','0')); body=self.rfile.read(n)
        try:
            if self.path == '/prefill' and self.role == 'prefill':
                prompt=json.loads(body); start=time.perf_counter(); first,state=prefill_request(self.engine,prompt,PARAMS); compute_ms=(time.perf_counter()-start)*1000; raw=packet_encode(first,state); self.reply(200,raw,'application/octet-stream',{'X-Compute-Ms':str(compute_ms)}); return
            if self.path == '/decode' and self.role == 'decode':
                meta_len=int.from_bytes(body[:8],'big'); meta=json.loads(body[8:8+meta_len]); packet=packet_decode(body[8+meta_len:]); seq=try_admit_completion(self.engine,meta['prompt'],PARAMS,**packet); assert seq is not None; out=[]
                while not self.engine.is_finished():
                    rows,_=self.engine.step(); out.extend(sum((list(row.token_ids) for row in rows),[]))
                self.reply(200,{'tokens':out,'kv_pages_after':len(self.engine.scheduler.block_manager.used_block_ids)}) ; return
            if self.path == '/normal' and self.role == 'decode':
                prompt=json.loads(body); start=time.perf_counter(); out=self.engine.generate([prompt],PARAMS,use_tqdm=False)[0]['token_ids']; self.reply(200,{'tokens':out,'compute_ms':(time.perf_counter()-start)*1000}); return
            self.reply(404,{'error':'route'})
        except Exception as e: self.reply(500,{'error':repr(e)})
    def log_message(self,*args): pass

def main():
    p=argparse.ArgumentParser(); p.add_argument('--role',choices=['prefill','decode'],required=True); p.add_argument('--model',required=True); p.add_argument('--port',type=int,required=True); p.add_argument('--gpu',type=int,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    import os; os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu); os.environ['NANOVLLM_RENDEZVOUS']='tcp://127.0.0.1:'+str(a.port+1)
    Handler.role=a.role; Handler.engine=LLM(a.model,enforce_eager=True,max_model_len=2048,max_num_seqs=8,max_num_batched_tokens=4096,gpu_memory_utilization=.53,stop_preempted_request=True)
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps({'role':a.role,'gpu':a.gpu})+'\n')
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()

if __name__=='__main__': main()
