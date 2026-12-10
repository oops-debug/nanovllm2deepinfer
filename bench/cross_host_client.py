import argparse, json, struct, time
from pathlib import Path
from urllib.request import Request, urlopen
from cross_host_pd import PROMPTS

def post(url, body, content='application/json'):
    req=Request(url,data=body,headers={'Content-Type':content})
    start=time.perf_counter()
    with urlopen(req,timeout=180) as r: return r.read(), (time.perf_counter()-start)*1000, dict(r.headers)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--prefill-url',required=True); p.add_argument('--decode-url',required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); rows=[]
    for i,prompt in enumerate(PROMPTS):
        normal_raw,normal_ms,_=post(a.decode_url+'/normal',json.dumps(prompt).encode()); normal_result=json.loads(normal_raw); normal=normal_result['tokens']
        raw,prefill_ms,prefill_headers=post(a.prefill_url+'/prefill',json.dumps(prompt).encode()); prefill_compute_ms=float(prefill_headers['X-Compute-Ms'])
        packet=struct.pack('>Q',len(json.dumps({'prompt':prompt}).encode()))+json.dumps({'prompt':prompt}).encode()+raw
        decode_raw,decode_ms,_=post(a.decode_url+'/decode',packet,'application/octet-stream'); d=json.loads(decode_raw)
        rows.append({'id':i,'prompt_tokens':len(prompt),'packet_bytes':len(raw),'prefill_ms':prefill_ms,'decode_ms':decode_ms,'normal_ms':normal_ms,'normal_compute_ms':normal_result['compute_ms'],'prefill_server_compute_ms':prefill_compute_ms,'prefill_transport_and_serialization_ms':prefill_ms-prefill_compute_ms,'normal_tokens':normal,'pd_tokens':d['tokens'],'tokens_match':d['tokens']==normal,'token_count':len(d['tokens']),'kv_pages_after':d['kv_pages_after']})
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps({'rows':rows},indent=2)+'\n'); print(json.dumps({'rows':rows},indent=2))

if __name__=='__main__': main()
