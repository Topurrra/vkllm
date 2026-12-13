
import json, os, subprocess, sys, urllib.request, numpy as np
exe="./vkllm-dev.exe"; model="inkling-2-mini-q4.vklm"
def post(path,obj):
    req=urllib.request.Request("http://127.0.0.1:8671"+path,data=json.dumps(obj).encode(),headers={"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(req,timeout=600))
txt=json.load(open("tests/inkling_long_prompts.json",encoding="utf-8"))[1]
ids=post("/tokenize",{"content":txt,"add_special":False,"parse_special":True})["tokens"]
open("bench/ids_long.txt","w").write(" ".join(map(str,ids)))
D=2304
def run(gpu, stop):
    h="bench/hid_%s_%d.bin"%(gpu,stop)
    if os.path.exists(h): os.remove(h)
    env=dict(os.environ); env["VKLLM_INK_HIDDEN"]=h
    if stop: env["VKLLM_INK_STOP"]=str(stop)
    subprocess.run([exe,"-m",model,"--gpu",gpu,"--logits-test","bench/ids_long.txt","bench/lg_tmp.bin"],env=env,capture_output=True)
    return np.fromfile(h,np.float32)
for stop in [int(a) for a in sys.argv[1:]]:
    a=run("0",stop); b=run("-1",stop)
    n=min(len(a),len(b))//D; a=a[:n*D].reshape(n,D); b=b[:n*D].reshape(n,D)
    rel=np.linalg.norm(a-b,axis=1)/np.linalg.norm(a,axis=1)
    print("stop",stop,"rows",n,"rel err: mean %.4f last %.4f max %.4f"%(rel.mean(),rel[-1],rel.max()), "by 256-blocks:", [round(float(rel[i:i+256].mean()),4) for i in range(0,n,256)])
