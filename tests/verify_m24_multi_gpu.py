#!/usr/bin/env python3
"""M24a 2-shard (--gpus 0,0) vs 1-shard exact parity."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request
BIN=os.environ.get("MATRIXDBD_BIN","/tmp/m24a_matrixdbd")
EXTRA="--gpus 0,0".split()
_s=socket.socket();_s.bind(("127.0.0.1",0));PORT=_s.getsockname()[1];_s.close()
BASE="http://127.0.0.1:%d"%PORT
N,DIM,K=10000,64,10
def req(path,js=None,raw=None,timeout=300):
    data=raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    r=urllib.request.Request(BASE+path,data=data,method="POST")
    if data is not None: r.add_header("Content-Type","application/octet-stream" if raw is not None else "application/json")
    with urllib.request.urlopen(r,timeout=timeout) as resp: return resp.status,json.loads(resp.read().decode())
def get(path,timeout=30):
    with urllib.request.urlopen(BASE+path,timeout=timeout) as resp: return resp.status,json.loads(resp.read().decode())
def wait_health():
    for _ in range(200):
        try: urllib.request.urlopen(BASE+"/health",timeout=2).read();return
        except Exception: time.sleep(0.2)
    raise RuntimeError("no health")
def envelope(u32,tnts,tstr,i64,f64,vecs,dtype="FP16",sharded=False):
    rows=len(u32);off=0;cols=[]
    def add(n,k,w,e=None):
        nonlocal off
        c={"name":n,"kind":k,"offset":off,"bytes":rows*w}
        if e: c.update(e)
        cols.append(c);off+=rows*w
    add("price","u32",4);add("tenant","dict",4,{"strings":tstr});add("ts","i64",8);add("score","f64",8)
    add("v","vec",4*DIM,{"dim":DIM,"dtype":dtype,"metric":"cosine"})
    desc={"rows":rows,"columns":cols}
    if sharded: desc["shards"]=2
    jb=json.dumps(desc).encode()
    raw=struct.pack("<%dI"%rows,*[int(x)&0xFFFFFFFF for x in u32])
    import numpy as _np
    raw+=_np.array([tstr.index(t) for t in tnts],dtype=_np.uint32).tobytes()
    raw+=struct.pack("<%dq"%rows,*[int(x) for x in i64]);raw+=struct.pack("<%dd"%rows,*[float(x) for x in f64])
    raw+=vecs.astype(_np.float32).tobytes()
    return struct.pack("<I",len(jb))+jb+raw
def start(d,w,lf,extra=[]): return subprocess.Popen([BIN,str(PORT),"--http","--data-dir",d,"--wal",w]+extra,stdout=lf,stderr=lf)
def kill9(p):
    try: p.send_signal(signal.SIGKILL)
    except Exception: pass
    p.wait(timeout=30)
def search(t,q,nprobe=0,f=None,fg=None):
    js={"vec":"v","query":[float(x) for x in q],"k":K,"nprobe":nprobe}
    if f is not None: js["filters"]=f
    if fg is not None: js["filter_groups"]=fg
    c,j=req("/tables/%s/vector_search"%t,js=js)
    assert c==200 and j.get("ok"),(c,j)
    return [int(x) for x in j["ids"]]
def main():
    base=tempfile.mkdtemp(prefix="m24a_");data=os.path.join(base,"data");wal=os.path.join(base,"wal");lf=open(os.path.join(base,"daemon.log"),"ab");p=None
    try:
        import numpy as np
        rng=np.random.default_rng(3);vecs=rng.standard_normal((N,DIM)).astype(np.float32);vecs/=np.maximum(np.linalg.norm(vecs,axis=1,keepdims=True),1e-9)
        vecs=vecs.astype(np.float16).astype(np.float32)
        price=np.arange(N,dtype=np.uint32)%100;tnts=(["a","b","c"]*(N//3+1))[:N];tstr=["a","b","c"]
        i64=(np.arange(N,dtype=np.int64)-5000)*1000;f64=(np.arange(N,dtype=np.float64)-500)*0.01
        p=start(data,wal,lf,EXTRA);wait_health()
        c,j=get("/ready");assert c==200 and j.get("gpus")==[0,0] and j.get("shard_count")==2,(c,j);print("READY_GPUS_OK",j.get("gpus"),j.get("shard_count"))
        env_ref=envelope(price,tnts,tstr,i64,f64,vecs,sharded=False)
        env_msh=envelope(price,tnts,tstr,i64,f64,vecs,sharded=True)
        c,j=req("/tables/ref/load_raw",raw=env_ref);assert c==200 and j.get("rows")==N,(c,j)
        c,j=req("/tables/msh/load_raw",raw=env_msh);assert c==200,(c,j)
        q=(vecs[0]/np.linalg.norm(vecs[0])).tolist()
        a0=search("ref",q,0);b0=search("msh",q,0);assert a0==b0,(a0[:5],b0[:5]);print("EXACT_NPROBE0_OK")
        fgOR=[[ {"col":"tenant","op":"in","values":["a","b"]}, {"col":"price","op":"lt","value":50} ],[ {"col":"score","op":"gte","value":0.5}, {"col":"ts","op":"gte","value":0} ]]
        a1=search("ref",q,0,None,fgOR);b1=search("msh",q,0,None,fgOR);assert a1==b1;print("FILTER_OR_OK")
        c,j=req("/tables/ref/build_ivf",js={"nlist":32});assert c==200,(c,j)
        c,j=req("/tables/msh/build_ivf",js={"nlist":32});assert c==200,(c,j)
        a2=search("ref",q,32);b2=search("msh",q,32);assert a2==b2;print("IVF_NLIST_OK")
        c,j=req("/tables/ref/aggregate",js={"col":"price","op":"sum","group_by":"tenant"});assert c==200 and j.get("ok"),(c,j);ga={g.get("group",g.get("id")):g["value"] for g in j["groups"]}
        c,j=req("/tables/msh/aggregate",js={"col":"price","op":"sum","group_by":"tenant"});assert c==200 and j.get("ok"),(c,j);gb={g.get("group",g.get("id")):g["value"] for g in j["groups"]}
        assert ga==gb,(ga,gb);print("GROUPBY_OK",gb)
        c,j=req("/tables/msh/vector_search",js={"vec":"v","query":q,"k":K,"nprobe":0});assert j.get("cold_borrows",0)==0,(c,j);print("COLD0_OK")
        print("M24A_SHARD_PARITY_OK N=%d"%N);return 0
    finally:
        if p is not None: kill9(p)
        shutil.rmtree(base,ignore_errors=True)
if __name__=="__main__": sys.exit(main())
