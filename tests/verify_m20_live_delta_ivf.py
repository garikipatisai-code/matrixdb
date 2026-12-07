#!/usr/bin/env python3
"""M20 live delta IVF (N=20000 dim=32 disclosed vs 1M target)."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request
import numpy as np
BIN=os.environ.get("MATRIXDBD_BIN","/tmp/matrixdbd")
_s=socket.socket();_s.bind(("127.0.0.1",0));PORT=_s.getsockname()[1];_s.close()
BASE="http://127.0.0.1:%d"%PORT
N,DIM,NI,ND=20000,32,200,100
def req(path,raw=None,js=None,timeout=120):
    data=raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    r=urllib.request.Request(BASE+path,data=data,method="POST" if data is not None else "GET")
    if data is not None: r.add_header("Content-Type","application/octet-stream" if raw is not None else "application/json")
    with urllib.request.urlopen(r,timeout=timeout) as resp: return resp.status,json.loads(resp.read().decode())
def wait_health():
    for _ in range(200):
        try: urllib.request.urlopen(BASE+"/health",timeout=2).read();return
        except Exception: time.sleep(0.2)
    raise RuntimeError("no health")
def envelope(u32,vecs):
    rows=len(u32);off=0;cols=[]
    def add(n,k,w,e=None):
        nonlocal off
        c={"name":n,"kind":k,"offset":off,"bytes":rows*w}
        if e: c.update(e)
        cols.append(c);off+=rows*w
    add("u","u32",4);add("v","vec",4*DIM,{"dim":DIM,"dtype":"FP16","metric":"cosine"})
    jb=json.dumps({"rows":rows,"columns":cols}).encode()
    raw=struct.pack("<%dI"%rows,*[int(x)&0xFFFFFFFF for x in u32])+vecs.astype(np.float32).tobytes()
    return struct.pack("<I",len(jb))+jb+raw
def start(d,w,lf): return subprocess.Popen([BIN,str(PORT),"--http","--data-dir",d,"--wal",w],stdout=lf,stderr=lf)
def kill9(p):
    try: p.send_signal(signal.SIGKILL)
    except Exception: pass
    p.wait(timeout=30)
def search(t,q,k=20,nprobe=16):
    c,j=req("/tables/%s/vector_search"%t,js={"vec":"v","query":[float(x) for x in q],"k":k,"nprobe":nprobe})
    assert c==200 and j.get("ok"),(c,j)
    return [int(x) for x in j["ids"]]
def agg(t):
    c,j=req("/tables/%s/aggregate"%t,js={"col":"u","op":"sum"})
    assert c==200 and j.get("ok"),(c,j)
    return int(j.get("value",j.get("sum",j.get("result",0))))
def main():
    base=tempfile.mkdtemp(prefix="m20_");data=os.path.join(base,"data");wal=os.path.join(base,"wal");lf=open(os.path.join(base,"log"),"ab");p=None
    try:
        rng=np.random.default_rng(7);vecs=rng.standard_normal((N,DIM)).astype(np.float32);vecs/=np.maximum(np.linalg.norm(vecs,axis=1,keepdims=True),1e-9);u32=np.arange(N,dtype=np.uint32)
        p=start(data,wal,lf);wait_health()
        c,j=req("/tables/t/load_raw",raw=envelope(u32,vecs));assert c==200 and j.get("rows")==N,(c,j)
        c,j=req("/tables/t/build_ivf",js={"nlist":32});assert c==200,(c,j)
        probe=vecs[0]/max(np.linalg.norm(vecs[0]),1e-9)
        ins = (probe + 0.001*rng.standard_normal((NI,DIM)).astype(np.float32))
        ins /= np.maximum(np.linalg.norm(ins,axis=1,keepdims=True),1e-9)
        insu = np.arange(N,N+NI,dtype=np.uint32)
        dels = list(range(10,10+ND))
        t0=time.perf_counter()
        for i in range(NI):
            c,j=req("/tables/t/insert",js={"vec":[float(x) for x in ins[i]],"u":int(insu[i])});assert c==200 and j.get("ok",True),(c,j)
        for d in dels:
            c,j=req("/tables/t/delete",js={"row":int(d)});assert c==200 and j.get("ok",True),(c,j)
        dt=(time.perf_counter()-t0)*1000;print("M20_DELTA_TIMING_MS=%.2f"%dt);assert dt<2000,(dt,)
        ids=search("t",probe);assert any(i>=N for i in ids),(ids[:10],);assert not any(i in set(dels) for i in ids),(ids,)
        live=np.ones(N+NI,dtype=bool)
        for d in dels: live[d]=False
        exp=int(np.concatenate([u32,insu]).astype(np.int64)[live].sum());got=agg("t");assert got==exp,(got,exp)
        c,j=req("/tables/t/compact",js={});assert c==200 and j.get("ok",True),(c,j)
        print("M20_COMPACT_OK");bef=search("t",probe);kill9(p);p=None;p=start(data,wal,lf);wait_health();aft=search("t",probe);assert aft==bef,(bef[:5],aft[:5])
        try:
            with urllib.request.urlopen(BASE+"/metrics",timeout=5) as r: mj=json.loads(r.read().decode());print("M20_METRICS=%s"%mj.get("cold_borrows","present"))
        except Exception as e: print("M20_METRICS_DEBT=no /metrics (%s)"%e)
        got2=agg("t");assert got2==exp,(got2,exp);print("M20_LIVE_DELTA_IVF_OK N=%d sum=%d"%(N,got2));return 0
    finally:
        if p is not None: kill9(p)
        shutil.rmtree(base,ignore_errors=True)
if __name__=="__main__": sys.exit(main())
