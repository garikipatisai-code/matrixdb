#!/usr/bin/env python3
"""M22a filters parity. MICROBATCH_GROUPS_DEBT: filter_groups bypass microbatch coalescing (served singly, exact)."""
import json, os, shutil, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request
from urllib.error import HTTPError
import numpy as np
BIN=os.environ.get("MATRIXDBD_BIN","/tmp/m22a_matrixdbd")
_s=socket.socket();_s.bind(("127.0.0.1",0));PORT=_s.getsockname()[1];_s.close()
BASE="http://127.0.0.1:%d"%PORT
N,DIM,K=2000,32,10
def req(path,js=None,raw=None,timeout=120):
    data=raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    r=urllib.request.Request(BASE+path,data=data,method="POST")
    if data is not None: r.add_header("Content-Type","application/octet-stream" if raw is not None else "application/json")
    with urllib.request.urlopen(r,timeout=timeout) as resp: return resp.status,json.loads(resp.read().decode())
def wait_health():
    for _ in range(200):
        try: urllib.request.urlopen(BASE+"/health",timeout=2).read();return
        except Exception: time.sleep(0.2)
    raise RuntimeError("no health")
def envelope(u32,tnts,tstr,i64,f64,vecs):
    rows=len(u32);off=0;cols=[]
    def add(n,k,w,e=None):
        nonlocal off
        c={"name":n,"kind":k,"offset":off,"bytes":rows*w}
        if e: c.update(e)
        cols.append(c);off+=rows*w
    add("price","u32",4);add("tenant","dict",4,{"strings":tstr});add("ts","i64",8);add("score","f64",8)
    add("v","vec",4*DIM,{"dim":DIM,"dtype":"FP16","metric":"cosine"})
    jb=json.dumps({"rows":rows,"columns":cols,"dicts":[{"name":"tenant","strings":tstr}]}).encode()
    raw=struct.pack("<%dI"%rows,*[int(x)&0xFFFFFFFF for x in u32])
    import numpy as _np
    codes=_np.array([tstr.index(t) for t in tnts],dtype=_np.uint32)
    raw+=codes.tobytes()
    raw+=struct.pack("<%dq"%rows,*[int(x) for x in i64])
    raw+=struct.pack("<%dd"%rows,*[float(x) for x in f64])
    raw+=vecs.astype(_np.float32).tobytes()
    return struct.pack("<I",len(jb))+jb+raw
def start(d,w,lf): return subprocess.Popen([BIN,str(PORT),"--http","--data-dir",d,"--wal",w],stdout=lf,stderr=lf)
def kill9(p):
    try: p.send_signal(signal.SIGKILL)
    except Exception: pass
    p.wait(timeout=30)
def search(t,q,f=None,fg=None,nprobe=0):
    js={"vec":"v","query":[float(x) for x in q],"k":K,"nprobe":nprobe}
    if f is not None: js["filters"]=f
    if fg is not None: js["filter_groups"]=fg
    c,j=req("/tables/%s/vector_search"%t,js=js)
    assert c==200 and j.get("ok"),(c,j)
    return [int(x) for x in j["ids"]]
def brute(ids_ok,vecs,q,F):
    qn=np.asarray(q,dtype=np.float32)/max(float((np.asarray(q,dtype=np.float32)**2).sum())**0.5,1e-9); out=[]
    for i in range(len(vecs)):
        if not F(i): continue
        v=vecs[i]; out.append((float(v@qn),i))
    out.sort(key=lambda x:(-x[0],x[1]))
    return [i for _,i in out[:K]]
def main():
    base=tempfile.mkdtemp(prefix="m22a_");data=os.path.join(base,"data");wal=os.path.join(base,"wal");lf=open(os.path.join(base,"log"),"ab");p=None
    try:
        rng=np.random.default_rng(11);vecs=rng.standard_normal((N,DIM)).astype(np.float32);vecs/=np.maximum(np.linalg.norm(vecs,axis=1,keepdims=True),1e-9)
        vecs = vecs.astype(np.float16).astype(np.float32)
        price=np.arange(N,dtype=np.uint32)%100;tnts=np.array(["a","b","c"]*(N//3+1))[:N].tolist();tstr=["a","b","c"]
        i64=(np.arange(N,dtype=np.int64)-1000)*1000;f64=(np.arange(N,dtype=np.float64)-500)*0.01
        p=start(data,wal,lf);wait_health()
        c,j=req("/tables/t/load_raw",raw=envelope(price,tnts,tstr,i64,f64,vecs));assert c==200 and j.get("rows")==N,(c,j)
        c,j=req("/tables/t/build_ivf",js={"nlist":32});assert c==200,(c,j)
        q=(vecs[0]/np.linalg.norm(vecs[0])).tolist()
        F1=lambda i: (1000<=int(i64[i])<=3000) and (float(f64[i])>0.0)
        f1=[{"col":"ts","op":"between","lo":1000,"hi":3000},{"col":"score","op":"gt","value":0.0}]
        assert search("t",q,f1,None,0)==brute(None,vecs,q,F1)==search("t",q,None,[[{"col":"ts","op":"between","lo":1000,"hi":3000},{"col":"score","op":"gt","value":0.0}]],0)
        fgOR=[[ {"col":"tenant","op":"in","values":["a","b"]}, {"col":"price","op":"lt","value":50} ],[ {"col":"score","op":"gte","value":0.9}, {"col":"ts","op":"gte","value":1000} ]]
        FOR=lambda i: ((tnts[i] in ("a","b") and int(price[i])<50) or (float(f64[i])>=0.9 and int(i64[i])>=1000))
        assert search("t",q,None,fgOR,0)==brute(None,vecs,q,FOR)
        fIN=[{"col":"tenant","op":"in","values":["a","c"]}]
        FIN=lambda i: tnts[i] in ("a","c")
        assert search("t",q,fIN,None,0)==brute(None,vecs,q,FIN)
        f8=[{"col":"price","op":"gte","value":10},{"col":"price","op":"lte","value":80},{"col":"tenant","op":"in","values":["a","b","c"]}]
        assert search("t",q,f8,None,32)==brute(None,vecs,q,lambda i: 10<=int(price[i])<=80)
        F2=lambda i: (-5000<=int(i64[i])<=-1000) and (-0.5<=float(f64[i])<=0.5)
        f2=[{"col":"ts","op":"between","lo":-5000,"hi":-1000},{"col":"score","op":"between","lo":-0.5,"hi":0.5}]
        assert search("t",q,f2,None,0)==brute(None,vecs,q,F2)
        try:
            search("t",q,None,[[{"col":"price","op":"gte","value":0} for _ in range(17)]],0)
            raise AssertionError("cap not enforced")
        except HTTPError as e:
            assert e.code==400
        newvec=vecs[0].copy()
        c,j=req("/tables/t/insert",js={"vec":[float(x) for x in newvec],"price":7,"tenant":"b","ts":12345,"score":0.5})
        assert c==200,(c,j)
        vecs=np.vstack([vecs,newvec[None,:].astype(np.float32)])
        price=np.concatenate([price,np.array([7],dtype=np.uint32)])
        tnts.append("b")
        i64=np.concatenate([i64,np.array([12345],dtype=np.int64)])
        f64=np.concatenate([f64,np.array([0.5],dtype=np.float64)])
        assert search("t",q,None,None,0)==brute(None,vecs,q,lambda i: True)
        print("M22A_FILTERS_OK (parity-given-FP16-quantization)")
        return 0
    finally:
        if p is not None: kill9(p)
        shutil.rmtree(base,ignore_errors=True)
if __name__=="__main__": sys.exit(main())
