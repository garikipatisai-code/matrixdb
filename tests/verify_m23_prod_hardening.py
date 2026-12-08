#!/usr/bin/env python3
"""M23 prod hardening: TLS + RBAC/log + metrics/ready + concurrency."""
import json,os,shutil,signal,socket,ssl,struct,subprocess,sys,tempfile,threading,time,urllib.request
from urllib.error import HTTPError,URLError
import numpy as np
BIN=os.environ.get("MATRIXDBD_BIN","./matrixdbd")
N,DIM,K=2000,16,10
def fport():
    s=socket.socket();s.bind(("127.0.0.1",0));p=s.getsockname()[1];s.close();return p
def req(base,path,js=None,raw=None,headers=None,timeout=60,ctx=None):
    data=raw if raw is not None else (json.dumps(js).encode() if js is not None else None)
    r=urllib.request.Request(base+path,data=data,method="POST" if data is not None else "GET")
    if data is not None: r.add_header("Content-Type","application/octet-stream" if raw is not None else "application/json")
    for k,v in (headers or {}).items(): r.add_header(k,v)
    try:
        with urllib.request.urlopen(r,timeout=timeout,context=ctx) as resp:
            body=resp.read(); ct=resp.headers.get("Content-Type","")
            return resp.status,(body.decode() if "json" in ct or path!="/metrics" else body.decode()), body
    except HTTPError as e:
        body=e.read(); 
        try: j=json.loads(body.decode())
        except Exception: j={"_raw":body.decode(errors="ignore")}
        return e.code,j,body
def reqj(base,path,js=None,raw=None,headers=None,timeout=60,ctx=None):
    st,j,_=req(base,path,js=js,raw=raw,headers=headers,timeout=timeout,ctx=ctx)
    if isinstance(j,str):
        try: j=json.loads(j)
        except Exception: j={"_text":j}
    return st,j
def wait_health(base,ctx=None):
    for _ in range(200):
        try:
            st,_,_=req(base,"/health",ctx=ctx); 
            if st==200: return
        except Exception: time.sleep(0.2)
    raise RuntimeError("no health "+base)
def start(port,data,wal,lf,extra=None):
    cmd=[BIN,str(port),"--http","--data-dir",data,"--wal",wal]+(extra or [])
    return subprocess.Popen(cmd,stdout=lf,stderr=lf)
def start_err(port,data,wal,ef,extra=None):
    cmd=[BIN,str(port),"--http","--data-dir",data,"--wal",wal]+(extra or [])
    return subprocess.Popen(cmd,stdout=ef,stderr=ef)
def kill9(p):
    try: p.send_signal(signal.SIGKILL)
    except Exception: pass
    try: p.wait(timeout=30)
    except Exception: pass
def envelope(price,vecs,extra=None):
    rows=len(price);off=0;cols=[]
    def add(n,k,w,e=None):
        nonlocal off
        c={"name":n,"kind":k,"offset":off,"bytes":rows*w}
        if e: c.update(e)
        cols.append(c);off+=rows*w
    add("price","u32",4); add("v","vec",4*DIM,{"dim":DIM,"dtype":"FP16","metric":"cosine"})
    hdr={"rows":rows,"columns":cols}
    if extra: hdr.update(extra)
    jb=json.dumps(hdr).encode()
    raw=struct.pack("<%dI"%rows,*[int(x)&0xFFFFFFFF for x in price])
    raw+=vecs.astype(np.float32).tobytes()
    return struct.pack("<I",len(jb))+jb+raw
def auth(k): return {"Authorization":"Bearer "+k}
def search(base,t,q,headers=None,ctx=None):
    st,j=reqj(base,"/tables/%s/vector_search"%t,js={"vec":"v","query":[float(x) for x in q],"k":K,"nprobe":0},headers=headers,ctx=ctx)
    return st,j
def agg(base,t,headers=None,ctx=None):
    st,j=reqj(base,"/tables/%s/aggregate"%t,js={"col":"price","op":"sum"},headers=headers,ctx=ctx)
    return st,j
def ins(base,t,vec,price,headers=None,ctx=None):
    st,j=reqj(base,"/tables/%s/insert"%t,js={"vec":[float(x) for x in vec],"price":int(price)},headers=headers,ctx=ctx)
    return st,j
def brute(vecs,q):
    qn=np.asarray(q,dtype=np.float32); qn=qn/max(float((qn**2).sum())**0.5,1e-9)
    out=[(float(vecs[i]@qn),i) for i in range(len(vecs))]
    out.sort(key=lambda x:(-x[0],x[1])); return [i for _,i in out[:K]]

def main():
    base=tempfile.mkdtemp(prefix="m23_"); data=os.path.join(base,"data"); wal=os.path.join(base,"wal")
    cert=os.path.join(base,"cert.pem"); key=os.path.join(base,"key.pem")
    r=subprocess.run(["openssl","req","-x509","-newkey","rsa:2048","-keyout",key,"-out",cert,"-days","1","-nodes","-subj","/CN=localhost"],capture_output=True)
    assert r.returncode==0,r.stderr.decode()
    rng=np.random.default_rng(23); vecs=rng.standard_normal((N,DIM)).astype(np.float32)
    vecs/=np.maximum(np.linalg.norm(vecs,axis=1,keepdims=True),1e-9); vecs=vecs.astype(np.float16).astype(np.float32)
    price=(np.arange(N,dtype=np.uint32)%100); q=(vecs[0]/max(float(np.linalg.norm(vecs[0])),1e-9)).tolist()
    env=envelope(price,vecs); env_chunk=envelope(price,vecs,{"append":True,"row_offset":0,"total_rows":N,"finalize":True})
    exp_ids=brute(vecs,q)
    ctx=ssl._create_unverified_context()
    # Phase 1 TLS
    port=fport(); lf=open(os.path.join(base,"p1.log"),"ab")
    p=start(port,data,wal,lf,["--tls-cert",cert,"--tls-key",key])
    try:
        b="https://127.0.0.1:%d"%port; wait_health(b,ctx=ctx)
        st,h=reqj(b,"/health",ctx=ctx); assert st==200
        st,rd=reqj(b,"/ready",ctx=ctx); assert st==200 and rd.get("ready") is True,(st,rd)
        st,j=reqj(b,"/tables/t1/load_chunk",raw=env_chunk,ctx=ctx); assert st==200 and j.get("rows")==N,(st,j)
        st,j=search(b,"t1",q,ctx=ctx); assert st==200 and j.get("ok"),(st,j)
        plain_ok=False
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/health"%port,timeout=2).read(); plain_ok=True
        except Exception: plain_ok=False
        assert not plain_ok,"plain http to TLS port unexpectedly succeeded"
        print("M23_TLS_OK")
    finally:
        kill9(p); lf.close()
    # Phase 2 RBAC + log
    data2=os.path.join(base,"data2"); wal2=os.path.join(base,"wal2")
    k_admin="adm_"+os.urandom(8).hex(); k_writer="wri_"+os.urandom(8).hex(); k_reader="rea_"+os.urandom(8).hex()
    rbacp=os.path.join(base,"rbac.json")
    json.dump([{"key":k_admin,"role":"admin","tables":["*"]},{"key":k_writer,"role":"writer","tables":["t1"]},{"key":k_reader,"role":"reader","tables":["t1"]}],open(rbacp,"w"))
    port=fport(); errp=os.path.join(base,"p2.err"); ef=open(errp,"wb")
    p=start_err(port,data2,wal2,ef,["--rbac-file",rbacp,"--log-json"])
    try:
        b="http://127.0.0.1:%d"%port; wait_health(b)
        for t in ("t1","t2"):
            st,j=reqj(b,"/tables/%s/load_raw"%t,raw=env,headers=auth(k_admin)); assert st==200,(st,t,j)
        st,j=search(b,"t1",q,headers=auth(k_reader)); assert st==200 and j.get("ok"),(st,j)
        st,j=agg(b,"t1",headers=auth(k_reader)); assert st==200 and j.get("ok"),(st,j)
        st,j=ins(b,"t1",q,7,headers=auth(k_reader)); assert st==403,(st,j)
        st,j=search(b,"t2",q,headers=auth(k_reader)); assert st==403,(st,j)
        st,j=ins(b,"t1",q,7,headers=auth(k_writer)); assert st==200,(st,j)
        st,j=search(b,"t2",q,headers=auth(k_writer)); assert st==403,(st,j)
        st,j=search(b,"t1",q,headers=None); assert st==401,(st,j)
        st,j=search(b,"t1",q,headers=auth("bad_"+os.urandom(4).hex())); assert st==401,(st,j)
        time.sleep(0.2); kill9(p); ef.close()
        logtxt=open(errp,"rb").read().decode(errors="ignore")
        # startup lines share stderr; audit lines are the JSON ones
        lines=[l for l in logtxt.splitlines() if l.strip() and l.lstrip().startswith("{")]
        assert lines, "no audit log lines"
        parsed=[json.loads(l) for l in lines]
        for sec in (k_admin,k_writer,k_reader): assert sec not in logtxt,"secret leaked in log"
        assert all(("role" in r and "table" in r) for r in parsed), ("missing role/table", parsed[:2])
        assert len(parsed)>=10,("too few audit lines",len(parsed))
        print("M23_RBAC_OK")
        p=None
    finally:
        if p is not None: kill9(p)
        try: ef.close()
        except Exception: pass
    # Phase 3 metrics/ready (new daemon no RBAC)
    data3=os.path.join(base,"data3"); wal3=os.path.join(base,"wal3")
    port=fport(); lf=open(os.path.join(base,"p3.log"),"ab")
    p=start(port,data3,wal3,lf)
    try:
        b="http://127.0.0.1:%d"%port; wait_health(b)
        st,rd=reqj(b,"/ready"); assert st==200 and rd.get("ready") is True and "tables" in rd and "cuda" in rd,(st,rd)
        st,j=reqj(b,"/tables/t1/load_raw",raw=env); assert st==200,(st,j)
        search(b,"t1",q)
        st,txt,body=req(b,"/metrics")
        assert st==200,(st,txt)
        m=txt if isinstance(txt,str) else body.decode()
        names=["matrixdb_requests_total","matrixdb_requests_errors_total","matrixdb_search_queries_total","matrixdb_search_latency_ms_sum","matrixdb_search_latency_ms_count","matrixdb_cold_borrows_total","matrixdb_tables_loaded","matrixdb_vram_used_bytes","matrixdb_vram_total_bytes"]
        for nm in names: assert nm in m,("missing metric",nm)
        assert "matrixdb_cold_borrows_total 0" in m
        for line in m.splitlines():
            if line.startswith("matrixdb_requests_total "):
                assert int(float(line.split()[-1]))>0, line; break
        else: raise AssertionError("requests_total line missing")
        print("M23_METRICS_OK")
        # Phase 4 concurrency on same daemon/table
        errs=[]; results=[]
        def worker():
            try:
                for _ in range(5):
                    st1,j1=search(b,"t1",q); st2,j2=agg(b,"t1")
                    if st1!=200 or st2!=200 or not j1.get("ok") or not j2.get("ok"):
                        errs.append((st1,st2,j1.get("ok"),j2.get("ok"))); return
                results.append(True)
            except Exception as e:
                errs.append(repr(e))
        ths=[threading.Thread(target=worker) for _ in range(16)]
        for t in ths: t.start()
        for t in ths: t.join()
        assert not errs,("concurrency errors",errs[:3])
        assert len(results)==16
        st,j=search(b,"t1",q); assert st==200 and j.get("ok")
        assert [int(x) for x in j["ids"]]==exp_ids,("parity mismatch",j["ids"][:5],exp_ids[:5])
        print("M23_CONC_OK")
    finally:
        kill9(p); lf.close(); shutil.rmtree(base,ignore_errors=True)

if __name__=="__main__":
    try: sys.exit(main() or 0)
    except SystemExit: raise
    except Exception as e:
        print("M23_FAIL",e); raise
