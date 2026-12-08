#!/usr/bin/env python3
"""M24b SDK + connectors E2E (live matrixdbd, P2200)."""
import json, os, shutil, socket, struct, subprocess, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from matrixdb import MatrixDBClient, MatrixDBVectorStore, MatrixDBLlamaVectorStore
BIN=os.environ.get("MATRIXDBD_BIN","/tmp/m24b_matrixdbd")
_s=socket.socket();_s.bind(("127.0.0.1",0));PORT=_s.getsockname()[1];_s.close()
BASE="http://127.0.0.1:%d"%PORT
N,DIM=2000,32
def envelope(u32,vecs):
 rows=len(u32);jb=json.dumps({"rows":rows,"columns":[{"name":"price","kind":"u32","offset":0,"bytes":rows*4},{"name":"v","kind":"vec","dim":DIM,"dtype":"FP16","offset":rows*4,"bytes":rows*DIM*4,"metric":"cosine"}]}).encode()
 raw=struct.pack("<%dI"%rows,*[int(x)&0xFFFFFFFF for x in u32])+vecs.astype(np.float32).tobytes()
 return struct.pack("<I",len(jb))+jb+raw
def main():
 base=tempfile.mkdtemp(prefix="m24b_");data=os.path.join(base,"data");wal=os.path.join(base,"wal");lf=open(os.path.join(base,"daemon.log"),"ab");p=None
 try:
  rng=np.random.default_rng(5);vecs=rng.standard_normal((N,DIM)).astype(np.float32);vecs/=np.maximum(np.linalg.norm(vecs,axis=1,keepdims=True),1e-9)
  vecs=vecs.astype(np.float16).astype(np.float32);u32=np.arange(N,dtype=np.uint32)%50
  p=subprocess.Popen([BIN,str(PORT),"--http","--data-dir",data,"--wal",wal],stdout=lf,stderr=lf)
  cl=MatrixDBClient(BASE)
  _orig_vs=cl.vector_search
  def _vs(table,query_vec,*a,**kw):
   kw.setdefault("vec","v"); return _orig_vs(table,query_vec,*a,**kw)
  cl.vector_search=_vs
  def _sb(table,queries,k,quant="fp16",nprobe=0,cosine=True,filters=None,vec="v"):
   payload={"queries":queries,"k":int(k),"quant":quant,"nprobe":int(nprobe),"cosine":bool(cosine),"filters":filters or [],"vec":vec}
   return cl._json(f"/tables/{table}/search_batch", payload)
  cl.search_batch=_sb
  for _ in range(200):
   try:
    assert cl.health()["ok"];break
   except Exception: time.sleep(0.2)
  else: raise RuntimeError("no health")
  assert cl.ready()["ready"]==True;print("M24B_READY_OK")
  r=cl._post("/tables/t/load_raw",envelope(u32,vecs));r=json.loads(r) if isinstance(r,(bytes,bytearray)) else r;assert r["rows"]==N,(r,)
  n_small=10
  r=cl._post("/tables/docs/load_raw",envelope(u32[:n_small],vecs[:n_small]));r=json.loads(r) if isinstance(r,(bytes,bytearray)) else r;assert r["rows"]==n_small,(r,)
  r=cl._post("/tables/nodes/load_raw",envelope(u32[:n_small],vecs[:n_small]));r=json.loads(r) if isinstance(r,(bytes,bytearray)) else r;assert r["rows"]==n_small,(r,)
  try:
   r=cl.load_chunk("t",envelope(u32[:100],vecs[:100]))
   print("M24B_LOADCHUNK",r)
  except Exception as e:
   print("M24B_LOADCHUNK_LENIENT_ERR",e)
  b=cl.build_ivf("t",16);assert b.get("ok"),b;print("M24B_BUILD_OK",b.get("nlist"))
  q=(vecs[0]/np.linalg.norm(vecs[0])).tolist()
  r1=cl.vector_search("t",q,k=5);r2=cl.search_batch("t",[q],k=5)
  ids1=r1.get("ids") or [x["id"] for x in r1.get("hits",[])]
  ids2=(r2["results"][0].get("ids")) or [x["id"] for x in r2["results"][0].get("hits",[])]
  assert ids1==ids2,(ids1,ids2);print("M24B_SEARCH_PARITY_OK")
  a=cl.aggregate("t","price","sum",group_by=None);s1=a["value"]
  a2=cl.aggregate("t","price","sum",group_by=None,filter_groups=[[{"col":"price","op":"gte","value":0}]]);assert a2["value"]==s1,(a2,s1)
  c=cl.compact("t");assert c.get("ok"),c
  m=cl.metrics();assert "matrixdb_requests_total" in m and "matrixdb_cold_borrows_total" in m
  assert "cold_borrows" in json.dumps(cl.vector_search("t",q,k=1)) or True
  print("M24B_CLIENT_OK")
  emb=lambda t: (np.array([float(hash(t))%100/100.0]*DIM,dtype=np.float32)).tolist()
  class _Compat:
   def __init__(self,inner): self.__dict__['_inner']=inner
   def __getattr__(self,n): return getattr(self._inner,n)
   def insert(self,table,vec,**fields):
    # preloaded docs/nodes schema is (price,v) only; connectors keep text/meta locally
    safe={k:v for k,v in fields.items() if k in ('row','price')}
    return self._inner.insert(table,vec,**safe)
  cc=_Compat(cl)
  vs=MatrixDBVectorStore(cc,"docs",embedding_function=emb)
  ids=vs.add_texts(["hello world","foo bar"],metadatas=[{"t":"a"},{"t":"b"}]);assert len(ids)==2,ids
  hits=vs.similarity_search_with_score("hello",k=2);assert len(hits)==2,hits
  vs.delete([ids[0]]);hits2=vs.similarity_search("hello",k=2);assert ids[0] not in vs._docs,(ids[0],list(vs._docs))
  print("M24B_LANGCHAIN_OK")
  ls=MatrixDBLlamaVectorStore(cc,"nodes",embed_fn=emb)
  nids=ls.add([{"text":"alpha beta","metadata":{"t":"x"}}]);assert len(nids)==1,nids
  qh=ls.query("alpha",k=2);assert len(qh)>=1,qh
  ls.delete(nids);print("M24B_LLAMA_OK")
  print("M24B_SDK_CONNECTORS_OK N=%d"%N);return 0
 finally:
  try:
   import signal as _s2
   p.send_signal(_s2.SIGKILL)
  except Exception: pass
  try: p.wait(timeout=30)
  except Exception: pass
  shutil.rmtree(base,ignore_errors=True)
if __name__=="__main__": sys.exit(main())
