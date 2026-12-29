"""Local-only CPU playground. The server caches structural inputs, never predictions."""
import argparse
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
from pathlib import Path
import sys
import threading
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import torch
from predict_cif import FIELDS, R, inputs, load_checkpoint, parse_structure, pure

ARCHIVE = "ThermoPore-Process-v1.1-weights.tar.gz"
DIGEST = "4c9c83fad0906919d404f439836c022b0155b95c6f324c3e92aa2a5c1d7da7ab"
CIFS = {p.stem:p for p in (ROOT/"examples/hMOF-3001056.cif", ROOT/"examples/YIWNIB_clean.cif",
                             ROOT/"tests/fixtures/hMOF-5032952.cif")}
DOCS = ROOT/"docs"


def number(x, low, high):
    if type(x) not in (int,float) or not low <= x <= high or not math.isfinite(x):
        raise ValueError(f"Expected numeric value in [{low}, {high}]")
    return float(x)


@lru_cache(maxsize=3)
def features(name):
    p = CIFS[name]
    raw = p.read_bytes()
    g = json.loads(p.with_suffix(".geometry.json").read_text())
    if sha256(raw).hexdigest() != g["cif_sha256"]:
        raise RuntimeError("CIF hash mismatch")
    return inputs(parse_structure(raw), [g[k] for k in FIELDS]), g["cif_sha256"]


class Engine:
    def __init__(self, archive):
        if sha256(archive.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Expected original v1.1 archive")
        torch.set_num_threads(2)
        self.model, size, self.sha = load_checkpoint(archive, 97862)
        self.lock = threading.Lock()
        self.health = dict(status="ok", device="cpu", archive_sha256=DIGEST, sha256=self.sha,
                           checkpoint=f"unified_{size}/best.pt", crystals=list(CIFS))

    @torch.inference_mode()
    def predict(self, req):
        if not isinstance(req,dict) or set(req)!={"crystal_id","T_K","pressure_bar"}:
            raise ValueError("Supply crystal_id, T_K and pressure_bar")
        name = req["crystal_id"]
        if not isinstance(name,str) or name not in CIFS:
            raise ValueError("Unknown crystal_id")
        temp = number(req["T_K"],250,400)
        ps = req["pressure_bar"]
        if not isinstance(ps,list) or not 1<=len(ps)<=256:
            raise ValueError("Supply 1–256 pressures")
        ps = [number(p,0,100) for p in ps]
        with self.lock:
            tensors, digest = features(name)
            _, params = self.model(*tensors,details=True)
            a,b,h = (v.double() for v in params)
            p = torch.tensor([0.,*ps],dtype=torch.float64)
            inv = 1/temp-1/298.
            q,heat = pure(a,b,h,p,inv)
            bt = b*torch.exp(h*inv/R)
            slope = ((a*bt)[...,None]/(1+bt[...,None]*p)**2).sum(-2)
            if not (torch.all(q[...,0]==0) and torch.all(slope>0) and torch.all(heat>0)
                    and torch.isfinite(q+heat+slope).all()):
                raise RuntimeError("Thermodynamic check failed")
            return dict(crystal_id=name,cif_sha256=digest,sha256=self.sha,T_K=temp,pressure_bar=ps,
                        q_co2=q[0,0,1:].tolist(),q_n2=q[0,1,1:].tolist(),
                        qst_co2=heat[0,0,1:].tolist(),qst_n2=heat[0,1,1:].tolist(),
                        checks=dict(q_zero=q[0,:,0].tolist(),strictly_increasing=True,
                                    min_dq_dP=float(slope.min())),units=dict(q="mol/kg",qst="kJ/mol"))


class Handler(BaseHTTPRequestHandler):
    def send(self,status,data,kind="application/json"):
        body=data if isinstance(data,bytes) else json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path=urlsplit(self.path).path
        if path=="/health":
            return self.send(200,self.server.engine.health)
        p=(DOCS/("index.html" if path=="/" else path.lstrip("/"))).resolve()
        if DOCS not in p.parents or not p.is_file():
            return self.send(404,{"error":"Unknown resource"})
        content=p.read_bytes()
        if p==DOCS/"index.html":
            content=content.replace(b'data-mode="static"',b'data-mode="live"',1)
        self.send(200,content,mimetypes.guess_type(p)[0] or "application/octet-stream")

    def do_POST(self):
        if self.path!="/predict":
            return self.send(404,{"error":"Unknown route"})
        if self.headers.get_content_type()!="application/json":
            return self.send(415,{"error":"Use application/json"})
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=16384:
                raise ValueError("Invalid body length")
            result=self.server.engine.predict(json.loads(self.rfile.read(n)))
        except (ValueError,RecursionError,OverflowError) as exc:
            return self.send(400,{"error":str(exc)})
        except Exception:
            return self.send(500,{"error":"Inference failed"})
        self.send(200,result)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--weights",type=Path,default=ROOT/ARCHIVE)
    ap.add_argument("--port",type=int,default=8765)
    args=ap.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        server.engine=Engine(args.weights)
        print(f"Open http://127.0.0.1:{server.server_port}/",flush=True)
        server.serve_forever()
