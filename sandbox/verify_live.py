"""Start a disposable local server and record real curl transactions."""
from pathlib import Path
import subprocess as sp
import json,sys
ROOT=Path(__file__).resolve().parents[1]
server=sp.Popen([sys.executable,"-u",str(ROOT/"sandbox/server.py"),"--port","0","--weights",sys.argv[1]],stdout=sp.PIPE,text=True)
try:
    url=server.stdout.readline().strip().split()[-1]
    def curl(path,payload=None):
        cmd=["curl","--noproxy","*","--max-time","90","-fsS",url+path]
        if payload:cmd+=["-H","Content-Type: application/json","--data",json.dumps(payload)]
        return json.loads(sp.check_output(cmd))
    health=curl("health")
    requests=[]
    for name in health["crystals"]:
        for t in (298,308,318):
            req=dict(crystal_id=name,T_K=t,pressure_bar=[0,.01,.05,.1,.25,.5,.75,1,1.5,2,2.5])
            response=curl("predict",req)
            assert response["sha256"]==health["sha256"] and response["checks"]["min_dq_dP"]>0
            for k in ("q_co2","q_n2"):
                q=response[k]
                assert q[0]==0 and all(a<b for a,b in zip(q,q[1:]))
            requests.append(dict(request=req,response=response))
    delta={k:requests[1]["response"][k][-1]-requests[0]["response"][k][-1]
           for k in ["q_co2","q_n2","qst_co2","qst_n2"]}
    assert delta["q_co2"]<0 and delta["q_n2"]<0
    assert len({r["response"]["q_co2"][-1] for r in requests})==9
    receipt=dict(health=health,sha256=health["sha256"],transactions=requests,
                 perturbation=dict(crystal_id=health["crystals"][0],T_K=[298,308],pressure_bar=2.5,delta=delta))
    (ROOT/"sandbox/curl_verification_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(health,delta)
finally:
    server.terminate()
    server.wait(timeout=10)
