"""Standard library only. Replay archived CPU predictions without loading PyTorch."""
from pathlib import Path
import json
import sys

data=json.loads((Path(__file__).resolve().parents[1]/"docs/data/portal_data.json").read_text())
if __name__=="__main__":
    name=sys.argv[1] if len(sys.argv)>1 else "hMOF-3001056"
    cases=[r for r in data["curves"] if r["crystal_id"]==name]
    if not cases:
        raise SystemExit("Choose hMOF-3001056, hMOF-5032952 or YIWNIB_clean")
    print(name, "archived TP-98k, 2.5 bar, q in mol/kg")
    for case in cases:
        for key in ("q_co2","q_n2"):
            q=case[key]
            assert q[0]==0 and all(a<b for a,b in zip(q,q[1:]))
        print(case["T_K"], "K", "CO2",round(case["q_co2"][-1],5),"N2",round(case["q_n2"][-1],5))
