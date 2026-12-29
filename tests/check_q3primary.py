"""Freeze an independently readable interim bundle while endpoint sweeps run."""
from q3screen import W,emit,write,sha,panel
from q3sweep import check
from q3tea import design,economic,ASSUMPTIONS,PRICES
from q3disconnect import audit
from check_q3screen import storage
from q3scenario import equilibrium_audit
from harness import read
import json
def main():
    p=panel()
    baseline=[check(W/x['basis'],x['id']) for x in read(W/'baseline.csv')]
    assert len(baseline)==119 and all(x['valid'] for x in baseline)
    refs=[design(c) for c in ('CALF-20','13X')]
    report={k:audit(k,p) for k in ('coal','cbm')}
    report['hydrogen']=storage()
    report['C3_inversion']=json.loads((W/'cracker/audit.json').read_bytes())['counts']
    report['scope']='Interim. One base pressure per task. Excludes sweeps, rankings among failed cases are compliance only.'
    equilibrium_audit()
    write(W/'primary.json',report)
    emit(W/'reference_designs.csv',refs)
    write(W/'tea_assumptions.json',ASSUMPTIONS)
    emit(W/'primary_cost.csv',[economic(x,price) for x in baseline+refs if x.get('component','CarbonDioxide')=='CarbonDioxide' for price in PRICES])
    paths=[W/x for x in ('primary.json','panel.csv','panel.json','authorization.json','coal.csv','cbm.csv','baseline.csv','rank_coal.csv','rank_cbm.csv','heat_coal.csv','reference_designs.csv','tea_assumptions.json','primary_cost.csv','cracker/audit.json','cracker/inversion.csv','cracker_flow8/scenario.csv','scenario_assumptions.json','feed_closure.csv')]
    paths.extend((W/'hydrogen').iterdir())
    for r in baseline:
        paths.extend(W/r['basis']/(r['id']+k) for k in ('.input.json','.json'))
    (W/'primary.sha256').write_text(''.join(f'{sha(x.read_bytes())}  {x}\n' for x in sorted(paths)))
    print('verified',len(paths))
if __name__=='__main__':main()
