"""Exercise real OOF input through CSS and a held-out hMOF through CSS and TEA."""
from process_regret import *
from process_bed import run
if __name__=='__main__':
    out={}
    for task,ids in [('cbm',['DIWNAA_clean']),('coal',['hMOF-5014057'])]:
        expected=inputs(task,ids)
        properties_by_id=properties(task,expected)
        c=ids[0]
        q,h,rho=properties_by_id[c]
        if task=='cbm':
            paths=sorted((Q/'runs/ch4n2').glob('*/lightgbm/pred.csv'))
            values,kind=load_predictions(paths,CBM,expected,1)
            q=values[c]
        else:
            kind='reference'
            assert math.isclose(rho,PANEL[c]['rho'])
        x=spec(c,task,q,h,rho,40)
        row=run(x)
        out[task]=dict(kind=kind,results=score([row],task))
        save(O/'replay_smoke.json',out)
