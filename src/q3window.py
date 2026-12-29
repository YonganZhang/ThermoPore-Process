"""Extend the common 0.046/0.024 bar design to every member of the 93-material panel."""
from q3screen import W, panel, runmany, json, emit
from q3sweep import check
def pending():
    p=panel()
    screened=json.loads((W/'shortlist.json').read_bytes())['ids']['coal']
    assert len(screened)==5
    label='coal_15_4600_2400'
    for c in sorted(p):
        if c in screened or p[c]['task']!='coal':continue
        if (W/label/(c+'.json')).exists():
            check(W/label,c)
        else:yield c,p[c],.15,100000,4600,2400,label
if __name__=='__main__':
    tasks=list(pending())
    if tasks:runmany(tasks,7,'extended')
    assert not list(pending())
