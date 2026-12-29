"""Finite non-isothermal design search with pressures in Pa and times in seconds."""
import argparse
from process_bed import batch, S, read
CBM=['XILLEL_clean','PIDMEV01_clean','DIWNAA_clean','TAKTIL_clean','IXURID_clean']
COAL=['13X','CALF-20','hMOF-5032614','hMOF-5011933','hMOF-5017303','hMOF-7003278','hMOF-7003364','hMOF-1003126']
def refine():
    for a,b,e,i,l in [(150,40,90,240000,10000),(160,40,100,260000,10000),(150,35,110,270000,15000),(170,35,95,220000,10000),(145,30,125,215000,10000),(165,40,95,285000,10000)]:
        for c in CBM: yield ['refine',c,a,b,e,i,l,16]
    for a,b,e,i,l,f in [(144.5,21,167,4600,2400,1),(180,21,170,4500,2200,1),(215,24,210,4500,2100,1),(150,25,140,4800,2100,1),(130,20,180,5200,2350,1),(190,25,160,5000,2350,.8),(255,30,200,5000,2350,.7),(220,30,210,4600,2000,1.2)]:
        yield ['refine','13X',a,b,e,i,l,16,None,f]
    for a,b,e,i,l,f in [(320,40,90,6400,2700,1),(370,40,100,7000,2600,1),(470,45,120,7600,2500,1),(500,40,120,8000,2000,1),(220,40,90,7000,2500,2),(270,40,100,8000,2200,2),(140,45,100,7400,2250,3.42),(350,45,110,7000,1800,2),(160,40,115,8000,1900,3.42),(280,45,85,5200,1950,1)]:
        for c in COAL[1:]+['hMOF-5032952']:
            yield ['refine',c,a,b,e,i,l,16,None,f]
    for r in read(S/'panel.csv'):
        if 'Qst' in r['selection']:
            for a,b,e,i,l in [(200,60,60,5300,2650),(350,40,100,7000,2400)]:
                yield ['strata',r['id'],a,b,e,i,l,16]

def methane_mesh():
    for m in (40,80):
        for c in CBM:
            yield ['cbm_mesh',c,150,40,90,240000,10000,m]

def advanced():
    # Overlapping inlet flux ranges. 13X has velocity feed, others use molar feed.
    for a,b,e,i,l,f in [(180,25,170,6400,1900,1),(185,26,200,6800,2150,1.4),
                         (155,25,195,7000,1800,1.65),(220,28,225,8000,1800,1.8),
                         (215,26,210,8500,1550,2.1),(150,24,185,6200,2100,1.3)]:
        yield ['advanced','13X',a,b,e,i,l,16,None,f]
    for a,b,e,i,l,f in [(180,40,110,10500,2200,3.42),(210,40,120,11000,1900,3.42),
                         (240,40,120,12500,1700,3.42),(160,40,130,11000,1850,5),
                         (180,40,130,13500,1650,5),(210,40,140,15500,1450,5),
                         (140,40,130,12500,1700,6.5),(145,40,110,9800,2050,4),
                         (165,40,125,9200,2000,3.42),(180,40,110,9000,2100,3.42)]:
        for c in ['CALF-20','hMOF-5032614','hMOF-5017303','hMOF-5032952','hMOF-7003278','hMOF-1003126']:
            yield ['advanced',c,a,b,e,i,l,16,None,f]
    for i,l in [(9000,2500),(11000,2700),(14000,2700),(15500,3000)]:
        for c in ['hMOF-5047568','hMOF-6641','CALF-20','hMOF-5032614']:
            yield ['advanced',c,245,45,100,i,l,16,None,1]

def finalists():
    # Grid over the recovery constraint for 13X, including faster feed and deeper vacuum.
    for a,b,e,i,l,f in [(190,26,230,9000,1500,2.1),(170,27,250,9300,1550,2.3),
                         (170,27,250,12000,1450,3),(190,27,250,11000,1400,2.6),
                         (170,27,250,10500,1600,2.6),(165,27,230,8800,1650,2.1),
                         (155,28,240,10000,1500,2.1),(175,27,240,12000,1350,3.5)]:
        yield ['fine13','13X',a,b,e,i,l,16,None,f]
    for m in [40,80]:
        for c in ['CALF-20','hMOF-5032952','hMOF-5032614','hMOF-1003126','hMOF-5017303']:
            yield ['coal_mesh',c,180,40,130,13500,1650,m,None,5]
        for c in ['CALF-20','hMOF-5032952','hMOF-5032614']:
            yield ['coal_mesh',c,210,40,120,11000,1900,m,None,3.42]
    for a,b,e,i,l,f in [(165,40,135,13500,1700,5.5),(180,40,130,14500,1700,5.5),(200,40,140,16500,1450,6.5),
                        (140,40,130,14500,1550,7),(140,40,130,16500,1500,7),(150,40,130,15500,1650,7)]:
        for c in ['CALF-20','hMOF-5032952','hMOF-5032614']:
            yield ['more',c,a,b,e,i,l,16,None,f]

def mesh13():
    # Include the fastest feasible 13X point plus near-feasible lower-work neighbours.
    for m in [80,40]:
        for a,b,e,i,l,f in [(190,27,250,11000,1400,2.6),(170,27,250,12000,1450,3),
                            (170,27,250,13000,1400,3),(155,27,255,15000,1400,3.5)]:
            yield ['coal_mesh','13X',a,b,e,i,l,m,None,f]
    for a,b,e,i,l,f in [(125,40,135,16500,1550,9),(115,40,130,16500,1550,9),
                         (110,40,150,20000,1400,11),(105,40,135,18000,1550,10),
                         (100,40,140,15500,1600,10),(120,40,150,20000,1350,12)]:
        for c in ['hMOF-5032952','CALF-20','hMOF-5032614']:
            yield ['flux',c,a,b,e,i,l,16,None,f]

def stress():
    from process_bed import PANEL
    for m in [40,80]:
        for c,a,b,e,i,l,f in [('13X',150,27,265,15500,1300,3.5),
                              ('CALF-20',115,40,130,16500,1550,9),
                              ('hMOF-5032952',115,40,130,16500,1550,9),
                              ('hMOF-5032614',115,40,130,16500,1550,9),
                              ('CALF-20',150,40,130,15500,1450,7),
                              ('hMOF-5032952',150,40,130,15500,1450,7)]:
            yield ['coal_mesh',c,a,b,e,i,l,m,None,f]
    for c in ['hMOF-5032952','hMOF-5032614']:
        p=PANEL[c]
        for h in [15,20,22.5,25,30,35,40,45,50,55]:
            yield ['heat',c,180,40,130,13500,1650,40,None,5,dict(heat=[h,p['heat'][1]],sites=p['sites'])]
    for c in ['XILLEL_clean','IXURID_clean','DIWNAA_clean']:
        for h in [15,21]:
            yield ['ch4heat',c,150,40,90,240000,10000,40,None,1,dict(heat=[h,12],sites=PANEL[c]['sites'])]

def methane_margin():
    from process_bed import PANEL
    for a,b,e,i in [(130,35,115,215000),(135,35,115,210000),(125,35,120,190000),
                    (130,40,110,260000),(125,40,110,250000),(140,40,110,215000)]:
        for c in ['XILLEL_clean','IXURID_clean','PIDMEV01_clean']:
            for h in (21,18,15):
                yield ['margin',c,a,b,e,i,10000,16,None,1,dict(heat=[h,12],sites=PANEL[c]['sites'])]

def methane_check():
    from process_bed import PANEL
    for m in (80,40):
        for h in [18,21,15]:
            for c in ['XILLEL_clean','IXURID_clean']:
                yield ['checkgas',c,125,35,120,190000,10000,m,None,1,dict(heat=[h,12],sites=PANEL[c]['sites'])]
    for c in ['DIWNAA_clean','PIDMEV01_clean']:
        for m in (80,40):
            yield ['checkgas',c,125,35,120,190000,10000,m,None,1,dict(heat=[18,12],sites=PANEL[c]['sites'])]


def heat_boundary():
    from process_bed import PANEL
    for m in [80,40]:
        for c,values in [('hMOF-5032952',[27,27.5,28]),('hMOF-5032614',[38,38.5,39])]:
            p=PANEL[c]
            for h in values:
                yield ['heat_boundary',c,180,40,130,13500,1650,m,None,5,dict(heat=[h,p['heat'][1]],sites=p['sites'])]

if __name__=='__main__':
    plans=[refine,advanced,finalists,mesh13,stress,methane_mesh,methane_margin,methane_check,heat_boundary]
    names={f.__name__:f for f in plans}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['all',*names])
    parser.add_argument('--workers',type=int,choices=range(1,11),default=8)
    args=parser.parse_args()
    for stage in plans if args.stage=='all' else [names[args.stage]]:
        results=batch(list(stage()),args.workers)
        if any('error' in r for r in results):raise RuntimeError(stage.__name__)
