"""Reference materials only. Design sensitivity outputs cannot open the calibration gate."""
from q3bed import run,mp,json,B
from q3nguyen import update
from pathlib import Path
from harness import emit
def change_vacuum(deck,pa):
    old=[]
    def walk(x):
        if isinstance(x,list):
            for item in x:walk(item)
        if isinstance(x,dict):
            if 'Boundary_Pressure' in x:
                r=x['Boundary_Pressure'].get('ptr_wrapper',{}).get('data',{})
                if 'End_Value' in r:
                    if 'Ramp_Time' in r:
                        r['Start_Value'].update(Value=float(pa),Expression=str(pa))
                    elif r['End_Value']['Value'] in (3000.,3100.):
                        old.append(r['End_Value']['Value'])
                        r['End_Value'].update(Value=float(pa),Expression=str(pa))
            for v in x.values():walk(v)
    walk(deck);assert len(old)==1
    return deck
def reference_sweep(args):
    import skarstrom as sk
    name,pa=args
    path=Path(sk.__file__).parent/'data/decks'/(name+'.json')
    deck=json.loads(path.read_bytes())
    if name.startswith('Nguyen'):update(deck,True)
    dest=B/'design_only'/str(pa);dest.mkdir(parents=True,exist_ok=True)
    p=dest/(name+'.input.json');p.write_text(json.dumps(change_vacuum(deck,pa)))
    d=run(name,p,dest)
    return dict(material=d['material'],parent=name,target_bar=pa/1e5,
        **{k:d[k] for k in ('cycles','physics','css','mass_err_max','energy_err','purity_pct','recovery_pct','work_kWh_t','design_95_90','deck_sha256')})
if __name__=='__main__':
    # Strict P_low < P_intermediate. Values over P_intermediate require a redesigned cycle.
    pairs=[(name,p) for p in [1000,2000,4000,5000] for name in ('Nguyen2023_Exp_VII','Perez2019_D1') if p< (4600 if name.startswith('Nguyen') else 7200)]
    with mp.get_context('fork').Pool(3) as pool:rows=pool.map(reference_sweep,pairs)
    emit(B/'vacuum_design_only.csv',rows)
