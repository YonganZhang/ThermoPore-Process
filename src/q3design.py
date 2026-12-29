"""Reference-only numerical design exploration. No fitting to measured performance."""
from q3vacuum import change_vacuum,update,run,mp,json,B,Path,emit
def point(params):
    import skarstrom as sk
    name,pi,pl=params
    assert 0<pl<pi<98600
    deck=json.loads((Path(sk.__file__).parent/'data/decks'/(name+'.json')).read_bytes())
    if name.startswith('Nguyen'):update(deck,True)
    change_vacuum(deck,pl)
    counts=[]
    def walk(x):
        if isinstance(x,list):
            for item in x:walk(item)
        if isinstance(x,dict):
            if 'Number_Of_Cycles' in x:x['Number_Of_Cycles']=1500;counts.append('cycles')
            if 'Boundary_Pressure' in x:
                r=x['Boundary_Pressure'].get('ptr_wrapper',{}).get('data',{})
                if r.get('End_Value',{}).get('Value') in [4600.,7200.]:
                    r['End_Value'].update(Value=float(pi),Expression=str(pi));counts.append('pi')
            for item in x.values():walk(item)
    walk(deck);assert sorted(counts)==['cycles','pi']
    dest=B/'design_refined'/f'{pi}_{pl}';dest.mkdir(parents=True,exist_ok=True)
    path=dest/(name+'.input.json');path.write_text(json.dumps(deck))
    d=run(name,path,dest)
    return dict(material=d['material'],parent=name,intermediate_bar=pi/1e5,target_bar=pl/1e5,
        **{k:d[k] for k in ('cycles','physics','css','mass_err_max','energy_err','purity_pct','recovery_pct','work_kWh_t','design_95_90','deck_sha256')})
if __name__=='__main__':
    params=[('Nguyen2023_Exp_VII',4600,x) for x in (2400,2600,1000)]
    params+=[('Perez2019_D1',pi,pl) for pi,pl in [(5000,2000),(5800,2000),(5400,1700),(6500,2400),(7200,1000)]]
    with mp.get_context('fork').Pool(6) as p:rows=p.map(point,params)
    emit(B/'refined_design_only.csv',rows)
