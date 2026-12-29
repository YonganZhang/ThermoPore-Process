"""Hold Table 2 operating points fixed. Test Table 1 pressure constants and bed length."""
from q3bed import B,CASES,run,mp,math,json,write
from pathlib import Path
from harness import emit
def update(d,use_length):
    changes=[]
    def walk(x):
        if isinstance(x,list):
            for v in x:walk(v)
        if isinstance(x,dict):
            if 'Factor' in x and x.get('Use_Step_Time') and 'End_Value' in x:
                dt=x['Step_Time']['Value']
                rate={60:.153,40:.075}[dt]
                f=math.exp(dt*rate)
                x['Factor'].update(Value=f,Expression=str(f));changes.append(rate)
            if use_length and 'Length' in x and isinstance(x['Length'],dict) and abs(x['Length']['Value']-.30391205)<1e-6:
                x['Length'].update(Value=.267,Expression='0.267');changes.append(.267)
            for v in x.values():walk(v)
    walk(d)
    assert sorted(changes)==sorted([.153,.075]+([.267] if use_length else [])),changes
    return d
def case_run(args):
    import skarstrom as sk
    name,use_length=args
    dest=B/('table1_length' if use_length else 'table1_mass')
    dest.mkdir(exist_ok=True)
    orig=Path(sk.__file__).parent/'data/decks'/(name+'.json')
    deck=dest/(name+'.input.json')
    # Cereal JSON must preserve field order.
    deck.write_text(json.dumps(update(json.loads(orig.read_bytes()),use_length)))
    return dict(variant=dest.name,**run(name,deck,dest))
if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as p:
        rows=p.map(case_run,[(c,k) for k in [True,False] for c in CASES[:5]])
    emit(B/'nguyen_sensitivity.csv',rows)
