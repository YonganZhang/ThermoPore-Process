"""Secondary unit-cost scenarios, kept separate from all simulator output."""
import math,json
from q3screen import W,template,sha,val,emit,write
from q3sweep import check
from harness import read
LABEL='parametric literature estimate'
OPT='design-optimized simulations on calibrated solver'
PRICES=(0,1,5,10,20,30,50,100)
POWER=(.04,.06,.08,.10,.12)
CARBON=(30,60,90,120)
ASSUMPTIONS=dict(
    label=LABEL,version=1,
    sources={
        'S':'https://doi.org/10.1016/j.seppur.2020.117832 (Subraveti et al., Table 3 and section 3.3.2, finance, labor, replacement)',
        'S_text':'https://sintef.brage.unit.no/sintef-xmlui/bitstream/11250/2763807/2/Subraveti2020tea_akseptert.pdf',
        '2019':'https://doi.org/10.1021/acs.iecr.9b04173 (optimization context only, no cost coefficients attributed)',
        'T':'https://orbi.umons.ac.be/bitstream/20.500.12907/49166/1/Manuscript_Preprint.pdf#page=13 (Turton bare-module correlations)',
        'index':'https://researchspace.ukzn.ac.za/server/api/core/bitstreams/a63272c2-1023-420c-99ab-5caebd0f9f23/content#page=99 (2001/2022 CEPCI)',
        'C3':'https://doi.org/10.1002/anie.202218590 (industrial separation duty only, 7-13.5 GJ/t, unmatched product quality and energy grade)',
        'CH4':'https://doi.org/10.1021/acsami.3c13533 (composition scenario, dataset identity unverified)'},
    scope='2022 USD scenario, capture section only. No plant quote, detailed vacuum design, pressure-vessel rating, drying, cooling, pretreatment, CO2 recompression, transport, storage, tax model or scale-dependent heat transfer. Infeasible rows retained only as diagnostics. Feed fraction varied at fixed gross CO2 throughput. Original 13X and CALF-20 cycle/geometry differ.',
    primary='CSS cell count 40. Product is heavy evacuation gas. moles n integrated on outlet. Productivity t/m3/d = n MW_kg/mol 86.4 / (cycle_s bed_m3), mol/kg/h = n 3600/(cycle_s bed_kg). W=integral positive molar flow R T gamma/(gamma-1) [max(1,ratio)^((gamma-1)/gamma)-1]/0.72 dt. CO2 and C3 gamma 1.4 engineering proxy, feed ratio p/1bar and effluent 1bar/p, no expansion credit. CH4 all feed 1 to 10 bar gamma 1.35, T=298 K. Nm3 of pure methane equivalent at 273.15 K, 101325 Pa. Electricity OPEX = specific kWh times power price.',
    geometry='600 MW x 0.8 t/MWh assumed gross emissions x recovery gives captured tph. A=8760 x 0.913 x tph. V=24 x tph/productivity. M=V x bed_kg/bed_m3. P=work_kWh/t x tph. Even number of columns 2ceil(V/200), equal volume. Power modules ceil(P/2500) equal load. Cycle time includes idle phases.',
    turton='T: log10 purchase(2001 USD) = k1+k2 log10 size+k3(log10 size)^2. Sum qty x purchase x FBM. Vessels m3 [3.4974,0.4485,0.1074], FBM=2.25+1.82 with FM=FP=1 assumed. Centrifugal compressor kW [2.2897,1.3604,-0.1027], FBM=2.7 as vacuum-cost proxy, using electrical kW as rated power. Out-of-range sizes flagged. FCI=1.18 (module factor) x sum x 726.5/397.',
    finance='S: r=.08, years=25. CRF=r/(1-(1+r)^-25). Annualized capital=FCI*(.4*1.08^3+.3*1.08^2+.3*1.08)*CRF. Fixed annual=.025 FCI maintenance+.02 FCI insurance+L+.30(L+.40*.025 FCI). L=5*60000 USD/yr assumed nominal US salary adapted from euro example. Inventory annual equivalent=M*price*CRF*sum(1.08^-k for k=0,5,10,15,20).',
    cost='Cost per captured t=(annualized capital+fixed annual+inventory annual equivalent)/A+work*electricity. Conditional carbon margin per t=carbon*(1-work*0.0008)-cost. Assumes 0.8 kg/kWh incremental electricity only, no credits for failed targets. No lifecycle claim.',
    sorbent_USD_kg=PRICES,price_basis='Dispatch literal 0/0/0 per kg collapsed to one zero case, additional nonzero scenario grid chosen for sensitivity only.',
    power_USD_kWh=POWER,carbon_USD_t=CARBON)
def capital(size,coeff):
    a,b,c=coeff;x=math.log10(size)
    return 10**(a+b*x+c*x*x)
def economic(r,price):
    work=r['kWh_t_CO2']
    tph=480*r['recovery_pct']/100
    annual=8760*.913*tph
    volume=24*tph/r['productivity_t_m3_d']
    mass=volume*r['bed_kg']/r['bed_m3']
    power=work*tph
    nv=2*math.ceil(volume/200);nc=math.ceil(power/2500)
    v,p=volume/nv,power/nc
    vc=nv*capital(v,(3.4974,.4485,.1074))*4.07
    pc=nc*capital(p,(2.2897,1.3604,-.1027))*2.7
    fci=1.18*(vc+pc)*726.5/397
    crf=.08/(1-1.08**-25)
    cap=fci*(.4*1.08**3+.3*1.08**2+.3*1.08)*crf
    fixed=.045*fci+300000+.30*(300000+.01*fci)
    ads=mass*price*crf*sum(1.08**-k for k in range(0,25,5))
    return dict(label=LABEL,id=r['id'],basis=r['basis'],meets_target=r['meets_target'],size_in_range=.3<=v<=520 and 450<=p<=3000,
        sorbent_USD_kg=price,captured_t_y=annual,bed_m3=volume,sorbent_kg=mass,electric_kW=power,vessel_n=nv,module_n=nc,
        vessel_unit_m3=v,module_unit_kW=p,FCI_USD=fci,annualized_capital_USD_t=cap/annual,fixed_USD_t=fixed/annual,
        inventory_USD_t=ads/annual,nonpower_USD_t=(cap+fixed+ads)/annual,kWh_t=work)
def design(cid):
    path=template(cid)
    data=json.loads(path.read_bytes())['value0']
    doc=json.loads(path.with_name(path.name.replace('.input','')).read_bytes())
    r=doc['result']
    assert sha(path.read_bytes())==r['deck_sha256'] and r['design_95_90'] and r['physics']
    layer=data['Bed']['Layers']['Layers'][0]
    V=math.pi/4*val(data['Bed']['Shape']['data'],'Diameter')**2*val(layer['Domain'],'Length')
    m=V*(1-val(layer,'Bed_Void_Fraction'))*val(data['Adsorbent_Directory']['Adsorbents'][0]['value'],'Density')
    dt=sum(val(s,'Step_Time') for s in data['Cycle']['Step_List'])
    n=doc['evac_mol']
    assert math.isclose(sum(x['J'] for x in doc['streams'].values())/(n*.04401*3600),r['work_kWh_t'],rel_tol=.001)
    return dict(id=cid,basis=OPT,meets_target=True,cells=40,T_K=val(data['Initial_Conditions'],'Initial_Temperature'),
        purity_pct=r['purity_pct'],recovery_pct=r['recovery_pct'],kWh_t_CO2=r['work_kWh_t'],productivity_t_m3_d=n*.04401*86.4/(dt*V),
        productivity_mol_kg_h=n*3600/(dt*m),bed_m3=V,bed_kg=m,cycle_s=dt,deck_sha=r['deck_sha256'])
def main():
    designs=[design(c) for c in ['CALF-20','13X']]
    from q3winners import cases
    rows=[check(W/a['basis'],a['id']) for a in cases()]
    assert len(rows)==len({(r['basis'],r['id']) for r in rows})>=329
    rows=[r for r in rows if r['valid'] and r['component']=='CarbonDioxide']+designs
    write(W/'tea_assumptions.json',ASSUMPTIONS)
    emit(W/'reference_designs.csv',designs)
    caps=[];cost=[]
    for r in rows:
        for price in PRICES:
            a=economic(r,price);caps.append(a)
            for power in POWER:
                o=power*a['kWh_t'];total=o+a['nonpower_USD_t']
                v=dict(label=LABEL,id=r['id'],basis=r['basis'],meets_target=r['meets_target'],size_in_range=a['size_in_range'],sorbent_USD_kg=price,
                    power_USD_kWh=power,electricity_USD_t=o,total_USD_t=total)
                for carbon in CARBON:
                    v[f'conditional_margin_at_{carbon}_USD_t']=carbon*(1-.0008*a['kWh_t'])-total if r['meets_target'] and a['size_in_range'] else None
                cost.append(v)
    emit(W/'tea_capital.csv',caps);emit(W/'tea_sensitivity.csv',cost)
    print('verified',len(rows),len(caps),len(cost))
if __name__=='__main__':main()
