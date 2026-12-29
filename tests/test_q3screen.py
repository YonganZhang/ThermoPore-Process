"""Offline checks with nonblind screen inputs only."""
import math,json,unittest
import numpy as np
from q3screen import W,panel,make,ptr,val,R
from q3sweep import check
from q3tea import capital,design,economic
from q3c3 import model
from q3disconnect import stats
from harness import read
class Screening(unittest.TestCase):
    def test_panel(self):
        p=panel()
        self.assertEqual(len(p),117)
        self.assertEqual(sum(x['task']=='coal' for x in p.values()),93)
        rows=read(W/'panel.csv')
        self.assertTrue(all(float(x['TSD_C'])>=300 for x in rows if x['task']=='cbm'))
        for tag,n in [('q2.5',20),('q0.1',20),('WC0.1-0.01',30),('APS',20),('static10bar',20)]:
            self.assertEqual(sum(tag in r['tags'] for r in p.values()),n)
    def test_equilibrium_and_boundary(self):
        p=panel()
        for c,y,ph,pi,pl in [('XILLEL_clean',.5,1e6,2e5,1e5),('hMOF-5032614',.04,1e5,8e3,5e3)]:
            x=p[c]
            d=make(c,x,y,ph,pi,pl)['value0']
            self.assertEqual(d['Bed']['Layers']['Layers'][0]['Domain']['Number_Of_Cells'],40)
            src=d['Adsorbent_Directory']['Adsorbents'][0]['value']['Adsorption_Source']
            pars=ptr(src['Isotherms'][0]['value'])['Isotherm_Params']
            for idx,rec in enumerate(pars):
                for i in (1,2):
                    v=rec['value']
                    b=val(v,f'IP_b{i}')*math.exp(val(v,f'IP_q{i}')/R/298)*1e5/(R*298)
                    self.assertTrue(math.isclose(b,x['sites'][1+idx][i-1]))
            for k,side,end in [(2,'Top',pi),(3,'Bottom',pl),(4,'Top',ph)]:
                stream=ptr(d['Cycle']['Step_List'][k][side+'_Boundary_Condition'])
                self.assertEqual(val(ptr(stream['Boundary_Pressure']),'End_Value'),end)
    def test_energy(self):
        for base,c in [('coal','13X'),('coal','CALF-20'),('coal','hMOF-5032614'),('cbm','XILLEL_clean')]:
            a=check(W/base,c)
            self.assertTrue(a['valid'])
            denom=a['evac_target_mol']*(.04401/1000 if base=='coal' else R*273.15/101325)
            self.assertAlmostEqual(a['power_J']/3.6e6/denom,a['kWh_t_CO2'] or a['kWh_Nm3_CH4'])
    def test_sites(self):
        # Nonunique interpolation must preserve the tabulated mixture and K ratio.
        for b in [.1,.3]:
            (m,k8,k6),d=model([.2,.8,1.4166667,0,np.nan,np.nan,1.6],b,25)
            self.assertAlmostEqual(np.dot(m,k8)/np.dot(m,k6),1.6)
            self.assertAlmostEqual(.15*np.dot(m,k8)+.85*np.dot(m,k6),25)
    def test_cost(self):
        self.assertEqual(capital(10,(1,2,1)),1e4)
        for c in ['CALF-20','13X']:
            r=design(c)
            a,b,e=[economic(r,v) for v in [0,10,20]]
            self.assertTrue(a['size_in_range'])
            self.assertEqual(a['inventory_USD_t'],0)
            self.assertAlmostEqual(b['inventory_USD_t']*2,e['inventory_USD_t'])
            self.assertAlmostEqual(a['bed_m3']*r['productivity_t_m3_d']*365*.913,a['captured_t_y'])
            self.assertAlmostEqual(a['nonpower_USD_t'],a['annualized_capital_USD_t']+a['fixed_USD_t'])
    def test_rank(self):
        r=stats([dict(id=i,x=i,y=-i) for i in range(21)],'x','y')
        self.assertEqual(r['discordant'],210)
        self.assertEqual(r['top10_overlap'],0)
        self.assertAlmostEqual(r['spearman'],-1.)
if __name__=='__main__':unittest.main()
