import unittest
import numpy as np
from unified_metrics import original_panel, paired, thermal_control, path_for
from unified_replay import MODELS, OLD, ROOT, SPB, prop_for
from coal_replay import make_deck
from process_bed import ptr

class UnifiedTests(unittest.TestCase):
    def test_lock(self):
        common,clean=original_panel()
        self.assertTrue(clean<common)
        self.assertEqual((len(common),len(clean)),(198,142))
        self.assertNotIn('hMOF-5546',common)
        self.assertNotIn('hMOF-7001310',common)

    def test_paths(self):
        for phase in ('uptake','predicted_heat'):
            self.assertTrue(path_for(phase,'oracle','a').is_relative_to(OLD))
            self.assertTrue(path_for(phase,MODELS[0],'a').is_relative_to(ROOT/phase))
        self.assertTrue(path_for('uptake',SPB,'a').is_relative_to(OLD))
        self.assertTrue(path_for('predicted_heat',SPB,'a').is_relative_to(ROOT))

    def test_heat(self):
        p=dict(heat=[21.,10.],predicted_heat={SPB:[22.,12.]},rho=500.)
        self.assertEqual(prop_for(p,'oracle','predicted_heat')['heat'],[21.,10.])
        self.assertEqual(prop_for(p,SPB,'uptake')['heat'],[21.,10.])
        self.assertEqual(prop_for(p,SPB,'predicted_heat')['heat'],[22.,12.])
        controls=[]
        for phase in ('uptake','predicted_heat'):
            prop=prop_for(p,SPB,phase)
            doc=make_deck('hMOF-1003729',prop,[[2,3],[1,4],[.1,.2]])['value0']
            src=doc['Adsorbent_Directory']['Adsorbents'][0]['value']['Adsorption_Source']
            for z in ptr(src['Isotherms'][0]['value'])['Isotherm_Params']:
                for j in (1,2):
                    for k in ('m','b'): z['value'].pop('IP_'+k+str(j))
            controls.append(thermal_control(doc,prop))
        self.assertEqual(*controls)

    def test_bootstrap(self):
        p={c:dict(family='B' if c=='c' else 'A') for c in 'abc'}
        r=paired(list(p),p,np.array([2,2,-1]))
        self.assertEqual(r['delta'],1)
        self.assertEqual(r['family_equal_delta'],.5)
        self.assertEqual((r['leave_one_min'],r['leave_one_max']),(-1,2))

if __name__=='__main__': unittest.main()
