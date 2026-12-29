"""Independent numerical checks on the single-run files. These tests never call a solver."""
import csv
import os
import unittest
from pathlib import Path

ROOT=Path(os.environ['O'])/'blind_audit'

def read(name):
    with (ROOT/(name+'.csv')).open() as f: return list(csv.DictReader(f))

class BlindChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=read('process')
        cls.data={(r['phase'],r['model'],r['id']):r for r in rows}
        assert len(cls.data)==len(rows)==131

    def ref(self,phase):
        return {c:r for (p,m,c),r in self.data.items() if m=='oracle' and p==('cbm' if phase=='cbm' else 'uptake')}

    def test_eligibility(self):
        self.assertEqual(len(self.ref('cbm')),15)
        self.assertEqual(len(self.ref('uptake')),8)
        self.assertEqual(len({r['id'] for r in read('excluded')}),6)
        self.assertTrue(all(r['valid']=='True' for r in self.data.values()))
        self.assertEqual(len(read('scores')),904)
        self.assertEqual(len(read('violations')),98)

    def test_common_maes(self):
        for r in read('process_metrics'):
            p,m,k=r['phase'],r['model'],r['metric']
            if r['sample']=='strict_fit': continue
            errors=[abs(float(self.data[p,m,c][k])-float(ref[k])) for c,ref in self.ref(p).items()
                    if r['sample']=='common' or ref['reference_fallback']=='False']
            self.assertEqual(len(errors),int(r['n']))
            self.assertAlmostEqual(sum(errors)/len(errors),float(r['mae']),places=10)

    def test_selection(self):
        for r in read('ranking'):
            if r['sample']!='common': continue
            p,m,k=r['phase'],r['model'],r['metric']
            ref=self.ref(p)
            def hit(item):
                return float(item['purity'])>=(90 if p=='cbm' else 95) and (r['rule']=='purity90' or float(item['recovery'])>=90)
            hits={c for c,v in ref.items() if hit(v)}
            self.assertEqual(len(hits),int(r['oracle_hits']))
            top=sorted((float(self.data[p,m,c][k]),c) for c in ref if hit(self.data[p,m,c]))[:int(r['k'])]
            self.assertEqual('|'.join(c for _,c in top),r['proposed'])
            picks=[float(ref[c][k]) for _,c in top if c in hits]
            if picks:
                self.assertAlmostEqual(min(picks)-min(float(ref[c][k]) for c in hits),float(r['regret']))
            else:
                self.assertEqual(r['regret'],'')

    def test_c3(self):
        for r in read('henry'):
            self.assertEqual(int(r['profiles']),265)
            if r['model']=='lightgbm_c3': self.assertEqual(r['identity_bad'],'')
            else: self.assertEqual(int(r['identity_bad']),265 if r['model']=='spb_multi_c3' else 0)

if __name__=='__main__': unittest.main()
