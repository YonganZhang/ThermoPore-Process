"""Validate raw single-seed Phys exports for both process tasks."""
import json
from process_bed import A, Q, read, sha
from process_regret import CBM, COAL

def export(folder,task,folds):
    assert sha(folder/'metadata.json')=='75fae9d77e07ebb4436e808bebb91050c70754e04177ea455173e3ed398b62cc'
    info=json.loads((folder/'metadata.json').read_bytes())
    assert info['members']['phys_seed1']==[1]
    stem,keys=('core_ch4n2',CBM) if task=='cbm' else ('hmof_co2_n2',COAL)
    path=folder/(stem+'_phys_seed1.csv')
    assert sha(path)==info['files'][path.name]['sha256']
    assert sha(A/'splits.csv')=='3b7152b3fdf3699bd926a161ff6d9cb312c8cd56cc4b03018cd2d0ac128c79f2'
    groups={r['id']:r['group'] for r in read(A/'splits.csv') if r['id'] in folds and r['role']=='dev'}
    assert groups.keys()==folds.keys()
    vals={}
    for r in read(path):
        c=r['sample_id']
        assert c not in vals and groups[c]==r['family']
        if task=='cbm': assert int(r['fold'])==folds[c]
        vals[c]=[float(r[k]) for k in keys]
    assert vals.keys()==folds.keys()
    assert len(set(groups.values()))==info['files'][path.name]['unique_families']
    return vals,[folder/'metadata.json',path]

def phys(panel,folder):
    return export(folder,'cbm',panel['folds'])

def heldout():
    assert sha(Q/'cohort.json')=='7beef3c089fd81c37a1be2fed620b29de53a2db3446a2f1853a1230ab2828086'
    cohort=json.loads((Q/'cohort.json').read_bytes())
    groups={r['id']:r['group'] for r in read(A/'splits.csv') if r['role']=='dev'}
    test={c:0 for c in cohort['test']}
    assert not {groups[c] for c in test}&{groups[c] for c in cohort['independent']+cohort['val']}
    return export(Q.parent/'stage3_q3_arch/export_for_process','coal',test)
