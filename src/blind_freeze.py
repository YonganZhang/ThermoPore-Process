"""Create the single-use source/checkpoint inventory without importing any label loader."""
import hashlib,os,json,subprocess,datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
B,O,Q,A,D,R=[Path(os.environ[k]) for k in ('B','O','Q','ARCH','D','R')]
H=B/'blind_277'
X=B/'cross_family'
LOCK=O/'locked_blind_families.json'
PRE=H/'frozen.sha256'
EXPECTED='6bea143a46b11a12216409eacf12e8146da2738044cd7e6bd01d38d024c6ad9b'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def jsonfile(p):return json.loads(p.read_bytes())
def create(p,v):
    with p.open('x') as f:json.dump(v,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
def sums(p,files):
    with ThreadPoolExecutor(6) as ex:
        files=sorted(set(files))
        hashes=list(ex.map(digest,files))
    with p.open('x') as f:
        for a,b in zip(hashes,files,strict=True):f.write(f'{a}  {b}\n')
def verify(p):
    h0=jsonfile(H/'freeze.json')['manifest']
    assert digest(PRE)==h0 and digest(LOCK)==EXPECTED
    d={Path(s):h for h,s in (r.split('  ',1) for r in PRE.read_text().splitlines())}
    assert digest(p)==d[p],p
    return d[p]
def models():
    files=subprocess.check_output(['rg','--files','--hidden','--no-ignore',str(A),str(O),str(Q),'-g','*.pt','-g','*.pth','-g','*.ckpt','-g','*.safetensors','-g','tree*.txt','-g','!**/cache/**','-g','!**/grid/**','-g','!**/graphs/**','-g','!**/tmp/**'],text=True).splitlines()
    return set(map(Path,files))|{D/'tensors.pt',D/'spbnet.ckpt'}
if __name__=='__main__':
    assert not PRE.exists() and digest(LOCK)==EXPECTED
    git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    assert git.startswith('6095d55') and not subprocess.check_output(['git','diff','HEAD','--name-only'])
    m=models()
    sources=[*Path('src').absolute().glob('*.py'),*Path('src').absolute().glob('*.cu'),*Path('configs').absolute().glob('*.json'),R/'tools/prep_extra_dataset.py',Q/'cohort.json',Q/'folds.json',A/'coal_4996/split.json',A/'unified/part3_verified.json',O/'splits.csv',O/'benchmark_ids.json',O/'hmof_ids.json',O/'core_wl.json',O/'lock.sha256',LOCK]
    print('Hashing',len(m),'checkpoints',sum(p.stat().st_size for p in m))
    sums(PRE,[*m,*sources])
    assert m==models() and digest(LOCK)==EXPECTED
    record={'timestamp':now(),'manifest':digest(PRE),'lock':EXPECTED,'commit':git,'checkpoints':len(m),'sources':len(sources)}
    create(H/'freeze.json',record)
    print(record)
