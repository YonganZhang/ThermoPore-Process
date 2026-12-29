"""Periodic bond graph grouping proxy, invariant to atom order and cell replication."""
import io, os, zipfile, multiprocessing as mp, math, collections
import numpy as np
from scipy.spatial import cKDTree
from ase.io import read
from ase.data import covalent_radii
from inventory import O,sha,write

def atoms(raw):
    from ase.io.cif import parse_cif
    b=next(parse_cif(io.BytesIO(raw)))
    if b._get_spacegroup_number()==1 and len(b._get_sitesym() or [])<=1 and all(float(x)==1 for x in (b._get_fractional_occupancies() or [])):
        a=b.get_unsymmetrized_structure()
        a.pbc=True
    else:
        a=b.get_atoms()
    if not a.pbc.all() or not len(a): raise ValueError('not periodic')
    a.wrap()
    return a

def images(pos,cell,r):
    # For points in the cell, include all images within r of its faces.
    inv=np.linalg.inv(cell)
    f=pos@inv
    eps=r*np.linalg.norm(inv,axis=0)+1.e-7
    lim=np.ceil(eps).astype(int)
    idx=[];xyz=[]
    for u in np.ndindex(*(2*lim+1)):
        s=u-lim
        ids=np.flatnonzero(np.all((f+s>=-eps)&(f+s<=1+eps),axis=1))
        if ids.size:
            idx.append(ids);xyz.append(pos[ids]+s@cell)
    return np.concatenate(idx),np.concatenate(xyz)

def family(a):
    a=a[a.numbers!=1]
    radii=covalent_radii[a.numbers]
    xyz=a.positions
    rc=2.4*max(radii)
    ix,P=images(xyz,a.cell.array,rc)
    mat=cKDTree(xyz).sparse_distance_matrix(cKDTree(P),rc,output_type='coo_matrix')
    i,j,d=mat.row,ix[mat.col],mat.data
    valid=(d>.35)&(d<1.2*(radii[i]+radii[j]))
    nb=[[] for _ in xyz]
    for u,v in zip(i[valid],j[valid]): nb[u].append(v)
    colors=[str(len(n)) for n in nb]
    if max(map(len,nb))==0:raise ValueError('disconnected')
    for _ in range(4):
        colors=[sha((c+':'+','.join(sorted(colors[v] for v in n))).encode())[:20] for c,n in zip(colors,nb)]
    hist=collections.Counter(colors); g=math.gcd(*hist.values())
    return sha(repr(sorted((k,v//g) for k,v in hist.items())).encode())
def init():
    global z
    z=zipfile.ZipFile(O/'core.zip')
def work(n):
    try:return n[:-4],family(atoms(z.read(n))),None
    except Exception as e:return n[:-4],None,repr(e)
if __name__=='__main__':
    names=zipfile.ZipFile(O/'core.zip').namelist()
    with mp.get_context('fork').Pool(16,init) as pool:
        rows=[]
        for i,r in enumerate(pool.imap(work,names,4)):
            if i%1000==0:print('parsed',i)
            rows.append(r)
    print(len(rows),collections.Counter(x[1] for x in rows).most_common(10))
    write(O/'core_wl.json',{n:[f,e] for n,f,e in rows})
