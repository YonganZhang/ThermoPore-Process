"""Periodic Voronoi void landmarks with straight-window approximation.
Aperture by 11-point quadrature, volume by 12^3 cell quadrature, not Zeo++.
"""
from families import atoms,images
from inventory import O,D,sha,write
from lock import load,verify
import numpy as np,zipfile,multiprocessing as mp,io,os,pickle
from scipy.spatial import Voronoi,cKDTree
from ase.data import vdw_radii
def winding(n,edges,shifts,width):
    # Union-find with integer potentials. A noncontractible cycle spans the pore.
    par=np.arange(n); offset=np.zeros((n,3),int)
    def root(i):
        v=np.zeros(3,int)
        while par[i]!=i:
            v+=offset[i]; i=par[i]
        return i,v
    for k in np.argsort(-width):
        if width[k]<=0:break
        i,j=edges[k];a,u=root(i);b,v=root(j)
        d=shifts[k]+u-v
        if a==b:
            if np.any(d):return width[k]
        else:par[b]=a;offset[b]=d
    return 0.
def features(a):
    cell=a.cell.array; pos=a.positions;inv=np.linalg.inv(cell)
    rad=np.nan_to_num(vdw_radii[a.numbers],nan=1.85)
    for pad in [6.,10.,16.,24.]:
        ix,p=images(pos,cell,pad); tree=cKDTree(p)
        # Use Voronoi circumcenters of the periodic framework.
        v=Voronoi(p).vertices
        f=v@inv; v=v[((f>=-1e-8)&(f<1-1e-8)).all(1)]
        if len(v) and tree.query(v)[0].max()+1<pad:break
    def clearance(x):
        d,j=tree.query(x,k=12)
        return (d-rad[ix[j]]).min(-1)
    r=clearance(v)
    # Greedy periodic cover of void space. Keep a sentinel for closed frameworks.
    keep=[];active=np.ones(len(v),bool);vv=cKDTree(v)
    for i in np.argsort(-r):
        if not active[i]:continue
        if keep and (r[i]<1.2 or len(keep)>=128):break
        keep.append(i)
        radius=max(r[i],2.)
        _,pp=images(v[i:i+1],cell,radius)
        for jj in vv.query_ball_point(pp,radius):active[jj]=False
    centers=v[keep];size=r[keep];nc=len(keep)
    jj,rep=images(centers,cell,max(8.,np.linalg.norm(cell,axis=1).min()+.05))
    ct=cKDTree(rep)
    dist,neighbors=ct.query(centers,k=min(13,len(rep)))
    dest=neighbors[:,1:].reshape(-1);src=np.repeat(np.arange(nc),neighbors.shape[1]-1)
    edges=np.stack([src,jj[dest]],1)
    ray=rep[dest]-centers[src]
    shifts=np.rint((rep[dest]-centers[jj[dest]])@inv).astype(int)
    points=centers[src,None,:]+ray[:,None,:]*np.linspace(0,1,11)[None,:,None]
    # Assess paths in the primary cell, including periodic seams.
    width=2*np.maximum(0,clearance((points@inv%1)@cell).min(1))
    pld=winding(nc,edges,shifts,width)
    grid=(np.indices((12,)*3).reshape(3,-1).T+.5)@cell/12
    ok=clearance(grid)>=1.2
    volume=np.bincount(jj[ct.query(grid[ok])[1]],minlength=nc)*a.get_volume()/len(grid)
    desc=np.array([pld,2*size.max(),size.mean(),size.std(),ok.mean(),nc/a.get_volume()*1000,
                   a.get_masses().sum()/a.get_volume(),a.numbers.mean(),a.numbers.std(),width.mean(),width.max()])
    cav=np.stack([size,np.log1p(volume),np.full(nc,pld),np.full(nc,2*size.max()),volume/a.get_volume()],1)
    k=12; _,j=tree.query(centers,k=k)
    ac=np.stack([ix[j].ravel(),np.repeat(np.arange(nc),k)],1)
    acvec=(centers[:,None]-p[j]).reshape(-1,3)
    d,j=tree.query(pos,k=25);u,m=np.where((d>1e-6)&(d<5.5))
    adj=np.stack([u,ix[j[u,m]]],1)
    vec=p[j[u,m]]-pos[u]
    we=np.stack([width,np.linalg.norm(ray,axis=1)],1)
    out=(a.numbers,adj,vec,ac,acvec,cav,edges,we,desc)
    assert all(np.isfinite(t).all() for t in out)
    return tuple(t.astype('f4') if t.dtype.kind=='f' else t.astype('i8') for t in out)
def job(c):
    try:
        raw=(D/'cif'/(c+'.cif')).read_bytes() if c.startswith('hMOF-') else (D/'extra_benchmarks/c3h6c3h8coremof/cif'/(c+'.cif')).read_bytes()
        assert sha(raw) in hashes[c]
        return c,features(atoms(raw))
    except Exception as e:return c,repr(e)
if __name__=='__main__':
    import csv
    verify();p=load('pilot.json')
    hashes={r['id']:r['sha256'].split('|') for r in csv.DictReader((O/'splits.csv').open()) if r['role']=='dev'}
    todo=sum(p['A']+p['B'],[])
    assert set(todo)<=hashes.keys()
    with mp.get_context('fork').Pool(14) as pool:
        data={}
        for i,(c,v) in enumerate(pool.imap_unordered(job,todo)):
            if isinstance(v,str):print('ERROR',c,v)
            else:data[c]=v
            if i%250==0:print('geometry',i)
    assert len(data)==len(todo),(len(data),len(todo))
    with (O/'geometry.part').open('wb') as f:pickle.dump(data,f,protocol=5)
    (O/'geometry.part').replace(O/'geometry.pkl')
    print('complete',len(data))
