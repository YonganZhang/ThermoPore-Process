"""Portable CPU featurization for the pure gas encoder.

Geometry, graph compression and low-discrepancy sampling follow families,
geometry, arch_prepare, arch_unified_cache and arch_lj. No dataset imports.
"""
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from ase.data import atomic_masses, vdw_radii
from scipy.spatial import Voronoi, cKDTree

K = 12
UFF = np.zeros((119, 2))
for number, row in json.loads(Path(__file__).with_name("uff_sites.json").read_text()).items():
    UFF[int(number)] = row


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


def compact(x):
    z, e, v, ac, u, c, w, r, desc = x
    assert (UFF[z] > 0).all(), np.unique(z[UFF[z, 0] == 0])
    # Atom vectors transform covariantly. Dot products with the atom-to-cavity
    # unit vector are E(3) invariants, including under reflection.
    i, j = e.T
    d = np.linalg.norm(v, axis=1).clip(min=1.0e-6)
    l = np.exp(-(((d - 1.6) / 0.85) ** 2))
    vec = np.zeros((len(z), 3, 2), np.float32)
    np.add.at(vec, i, (v / d[:, None])[:, :, None] * np.stack([l, l * UFF[z[j], 0] / 60], 1)[:, None, :])
    i, j = ac.T
    d = np.linalg.norm(u, axis=1).clip(min=1.0e-6)
    unit = u / d[:, None]
    proj = (vec[i] * unit[:, :, None]).sum(1)
    ff = UFF[z[i]]
    attr = np.c_[d / 5, d - c[j, 0], ff[:, 0] / 80, ff[:, 1] / 3, z[i] / 25, np.exp(-d / 3), proj]
    assert np.array_equal(j, np.repeat(np.arange(len(c)), 12))
    # Largest volume landmarks. Preserve a closed-cell sentinel.
    n = 12
    order = np.argsort(-c[:, 1], kind="stable")[:n]
    k = len(order)
    nodes = np.zeros((n, 5 + attr.shape[1] * 2 + 2), np.float32)
    a = attr.reshape(len(c), 12, -1)
    src, dst = w.T
    nb = np.zeros((len(c), 2))
    np.maximum.at(nb[:, 0], src, r[:, 0])
    np.add.at(nb[:, 1], src, r[:, 0] / 12)
    nodes[:k] = np.c_[c, a.mean(1), a.std(1), nb][order]
    mat = np.zeros((len(c), len(c)))
    np.add.at(mat, (src, dst), np.exp(-r[:, 1] / 6) * (0.05 + r[:, 0]) ** 2)
    edges = np.zeros((n, n), np.float32)
    edges[:k, :k] = mat[order][:, order]
    edges = edges / (edges.sum(1, keepdims=True) + 1.0e-8)
    mass = atomic_masses[z].sum()
    stats = np.r_[
        desc,
        1 / desc[6],
        desc[4] / desc[6],
        UFF[z].mean(0),
        UFF[z].std(0),
        np.isin(z[:, None], [1]).mean(),
        (z == 6).mean(),
        (z == 7).mean(),
        (z == 8).mean(),
        (z > 20).mean(),
    ]
    return stats.astype("f"), nodes, edges, mass


def compress(record):
    z, edges, v, ac, u, c, _, _, _ = record
    assert np.all(edges[1:, 0] >= edges[:-1, 0]) and z.min() > 0 and z.max() < 119
    i, j = edges.T
    counts = np.bincount(i, minlength=len(z))
    r = np.arange(len(i)) - (np.cumsum(counts) - counts)[i]
    keep = r < K
    dst = np.full((len(z), K), -1, np.int32)
    vec = np.zeros((len(z), K, 3), np.float32)
    dst[i[keep], r[keep]] = j[keep]
    vec[i[keep], r[keep]] = v[keep]
    d = np.linalg.norm(vec, axis=-1)
    assert ((np.diff(d, axis=1) >= -1e-5) | (dst[:, 1:] < 0)).all()
    # Include every cavity, with the original 12 closest periodic atom images.
    assert np.array_equal(ac[:, 1], np.repeat(np.arange(len(c)), 12))
    return z.astype("i2"), dst, vec, ac[:, 0].reshape(-1, 12).astype("i4"), u.reshape(-1, 12, 3), c


@lru_cache(None)
def offsets(key):
    return np.array(list(itertools.product(*(range(-n, n + 1) for n in key))), dtype="f")


def expand(x, c, cut):
    eps = cut * np.linalg.norm(np.linalg.inv(c), axis=0) + 1e-5
    shift = offsets(tuple(np.ceil(eps).astype(int)))
    f = x[None, :, :3] + shift[:, None, :]
    i, j = np.nonzero((abs(f - 0.5) <= 0.5 + eps).all(-1))
    return np.c_[f[i, j] @ c, np.sqrt(x[j, 3]), x[j, 4]].astype("f")


def samples(power):
    from scipy.spatial.transform import Rotation
    from scipy.stats import qmc

    x = qmc.Sobol(6, scramble=True, seed=237).random_base2(power)
    a, u, v = x[:, 3], 2 * np.pi * x[:, 4], 2 * np.pi * x[:, 5]
    q = np.stack(
        [
            np.sqrt(1 - a) * np.sin(u),
            np.sqrt(1 - a) * np.cos(u),
            np.sqrt(a) * np.sin(v),
            np.sqrt(a) * np.cos(v),
        ],
        1,
    )
    axes = Rotation.from_quat(q).as_matrix()[:, :2].reshape(-1, 6)
    return np.c_[x[:, :3], axes].astype("f")


def summarize(y, c3):
    import torch

    # Bounded dimensionless Boltzmann moments and integrated energy histogram.
    x = (-y / 298.0).clamp(-45, 50)
    out = []
    for temp in [0.5, 0.8, 1.0, 1.2] if c3 else [0.55, 1.0, 1.55, 2.4]:
        v = x * temp
        m = torch.logsumexp(v, -1) - np.log(v.size(-1))
        p = v.softmax(-1)
        mean = (p * x).sum(-1)
        sd = (p * (x - mean[..., None]).square()).sum(-1).sqrt()
        out.extend([m, mean, sd])
        if c3:
            out.extend([m[:, 0:1] - m[:, 1:2], m[:, 0:1] - m[:, 2:3], m[:, 0:1] - m[:, 3:4]])
    out.append(x.amax(-1))
    for t in [-1, 1, 3, 6, 10, 14] if c3 else [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10]:
        out.append(torch.log1p(1000 * (x > t).float().mean(-1)))
    return torch.cat(out, 1)


def probe_cpu(atoms, power=13):
    """Evaluate the six radial 12 A truncated probes on 8192 periodic points."""
    cell = atoms.cell.array.astype("f")
    xyz = np.c_[atoms.get_scaled_positions(), UFF[atoms.numbers]].astype("f")
    positions = expand(xyz, cell, 12.)
    queries = samples(power)[:, :3] @ cell
    tree = cKDTree(positions[:, :3])
    probes = np.array([[3.73, 148], [3.31, 80], [2.96, 36.7], [4.1, 220],
                       [3.55, 120], [3.95, 180]], dtype="f")
    energy = np.zeros((6, len(queries)), dtype="f")
    for start in range(0, len(queries), 128):
        query = queries[start:start + 128]
        neighbors = tree.query_ball_point(query, 12., return_sorted=True)
        lengths = np.array(list(map(len, neighbors)))
        if not lengths.sum():
            continue
        rows = np.repeat(np.arange(len(query)), lengths)
        at = positions[np.concatenate(neighbors).astype(int)]
        d2 = np.sum((query[rows] - at[:, :3])**2, axis=1)
        for j, (sigma, epsilon) in enumerate(probes):
            r = ((at[:, 4] + sigma)*.5)**2 / np.maximum(d2, 3.)
            t = r*r*r
            v = 4*at[:, 3]*np.sqrt(epsilon)*t*(t-1)
            energy[j, start:start + len(query)] = np.bincount(
                rows, np.where(d2 < 144., v, 0.), minlength=len(query))
    return summarize(torch.from_numpy(energy[None]), False).numpy()[0]


def inputs(atoms, geometry, power=13):
    missing = sorted(set(atoms.numbers[UFF[atoms.numbers, 0] <= 0].tolist()))
    if missing:
        raise ValueError(f"No verified dispersion coefficients for atomic numbers {missing}")
    rec = features(atoms)
    stats, nodes, edges, _ = compact(rec)
    z, nbr, vec, nearest, u, cav = compress(rec)
    graph = (torch.from_numpy(z).long(), torch.from_numpy(nbr).long(), torch.from_numpy(vec),
             torch.from_numpy(nearest).long(), torch.from_numpy(u), torch.from_numpy(cav),
             torch.zeros(len(z), dtype=torch.long), torch.zeros(len(cav), dtype=torch.long),
             torch.tensor([len(z)]), torch.tensor([len(cav)]))
    x = np.concatenate((stats, probe_cpu(atoms, power), geometry)).astype("f")
    if x.shape != (171,) or not np.isfinite(x).all():
        raise ValueError("Invalid 171-component feature vector")
    return tuple(torch.from_numpy(v[None]) for v in (x, nodes, edges)) + (graph,)


def olefin_probes(atoms):
    """298 K rigid C3 native and crossed insertion moments, matching arch_lj.cu."""
    cell = atoms.cell.array.astype("f")
    xyz = np.c_[atoms.get_scaled_positions(), UFF[atoms.numbers]].astype("f")
    cloud = expand(xyz, cell, 13.55)
    tree = cKDTree(cloud[:, :3])
    s = samples(17)
    centers = s[:, :3] @ cell
    energy = np.zeros((4, len(s)), dtype="f")
    # Bound temporary memory, including for cells with many periodic images.
    for start in range(0, len(s), 128):
        q = centers[start:start+128]
        neighbors = tree.query_ball_point(q, np.sqrt(184.), return_sorted=True)
        counts = np.fromiter(map(len, neighbors), dtype=np.int64)
        if not counts.sum():
            continue
        rows = np.repeat(np.arange(len(q)), counts)
        at = cloud[np.concatenate(neighbors).astype(int)]
        delta = q[rows] - at[:, :3]
        u = s[start+rows, 3:6]
        v = s[start+rows, 6:9]

        def norm2(x):
            return np.einsum("ij,ij->i", x, x)

        def pair(r2, sigma, epsilon):
            t = ((sigma + at[:, 4]) * .5)**2 / np.maximum(r2, 3.)
            t = t*t*t
            return np.where(r2 < 144., 4*at[:, 3]*np.float32(np.sqrt(epsilon))*t*(t-1), 0.)

        rr = norm2(delta)
        left = pair(norm2(delta + 1.54*u), 3.75, 98)
        right = norm2(delta - .627*u + 1.407*v)
        alkene = norm2(delta - .664*u + 1.164*v)
        propane = left + pair(rr, 3.95, 46)
        propylene = left + pair(rr, 3.77, 46)
        for j, val in enumerate((propane + pair(right, 3.75, 98),
                                 propylene + pair(alkene, 3.72, 85),
                                 propylene + pair(right, 3.72, 85),
                                 propane + pair(alkene, 3.75, 98))):
            energy[j, start:start+len(q)] = np.bincount(rows, val, minlength=len(q))
    return summarize(torch.from_numpy(energy[None]), True)
