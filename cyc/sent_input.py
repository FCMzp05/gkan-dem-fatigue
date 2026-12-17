from __future__ import annotations
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
import numpy as np
import torch


def theta_input(path, mat):
    raw=Path(path).read_bytes();spec=json.loads(raw)
    if spec.get('schema')!='sent-theta-v1' or spec.get('parameter')!='sigma_yy' or spec.get('units')!='MPa':
        raise ValueError('theta file requires schema=sent-theta-v1,parameter=sigma_yy,units=MPa')
    edges=np.asarray(spec['edges_mm'],dtype=np.float64);theta=np.asarray(spec['theta'],dtype=np.float64)
    if edges.ndim!=1 or theta.ndim!=1 or len(theta)<1 or len(edges)!=len(theta)+1:
        raise ValueError('theta requires K amplitudes and K+1 bin edges')
    if not np.isfinite(edges).all() or not np.isfinite(theta).all() or not (np.diff(edges)>0).all():
        raise ValueError('theta amplitudes/edges must be finite and edges strictly increasing')
    def eigenstrain(x,y):
        index=np.searchsorted(edges,x,side='right')-1
        index=np.minimum(index,len(theta)-1)
        inside=(x>=edges[0])&(x<=edges[-1])
        sigma=np.where(inside,theta[index.clip(0,len(theta)-1)],0.)
        if mat.plane=='stress':return mat.nu*sigma/mat.E,-sigma/mat.E,np.zeros_like(sigma)
        return mat.nu*(1+mat.nu)*sigma/mat.E,-(1-mat.nu**2)*sigma/mat.E,np.zeros_like(sigma)
    return eigenstrain,dict(spec=spec,sha256=hashlib.sha256(raw).hexdigest(),
        convention='sigma_yy MPa on physical x bins; eps*=-S:sigma; zero outside supplied x interval',
        plane=mat.plane,E=mat.E,nu=mat.nu)


def atomic_checkpoint(payload,path,keep=3):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');torch.save(payload,temp)
    if path.exists():
        for i in range(keep-1,0,-1):
            source=path if i==1 else path.with_name(f'{path.stem}_previous{i-1}{path.suffix}')
            destination=path.with_name(f'{path.stem}_previous{i}{path.suffix}')
            if source.exists():
                for attempt in range(50):
                    try:
                        if i==1:shutil.copyfile(source,destination)
                        else:os.replace(source,destination)
                        break
                    except PermissionError:time.sleep(.1)
                else:raise RuntimeError('Checkpoint rotation remained locked')
    for attempt in range(50):
        try:os.replace(temp,path);break
        except PermissionError:time.sleep(.1)
    else:raise RuntimeError('Checkpoint replacement remained locked')


def optimizer_state(opt):
    if hasattr(opt,'Sb'):
        return dict(kind='fused',k=opt.k,**{name:getattr(opt,name).detach().clone() for name in ('Sb','Yb','mask')})
    return dict(kind='graphed',mem=getattr(opt,'mem',None))


def solver_state(solver):
    return dict(snapshot=solver.snapshot(),fresh=dict(solver.fresh),
        optimizers={str(k):optimizer_state(v) for k,v in solver.ou.items()},damage_optimizer=optimizer_state(solver.od))


def restore_solver(solver,saved):
    solver.restore(saved['snapshot']);solver.fresh=saved['fresh']
    checks=[]
    for name,net in [('u1',solver.net_u[1]),('u-1',solver.net_u[-1]),('d',solver.net_d)]:
        for key,value in net.state_dict().items():
            assert torch.equal(value.cpu(),saved['snapshot'][name][key].cpu()),(name,key)
            checks.append(name+':'+key)
    def restore(opt,state):
        if state['kind']=='fused':
            for name in ('Sb','Yb','mask'):
                getattr(opt,name).copy_(state[name]);assert torch.equal(getattr(opt,name).cpu(),state[name].cpu())
            opt.k=state['k']
        else:
            mem=state['mem'];opt.mem=None if mem is None else tuple([v.to(opt.theta.device) for v in values] for values in mem)
    for k,opt in solver.ou.items():restore(opt,saved['optimizers'][str(k)])
    restore(solver.od,saved['damage_optimizer'])
    return dict(network_tensors_bitwise_equal=len(checks),optimizer_history_bitwise_equal=True,
        note='Compiled/CUDA graphs recreated;production float32 GPU reductions and finite stopping tolerances do not guarantee bitwise future trajectories')
