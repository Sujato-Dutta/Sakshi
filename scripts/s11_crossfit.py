"""Fit S11 archive diagnostics without exposing the held-out donor seed."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from s10_worlds import DOMAINS
from sakshi_s9 import SEEDS


def design(x,future):
    cases,coordinates,width=x.shape
    x=x.astype(np.float64)
    past=np.zeros((cases,coordinates,3))
    for i in range(3,cases):
        past[i,:,0]=x[i-3,:,0]
        past[i,:,1]=future[i-3]
        past[i,:,2]=x[i-3,:,3]
    return x,np.concatenate((x,past),axis=-1)


def stats(x,y):
    x=x.reshape(-1,x.shape[-1])
    return x.T@x,x.T@y.ravel()


def fit(archive,out):
    out.mkdir(exist_ok=True,parents=True)
    fits={seed:{} for seed in SEEDS}
    for domain in DOMAINS:
        observations=[]
        for seed in SEEDS:
            with np.load(archive/f"seed{seed}_gradients.npz") as saved:
                future=saved[f"{domain}_future_a"].astype(np.float64)
                x,xh=design(saved[domain],future)
                observations.append((future.sum(0),stats(x,future),stats(xh,future)))
        for serial,seed in enumerate(SEEDS):
            other=[bank for i,bank in enumerate(observations) if i!=serial]
            fits[seed][domain+"_constant"]=sum(bank[0] for bank in other)/(len(other)*len(future))
            for i,label in ((1,"state"),(2,"history")):
                cov=sum(bank[i][0] for bank in other)
                xy=sum(bank[i][1] for bank in other)
                penalty=np.diag(np.diag(cov).clip(1e-8))*1e-3+1e-12*np.eye(len(cov))
                fits[seed][domain+"_"+label]=np.linalg.solve(cov+penalty,xy)
    for seed,row in fits.items():
        np.savez(out/f"seed{seed}_fit.npz",**row)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    fit(a.archive,a.output)
