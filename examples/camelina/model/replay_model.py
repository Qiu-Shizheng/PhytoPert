"""Reconstruct matched-target PhytoPert predictions using the public Arabidopsis checkpoint."""
import argparse
import itertools
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

METHODS=['PhytoPert','Support mean','RNA similarity','No context']

def project_delta(delta, control):
    upper=torch.stack((torch.full_like(control[...,0],float(np.log1p(10000))),torch.ones_like(control[...,1])),dim=-1)-control
    return torch.maximum(-control,torch.minimum(delta,upper))

@torch.inference_mode()
def branch_output(model,q,sc,tr,variance,mask,g):
    k=len(sc);n=len(q);gall=len(mask)
    cov=np.zeros((k,k,gall,2),dtype='f4');cov[np.arange(k),np.arange(k)]=variance
    repeat=lambda v:np.repeat(v[None],n,axis=0)
    vals=model._inputs(q,repeat(sc),repeat(tr-sc),repeat(mask[None].repeat(k,axis=0)),repeat(cov))
    qc,cs,sy,av,co=vals
    full=raw=muted=muted_raw=hybrid=None
    for branch,w in [(model.learned,1-model.alpha),(model.descriptor,model.alpha)]:
        v,parts=branch(branch.full_gene_ids,qc,cs,sy,av,support_cov=co,return_explanation=True)
        z=parts['unclamped_prediction'];context_free=parts['base']+parts['gene_correction']+parts['program_correction']
        # Each branch is separately projected before the released weighted combination.
        v0=project_delta(context_free,qc)
        hp=project_delta(z[None,:,:,:],qc[:,None,:,:])[:,:,:,0][:,:,g]
        vectors=(v[:,g,0],z[:,g,0],v0[:,g,0],context_free[:,g,0],hp)
        if full is None:full,raw,muted,muted_raw,hybrid=[x*w for x in vectors]
        else:
            full,raw,muted,muted_raw,hybrid=[a+b*w for a,b in zip((full,raw,muted,muted_raw,hybrid),vectors)]
    assert torch.equal(hybrid[torch.arange(n),torch.arange(n)],full)
    return tuple(x.numpy() for x in (full,raw,muted,muted_raw,hybrid))

def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=here/'matched_population_inputs.npz')
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--model-repo',type=Path,help='Directory containing the published phytopert package, if it is not installed.')
    parser.add_argument('--out',type=Path,default=Path('primary_predictions.npz'))
    parser.add_argument('--threads',type=int,default=3)
    opts=parser.parse_args()
    if opts.model_repo:sys.path.insert(0,str(opts.model_repo.resolve()))
    from phytopert import PhytoPert
    expected='1cbecc8b2b327dd522ddc8cf5bbda9cf98d739c615ab9727b946ae253a4e3487'
    if sha256((opts.checkpoint/'weights.npz').read_bytes()).hexdigest()!=expected:raise ValueError('Checkpoint differs from the Arabidopsis release.')
    torch.set_num_threads(opts.threads)
    fit=PhytoPert.from_pretrained(opts.checkpoint)
    with np.load(opts.input,allow_pickle=False) as f:
        cond=f['condition'];reps=f['replicate'];types=f['cell_types'];gs=f['model_genes'];pos=f['available_positions'];g=f['score_positions']
        m=f['sampled_moments'];all_y=f['full_observed_expression'].astype('f8');other_y=f['disjoint_control_expression']
    assert list(cond)==['Ctrl','5uM_ABA','100mM_NaCl'] and list(fit.genes)==list(gs)
    assert np.array_equal(g,sorted(set(pos)&set(fit.primary_positions),key=lambda k:gs[k])) and len(g)==1864
    support=np.array(list(itertools.combinations(range(len(types)),3)));target=np.array([np.setdiff1d(np.arange(len(types)),s) for s in support])
    mask=np.isin(np.arange(len(gs)),pos);n=len(g)
    shape=(2,2,len(support),4,n)
    pred=np.empty((4,)+shape,dtype='f8');raw=np.empty_like(pred);cube=np.empty((2,2,len(support),4,4,n),dtype='f4')
    weights=np.empty((2,len(support),4,3));bound=float(np.log1p(10000))
    for r in range(2):
        for si,s in enumerate(support):
            q=m[0,r,target[si],:,:2];sc=m[0,1-r,s,:,:2]
            qs=q[:,pos,0].astype('f8');cs=sc[:,pos,0].astype('f8')
            cos=(qs@cs.T)/(np.linalg.norm(qs,axis=1)[:,None]*np.linalg.norm(cs,axis=1)[None,:])
            w=np.exp((cos-cos.max(1,keepdims=True))/.1);w/=w.sum(1,keepdims=True);weights[r,si]=w
            for t in range(2):
                sp=m[t+1,1-r,s,:,:2];v=m[t+1,1-r,s,:,2:]+m[0,1-r,s,:,2:]
                full,rawfull,noctx,rawfree,h=branch_output(fit,q,sc,sp,v,mask,g)
                effects=(sp-sc)[:,g,0].astype('f8');qbase=q[:,g,0].astype('f8')
                clip=lambda x:np.clip(x,-qbase,bound-qbase)
                mean=effects.mean(0);rna=w@effects
                pred[:,t,r,si]=[full,clip(mean),clip(rna),noctx]
                raw[:,t,r,si]=[rawfull,np.broadcast_to(mean,(4,n)),rna,rawfree]
                cube[t,r,si]=h
    obs=(all_y[1:]-all_y[:1])[:,:,target,:];dis=(all_y[1:]-other_y[None])[:,:,target,:]
    assert all(np.array_equal(cube[:,:,:,i,i],pred[0,:,:,:,i]) for i in range(4))
    opts.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(opts.out,treatment=cond[1:],replicate=reps,cell_types=types,support=support,target=target,genes=gs[g],
                        methods=METHODS,predictions=pred,unprojected_predictions=raw,fixed_bounds_swaps=cube,observed=obs,observed_disjoint=dis,
                        support_rna_weights=weights,query_control=m[0,:,:,:,0][:,:,g],score_positions=g)
    print(f'Predicted {np.prod(shape[:-1])} matched targets on {n} families.')

if __name__=='__main__':main()
