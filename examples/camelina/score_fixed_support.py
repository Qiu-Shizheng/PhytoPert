"""Score predictions from the released model on fixed-support Camelina target sets."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
KS=(10,50,100)
METRICS=['MSE','Pearson_r']+[f'signed_top{k}' for k in KS]
DA=np.array([p for p in itertools.permutations(range(4)) if all(j!=i for i,j in enumerate(p))])
TARGET=np.arange(4)
assert DA.shape==(9,4)
def ordinal(x):
    return np.argsort(-np.abs(x),axis=-1,kind='stable')
def scores(y,x,y_order=None):
    y=np.asarray(y,dtype=np.float64);x=np.asarray(x,dtype=np.float64)
    yr=ordinal(y) if y_order is None else y_order
    inv=np.empty_like(yr);np.put_along_axis(inv,yr,np.broadcast_to(np.arange(y.shape[-1]),yr.shape),axis=-1)
    xr=ordinal(x)[...,:KS[-1]]
    rank=np.take_along_axis(inv,xr,axis=-1)
    observed=np.take_along_axis(y,xr,axis=-1);predicted=np.take_along_axis(x,xr,axis=-1)
    signs_ok=(np.sign(observed)==np.sign(predicted)) & (predicted!=0) & (observed!=0)
    a=x-x.mean(-1,keepdims=True);b=y-y.mean(-1,keepdims=True)
    den=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    rho=np.divide(np.sum(a*b,axis=-1),den,out=np.full(den.shape,np.nan),where=den>0)
    return np.stack([np.mean((y-x)**2,axis=-1),rho]+[(signs_ok[...,:k] & (rank[...,:k]<k)).sum(-1)/k for k in KS],axis=-1)
def centre(z):return z-z.mean(-2,keepdims=True)
def labels(z,types):
    a=np.asarray(z)
    return types[a] if a.dtype.kind in 'ui' else a.astype(str)
def append(rows,base,actual,swapped):
    for i,(a,b) in enumerate(zip(actual,swapped)):
        rows.append([*base,i,*a,*b])
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--encoders',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    with np.load(a.model,allow_pickle=False) as m,np.load(a.encoders,allow_pickle=False) as e:
        tr=m['treatment'].astype(str);reps=m['replicate'].astype(str);ct=m['cell_types'].astype(str);genes=m['genes'].astype(str)
        assert list(genes)==sorted(genes) and len(set(genes))==1864
        for k,arr in [('treatment',tr),('replicate',reps),('cell_types',ct),('genes',genes)]:np.testing.assert_array_equal(arr,e[k].astype(str))
        support=labels(m['support'],ct);target=labels(m['target'],ct)
        for k,val in [('support',support),('target',target)]:np.testing.assert_array_equal(val,labels(e[k],ct))
        assert support.shape==(35,3) and target.shape==(35,4) and len(set(ct))==7
        assert {tuple(v) for v in support}==set(itertools.combinations(ct,3))
        for so,ta in zip(support,target):
            assert sorted(so.tolist()+ta.tolist())==sorted(ct)
        assert np.all(np.unique(target,return_counts=True)[1]==20)
        truths={'full control':m['observed'].astype('f8'),'disjoint control':m['observed_disjoint'].astype('f8')}
        ma=m['methods'].astype(str).tolist();enc=e['methods'].astype(str).tolist()
        mx=m['predictions'];ex=e['predictions'];raw=m['unprojected_predictions']
        predictions={name:mx[j] for j,name in enumerate(ma)}
        predictions.update({name:ex[j] for j,name in enumerate(enc)})
        # Reuse the same modeled bounds for the primary readouts; raw mean is the target-invariant reference.
        for name in ['Support mean','RNA similarity','PhytoPert']:
            predictions[name+' (unprojected)']=raw[ma.index(name)]
        fixed=m['fixed_bounds_swaps']
    baseline=predictions['PhytoPert']
    np.testing.assert_allclose(fixed[:,:,:,TARGET,TARGET,:],baseline,rtol=2e-5,atol=4e-6)
    assert max(np.ptp(predictions['Support mean (unprojected)'],axis=3).ravel())<1e-10
    for z in list(predictions.values())+list(truths.values()):
        assert z.shape==(2,2,35,4,1864) and np.isfinite(z).all()
    rows=[];block_keys=['treatment','target_replicate','support_id','reference','response','method']
    for ti,t in enumerate(tr):
        for di,rep in enumerate(reps):
            for si in range(35):
                for truth_name,truth in truths.items():
                    for scale in ['cell-type deviation','total response']:
                        y=truth[ti,di,si]
                        if scale=='cell-type deviation':y=centre(y)
                        # Each alternative identity occurs in exactly three of the nine derangements for each target.
                        for method,raw_pred in predictions.items():
                            p=raw_pred[ti,di,si].astype('f8')
                            if scale=='cell-type deviation':p=centre(p)
                            yi=np.broadcast_to(y[:,None,:],(4,4,len(genes)))
                            xi=np.broadcast_to(p[None,:,:],yi.shape)
                            mat=scores(yi,xi)
                            c=mat[TARGET,TARGET];w=mat[TARGET[None,:],DA,:].mean(axis=0)
                            append(rows,(t,rep,si,truth_name,scale,method),c,w)
                        # Each permutation can have a different shared component if every true target retains its own bounds.
                        x=fixed[ti,di,si];ix=np.vstack((TARGET,DA))
                        xx=x[TARGET[None,:],ix,:].astype('f8')
                        if scale=='cell-type deviation':xx=centre(xx)
                        yy=np.broadcast_to(y[None,:,:],xx.shape)
                        res=scores(yy,xx)
                        append(rows,(t,rep,si,truth_name,scale,'PhytoPert (bounds fixed to scored target)'),res[0],res[1:].mean(axis=0))
    measure=['correct_'+m for m in METRICS]+['swapped_'+m for m in METRICS]
    df=pd.DataFrame(rows,columns=block_keys+['target_index']+measure)
    df['support_types']=['|'.join(support[s]) for s in df.support_id];df['cell_type']=[target[s,q] for s,q in zip(df.support_id,df.target_index)]
    df.drop(columns=['target_index'],inplace=True)
    for mth in METRICS:
        df['gain_'+mth]=(df['correct_'+mth]-df['swapped_'+mth])*(-1 if mth=='MSE' else 1)
    measure+=['gain_'+mth for mth in METRICS]
    def write(tab,f):tab.to_csv(out/f,sep='\t',index=False,float_format='%.10g',na_rep='NA')
    write(df,'scores_by_target.tsv.gz')
    block=df.groupby(block_keys,sort=False,as_index=False)[measure].mean()
    write(block,'scores_by_support_set.tsv.gz')
    groups=['treatment','target_replicate','reference','response','method']
    summ=block.groupby(groups,sort=False,as_index=False)[measure].mean()
    for k in KS:
        col='gain_signed_top'+str(k)
        v=block.groupby(groups,sort=False)[col]
        summ[f'positive_sets_top{k}']=v.apply(lambda x:(x>1e-10).sum()).to_numpy();summ[f'tied_sets_top{k}']=v.apply(lambda x:(x.abs()<=1e-10).sum()).to_numpy()
    write(summ,'scores_by_direction.tsv')
    cases=[]
    for si,s in enumerate(support):cases.append((si,'|'.join(s),'|'.join(target[si])))
    write(pd.DataFrame(cases,columns=['support_id','support_types','eligible_targets']),'support_sets.tsv')
    refmean=df.query("method=='Support mean (unprojected)' and response=='cell-type deviation'")
    assert refmean['correct_signed_top100'].eq(0).all() and refmean['swapped_signed_top100'].eq(0).all()
    i=['treatment','target_replicate','support_id','reference','response','cell_type']
    p=df[df.method=='PhytoPert'].set_index(i);fixeddf=df[df.method.str.contains('bounds fixed')].set_index(i)
    for k in KS:np.testing.assert_allclose(p['correct_signed_top'+str(k)],fixeddf['correct_signed_top'+str(k)],rtol=0,atol=1e-12)
    print('Direction summaries',len(summ),'target rows',len(df),'support sets',len(cases),'correct assignments per treatment/direction',len(cases)*4)
if __name__=='__main__':main()
