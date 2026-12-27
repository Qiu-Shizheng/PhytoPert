"""Replay the five frozen-encoder readouts for all 35 combinations of measured populations."""
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
from linear_head import normalized, transfer

def replay(inputs):
    cells=inputs['cell_types'];rep=inputs['replicate'];names=inputs['methods']
    treatment=inputs['condition'][1:];means=inputs['measurements']
    support=np.array(list(combinations(range(len(cells)),3)))
    target=np.array([sorted(set(range(len(cells)))-set(s)) for s in support])
    p=np.empty((len(names),len(treatment),len(rep),len(support),target.shape[1],len(inputs['genes'])))
    raw=np.empty_like(p)
    weights=np.empty(p.shape[:-1]+(3,))
    for m,name in enumerate(names):
        embeddings=normalized(inputs[str(name)])
        for t in range(len(treatment)):
            for d in range(len(rep)):
                for s,(a,b) in enumerate(zip(support,target)):
                    effects=means[1-d,t+1,a]-means[1-d,0,a]
                    for j,c in enumerate(b):
                        ix=(m,t,d,s,j)
                        q=embeddings[d,c];sc=embeddings[1-d,a]
                        wt=transfer(q,sc,np.eye(3),np.ones(3))
                        raw[ix]=wt@effects
                        weights[ix]=wt
                        p[ix]=transfer(q,sc,effects,means[d,0,c])
    return dict(methods=names,predictions=p,unprojected_predictions=raw,weights=weights,genes=inputs['genes'],replicate=rep,treatment=treatment,cell_types=cells,support=support,target=target)

if __name__=='__main__':
    local=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=local/'inputs.npz')
    ap.add_argument('--output',type=Path,default=Path('encoder_predictions.npz'))
    args=ap.parse_args()
    with np.load(args.input,allow_pickle=False) as data:
        results=replay(data)
    np.savez_compressed(args.output,**results)
