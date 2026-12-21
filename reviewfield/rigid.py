"""Independent geometric upper bounds for common coordinate corrections.

Graph construction and coloring are heuristic. Each color is then checked
pair by pair using exact rational arithmetic on the stored coordinates.
"""
from fractions import Fraction
from itertools import combinations
import numpy as np
from scipy.spatial.distance import cdist

def colors(possible):
    n=len(possible)
    assert np.diag(possible).all()
    # DSATUR heuristic. A used color at a neighbor outweighs any degree tie.
    penalty=np.zeros_like(possible)
    color=np.full(n,-1)
    score=possible.sum(1)
    for i in range(n):
        k=score.argmax()
        assert color[k]==-1
        color[k]=c=np.argmin(penalty[:,k])
        score+=(~penalty[c]&possible[k])*(n+1)
        penalty[c]|=possible[k]
        score[k]=-3*(n+1)**2
    assert (color>=0).all()
    return color

def too_far(d,p):
    """Exact test for sqrt(d)>150+sqrt(p), all inputs nonnegative."""
    r=d-p-22500
    return r>0 and r*r>90000*p

def square_distance(a,b):
    return sum((x-y)**2 for x,y in zip(a,b))

def certify(source,target,labels,rigid,L):
    # Floating point only suggests a partition, including slack at the limit.
    x=cdist(source,source)
    y=cdist(target,target)
    z=(np.abs(y-x)<=150.02 if rigid else y<=float(L)*x+150.02)
    z&=labels[:,None]!=labels[None,:]
    np.fill_diagonal(z,True)
    c=colors(z)
    # A hit set selects at most one vertex per target. Every pair of
    # distinct selected targets must meet the triangle inequality bound.
    # Prove each color contains at most one such selected vertex.
    a=[tuple(map(int,v)) for v in source]
    b=[tuple(Fraction.from_float(float(w)) for w in v) for v in target]
    assert np.array_equal(a,source)
    tests=repeat=0
    for group in range(c.max()+1):
        for i,j in combinations(np.flatnonzero(c==group),2):
            if labels[i]==labels[j]:
                repeat+=1
                continue
            d=square_distance(b[i],b[j])
            p=square_distance(a[i],a[j])
            assert too_far(d,p*L*L) or (rigid and too_far(p,d))
            tests+=1
    return dict(upper=int(c.max())+1,candidate_pairs_tested=tests,
                same_target=repeat,color_sizes=np.bincount(np.bincount(c)))

def bounds(cases):
    label=[]; proposals=[]; targets=[]
    j=0
    for w in cases:
        for t in w['targets']:
            for sec,x,y,z in w['pred'][0]:
                if t['lo']<=sec<=t['hi']:
                    proposals.append((x,y,z))
                    targets.append(t['beak'])
                    label.append(j)
            j+=1
    source,target,labels=map(np.asarray,(proposals,targets,label))
    out=dict(guesses=len(labels),timed=len(set(label)),required_45=(j*45+99)//100)
    for k,rigid,L in [('rigid',True,1),('nonexpanding',False,1),('lip1.5',False,Fraction(3,2))]:
        out[k]=certify(source,target,labels,rigid,L) if len(labels) else dict(upper=0)
    return out

def partitioned(cases):
    out=bounds(cases)
    for col,name in [('date','per_date'),('source','per_recording')]:
        panels=[bounds([w for w in cases if w[col]==k]) for k in sorted({w[col] for w in cases})]
        assert sum(r['timed'] for r in panels)==out['timed']
        out[name]={k:sum(r[k]['upper'] for r in panels) for k in ('rigid','nonexpanding','lip1.5')}
    return out

def selfcheck():
    assert not too_far(150**2,0)
    assert not too_far(250**2,100**2)
    assert too_far(251**2,100**2)
    # Repeated target and a distant incompatible one can share a color.
    s=np.array([[0,0,0],[1,0,0],[5,0,0]])
    t=np.array([[0,0,0],[0,0,0],[200,0,0]])
    assert certify(s,t,np.array([0,0,1]),False,Fraction(3,2))['upper']==1
    assert certify(t[[0,2]],s[[0,2]],np.array([0,1]),True,1)['upper']==1
    assert certify(t[[0,2]],s[[0,2]],np.array([0,1]),False,1)['upper']==2
