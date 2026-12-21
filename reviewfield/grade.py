"""Independent proposal scoring. Equal numbers of admissible edges may have many witnesses."""
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from inputs import project,load,save,DT,METHODS,FS

FAMILY=list(range(1,26))
BLEND=list(range(26,36))
ALL=FAMILY+BLEND
idx=METHODS.index

def one_to_one(edges):
    """For each method, maximize number of valid proposal to target matches.
    Independent target rows are exact when no proposal can touch two rows.
    """
    assert edges.ndim==3
    matched=edges.any(axis=-1)
    conflicts=(edges.sum(axis=0)>1).any(axis=1)
    for k in np.flatnonzero(conflicts):
        hit=edges[:,k,:]
        i,j=linear_sum_assignment(hit.astype(np.int8),maximize=True)
        matched[:,k]=False
        matched[i,k]=hit[i,j]
    return matched

def selfcheck():
    x=np.array([[[1,1,0]],[[1,0,0]],[[0,0,1]]],bool)
    assert one_to_one(x).sum()==3
    x[0,0,0]=False
    x[0,0,1]=False
    assert one_to_one(x).sum()==2
    assert one_to_one(np.ones((4,2,2),dtype=bool)).sum()==4

def grade_case(w):
    t=w['targets']
    q=w['pred']
    a=np.array([r['lo'] for r in t])[:,None,None]
    b=np.array([r['hi'] for r in t])[:,None,None]
    center=np.stack([r['beak'] for r in t])[:,None,None,:]
    point=q[None,:,:,1:]
    d=np.linalg.norm(point-center,axis=3)
    timing=q[None,:,:,0]
    inside=lambda x:(x>=a)&(x<=b)
    valid=inside(timing)
    finite=valid&(d<=75.)
    # No strict temporal collision is assumed until directly verified.
    collisions=(valid.sum(axis=0)>1)
    assert not collisions.any()
    nearest=np.empty_like(valid)
    for k,r in enumerate(t):
        # Compare median beak points of all candidates during the assigned target.
        di=np.linalg.norm(point[0,:,:,None,:]-r['all'][None,None],axis=-1)
        nearest[k]=di.argmin(axis=-1)==r['slot']
    score={'strict':one_to_one(finite),'time':one_to_one(valid),
           'strict_closest':one_to_one(finite&nearest),'any_closest':one_to_one(valid&nearest),
           'broad':one_to_one(valid&(d<=150.)),
           'grace':one_to_one((timing>=a-.020)&(timing<=b+.020)&(d<=150.)),
           'grace75':one_to_one((timing>=a-.020)&(timing<=b+.020)&(d<=75.))}
    assert np.array_equal(score['strict'],finite.any(axis=-1))
    for k in (1,3,6,9):
        score['budget'+str(k)]=one_to_one(finite[:,:,:k])
    for mm in [25,50,65,70,80,85,100,125,200]:
        score['mm'+str(mm)]=one_to_one(valid&(d<=mm))
    for step in (-1,1):
        for amount,sec in [('sample',1/FS),('tick',DT),('20ms',.020)]:
            score[('early_' if step<0 else 'late_')+amount]=one_to_one(
                    inside(timing+step*sec)&(d<=75.))
    for tag in ['mean','first','last','unpadded']:
        def locate(r):
            if tag=='unpadded':
                return np.median(r['track'][1:-1],axis=0)
            return r['mean'] if tag=='mean' else r['track'][0 if tag=='first' else -1]
        pos=np.stack([locate(r) for r in t])
        err=np.linalg.norm(point-pos[:,None,None],axis=3)
        score[tag]=one_to_one(valid&(err<=75.))
    win=np.array([np.flatnonzero(v[0])[0]+1 if v[0].any() else 0 for v in finite])
    return score,win,valid,finite

def score_all(cases):
    totals=[]
    details=[]
    picks=[]
    collision=0
    for w in cases:
        scores,win,valid,finite=grade_case(w)
        details.append(scores['strict'])
        picks.extend(win)
        totals.append({k:np.sum(v,axis=0) for k,v in scores.items()})
        collision+=int(((finite.sum(axis=0)>1)).sum())
    return ({key:np.stack([t[key] for t in totals]) for key in totals[0]},
            np.concatenate(details),np.array(picks),collision)

def ci(z):
    return np.percentile(z,[2.5,97.5])

def draw_weights(m,locked):
    if locked:
        return np.random.default_rng(433109).multinomial(m,[1/m]*m,size=20000)
    rng=np.random.default_rng(619817)
    return np.stack([np.bincount(ix,minlength=m) for ix in rng.integers(0,m,size=(20000,m))])

def rival_summary(rates,family):
    k=family[int(rates[family].argmax())]
    ties=[METHODS[j] for j in family if abs(rates[j]-rates[k])<1.e-13]
    return dict(name=METHODS[k],ties=ties,rate=rates[k],gap=rates[0]-rates[k])

def report(h,count):
    rates=h.sum(axis=0)/count.sum()
    return dict(n=int(count.sum()),hit=int(h[:,0].sum()),rate=rates[0],
                principal=rival_summary(rates,FAMILY),hybrid=rival_summary(rates,BLEND),
                counts={k:int(n) for k,n in zip(METHODS,h.sum(axis=0))})

def infer(h,count,labels,locked=False):
    keys,ix=np.unique(labels,return_inverse=True)
    m=len(keys)
    assert m>1
    n=np.bincount(ix,weights=count)
    assert n.min()>0
    z=np.zeros((m,h.shape[1]))
    np.add.at(z,ix,h)
    equal=z/n[:,None]
    rates=z.sum(axis=0)/n.sum()
    diff=lambda x,f:x[:,0]-np.max(x[:,f],axis=1)
    out=dict(files=m,effective_count=n.sum()**2/np.sum(n**2),largest=int(n.max()),
             accuracy=rates[0],equal_accuracy=equal[:,0].mean())
    weights=draw_weights(m,locked)
    boot=(weights@z)/(weights@n)[:,None]
    eqboot=(weights@equal)/m
    out.update(accuracy_ci=ci(boot[:,0]),equal_accuracy_ci=ci(eqboot[:,0]))
    omit=(z.sum(axis=0)-z)/(n.sum()-n[:,None])
    for name,f in [('principal',FAMILY),('hybrid',BLEND),('both',ALL)]:
        k=f[int(rates[f].argmax())]
        delta=equal[:,0]-equal[:,k]
        bounds=diff(boot,f)
        out[name]=dict(**rival_summary(rates,f),ci=ci(bounds),
            fixed_ci=ci(boot[:,0]-boot[:,k]),wtl=[int(sum(delta>0)),int(sum(delta==0)),int(sum(delta<0))],
            leave_min=diff(omit,f).min(),leave_max=diff(omit,f).max(),
            equal=rival_summary(equal.mean(axis=0),f),equal_ci=ci(diff(eqboot,f)))
    out['specific']={METHODS[k]:dict(gap=rates[0]-rates[k],ci=ci(boot[:,0]-boot[:,k]))
                     for k in [idx('boost_field'),idx('learn_peak'),idx('learn_phase'),idx('learn_posterior')]}
    return out

def arrange(q):
    count=np.array([len(w['targets']) for w in q])
    dates=np.array([w['date'] for w in q])
    sources=np.array([w['source'] for w in q])
    return count,dates,sources

def panel(q,scored=None):
    count,dates,sources=arrange(q)
    h,rows,win,conflicts=score_all(q) if scored is None else scored
    s=h['strict']
    top=report(s,count)
    b=infer(s,count,sources,False)
    main=infer(s,count,sources,True)
    daily={}
    for i,d in enumerate(sorted(set(dates))):
        mask=(dates==d)
        daily[d]=dict(windows=int(sum(mask)),files=len(set(sources[mask])),
                      **report(s[mask],count[mask]))
        daily[d]['omit']=report(s[~mask],count[~mask])['principal']['gap']
    negative={k:float((s[:,0]-s[:,idx(k)]).sum()/count.sum()) for k in ['reverse','shift']}
    decision=(top['n']>=400 and main['files']>=20 and top['rate']>=.45 and
              main['principal']['gap']>=.05 and main['principal']['ci'][0]>0
              and main['principal']['equal']['gap']>0 and
              sum(v['principal']['gap']>0 for v in daily.values())>=2 and min(negative.values())>=.20)
    errors={}
    for m in ['principal','hybrid']:
        for tied in main[m]['ties']:
            w=rows[:,0]
            u=rows[:,idx(tied)]
            errors[tied]=dict(both=int(sum(w&u)),model_only=int(sum(w&~u)),rival_only=int(sum(u&~w)),
                             neither=int(sum(~(w|u))))
        w=rows[:,0]
        u=rows[:,idx(main[m]['name'])]
        errors[m]=dict(both=int(sum(w&u)),model_only=int(sum(w&~u)),rival_only=int(sum(u&~w)),
                       neither=int(sum(~(w|u))))
    return dict(strict=top,parallel=b,lock=main,paired=errors,days=daily,negative=negative,
                decision=bool(decision),conflicts=conflicts,first_hit=np.bincount(win,minlength=13),
                variants={k:report(v,count) for k,v in h.items() if k!='strict'})

if __name__=='__main__':
    selfcheck()
    cases=load(project(*sys.argv[1:]))
    results={k:panel(v) for k,v in cases.items()}
    save('scores',results)
    for tag,v in results.items():
        print(tag,v['decision'],v['strict']['hit'],v['lock']['principal'],v['lock']['hybrid'],flush=True)
