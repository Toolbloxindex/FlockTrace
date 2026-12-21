"""Explore spatial errors and bound any common translation of a fixed packet."""
import heapq
from itertools import product
import numpy as np
from inputs import MAIN,METHODS

def translation(centers,labels,max_boxes=18000):
    """Bound distinct target coverage by equal-radius closed balls.

    A real translation is the point being tested. Each target contributes
    at most one, regardless of how many candidate centers hit its 75 mm balls.
    Round each coordinate to a micron. Its Euclidean error is below one micron.
    Inflate box tests by one micron and shrink witnesses by one micron.
    """
    pts=np.rint(centers*1000).astype(np.int64)
    assert np.abs(pts).max()<10_000_000
    assert np.abs(centers*1000-pts).max()<.51
    hi_r,lo_r=75001,74999
    lo=pts.min(axis=0)-hi_r
    hi=pts.max(axis=0)+hi_r
    best,point=0,None
    serial=0
    heap=[]
    def add(a,b,ii):
        nonlocal best,point,serial
        x=pts[ii]
        d=np.maximum(np.maximum(a-x,x-b),0)
        ok=(d*d).sum(axis=1)<=hi_r**2
        ii=ii[ok]
        if len(ii)<=best:
            return
        ub=len(np.unique(labels[ii]))
        if ub<=best:
            return
        mid=(a+b)//2
        eps=pts[ii]-mid
        win=(eps*eps).sum(axis=1)<=lo_r**2
        lower=len(np.unique(labels[ii[win]]))
        if lower>best:
            best,point=lower,mid
        if ub>best:
            serial+=1
            heapq.heappush(heap,(-ub,serial,a,b,ii))
    add(lo,hi,np.arange(len(labels)))
    ends=0
    steps=0
    while heap and steps<max_boxes and -heap[0][0]>best:
        ub,_,a,b,ii=heapq.heappop(heap)
        steps+=1
        if (b-a).max()<=1:
            ends=max(ends,-ub)
            continue
        mid=(a+b)//2
        for direction in product(*[(0,1) if z>1 else (0,) for z in b-a]):
            left=np.where(direction,mid,a)
            right=np.where(np.asarray(direction)|(b-a<=1),b,mid)
            add(left,right,ii)
    upper=max(best,ends,-heap[0][0] if heap else 0)
    assert point is not None
    d=point/1000
    exact=len(np.unique(labels[np.linalg.norm(centers-d,axis=1)<=75.]))
    assert best<=exact<=upper
    return dict(lower=best,witness_mm=d,witness_hits=exact,upper=upper,boxes_split=steps)

def collect(cases,method=MAIN):
    first=[]; targets=[]; candidate=[]; y=[]; cov=[]; slots=[]; dates=[]; files=[]; durations=[]
    for w in cases:
        q=w['pred'][METHODS.index(method)]
        time=q[:,0]
        used=np.zeros(12,bool)
        for t in w['targets']:
            use=(time>=t['lo'])&(time<=t['hi'])
            assert not (used&use).any()
            used|=use
            i=len(targets)
            targets.append(t['beak'])
            dates.append(w['date'])
            files.append(w['source'])
            slots.append(t['slot'])
            durations.append(t['hi']-t['lo'])
            hits=q[use,1:]
            candidate.extend(t['beak']-hits)
            y.extend([i]*len(hits))
            first.append(t['beak']-hits[0] if len(hits) else np.full(3,np.nan))
            cov.append(bool(len(hits)))
    return tuple(map(np.array,[first,targets,candidate,y,cov,slots,dates,files,durations]))

def diagnostic(cases,method=MAIN):
    first,xyz,cand,ix,live,slots,date,files,duration=collect(cases,method)
    n=len(xyz)
    def hits(delta):
        return np.bincount(ix[sumdist(cand-delta)<=75.],minlength=n)>0
    sumdist=lambda x:np.sqrt(np.square(x).sum(axis=-1))
    found=hits(np.zeros(3))
    err=sumdist(first)
    def one(mask):
        sub=live&mask
        if not sub.any():
            return dict(n=int(mask.sum()),time=0)
        med=np.median(first[sub],axis=0)
        return dict(n=int(mask.sum()),time=int(sub.sum()),strict=int(sum(found&mask)),
            first_strict=int(sum((err<=75)&sub)),files=len(set(files[mask])),
            median_mm=np.median(err[sub]),median_delta=med,centered_mm=np.median(sumdist(first[sub]-med)),
            target_mm=np.median(xyz[mask],axis=0),duration_ms=1000*np.median(duration[mask]))
    allrows=np.ones(n,dtype=bool)
    report=dict(summary=one(allrows),proposals=len(ix),by_date={},slots={},slices={})
    for key in np.unique(date):
        report['by_date'][key]=one(date==key)
    for k in np.unique(slots):
        report['slots'][str(k)]=one(slots==k)
    firstday=np.unique(date)[0]
    later=date!=firstday
    shift=np.median(first[(~later)&live],axis=0)
    shifted=hits(shift)
    report['day_diagnostic']=dict(day=firstday,mm=shift,test_n=int(sum(later)),
            initial=int(sum(found&later)),translated=int(sum(shifted&later)),
            gained=int(sum(shifted&~found&later)),lost=int(sum(found&~shifted&later)))
    for axis,limits in enumerate([[400,600,800,1000],[-1400,-1250,-1100],[300,400,500]]):
        bins=np.digitize(xyz[:,axis],limits)
        report['slices']['xyz'[axis]]=dict(cuts=limits,bins=[one(bins==i) for i in range(len(limits)+1)])
    report['translation']=translation(cand,ix)
    for level,keys in [('date',date),('recording',files)]:
        # Each subgroup can choose its own maximizer. The independent
        # optimizations add exactly when both bounds coincide.
        summary=dict(groups=len(set(keys)),groups_with_guesses=0,
                     lower=0,upper=0,witness_hits=0,boxes_split=0)
        for g in np.unique(keys):
            mask=keys[ix]==g
            if mask.any():
                z=translation(cand[mask],ix[mask],max_boxes=1800)
                summary['groups_with_guesses']+=1
                for k in ('lower','upper','witness_hits','boxes_split'):
                    summary[k]+=z[k]
        report['translation_per_'+level]=summary
    return report

def compare_space(batches):
    """Descriptive checks defined after seeing the primary results."""
    from scipy.spatial.distance import cdist
    from scipy.optimize import linear_sum_assignment
    fields={}
    report={}
    for part in ('pilot','bp02'):
        experiments={}
        for key in [MAIN,'learn_posterior','learn_window','learn_phase','boost_posterior']:
            first,xyz,cand,ix,live,slots,date,files,duration=collect(batches[part],key)
            n=len(xyz)
            err=np.linalg.norm(first,axis=1)
            strict=np.bincount(ix[np.linalg.norm(cand,axis=1)<=75.],minlength=n)>0
            xhigh=xyz[:,0]>=800
            yhigh=xyz[:,1]>=-1250
            pred=xyz-first
            def describe(mask):
                ok=mask&live
                return dict(n=int(mask.sum()),timed=int(ok.sum()),strict=int((strict&mask).sum()),
                     files=len(set(files[mask])),median_error_mm=np.median(err[ok]),
                     guesses_x_ge_800=int((pred[ok,0]>=800).sum()),median_dx=np.median(first[ok,0]))
            experiments[key]=dict(xhigh=describe(xhigh),xlow=describe(~xhigh),
                quadrants={('high' if a else 'low')+'X_'+('high' if b else 'low')+'Y':
                  describe((xhigh==a)&(yhigh==b)) for a,b in product([0,1],repeat=2)})
            if key==MAIN:
                fields[part]=(xyz,live,strict,err)
        report[part]=experiments
    dist=cdist(fields['pilot'][0],fields['bp02'][0])
    matched={}
    for mm in [25,50,75,100]:
        # A single forbidden edge costs more than all accepted edges combined.
        a,b=linear_sum_assignment(np.where(dist<=mm,dist,(len(dist)+1)*(mm+1)))
        use=dist[a,b]<=mm
        a,b=a[use],b[use]
        both=fields['pilot'][1][a]&fields['bp02'][1][b]
        z=dict(n=len(a),median_mm=np.median(dist[a,b]),both_timed=int(both.sum()))
        for tag,i in [('pilot',a),('bp02',b)]:
            _,time,hit,err=fields[tag]
            z[tag]=dict(timed=int(time[i].sum()),strict=int(hit[i].sum()),
                        median_error_mm=np.nanmedian(err[i]),both_timed_strict=int(hit[i[both]].sum()))
        matched[str(mm)]=z
    report['pairs']=matched
    return report

def synthetic():
    # Multiple alternatives for one target cannot inflate the objective.
    z=np.array([[0,0,0],[0,0,1],[149,0,0],[302,0,0]],float)
    labels=np.array([0,0,1,2])
    r=translation(z,labels)
    assert r['lower']==2==r['upper']
    # Exact tangency can need a non-grid witness, so only check enclosure.
    r=translation(np.array([[0.,0.,0.],[150.,0.,0.]]),np.array([0,1]))
    assert r['lower']<=2<=r['upper']

