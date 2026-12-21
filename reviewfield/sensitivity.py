"""Post-score diagnostics of sparse coverage and unequal sampling."""
import numpy as np
from inputs import METHODS,groups
from grade import infer,report,arrange,idx,draw_weights,ci

def groups_by_time(q):
    keep=np.zeros(len(q),bool)
    isolated=keep.copy()
    linked=[]
    target_overlap=0
    for ii in groups(q).values():
        end=-np.inf
        # Earliest finish gives a maximum-cardinality nonintersecting subset.
        # Neither target coordinates nor forecast correctness enters this choice.
        for i in sorted(ii,key=lambda i:(q[i]['right'],q[i]['left'],q[i]['id'])):
            if q[i]['left']>=end:
                keep[i]=True
                end=q[i]['right']
            isolated[i]=not any(j!=i and q[j]['left']<q[i]['right'] and
                                q[j]['right']>q[i]['left'] for j in ii)
        calls=[t for j in ii for t in q[j]['targets']]
        for t in calls:
            target_overlap+=sum(v['item']<t['item'] and v['start']<t['stop']
                                and t['start']<v['stop'] for v in calls)
    for i,w in enumerate(q):
        for t in w['targets']:
            linked.append(sum(v['source']==w['source'] and v['left']<=t['start']
                              and v['right']>=t['stop'] for v in q))
    return keep,isolated,np.array(linked),target_overlap

def paired(h,count,labels):
    """Fixed contrasts use the same paired recording weights as the protocol."""
    _,idxs=np.unique(labels,return_inverse=True)
    m=int(max(idxs)+1)
    w=draw_weights(m,True)
    base=w@np.bincount(idxs,weights=count)
    contrasts={}
    for metric,a,b in [('time','learn_field','boost_field'),
                       ('strict','learn_field','learn_posterior'),
                       ('strict','boost_field','boost_posterior'),
                       ('strict','learn_field','boost_field'),
                       ('strict','learn_posterior','boost_posterior')]:
        v=h[metric]
        x=v[:,idx(a)]-v[:,idx(b)]
        z=np.bincount(idxs,weights=x)
        contrasts[metric+' '+a+' minus '+b]=dict(gap=z.sum()/count.sum(),file_ci=ci((w@z)/base))
    return contrasts

def analyze(q,scored):
    h,rows,win,conflicts=scored
    count,day,source=arrange(q)
    sources=np.repeat(source,count)
    unit=np.ones(len(rows),int)
    targets=[t for r in q for t in r['targets']]
    sides=np.array([v['side'] for v in targets])
    slots=np.array([v['slot'] for v in targets])
    gaps=np.array([v['gap'] for v in targets])
    duration=np.array([v['stop']-v['start'] for v in targets])
    keep,isolated,linked,both=groups_by_time(q)
    reportable={'greedy':np.repeat(keep,count),'isolated':np.repeat(isolated,count),
              'once':linked==1,'repeated':linked>1,'before':sides=='before','after':sides=='after',
              'near':gaps<1.,'far':gaps>=1.,'short':duration<.100,'long':duration>=.100}
    for k in np.unique(slots):
        reportable['omit_slot_'+str(k)]=slots!=k
    out=dict(contrasts=paired(h,count,source),greedy_windows=int(keep.sum()),
             isolated_windows=int(isolated.sum()),overlapping_target_pairs=int(both),
             appearances=np.bincount(linked),subsets={})
    for key,mask in reportable.items():
        s=report(rows[mask],unit[mask])
        out['subsets'][key]=dict(n=s['n'],model=s['hit'],files=len(set(sources[mask])),
            rival=s['principal']['name'],best=s['counts'][s['principal']['name']],
            hybrid=s['hybrid']['name'],hybrid_count=s['counts'][s['hybrid']['name']],
            gap=s['principal']['gap'])
        if key in ['greedy','once']:
            v=infer(rows[mask],unit[mask],sources[mask],True)
            out['subsets'][key]['CI']=v['principal']['ci']
    # Combine adjacent recordings to challenge the assumption of independence.
    # This is the hour in the source stem, not a reconstruction of physical time.
    hour=np.array([s[:16] for s in source])
    by_hour=infer(h['strict'],count,hour,True)
    out['hour_bootstrap']=dict(hours=len(set(hour)),ci=by_hour['principal']['ci'],
           leave_min=by_hour['principal']['leave_min'],leave_max=by_hour['principal']['leave_max'])
    return out
