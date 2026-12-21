"""After grading, verify the released reports against the independent arrays."""
import numpy as np
from inputs import read,sha,METHODS
from grade import arrange,infer

KEYS={'strict':'strict','six':'budget6','three':'budget3','time':'time',
      'strict_nearest':'strict_closest','time_nearest':'any_closest',
      'wide':'broad','forgiving':'grace'}

def verify(root,part,q,scored,result):
    path=root/'stream'/part/'result.json'
    r=read(path)
    assert r['part']==part and ('GO' if result['decision'] else 'STOP')==r['decision']
    counts,day,source=arrange(q)
    h,rows,win,conflicts=scored
    n=counts.sum()
    assert n==r['n'] and len(q)==r['windows'] and len(set(source))==r['recordings']
    assert set(r['controls'])==set(METHODS)
    for j,k in enumerate(METHODS):
        assert r['controls'][k]=={s:int(h[z][:,j].sum()) for s,z in KEYS.items()}, k
    for i,w in enumerate(q):
        tab=r['windows_table'][i]
        assert tab['day']==day[i] and tab['stem']==source[i] and tab['window']==w['id']
        assert tab['n']==counts[i]
        assert tab['hits']==dict(zip(METHODS,h['strict'][i]))
    items={t['item']:t for t in r['targets']}
    assert len(items)==len(r['targets'])==n
    clock_err=beak_err=0.
    alt=j=0
    for i,w in enumerate(q):
        used=set()
        for t in w['targets']:
            a=items[t['item']]
            assert a['window']==i and a['target']==t['slot']
            clock_err=max(clock_err,abs(a['onset']-t['lo']),abs(a['offset']-t['hi']))
            beak_err=max(beak_err,np.abs(a['mm']-t['beak']).max())
            g=a['winner']
            assert (g is not None)==rows[j,0]
            if g is not None:
                assert g not in used
                used.add(g)
                point=w['pred'][0,g]
                assert t['lo']<=point[0]<=t['hi'] and np.linalg.norm(point[1:]-t['beak'])<=75
                alt+=int(g!=win[j]-1)
            j+=1
    assert clock_err<5.01e-7 and beak_err<.00501, (clock_err,beak_err)
    for d,entry in r['by_date'].items():
        v=result['days'][d]
        assert entry['n']==v['n'] and entry['correct']==v['hit']
        assert entry['control']==v['counts'][entry['best']] and entry['best'] in v['principal']['ties']
    assert set(r['by_date'])==set(result['days'])
    for kind,statistic,fam in [('primary','strict','principal'),('equal_file','strict','principal'),
                               ('all_hybrids','strict','both'),('broad','grace','principal'),
                               ('half','budget6','principal')]:
        z=r[kind]
        calc=result['lock'] if statistic=='strict' else infer(h[statistic],counts,source,True)
        s=calc[fam]
        eq=kind=='equal_file'
        best=s['equal'] if eq else s
        assert z['top'] in best['ties']
        pairs=[(z['model'],calc['equal_accuracy' if eq else 'accuracy']),
               (z['rates'],calc['equal_accuracy_ci' if eq else 'accuracy_ci']),
               (z['ci'],s['equal_ci' if eq else 'ci']),(z['lead'],best['gap']),
               (z['baseline'],best['rate'])]
        for x,y in pairs:
            np.testing.assert_allclose(x,y,atol=2e-13,rtol=0.)
        j=METHODS.index(z['top'])
        f=h[statistic]
        file_gap=np.array([sum(f[source==k,0]-f[source==k,j]) for k in set(source)])
        assert z['frequencies']==[sum(file_gap>0),sum(file_gap==0),sum(file_gap<0)]
    strict=result['strict']
    checks=dict(complete=n>=400 and len(set(source))>=20,raw=strict['rate']>=.45,
        edge=strict['principal']['gap']>=.05,positive=result['lock']['principal']['ci'][0]>0,
        per_file=result['lock']['principal']['equal']['gap']>0,
        days=sum(d['principal']['gap']>0 for d in result['days'].values())>=2,
        **{v:g>=.20 for v,g in result['negative'].items()})
    assert checks==r['checks']
    return dict(result_sha256=sha(path),n=n,windows=len(q),clock_max_error_us=clock_err*1e6,
        coordinate_max_error_mm=beak_err,different_valid_winners=alt,
        method_totals_checked=len(KEYS)*len(METHODS),per_window_totals_checked=len(q)*len(METHODS),
        intervals_checked=10,days_checked=len(result['days']),checks=checks,decision=r['decision'])
