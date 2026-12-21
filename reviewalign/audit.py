"""Independent frozen-parameter array scorer and sensitivity analysis."""
import argparse, itertools, hashlib, json, os
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
elif hasattr(os,'nice'):
    os.nice(10)
if not __debug__:
    raise RuntimeError('Assertions are required')
import numpy as np
from scipy.ndimage import convolve1d

HERE=Path(__file__).resolve().parent
FS=24414.0625
R=92
GROUPS=(1,2,5)
PAIRS=list(itertools.combinations(range(5),2))
P,Q=np.array(PAIRS).T
REVERSE=[PAIRS.index((4-j,4-i)) for i,j in PAIRS]
BASE=['central0','central2','central5','central10','central20','median20','mixed20','body20','nearest','loudest']
KINDS=['center','peak1','peak2','peak3','peak5','smooth1','smooth2','smooth3']
MIC=np.array([[682,-1060,775],[303,-1266,775],[682,-1434,775],[1020,-1266,775],[855,-1266,1265]],float)
ZERO={'mics':MIC,'offsets':np.zeros(5)}
PINS={
    'bench/crosswalk.npz':'6cdb21de020db15013da64f1ec0eaf78992c5eed3445d78cae2fbbfbfba8a236',
    'calibrate/predictions.json':'6902bd0744c2844ec826e780dfe23344dd9afb4c77c00ed64572cba9e5b270a8',
    'calibrate/PROTOCOL.md':'21d889167f341f68ebbcc02a03943d6b206b54e561d386112db634bca7ba68b2'}
PANEL={1:('2021-07-31',8307,395,3342,4),2:('2022-05-24',3830,101,624,3),5:('2023-07-10',926,15,0,4)}

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    raw=p.read_bytes()
    if p.suffix in ('.md','.json'):
        raw=raw.replace(b'\r\n',b'\n')
    return hashlib.sha256(raw).hexdigest()

def packet(p):
    with np.load(p,allow_pickle=False) as t:
        return dict(t)

def paths(arg):
    opts=[Path(arg)] if arg else [HERE.parent,HERE.parent.parent/'FlockTrace']
    for root in opts:
        if (root/'calibrate/PROTOCOL.md').exists():
            return root
    raise FileNotFoundError('Specify FlockTrace root')

def validate(root):
    for k,h in PINS.items():
        assert sha(root/k)==h,k
    d=root/'calibrate'
    seal=read(d/'predictions.json')
    for k,h in seal.items():
        if k.endswith(('.output.npz','configuration.json')):
            assert sha(d/'forecasts'/k)==h
    return packet(root/'bench/crosswalk.npz'),read(d/'forecasts/configuration.json')

def read_group(root,x,g):
    cal=root/'calibrate'
    prefix='bp%02d'%g
    filenames=dict(inputs='inputs/'+prefix+'.npz',output='forecasts/'+prefix+'.output.npz',
                   reference=prefix+'.reference.npy',result=prefix+'.result.json')
    h={f:sha(cal/f) for f in filenames.values()}
    a=packet(cal/filenames['inputs'])
    expected=packet(cal/filenames['output'])
    ref=np.load(cal/filenames['reference'],allow_pickle=False)
    result=read(cal/filenames['result'])
    ids=a['rows']
    first,n,m,derived,k=PANEL[g]
    assert len(set(ids))==len(ids)==n+512
    assert np.array_equal(ids[512:],expected['rows'])
    assert np.all(np.diff(ids[512:])>0) and min(ids)>=0 and max(ids)<len(x['path'])
    names=x['path'][ids].astype(str)
    assert len(set(names))==len(ids)
    assert all(f'/juvExpBP{g:02d}/' in s for s in names)
    stems=np.array([p.split('/')[-1].rsplit('_',1)[0] for p in names])
    days=np.array([s[3:13] for s in stems])
    assert np.all(days[:512]==first) and np.all(days[512:]>first)
    assert not set(stems[:512])&set(stems[512:]) and len(set(stems[512:]))==m
    listed=x['size'][ids[512:]]>0
    assert int((~listed).sum())==derived
    assert ref.shape==(n,) and min(ref)>=0 and max(ref)<k
    assert a['pos'].shape==(n+512,k,3) and np.isfinite(a['pos']).all()
    assert a['q'].shape==(n+512,2,10,2*R+1) and a['q'].dtype==np.int8
    assert a['s'].shape==a['q'].shape[:-1] and np.isfinite(a['s']).all() and (a['s']>0).all()
    assert a['ref'].shape==(n+512,10)
    return a,expected,ref,result,stems[512:],days[512:],listed,h

def blend(a,i):
    v=a['q'][i]*a['s'][i,...,None]
    w=v/(np.abs(v).max(-1,keepdims=True)+np.float32(.01))
    return np.float32(.48)*w[:,0]+np.float32(.52)*w[:,1]

def smooth(c,sigma):
    j=np.arange(-int(4*sigma+.5),int(4*sigma+.5)+1)
    kernel=np.exp(-.5*(j/sigma)**2)
    return convolve1d(c,kernel/kernel.sum(),axis=-1,mode='reflect')

def delays(pos,cfg):
    dist=np.linalg.norm(pos[:,:,None]-np.asarray(cfg['mics']),axis=3)
    t=dist*(FS/343000.)+np.array(cfg['offsets'])
    return t[:,:,P]-t[:,:,Q]

def sample(curve,delay):
    """Cubic Hermite interpolation with symmetric endpoint slopes."""
    p=np.clip(delay+R,1,2*R-1.00001)
    i=np.floor(p).astype(int)
    t=p-i
    t2=t*t
    a=t2*(3.-2*t)
    b=.5*t*(1-t)**2
    c=-.5*t2*(1-t)
    weights=np.stack((-b,1-a-c,a+b,c),axis=-1)
    v=curve[np.arange(len(i))[:,None,None,None],np.arange(10)[None,None,:,None],
            i[...,None]+np.arange(-1,3)]
    return np.mean(np.sum(weights*v,axis=-1),axis=-1)

def variants(curves,d):
    scores={'center':sample(curves[0],d)}
    ticks=np.rint(d).astype(int)[...,None]+R+np.arange(-5,6)
    nearby=curves[0][np.arange(len(d))[:,None,None,None],np.arange(10)[None,None,:,None],
                     ticks.clip(0,2*R)]
    for w in [1,2,3,5]:
        scores['peak'+str(w)]=nearby[...,5-w:6+w].max(-1).mean(-1)
    for k in (1,2,3):
        scores['smooth'+str(k)]=sample(curves[k],d)
    return scores

def first_day(a,baseline=ZERO):
    """Physical baseline with a single pass and no continuous optimization."""
    c=smooth(blend(a,slice(512)).astype(float),.95)
    d=np.rint(delays(a['pos'][:512].astype(float),baseline)).astype(int)
    score=[]
    for offset in range(-22,23):
        z=d+R+offset
        assert z.min()>=0 and z.max()<=2*R
        v=np.take_along_axis(c[:,None],z[...,None],axis=-1)[...,0]
        score.append(v.mean((0,1)))
    peaks=np.argmax(score,axis=0)-22
    # Complete graph least squares amounts to averaging signed differences.
    M=np.zeros((5,5))
    M[P,Q]=peaks; M[Q,P]=-peaks
    estimates=M.mean(1)
    return peaks,estimates-estimates[0]

def candidates(pos):
    d=np.linalg.norm(pos[:,:,None]-MIC,axis=3)
    separate=np.linalg.norm(pos[:,:,None]-pos[:,None],axis=3)
    sep=separate+np.eye(pos.shape[1])*1.e6
    return {'geom_high':pos[:,:,2],'geom_near':-d.min(2),
            'geom_center':-d.mean(2),'geom_far':d.min(2),
            'geom_isolated':sep.min(2),'geom_crowded':-sep.min(2)}

def predict(a,cfg,g,stems):
    own=cfg[str(g)]
    others=[cfg[str(j)] for j in GROUPS if j!=g]
    assert np.array_equal(own['offset']['mics'],MIC)
    peaks,ols=first_day(a)
    assert np.array_equal(peaks,own['joint']['pair_init'])
    trained=sample(smooth(blend(a,slice(512)),3),
                   delays(a['pos'][:512].astype(float),own['joint']))
    train_counts=np.bincount(trained.argmax(1),minlength=trained.shape[1])
    foreign_off=np.mean([v['offset']['offsets'] for v in others],0)
    foreign_cfg={k:np.mean([z['joint'][k] for z in others],0) for k in ('offsets','mics')}
    earlier=cfg['1']['joint']
    if g!=1:
        new_peak,new_clock=first_day(a,earlier)
    n=len(stems)
    order=np.argsort(stems,kind='stable')
    m=max(np.unique(stems,return_counts=True)[1])
    swap=np.zeros(n,dtype=int)
    swap[order]=np.roll(order,m)
    assert np.all(stems[swap]!=stems)
    chunks=[]
    for start in range(0,n,192):
        ix=np.arange(start,min(start+192,n))
        pos=a['pos'][ix+512].astype(float)
        v=blend(a,ix+512)
        c=[v]+[smooth(v,k) for k in range(1,4)]
        nominal=delays(pos,ZERO)
        full=delays(pos,own['joint'])
        scores=candidates(pos)
        scores['adaptive']=sample(c[3],full)
        for family,d in [('fixed',nominal),('offset',delays(pos,own['offset']))]:
            for key,s in variants(c,d).items():
                scores[family+'_'+key]=s
        scores['foreign']=np.mean([sample(c[3],delays(pos,z['joint'])) for z in others],axis=0)
        scores['uniform']=sample(c[3],delays(pos,own['uniform']))
        scores['shuffled_fit']=sample(c[3],delays(pos,own['shuffled']))
        scores['reverse']=sample(c[3][:,REVERSE,::-1],full)
        scores['deranged']=sample(smooth(blend(a,swap[ix]+512),3),full)
        scores['peak_pairs']=sample(c[3],nominal+peaks)
        scores['peak_clocks']=sample(c[3],nominal+(ols[P]-ols[Q]))
        scores['foreign_clocks']=sample(c[3],nominal+(foreign_off[P]-foreign_off[Q]))
        scores['foreign_geometry']=sample(c[3],delays(pos,foreign_cfg))
        if g!=1:
            given=delays(pos,earlier)
            scores['reuse_pairs']=sample(c[3],given+new_peak)
            scores['reuse_clocks']=sample(c[3],given+(new_clock[P]-new_clock[Q]))
        for j,z in zip([j for j in GROUPS if j!=g],others):
            scores['from_bp%02d'%j]=sample(c[3],delays(pos,z['joint']))
        chunks.append(scores)
    all_scores={k:np.concatenate([part[k] for part in chunks]) for k in chunks[0]}
    calls={k:x.argmax(axis=1) for k,x in all_scores.items()}
    calls['training_mode']=np.full(n,np.argmax(train_counts))
    for j in range(a['pos'].shape[1]):
        calls['slot_'+str(j)]=np.full(n,j)
    for j,k in enumerate(BASE):
        calls[k]=a['ref'][512:,j]
    params=dict(peaks=peaks,initial_ols=ols,foreign_offsets=foreign_off,train_counts=train_counts)
    if g!=1:
        params.update(reuse_peaks=new_peak,reuse_clocks=new_clock)
    return calls,all_scores['adaptive'],params

def families(nslot,names):
    nominal=BASE+['fixed_'+k for k in KINDS]+['slot_'+str(k) for k in range(nslot)]
    clocks=['offset_'+k for k in KINDS]
    core=nominal+clocks+['contrast','uniform','foreign']
    return dict(nominal=nominal,clock=clocks,learned=['contrast'],uniform=['uniform'],
           foreign=['foreign'],all_controls=core,
           no_slot=nominal[:-nslot],peak_pairs=['peak_pairs'],peak_clocks=['peak_clocks'],
           training_mode=['training_mode'],shuffled_fit=['shuffled_fit'],
           geometry_only=[k for k in names if k.startswith('geom_')],
           from_others=[k for k in names if k.startswith('from_bp')],
           outside_offsets=['foreign_clocks'],outside_parameters=['foreign_geometry'],
           **{k:[k] for k in names if k.startswith('reuse_')})

def joined(z,labels):
    key,ix,n=np.unique(labels,return_inverse=True,return_counts=True)
    by=np.zeros((len(key),z.shape[1]))
    np.add.at(by,ix,z)
    return by,n

def pct(x):
    return np.percentile(x,[2.5,97.5])

def draw(z,labels,names,fam,g):
    correct,n=joined(z,labels)
    m=len(n)
    per=correct/n[:,None]
    gen=np.random.default_rng(952731+g)
    call=[];record=[]
    for _ in range(20):
        w=gen.multinomial(m,[1/m]*m,size=1000)
        call.append((w@correct)/(w@n)[:,None])
        record.append(w@per/m)
    out={k:{} for k in fam}
    accuracy_ci={}
    for key,rate,boot in [('call',z.mean(0),np.concatenate(call)),
                          ('recording',per.mean(0),np.concatenate(record))]:
        accuracy_ci[key]=pct(boot[:,0])
        for family,keys in fam.items():
            f=[names.index(k) for k in keys]
            winner=f[np.argmax(rate[f])]
            out[family][key]=dict(accuracy=rate[0],best=rate[winner],rival=names[winner],
                     margin=rate[0]-rate[winner],ci=pct(boot[:,0]-boot[:,f].max(1)))
    return out,accuracy_ci

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=2e-13)

def verify(g,y,days,stems,listed,expected,ref,calls,score):
    slots=score.shape[1]
    names=list(expected['names'].astype(str))
    calls['contrast']=expected['neural'].argmax(1)
    assert np.isfinite(score).all() and np.isfinite(expected['neural']).all()
    err=np.abs(score-expected['physical'])
    assert err.max()<1.e-7
    sorted_scores=np.sort(score,axis=1)
    margin=sorted_scores[:,-1]-sorted_scores[:,-2]
    assert np.all(margin>2*err.max())
    assert np.array_equal(expected['physical'].argmax(1),calls['adaptive'])
    assert names[0]=='adaptive' and len(set(names))==len(names)
    assert np.array_equal(np.column_stack([calls[k] for k in names]),expected['calls'])
    names+=sorted(set(calls)-set(names))
    z=np.column_stack([calls[k]==y for k in names])
    fam=families(slots,names)
    n=len(z)
    assert ref['n']==n and ref['files']==len(set(stems))
    def compare(result,mask):
        assert result['n']==int(mask.sum())
        assert result['correct']=={k:int(z[mask,names.index(k)].sum()) for k in expected['names']}
    compare(ref['all'],np.ones(n,bool))
    compare(ref['listed'],listed)
    compare(ref['derived'],~listed)
    assert set(ref['by_slot'])==set(map(str,np.unique(y)))
    for k,obj in ref['by_slot'].items():
        compare(obj,y==int(k))
    cm=np.zeros((slots,slots),int)
    np.add.at(cm,(y,calls['adaptive']),1)
    assert np.array_equal(cm,ref['confusion'])
    observed=cm.sum(axis=1)>0
    macro=(cm.diagonal()[observed]/cm.sum(1)[observed]).mean()
    close(ref['macro'],macro)
    rank=np.lexsort((expected['rows'],-margin))
    for k,obj in ref['by_confidence'].items():
        selected=rank[:n*int(k)//100]
        assert len(selected)==obj['n'] and z[selected,0].sum()==obj['correct']
        assert len(set(stems[selected]))==obj['recordings']
        assert np.array_equal(np.bincount(y[selected],minlength=slots),obj['slots'])
        close(1-z[selected,0].mean(),obj['risk'])
    wins=0
    for d in np.unique(days):
        mask=days==d
        counts=z[mask].sum(0)
        item=dict(n=mask.sum(),correct=counts[0],learned=counts[names.index('contrast')])
        for f in ('clock','nominal'):
            item['best_'+f]=max(counts[names.index(k)] for k in fam[f])
        assert ref['by_day'][d]==item
        wins+=int(item['correct']>item['best_nominal'])
    vs,acc_ci=draw(z,stems,names,fam,g)
    close(ref['accuracy_interval'],acc_ci['call'])
    for k,methods in ref['vs'].items():
        for weighting,entry in methods.items():
            alt=vs[k][weighting]
            assert alt['rival']==entry['rival']
            for field in ('accuracy','best','margin','ci'):
                try:
                    close(alt[field],entry[field])
                except AssertionError:
                    print('disagreement',g,k,weighting,field,alt[field],entry[field],flush=True)
                    raise
    p=vs['nominal']
    test=dict(complete=n==PANEL[g][1],accuracy=z[:,0].mean()>=.70,macro=macro>=.60,
        gain=p['call']['margin']>=.05,call_interval=p['call']['ci'][0]>0,
        recording_interval=p['recording']['ci'][0]>0,day_wins=2*wins>len(set(days)),
        swap_loss=z[:,0].mean()-z[:,names.index('deranged')].mean()>=.15,
        reverse_loss=z[:,0].mean()-z[:,names.index('reverse')].mean()>=.15)
    decision='PASS' if all(test.values()) else 'STOP'
    clock=vs['clock']['call']['margin']>=.02 and min(t['ci'][0] for t in vs['clock'].values())>0
    assert test==ref['checks'] and decision==ref['decision'] and clock==ref['clock_advantage']
    report=dict(n=n,files=len(set(stems)),decisions_compared=expected['calls'].size,
        candidates=score.size,max_abs_error=err.max(),min_winning_margin=margin.min(),
        cm=cm,macro=macro,day_wins=wins,checks=test,decision=decision,clock_advantage=clock,
        accuracy_ci=acc_ci,paired=vs,correct=dict(zip(names,z.sum(0))))
    return report,z,names,fam

def stress(g,y,days,stems,z,names,fam,scores,pos):
    """Diagnostics generated after the protocol, preserving every supplied label."""
    nslots=scores.shape[1]; ix=names.index
    chosen=scores.argmax(1)
    margin=np.diff(np.sort(scores,axis=1)[:,-2:],axis=1).ravel()
    dist=np.linalg.norm(pos[:,:,None]-pos[:,None],axis=-1)+1.e6*np.eye(nslots)
    allrows=np.ones(len(y),bool)
    fixed=['adaptive','uniform','shuffled_fit','foreign','training_mode','peak_pairs','peak_clocks',
           'foreign_clocks','foreign_geometry','contrast']+fam['from_others']
    def summarize(rate):
        out={k:rate[ix(k)] for k in fixed}
        for f in ('nominal','clock','no_slot','geometry_only'):
            k=max(fam[f],key=lambda t:rate[ix(t)])
            out['best_'+f]=dict(method=k,rate=rate[ix(k)],lead=rate[0]-rate[ix(k)])
        return out
    def equal(mask,labels):
        a,b=joined(z[mask],labels[mask])
        return (a/b[:,None]).mean(0)
    def sub(mask):
        return dict(n=int(mask.sum()),files=len(set(stems[mask])),
             slots=np.bincount(y[mask],minlength=nslots),predicted=np.bincount(chosen[mask],minlength=nslots),
             median_margin=np.median(margin[mask]),median_nearest_mm=np.median(dist[mask].min((1,2))),
             call=summarize(z[mask].mean(0)),slot=summarize(equal(mask,y)))
    daily={}; byslot={}
    for d in np.unique(days):
        take=days==d
        daily[d]=sub(take)
        daily[d]['omit']=summarize(z[~take].mean(0))
    for j in np.unique(y):
        take=y==j
        byslot[int(j)]=dict(n=take.sum(),files=len(set(stems[take])),days=len(set(days[take])),
                            recall=summarize(z[take].mean(axis=0)))
    # Macro by day first gives the same total weight to each date, then
    # equal weight to all slots observed on that date.
    balanced=dict(date=equal(allrows,days),slot=equal(allrows,y),file=equal(allrows,stems),
             date_then_slot=np.mean([equal(days==d,y) for d in np.unique(days)],axis=0),
             file_then_slot=np.mean([equal(stems==f,y) for f in np.unique(stems)],axis=0))
    byfile,counts=joined(z,stems)
    leave=(z.sum(0)-byfile)/(len(y)-counts[:,None])
    gaps={'accuracy':leave[:,0]}
    for f in ('nominal','clock'):
        gaps[f]=leave[:,0]-leave[:,[ix(m) for m in fam[f]]].max(1)
    # Leave-one-recording macro recall using file by slot sufficient statistics.
    _,file_index=np.unique(stems,return_inverse=True)
    total=np.zeros((len(counts),nslots),int)
    correct=np.zeros_like(total)
    np.add.at(total,(file_index,y),1)
    np.add.at(correct,(file_index,y),z[:,0])
    remainder=total.sum(0)-total
    valid=remainder>0
    macro=np.divide(correct.sum(0)-correct,np.maximum(remainder,1))
    gaps['slot_macro']=macro.sum(1)/valid.sum(1)
    stats={k:[a.min(),a.max()] for k,a in gaps.items()}
    contrast={}
    for k in ['uniform','foreign','shuffled_fit','peak_pairs','training_mode']+fam['from_others']+[
            k for k in names if k.startswith('reuse_')]:
        same=z[:,0]==z[:,ix(k)]
        contrast[k]=dict(model_only=int((z[:,0]&~same).sum()),other_only=int((z[:,ix(k)]&~same).sum()),
            different_winners=None)
    # Whole-day resampling shows time clustering sensitivity, especially
    # when only a few calendar dates are present. No population inference.
    daily_n,dcount=joined(z,days)
    h=len(dcount)
    w=np.random.default_rng(11639+g).multinomial(h,[1/h]*h,size=20000)
    day_call=(w@daily_n)/(w@dcount)[:,None]
    day_equal=w@(daily_n/dcount[:,None])/h
    def ci(a):
        return dict(accuracy=pct(a[:,0]),
          nominal=pct(a[:,0]-a[:,[ix(k) for k in fam['nominal']]].max(1)),
          clock=pct(a[:,0]-a[:,[ix(k) for k in fam['clock']]].max(1)))
    return dict(balance={k:summarize(a) for k,a in balanced.items()},by_date=daily,by_slot=byslot,
        recording_weight_concentration=len(y)**2/sum(counts.astype(float)**2),
        largest_recording=int(counts.max()),leave_one_file=stats,
        fixed_contrasts=contrast,date_resampling=dict(call=ci(day_call),equal=ci(day_equal)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',nargs='?')
    args=parser.parse_args()
    root=paths(args.root)
    x,cfg=validate(root)
    out={}
    allrows=set()
    seals=dict(PINS)
    seals['calibrate/forecasts/configuration.json']=sha(root/'calibrate/forecasts/configuration.json')
    for g in GROUPS:
        a,e,y,r,st,days,available,h=read_group(root,x,g)
        assert not allrows.intersection(a['rows'])
        allrows.update(a['rows'])
        seals.update({'calibrate/'+k:v for k,v in h.items()})
        pred,s,params=predict(a,cfg,g,st)
        v,z,names,fam=verify(g,y,days,st,available,e,r,pred,s)
        sensitivity=stress(g,y,days,st,z,names,fam,s,a['pos'][512:].astype(float))
        for k,item in sensitivity['fixed_contrasts'].items():
            item['different_winners']=int(sum(pred['adaptive']!=pred[k]))
        out[str(g)]=dict(verification=v,exploratory=sensitivity,first_day=params)
        print(g,v['decision'],'clock gain',v['clock_advantage'],'max score difference',v['max_abs_error'],flush=True)
    if (HERE/'inputs.json').exists():
        assert read(HERE/'inputs.json')==seals,'Input digest differs from the audited version'
    physical=np.stack([a['verification']['paired']['nominal']['call']['accuracy'] for a in out.values()])
    mean={k:np.mean([a['verification']['paired'][k]['call']['margin'] for a in out.values()])
          for k in ('nominal','clock','foreign','uniform','peak_pairs','peak_clocks','training_mode')}
    results=dict(panels=out,equal_group_accuracy=physical.mean(),equal_group_mean_lead=mean,
             all_groups_pass=all(v['verification']['decision']=='PASS' for v in out.values()))
    for name,obj in [('replay',results),('inputs',seals)]:
        (HERE/(name+'.json')).write_bytes((json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,
                          default=lambda t:t.tolist())+'\n').encode('utf8'))
    print('All checks passed.')

if __name__=='__main__':
    main()
