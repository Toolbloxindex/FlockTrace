"""Independent, date-bounded radio verification. No study imports."""
import os,sys,hashlib,itertools,json,io
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
elif hasattr(os,'nice'):
    os.nice(10)
if not __debug__:
    raise RuntimeError('Assertions required')
import numpy as np
from scipy.stats import rankdata
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent
DATES=('2021-08-01','2022-05-24','2023-07-10')
EXPECTED=((0,1,2,3),(0,1,2),(0,1,3,2))
PH=['radio_theta'+k for k in 'ABCD']
PW=['radio_powR'+k for k in 'ABCD']
COLS=['audio_path','video_stem','date','n_frames','keypoints_3d']+PH+PW
LEFT,RIGHT=np.triu_indices(4,1)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def select_root():
    opts=[Path(sys.argv[1])] if len(sys.argv)>1 else [HERE.parent,HERE.parent.parent/'FlockTrace']
    for p in opts:
        if (p/'radio/PROTOCOL.md').is_file():
            return p
    raise FileNotFoundError('Specify FlockTrace root')

def read_raw(root):
    data={d:{} for d in DATES}
    arr=lambda x:np.load(io.BytesIO(x),allow_pickle=False).astype(float)
    for p in sorted((root/'cache/ordinary').glob('v33da-*.parquet')):
        table=pq.read_table(p,columns=COLS,filters=[('date','in',list(DATES))],
                           use_threads=False,pre_buffer=False)
        assert set(table['date'].to_pylist())<=set(DATES)
        for r in table.to_pylist():
            d,pth,n,src=r['date'],r['audio_path'],r['n_frames'],r['video_stem']
            assert pth not in data[d] and src in pth and d in src
            k=len(EXPECTED[DATES.index(d)])
            pts=arr(r['keypoints_3d'])
            assert pts.shape==(n,k,5,3) and np.isfinite(pts).all()
            backpack=pts[:,:,2].copy()
            phase=np.stack([arr(r[t]).T for t in PH],axis=-1)
            power=np.stack([arr(r[t]).T for t in PW],axis=-1)
            assert phase.shape==power.shape==(n,k,4)
            assert np.isfinite(phase).all() and np.isfinite(power).all()
            frame=int(Path(pth).stem.rsplit('_',1)[1])
            data[d][pth]=(src,frame,backpack,phase,power)
    return data

def panel(raw,paths):
    assert set(raw)==set(paths) and len(paths)==len(raw)
    src,frame,pos,ph,powr=zip(*(raw[p] for p in paths))
    files=np.array(src); n=np.array(list(map(len,pos)))
    packs=[]
    for frames in np.unique(n):
        take=np.flatnonzero(n==frames)
        xyz,theta,power=(np.stack([v[i] for i in take]) for v in (pos,ph,powr))
        packs.append((take,xyz,theta,power))
    return files,np.array(frame),n,packs

def norms(x):
    return np.sqrt(np.square(x).sum(-1))

def original(n,packs):
    k=packs[0][1].shape[2]
    store={name:np.zeros((len(n),k)) for name in ('joint','body','power','phase')}
    for rows,x,theta,p in packs:
        # Chord-length identity gives a real-valued independent replay.
        angles=np.deg2rad(theta[...,LEFT]-theta[...,RIGHT])
        chord=2*np.sin(np.diff(angles,axis=1)/2)
        r=norms(chord)
        a=norms(np.diff(p,axis=1))
        store['body'][rows]=norms(np.diff(x,axis=1)).mean(1)
        store['joint'][rows]=np.hypot(r,a/6).mean(1)
        store['phase'][rows]=r.mean(1)
        store['power'][rows]=a.mean(1)
    return store

def normalized(t,axis):
    r=rankdata(t,axis=axis)
    r-=r.mean(axis,keepdims=True)
    s=np.sqrt(np.sum(r*r,axis=axis,keepdims=True))
    return r/np.where(s==0,1,s)

def correlation(x,y):
    return normalized(x,0).T@normalized(y,0)

def perms(k):
    return np.array(list(itertools.permutations(range(k))))

def summarize(a):
    k=len(a); allp=perms(k); rows=np.arange(k)
    e=a[rows,allp].mean(-1)
    idx=np.argsort(-e,kind='stable')
    m=allp[idx[0]]
    win=a[rows,m]
    other=a.copy();other[rows,m]=-np.inf
    return dict(order=m.tolist(),mean=e[idx[0]],runner=e[idx[1]],gap=e[idx[0]]-e[idx[1]],
                minimum=win.min(),weakest_row=(win-other.max(1)).min(),matrix=a,
                identity_mean=np.diag(a).mean())

def close(r,q):
    for k in q:
        if k=='order':
            assert q[k]==r[k]
        else:
            np.testing.assert_allclose(r[k],q[k],rtol=0,atol=5.1e-8 if k=='matrix' else 1.e-11)

def halves(files):
    keys,ix,counts=np.unique(files,return_inverse=True,return_counts=True)
    labels=np.zeros(len(keys),int)
    total=np.zeros(2,int)
    for i in sorted(range(len(keys)),key=lambda i:(-counts[i],digest(keys[i].encode()))):
        j=total.argmin()
        labels[i]=j
        total[j]+=counts[i]
    return labels[ix]

def registered(files,store):
    x=store['joint']; y=store['body']
    result={name:summarize(correlation(store[name],y)) for name in ('phase','power','joint')}
    indices=np.arange(len(x))
    for f in set(files):
        ii=np.flatnonzero(files==f)
        indices[ii]=np.roll(ii,len(ii)//2)
    result['shifted']=summarize(correlation(x[indices],y))
    split=halves(files)
    result['halves']=[summarize(correlation(x[split==s],y[split==s])) for s in (0,1)]
    return result

def within(u,v):
    # Rank along time separately within each clip, stream and track.
    # Constant series contribute zero evidence rather than a dropped clip.
    return np.einsum('bti,btj->bij',normalized(u,1),normalized(v,1))

def variant(n,packs):
    k=packs[0][1].shape[2]
    all_scores={}; profiles=[None]*len(n)
    power=np.zeros((len(n),k)); move=np.zeros_like(power)
    location=np.zeros((len(n),k,3))
    def add(key,ix,u,v):
        if key not in all_scores:
            all_scores[key]=np.full((len(n),k,k),np.nan)
        all_scores[key][ix]=within(u,v)
    for ix,x,_,p in packs:
        location[ix]=np.median(x,axis=1)
        y=norms(x[:,2:]-x[:,:-2])
        move[ix]=np.median(y,axis=1)
        delta=p[:,2:]-p[:,:-2]
        def contrast(v):
            # RMS power changes after removing common antenna drift.
            return v.std(-1)
        u=contrast(delta)
        power[ix]=np.median(u,axis=1)
        if u.shape[1]<4:
            continue
        A=normalized(u,1)
        B=normalized(y,1)
        for i,j in enumerate(ix):
            profiles[j]=(A[i],B[i])
        add('aligned',ix,u,y)
        add('reversed',ix,u[:,::-1],y)
        add('remove_shared_motion',ix,u-u.mean(2,keepdims=True),y-y.mean(2,keepdims=True))
        for a,label in enumerate('ABCD'):
            add('without_'+label,ix,contrast(np.delete(delta,a,axis=-1)),y)
        if u.shape[1]>=8:
            for lag in range(-2,3):
                # Positive lag samples the radio after the corresponding image pair.
                add('lag_'+str(lag),ix,u[:,2+lag:u.shape[1]-2+lag],y[:,2:-2])
    return all_scores,power,move,location,profiles

def file_means(scores,files):
    keys,j,n=np.unique(files,return_inverse=True,return_counts=True)
    t=np.zeros((len(keys),)+scores.shape[1:])
    np.add.at(t,j,scores)
    return keys,t/n[:,None,None]

def on_map(a,mapping):
    return a[...,np.arange(len(mapping)),list(mapping)].mean(-1)

def bootstrap(t,mapping,seed):
    # Fixed target vs reselected strongest rival on each recording draw.
    k=len(mapping)
    p=perms(k)
    j=int(np.flatnonzero(np.all(p==mapping,axis=1))[0])
    x=t[:,np.arange(k),p].mean(-1)
    w=np.random.default_rng(seed).multinomial(len(x),[1./len(x)]*len(x),size=10000)
    estimates=w@x/len(x)
    best=estimates[:,j]
    gap=best-np.delete(estimates,j,1).max(1)
    interval=lambda v:np.percentile(v,[2.5,97.5])
    return dict(observed=interval(best),gap=interval(gap),stable=np.mean(gap>0),
                vs_identity=interval(best-estimates[:,0]))

def scores_by_source(values,files,mapping,seed):
    reports={}
    blocks={}
    for key,v in values.items():
        valid=np.isfinite(v).all((1,2))
        keys,t=file_means(v[valid],files[valid])
        s=summarize(t.mean(0))
        reports[key]=dict(n=valid.sum(),files=len(keys),at_map=on_map(t.mean(0),mapping),
                          clip_weighted=on_map(v[valid].mean(0),mapping),**s)
        blocks[key]=t
    t=blocks['aligned']
    r=reports['aligned']
    r['bootstrap']=bootstrap(t,mapping,seed)
    r['time_halves']=[summarize(q.mean(0)) for q in np.array_split(t,2)]
    r['omit_one_stable']=sum(summarize(t.sum(0)-q)['order']==list(mapping) for q in t)
    r['reversal_drop']=on_map((t-blocks['reversed']).mean(0),mapping)
    each=[summarize(q) for q in t]
    r['source_wins']=sum(q['order']==list(mapping) and q['gap']>1.e-12 for q in each)
    r['source_tied_best']=sum(q['gap']<=1.e-12 for q in each)
    r['source_better_than_identity']=sum(on_map(q,mapping)>np.diag(q).mean()+1.e-12 for q in t)
    return reports

def matched(files,frame,n,location,power,move,mapping,profiles=None):
    # For each target separately, greedily take nearby positions in the
    # same source, disjoint clips, similar lengths, at least 47 frames apart.
    # No power or displacement statistic enters pair selection.
    k=len(mapping)
    raw=[[] for _ in range(k)]
    per_file=[[] for _ in range(k)]
    distances=[[] for _ in range(k)]
    cross=[[] for _ in range(k)]
    for key in np.unique(files):
        ids=np.flatnonzero(files==key)
        a,b=np.triu_indices(len(ids),1)
        i,j=ids[a],ids[b]
        valid=(np.abs(frame[i]-frame[j])>=47)&(np.abs(n[i]-n[j])<=2)
        if profiles is not None:
            valid&=(n[i]>=6)&(n[i]==n[j])
        i,j=i[valid],j[valid]
        if len(i)==0:
            continue
        d=norms(location[i]-location[j])
        for track in range(k):
            near=np.flatnonzero(d[:,track]<=60)
            taken=set()
            choice=[]
            for h in near[np.argsort(d[near,track],kind='stable')]:
                if i[h] not in taken and j[h] not in taken:
                    taken.update([i[h],j[h]])
                    choice.append(h)
            if choice:
                a,b=i[choice],j[choice]
                value=np.sign(power[a]-power[b])*np.sign(move[a,track]-move[b,track])[:,None]
                distances[track].extend(d[choice,track].tolist())
                raw[track].extend(value)
                per_file[track].append(value.mean(0))
                if profiles is not None:
                    matched_profile=[]
                    for l,r in zip(a,b):
                        u,y=profiles[l]
                        v,z=profiles[r]
                        # Same-length pairs, evaluated in both directions.
                        own=(u.T@y[:,track]+v.T@z[:,track])/2
                        other=(v.T@y[:,track]+u.T@z[:,track])/2
                        matched_profile.append(np.stack([own,other]))
                    cross[track].extend(matched_profile)
    def score(samples):
        return summarize(np.stack([np.mean(z,axis=0) for z in samples],axis=1))
    if profiles is not None:
        aligned,swapped=np.stack([np.mean(z,axis=0) for z in cross],axis=-1)
        return dict(pairs=list(map(len,cross)),sources=list(map(len,per_file)),
              median_mm=[np.median(t) for t in distances],aligned=summarize(aligned),
              swapped=summarize(swapped),at_map=on_map(aligned,mapping),
              control_at_map=on_map(swapped,mapping),delta=on_map(aligned-swapped,mapping))
    return dict(pairs=list(map(len,raw)),sources=list(map(len,per_file)),
                median_mm=[np.median(t) for t in distances],pair_weighted=score(raw),file_weighted=score(per_file))

def timing(files,values,mapping,seed):
    mask=np.isfinite(values['lag_0']).all((1,2))
    seq=[]
    for delay in range(-2,3):
        v=values['lag_'+str(delay)]
        assert np.array_equal(mask,np.isfinite(v).all((1,2)))
        keys,t=file_means(v[mask],files[mask])
        seq.append(t[:,np.arange(len(mapping)),list(mapping)])
    panel=np.stack(seq,axis=1)
    w=np.random.default_rng(seed).multinomial(len(keys),[1./len(keys)]*len(keys),size=10000)
    gap=panel.mean(2)-panel.mean(2)[:,2,None]
    return dict(order=list(range(-2,3)),by_stream=panel.mean(0).T,files=len(keys),n=mask.sum(),
          minus_zero=gap.mean(0),interval=np.percentile(w@gap/len(keys),[2.5,97.5],axis=0),
          higher_files=(gap>0).sum(0))

def reduced(files,frame,n,values,mapping):
    # Conservative thinning to at most one clip per second.
    ids=[]
    for key in np.unique(files):
        stop=-np.inf
        f=np.flatnonzero(files==key)
        for i in f[np.argsort(frame[f])]:
            if frame[i]>=stop and n[i]>=6:
                ids.append(i)
                stop=frame[i]+47
    keys,t=file_means(values['aligned'][ids],files[ids])
    return dict(n=len(ids),sources=len(keys),**summarize(t.mean(0)))

def inspect(root,d,raw,mapping):
    base=root/'radio'
    path=base/(d+'.npz')
    report=json.loads((base/(d+'.json')).read_bytes())
    assert report['date']==d and digest(path.read_bytes())==report['sha']
    with np.load(path,allow_pickle=False) as t:
        ref=dict(t)
    files,frame,n,packs=panel(raw,ref['path'])
    metadata_order=np.array_equal(list(raw),ref['path'])
    assert np.array_equal(files,ref['files'])
    assert len(files)==report['n'] and len(set(files))==report['files']
    assert np.array_equal(np.bincount(halves(files)),report['sizes'])
    base_data=original(n,packs)
    err={k:float(np.max(np.abs(v-ref[k]))) for k,v in base_data.items()}
    assert max(err.values())<1.e-11
    check=registered(files,base_data)
    for k in ('phase','power','joint','shifted'):
        close(check[k],report[k])
    for a,b in zip(check['halves'],report['halves']):
        close(a,b)
    joint=check['joint']
    assert joint['order']==list(mapping)
    shift=on_map(check['shifted']['matrix'],mapping)
    loss=joint['mean']-shift
    meta_shift=None
    if not metadata_order:
        ix={s:j for j,s in enumerate(ref['path'])}
        order=[ix[k] for k in raw]
        meta=registered(files[order],{k:v[order] for k,v in base_data.items()})
        meta_shift=on_map(meta['shifted']['matrix'],mapping)
    assert abs(report['shifted_at_original']-shift)<1.e-11 and abs(report['collapsed']-loss)<1.e-11
    gates=dict(coverage=len(n)>=1000 and len(set(files))>=20 and min(report['sizes'])>=400,
               positive=joint['mean']>=.42 and joint['minimum']>=.27,
               specific=joint['gap']>=.075 and joint['weakest_row']>=.12,
               stable=all(e['order']==joint['order'] for e in check['halves']),timing=loss>=.25)
    assert gates==report['gates'] and all(gates.values())==report['pass']
    v,power,move,loc,profiles=variant(n,packs)
    scores=scores_by_source(v,files,mapping,12345)
    return dict(n=len(files),files=len(set(files)),max_error=err,pass_checks=gates,loss=loss,
                original_order=metadata_order,independent_shift=shift if metadata_order else meta_shift,
                registered=check,within=scores,timing=timing(files,v,mapping,31052),
                thinned=reduced(files,frame,n,v,mapping),position=matched(files,frame,n,loc,power,move,mapping),
                exchange=matched(files,frame,n,loc,power,move,mapping,profiles))

def main():
    root=select_root()
    data=read_raw(root)
    inputs={}
    for name in ['PROTOCOL.md']+[d+e for d in DATES for e in ('.npz','.json')]:
        raw=(root/'radio'/name).read_bytes()
        inputs[name]=digest(raw if name.endswith('.npz') else raw.replace(b'\r\n',b'\n'))
    if (HERE/'inputs.json').exists():
        assert inputs==json.loads((HERE/'inputs.json').read_bytes())
    result={}
    for d,mapping in zip(DATES,EXPECTED):
        result[d]=inspect(root,d,data[d],mapping)
        y=result[d]['within']['aligned']
        print(d,'within-clip map',y['order'],'gap',round(float(y['gap']),4),flush=True)
    for name,obj in [('replay',result),('inputs',inputs)]:
        (HERE/(name+'.json')).write_bytes((json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,
                   default=lambda t:t.tolist())+'\n').encode())

if __name__=='__main__':
    main()
