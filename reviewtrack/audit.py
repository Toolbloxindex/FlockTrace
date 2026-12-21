"""Independent frozen-model replay. No imports from the study or network access."""
import sys,os,io,json,hashlib,itertools
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
elif hasattr(os,'nice'):
    os.nice(10)
if not __debug__:
    raise RuntimeError('Assertions required')
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from scipy.spatial.distance import cdist
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent
BANK={1:'2021-07-31',2:'2022-05-24',5:'2023-07-10'}
DATES={'pilot-1':['2021-08-%02d'%j for j in range(2,9)],'stress-1':['2021-08-09'],
       'confirm-2':['2022-05-25','2022-05-26'],'confirm-5':['2023-07-11','2023-07-12']}
ORDER={1:[0,1,2,3],2:[0,1,2],5:[0,1,3,2]}
GROUP={d:g for g,d in BANK.items()}
GROUP.update({d:int(k[-1]) for k,v in DATES.items() for d in v})
CTRL=['boost_bones','forest_bones','forest_where','occupy_orient','occupy_xyz','roll_between','roll_within']
I,J=np.triu_indices(4,1)

def root_path():
    for root in ([Path(sys.argv[1])] if len(sys.argv)>1 else [HERE.parent,HERE.parent.parent/'FlockTrace']):
        if (root/'radio/TRACKING.md').is_file():
            return root
    raise FileNotFoundError('Specify FlockTrace root')

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def checksum(p):
    u=p.read_bytes()
    if p.suffix in ('.md','.py','.json'):
        u=u.replace(b'\r\n',b'\n')
    return sha(u)

def read(p):
    return json.loads(p.read_bytes())

def packet(p):
    with np.load(p,allow_pickle=False) as t:
        return dict(t)

def save(name,v):
    (HERE/(name+'.json')).write_bytes((json.dumps(v,indent=2,sort_keys=True,allow_nan=False,
             default=lambda q:q.tolist())+'\n').encode())

def norm(x):
    return np.sqrt(np.einsum('...i,...i->...',x,x))

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-6)

def radio(x):
    # Input in degrees and per-antenna power. No frequency feature.
    delta=np.deg2rad(x[...,I]-x[...,J])
    return np.concatenate([np.cos(delta),np.sin(delta),x[...,4:]/6],axis=-1)

def derive(root):
    """Retain center samples and motion summaries. Only read selected metadata."""
    columns=['audio_path','video_stem','n_frames','date','keypoints_3d','radio_frq']
    rf=['radio_'+s+c for s in ('theta','powR') for c in 'ABCD']
    decode=lambda v:np.load(io.BytesIO(v),allow_pickle=False)
    records={d:[] for d in GROUP}
    seen=set()
    for f in sorted((root/'cache/ordinary').glob('v33da-*.parquet')):
        t=pq.read_table(f,use_threads=False,pre_buffer=False,columns=columns+rf,
                filters=[('date','in',list(GROUP))])
        for r in t.to_pylist():
            d,p,h,n=r['date'],r['audio_path'],r['video_stem'],r['n_frames']
            assert d in GROUP and d in h and h in p and p not in seen
            seen.add(p)
            a=decode(r['keypoints_3d'])
            b=np.stack([decode(r[c]).T for c in rf],axis=-1)
            k=len(ORDER[GROUP[d]])
            assert a.shape==(n,k,5,3) and b.shape==(n,k,8)
            assert np.isfinite(a).all() and np.isfinite(b).all()
            marker=a[:,:,2].astype(float)
            visual=norm(np.diff(marker,axis=0)).mean(0)
            z=b.astype(float)
            chord=2*np.sin(np.diff(np.deg2rad(z[...,I]-z[...,J]),axis=0)/2)
            signal=np.hypot(norm(chord),norm(np.diff(z[...,4:],axis=0))/6).mean(0)
            i=n//2
            rail=np.abs(decode(r['radio_frq'])[:,i])>=749999.5
            records[d].append((h,int(Path(p).stem.rsplit('_',1)[1]),n,a[i].copy(),b[i].copy(),
                               signal,visual,rail))
    return records

def choose(value):
    """Solve each bijection. Reverse enumeration makes a lex-last tie win."""
    k=value.shape[1]
    P=np.array(list(itertools.permutations(range(k))))[::-1]
    total=sum(value[:,j,P[:,j]] for j in range(k))
    p=P[total.argmax(1)]
    gap=np.diff(np.sort(total,axis=1)[:,-2:],axis=-1).ravel()
    return p,gap

def lookup_intake(rows,d,base):
    files,frame,n,pose,signal,x,y,rail=map(np.asarray,zip(*rows))
    g=GROUP[d]; k=len(ORDER[g])
    archived=packet(base/'forecasts'/('day-'+d+'.npz'))
    corr=np.corrcoef(rankdata(x,axis=0).T,rankdata(y,axis=0).T)[:k,k:]
    motion=choose(corr[None])[0][0]
    known=d==BANK[g]
    P=pose[:,:,2]
    # Check that every candidate is unambiguously sortable independently
    # of the order in the raw metadata. Shuffle first, then sort tuples.
    j=np.random.default_rng(12849).random(P.shape[:2]).argsort(1)
    original=np.broadcast_to(ORDER[g],P.shape[:2])
    if known:
        perm=original
    else:
        perm=np.array([sorted(row,key=lambda a:tuple(P[i,a])) for i,row in enumerate(j)])
        assert np.all(norm(np.diff(P[np.arange(len(P))[:,None],perm],axis=1))>0)
    truth=np.argsort(perm,axis=1)[:,ORDER[g]]
    pose=pose[np.arange(len(P))[:,None],perm]
    xyz=pose[:,:,2].astype(float)
    head=unit(pose[:,:,1]-xyz);tail=unit(pose[:,:,3]-xyz)
    axis=np.concatenate((head,tail),axis=-1)
    assert np.array_equal(archived['recording'],files)
    assert np.array_equal(archived['pose'],pose) and np.array_equal(archived['pos'],xyz)
    assert np.array_equal(archived['axis'],axis)
    assert np.array_equal(archived['radio'][:,:,[2,3,4,5,11,12,13,14]],signal)
    assert np.array_equal(archived['pos'][np.arange(len(P))[:,None],truth],P[:,ORDER[g]])
    if not known:
        r=packet(base/'reference'/('reference-'+d+'.npz'))
        assert np.array_equal(r['order'],truth) and np.array_equal(r['joint'],motion)
        assert np.array_equal(r['counts'],n) and np.array_equal(r['rail'],rail)
        assert np.array_equal(r['correlations'],np.round(corr,7))
    return dict(pos=xyz,axis=axis,rf=radio(signal.astype(float)),pose=pose,files=files,
         frame=frame,n=n,truth=truth,motion=motion,corr=corr,rail=rail,
         u=np.concatenate((xyz/110.,axis/.8),axis=-1))

def verify_seals(root):
    base=root/'radio'
    pins={}
    for name in ['tracking.lock.json','train.lock.json','TRACKING.md','models/summary.json',
                 'forecasts/pilot.json','forecasts/stress.json','forecasts/confirm.json']:
        pins[name]=checksum(base/name)
    for k in ('pilot','stress','confirm'):
        path=base/'forecasts'/(k+'.json')
        for filename,digest in read(path).items():
            f=base/'forecasts'/filename
            assert digest==checksum(f)
    summary=read(base/'models/summary.json')
    train=read(base/'train.lock.json')
    bank=packet(base/'forecasts'/('day-'+BANK[1]+'.npz'))
    h=hashlib.sha256()
    for k in ('pos','axis','radio'):
        h.update(np.asarray(bank[k],dtype='<f4').tobytes(order='C'))
    h.update('\n'.join(bank['recording']).encode())
    assert h.hexdigest()==train['input']==summary['calibration']
    assert summary['source']==train['sources']
    for name,rec in summary['models'].items():
        assert checksum(base/'models'/name)==rec['sha256']
    for name,digest in {**read(base/'tracking.lock.json'),**summary['source']}.items():
        if name.startswith('radio/'):
            assert checksum(root/name)==digest,name
    for part,dates in DATES.items():
        p=base/'reference'/(part+'.json')
        r=read(p)
        pins['reference/'+p.name]=checksum(p)
        for day in dates:
            assert checksum(base/'reference'/('reference-'+day+'.npz'))==r['date'][day]['reference_sha']
    return pins

def neighbors(query,bank,k):
    """Exhaustive search in blocks, in place of the study's kd-tree."""
    flat=query.reshape((-1,query.shape[-1]))
    ids=[];dist=[];ties=0
    for start in range(0,len(flat),384):
        z=cdist(flat[start:start+384],bank,'sqeuclidean')
        hit=np.argpartition(z,k,axis=1)[:,:k+1]
        d=np.take_along_axis(z,hit,axis=1)
        order=np.argsort(d,axis=1)
        d=np.take_along_axis(d,order,axis=1)
        ids.append(np.take_along_axis(hit,order[:,:k],axis=1))
        dist.append(np.sqrt(d[:,:k]))
        ties+=np.any(np.diff(d,axis=1)==0,axis=1).sum()
    shape=query.shape[:-1]+(k,)
    return np.concatenate(ids).reshape(shape),np.concatenate(dist).reshape(shape),int(ties)

def lookup(bank,q):
    tables={}; assignments={}; ties={}
    for mode,col,scale in [('xyz','pos',110.),('orient','u',1.)]:
        idx,d,n=zip(*(neighbors(q[col]/scale,t/scale,24) for t in bank[col].swapaxes(0,1)))
        dist=np.stack(d,axis=1)
        tables[mode]=np.stack(idx,axis=1)
        tables[mode+'_min']=dist[...,0]*scale
        ties[mode]=sum(n)
        assignments['occupy_'+mode]=choose(-np.log(.015+dist.mean(-1)))[0]
    return tables,assignments,ties

def forward(bank,q):
    idx,d,ambiguous=zip(*(neighbors(q[:,j],bank[:,j],64) for j in range(bank.shape[1])))
    return np.stack(idx,1),np.stack(d,1),sum(ambiguous)

def evidence(pos,axis,dr,du,direction):
    """The 16 quantities specified by the frozen model."""
    l=np.log1p
    def relative(d):
        return d-np.min(d,axis=-1,keepdims=True)
    rd=norm(dr); geom=norm(du); mag=np.abs(dr)
    out=[l(norm(pos)/25),l(abs(pos[...,2])/25),l(norm(pos[...,:2])/25),
         norm(axis),norm(axis[...,:3]),norm(axis[...,3:]),l(rd),l(3*relative(rd)),
         l(mag.max(-1)),l(geom),l(relative(geom)),l(mag.mean(-1)),l(mag.std(-1)),
         l(norm(dr[...,:12])),l(norm(dr[...,-4:])),np.full_like(rd,direction)]
    return np.stack(out,-1).astype('f')

def design(bank,q,bankrf,testrf,fw,back,i,j):
    # i selects visual scenes, j selects radio scenes. Closed-set alignment has i=j.
    m=fw.shape[1]
    result=np.empty((len(i),m,m,2,16,16),dtype='f')
    for s in range(m):
        for o,nn in enumerate((fw[j,s,None,:16],back[i,s,:,:16])):
            dp=q['pos'][i,:,None]-bank['pos'][nn,s]
            da=q['axis'][i,:,None]-bank['axis'][nn,s]
            du=q['u'][i,:,None]-bank['u'][nn,s]
            dr=testrf[j,s,None,None]-bankrf[nn,s]
            # Forward radio distances are identical across the target candidates.
            dr=np.broadcast_to(dr,dp.shape[:-1]+(dr.shape[-1],))
            result[:,s,:,o]=evidence(dp,da,dr,du,int(o==0))
    return result

def predict(z,W):
    """NumPy inference. No Torch import, no test-time dropout."""
    def linear(x,key):
        h=x.reshape((-1,x.shape[-1]))@W[key+'.weight'].T
        if key+'.bias' in W:
            h+=W[key+'.bias']
        return h.reshape(x.shape[:-1]+(h.shape[-1],))
    def swish(x,key):
        h=linear(x,key)
        return h*expit(h)
    h=z
    for key in ('encode.0','encode.2','encode.4'):
        h=swish(h,key)
    u=np.concatenate((h.mean(axis=-2),h.max(axis=-2),h[...,0,:]),axis=-1).reshape(z.shape[:3]+(96,))
    a=linear(swish(u,'mix.0'),'mix.2')
    a=a-a.mean(-1,keepdims=True)
    a=a/np.sqrt((a*a).mean(-1,keepdims=True)+1.e-5)
    a=a*W['mix.3.weight']+W['mix.3.bias']
    h=np.concatenate([a]+[np.broadcast_to(a.mean(k,keepdims=True),a.shape) for k in (1,2)],axis=-1)
    return (linear(swish(a,'base.0'),'base.2')+linear(swish(h,'grade.0'),'grade.3'))[...,0]

def ensemble(z,weights):
    return sum(predict(z,w).astype(float) for w in weights)/len(weights)

def models(base,kind):
    out=[packet(base/'models'/f'{kind}-{j}.npz') for j in [77123,221109,613921]]
    assert all(sum(x.size for x in m.values())==11201 for m in out)
    return out

def view(base,d):
    a=packet(base/'forecasts'/('day-'+d+'.npz'))
    a['rf']=radio(a['radio'][:,:,[2,3,4,5,11,12,13,14]].astype(float))
    a['u']=np.concatenate((a['pos']/110.,a['axis']/.8),axis=-1)
    return a

def lagged(q):
    # Frozen controls and a strict past-only, most-recent-clip diagnostic.
    src=q['files']; frame=q['frame']
    n=len(src); identity=np.arange(n)
    within=identity.copy()
    between=identity.copy()
    previous=identity.copy()
    sorted_rows=np.argsort(src,kind='stable')
    between[sorted_rows]=np.roll(sorted_rows,n//2)
    for f in np.unique(src):
        ii=np.flatnonzero(src==f)
        within[ii]=np.roll(ii,len(ii)//2)
        time=ii[np.argsort(frame[ii])]
        assert np.all(np.diff(frame[time])>0)
        previous[time[1:]]=time[:-1]
    return dict(roll_within=within,roll_between=between,previous=previous)

def rules(bank,q,h,dist,kind):
    pred={}
    tag=np.arange(h.shape[1])[None,:,None]
    seen=bank['pos'][h,tag]
    median=np.median(seen[:,:,:5],axis=2)
    u=bank['axis'][h,tag]
    for i in range(0,len(h),160):
        s=slice(i,i+160)
        gp=norm(q['pos'][s,None,:,None]-seen[s,:,None])
        ga=norm(q['axis'][s,None,:,None]-u[s,:,None])
        penalty=(dist[s,:,None]-dist[s,:,None,:1])/.37
        w=np.exp(-penalty)/(1+(gp/75)**2)**2
        scores={'nearest':-gp[...,0]}
        for k in (4,16,64):
            scores['space'+str(k)]=np.log(w[...,:k].sum(-1))
            scores['oriented'+str(k)]=np.log((w[...,:k]/(1+(ga[...,:k]/.63)**2)).sum(-1))
        for key,z in scores.items():
            pred.setdefault(kind+'_'+key,[]).append(choose(z)[0])
    aux={kind+'_position':seen[:,:,0],kind+'_median':median,kind+'_gap':dist[:,:,0]}
    return {k:np.concatenate(v) for k,v in pred.items()},aux

def evaluate_neighborhoods(base,bank,q,d):
    assert set(q['files']).isdisjoint(bank['files'])
    arch=packet(base/'forecasts'/('guess-'+d+'.npz'))
    methods=list(arch['method'])
    tables,pred,ties=lookup(bank,q)
    shifts=lagged(q)
    ids=np.arange(len(q['files']))
    changes={}
    k=q['pos'].shape[1]
    p,r=np.triu_indices(k,1)
    mind=norm(q['pos'][:,p]-q['pos'][:,r]).min(1)
    assert np.array_equal(mind.astype('f'),arch['separation'])
    aux={'fixed':np.broadcast_to(np.median(bank['pos'],0),q['pos'].shape)}
    max_discrepancy=None
    for kind,cols in [('both',slice(None)),('power',slice(12,None)),('phase',slice(12))]:
        W=models(base,kind)
        a=bank['rf'][...,cols]; b=q['rf'][...,cols]
        fw,dist,ties[kind]=forward(a,b)
        simple,additional=rules(bank,q,fw,dist,kind)
        pred.update(simple); aux.update(additional)
        todo={'joint':ids,**shifts} if kind=='both' else {'net_'+kind:ids}
        for name,source in todo.items():
            matrices=[]
            for j in range(0,len(ids),160):
                i=ids[j:j+160]
                z=design(bank,q,a,b,fw,tables['orient'],i,source[i])
                y=ensemble(z,W)
                if name=='joint' and j==0:
                    # Blindly relabel both sides, then check equivariance.
                    g=np.random.default_rng(719)
                    left,right=g.permutation(k),g.permutation(k)
                    trial=ensemble(z[:8,left][:,:,right],W)
                    np.testing.assert_allclose(trial,y[:8,left][:,:,right],atol=2.e-5,rtol=0.)
                matrices.append(y)
            mat=np.concatenate(matrices)
            pred[name],gap=choose(mat)
            if name=='joint':
                max_discrepancy=float(np.abs(mat-arch['logit']).max())
                max_margin=float(np.abs(gap-arch['margin']).max())
    for name,value in aux.items():
        changes[name]=int((arch[name]!=value.astype('f')).sum())
    diff={k:int(np.any(v!=arch['assignment'][:,methods.index(k)],axis=1).sum())
                    for k,v in pred.items() if k!='previous'}
    usable=(shifts['previous']!=ids)
    prev_frame=q['frame'][shifts['previous']]
    dt=q['frame']-prev_frame
    assert np.array_equal(usable,dt>0)
    # Exact calibration pose and test pose distances to own and any tag.
    all_dist=tables['xyz_min']
    rows=np.arange(len(ids))[:,None]
    proper=all_dist[rows,np.arange(k),q['truth']]
    anytag=all_dist.min(1)
    roll={k:dict(fixed=int((z==ids).sum()),same_file=int((q['files'][z]==q['files']).sum()))
          for k,z in shifts.items() if k!='previous'}
    report=dict(logit_max=max_discrepancy,margin_max=max_margin,ties=ties,
           assignment_mismatches=diff,auxiliary_mismatches=changes,roll=roll)
    return report,dict(previous=np.all(pred['previous']==q['truth'],1),dt=dt,own=proper,any=anytag)

def frozen_raw(root):
    base=root/'radio'
    pins=verify_seals(root)
    if (HERE/'inputs.json').exists():
        assert pins==read(HERE/'inputs.json')
    z=derive(root)
    q={d:lookup_intake(t,d,base) for d,t in z.items()}
    for g,d in BANK.items():
        assert not any(set(q[d]['files'])&set(q[t]['files']) for t in q if t!=d)
    print('Raw reference checks',sum(len(v['files']) for v in q.values()),flush=True)
    save('inputs',pins)
    return q

def network_check(root):
    q=frozen_raw(root)
    base=root/'radio'
    results={};controls={}
    for part,dates in DATES.items():
        bank=q[BANK[int(part[-1])]]
        for d in dates:
            r,s=evaluate_neighborhoods(base,bank,q[d],d)
            results[d]=r
            controls.update({d+'_'+k:v for k,v in s.items()})
            print(d,r['logit_max'],{k:v for k,v in r['assignment_mismatches'].items() if v},
                   {k:v for k,v in r['auxiliary_mismatches'].items() if v},r['ties'],flush=True)
    save('networks',results)
    return results,controls
