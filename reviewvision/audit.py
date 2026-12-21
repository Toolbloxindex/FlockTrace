"""Independent, caller-free camera alignment audit. No study imports."""
import os,sys,io,json,hashlib,itertools
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
elif hasattr(os,'nice'):
    os.nice(10)
if not __debug__:
    raise RuntimeError('Assertions required')
import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent
ORIGINS={'top':(994,724),'back':(994,0)}
GROUPS=(1,2,5)
SHIFTS=np.array(list(itertools.product(range(-96,97,8),repeat=2)))
RADIUS=np.linalg.norm(SHIFTS,axis=1)
ZERO=int(np.argmin(RADIUS))

def read(p):
    return json.loads(p.read_bytes())

def digest(data):
    return hashlib.sha256(data).hexdigest()

def root_path(arg):
    opts=[Path(arg)] if arg else [HERE.parent,HERE.parent.parent/'FlockTrace']
    for p in opts:
        if (p/'vision/videos.json').is_file():
            return p
    raise FileNotFoundError('Specify FlockTrace root')

def write(name,obj):
    data=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,default=lambda x:x.tolist())
    (HERE/name).write_bytes((data+'\n').encode())

def load(root):
    p=root/'vision/videos.json'
    assert digest(p.read_bytes().replace(b'\r\n',b'\n'))=='6969053df909923c1ab01a3f616edf84a0690c72e4338dd252ea096d395f5b10'
    videos=read(p)
    for k in ('video_stem','audio_path','video_path','sha'):
        assert len(set(t[k] for t in videos))==108==len(videos)
    wanted={r['audio_path']:r for r in videos}
    assert sorted(set(v['k'] for v in videos))==list(GROUPS)
    cols=['date','experiment','video_stem','video_path','audio_path','n_frames']
    pts=['keypoints_2d_'+k for k in ORIGINS]
    seen=set()
    for f in sorted((root/'cache/ordinary').glob('v33da-*.parquet')):
        t=pq.read_table(f,use_threads=False,pre_buffer=False,columns=cols+pts,
                        filters=[('audio_path','in',list(wanted))])
        for r in t.to_pylist():
            u=wanted[r['audio_path']]
            assert all(u[k]==r[k] for k in cols) and u['sha'] not in seen
            seen.add(u['sha'])
            assert u['experiment']=='juvExpBP%02d'%u['k']
            for name in ORIGINS:
                a=np.load(io.BytesIO(r['keypoints_2d_'+name]),allow_pickle=False)
                assert a.shape==(u['n_frames'],3 if u['k']==2 else 4,5,2)
                u[name]=a.astype(float)
    assert len(seen)==108
    return videos

def edge(frame):
    assert (frame.width,frame.height)==(2976,2016)
    assert frame.format.name in ('yuv420p','yuvj420p')
    p=frame.planes[0]
    y=np.frombuffer(p,np.uint8).reshape(frame.height,p.line_size)[:,:frame.width]
    # Coordinates (4j+2,4i+2). The last sample on each axis is omitted.
    center=slice(2,-4,4); lo=slice(0,-4,4); hi=slice(4,None,4)
    h=np.abs(y[center,lo].astype(np.int16)-y[center,hi])
    v=np.abs(y[lo,center].astype(np.int16)-y[hi,center])
    integral=np.pad(np.minimum(h+v,80),((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    return (integral[13:,13:]-integral[:-13,13:]-integral[13:,:-13]+integral[:-13,:-13])

def decode(root,r,info):
    f=root/'cache/footage'/(r['sha']+'.mp4')
    assert f.stat().st_size==r['size'] and digest(f.read_bytes())==r['sha']
    n=r['n_frames']
    assert 4<=n<=17
    chosen=np.rint(np.linspace(0,n-1,min(n,8))).astype(int)
    ix=(len(chosen)-1)//2
    assert info['selected']==chosen.tolist() and info['slot']==ix and info['frame']==chosen[ix]
    output=None
    with av.open(str(f)) as vid:
        stream=vid.streams.video[0]
        stream.codec_context.thread_count=1
        for j,frame in enumerate(vid.decode(stream)):
            if j==chosen[ix]:
                output=edge(frame)
    assert output is not None and j+1==info['actual']==n
    return output,chosen[ix]

def win(a):
    # For each possible frame assignment, the half-tie rank vs all other frames.
    a=np.asarray(a)
    ix=np.argsort(a,axis=-1,kind='stable')
    sa=np.take_along_axis(a,ix,axis=-1)
    ranks=np.arange(12)
    start=np.r_[True,np.zeros(11,bool)]|np.concatenate(
        (np.zeros_like(sa[...,:1],bool),sa[...,1:]!=sa[...,:-1]),axis=-1)
    end=np.concatenate((start[...,1:],np.ones_like(start[...,:1],bool)),axis=-1)
    first=np.maximum.accumulate(np.where(start,ranks,0),axis=-1)
    last=np.minimum.accumulate(np.where(end,ranks,11)[...,::-1],axis=-1)[...,::-1]
    return np.take_along_axis((first+last)/22.,np.argsort(ix,axis=-1),axis=-1)

def challenge(images,points,origin):
    # Require each landmark patch to exist for every proposed placement.
    offsets=np.vstack([SHIFTS+origin,[0,0]])
    # floor(pixel/4) is the nearest lattice point, resolving exact midpoints up.
    raw=points[...,None,:]+offsets
    grid=np.floor(np.nan_to_num(raw,nan=-1.e6)/4).astype(np.int32)-6
    support=np.isfinite(raw).all((-1,-2))&((grid>=0)&(grid<images.shape[:0:-1])).all((-1,-2))
    nx=len(offsets)
    matrices=np.zeros((nx,12,12))
    # Post hoc within-frame test with four equal-radius, cardinal neighbors.
    rings={k:np.flatnonzero(RADIUS==k) for k in (8,16,32,64,96)}
    spatial=[]
    count=0
    for i,clip in enumerate(grid):
        tracks=[]; physical=[]
        for j,t in enumerate(clip):
            x=t[support[i,j]]
            if len(x)==0:
                continue
            # Integer box sums eliminate spurious tie-breaking within a track.
            values=images[:,x[:,:,1],x[:,:,0]].sum(axis=1).T
            tracks.append(win(values))
            physical.append([np.sign(values[ZERO]-values[R]).mean(0)*.5+.5 for R in rings.values()])
            count+=1
        assert tracks
        matrices[:,i]=np.mean(tracks,axis=0)
        spatial.append(np.mean(physical,axis=0))
    ranks=np.diagonal(matrices,axis1=-2,axis2=-1).mean(1)
    same={}
    for k,j in enumerate(rings):
        z=np.array(spatial)[:,k,:]
        same[str(j)]=dict(own=np.diag(z).mean(),other=z[~np.eye(12,dtype=bool)].mean())
    return ranks[:-1],matrices[ZERO]-matrices[-1],dict(spatial=same,
           markers=int(support.size),retained=int(support.sum()),tracks=count,
           local=ranks[ZERO],unshifted=ranks[-1],peak_shift=SHIFTS[ranks[:-1].argmax()],
           peak=ranks[:-1].max(),adversarial_peak=ranks[:-1][RADIUS>=64].max())

def pixel_panel(root,rows,measure):
    output={}; maps={k:[] for k in ORIGINS}; delta={k:[] for k in ORIGINS}
    for date,block in sorted(measure.items()):
        selected=[a for a in rows if a['date']==date]
        assert len(selected)==12 and [a['video_stem'] for a in selected]==block['source']
        decoded=[decode(root,u,q) for u,q in zip(selected,block['info'])]
        images=np.array([v[0] for v in decoded])
        output[date]={}
        for view,origin in ORIGINS.items():
            pos=np.array([u[view][j] for u,(_,j) in zip(selected,decoded)])
            scores,contrast,rep=challenge(images,pos,origin)
            rep['temporal']=temporal(images,selected,decoded,view)
            maps[view].append(scores)
            delta[view].append(contrast)
            output[date][view]=rep
        print(date,'edge scores',[(k,round(float(v['local']),3),round(float(v['unshifted']),3),
                                      v['tracks']) for k,v in output[date].items()],flush=True)
    for view,curve in maps.items():
        scores=np.array(curve)
        for i,date in enumerate(sorted(measure)):
            other=scores[np.arange(3)!=i].mean(0)
            for k,lo in [('near',0),('displaced',64)]:
                j=np.where(RADIUS>=lo,other,-np.inf).argmax()
                output[date][view][k]=dict(shift=SHIFTS[j],rank=scores[i,j])
    return output,delta

def shuffle(contrast,sources,g):
    """Same conditional permutation draws for every proxy and view."""
    z=np.asarray(contrast)
    assert z.shape==(3,12,12) and np.abs(z.mean(-1)).max()<1.e-12
    value=np.diagonal(z,axis1=-2,axis2=-1).mean()
    rng=np.random.default_rng(297135+g)
    assignment=np.argsort(rng.random((19999,3,12)),axis=-1)
    null=z[np.arange(3)[None,:,None],np.arange(12),assignment].mean((1,2))
    hits=int((null>=value-1.e-12).sum())
    # Adjacent-time pairs condition on six coarser bins per date.
    # Enumerate every combination of swapping within a pair vs leaving it fixed.
    loss=np.zeros(1)
    effect=[]
    for a,stems in zip(z,sources):
        for i,j in np.argsort(stems).reshape(6,2):
            s=a[i,i]+a[j,j]-a[i,j]-a[j,i]
            effect.append(s)
            loss=np.r_[loss,loss+s]
    assert len(loss)==2**18
    return dict(gain=value,null_mean=null.mean(),hits=hits,randomization=(hits+1)/20000.,
             adjacent_positive=sum(v>1.e-12 for v in effect),adjacent_exact=float((loss<=1.e-12).mean()))

def verify(measure,reported,g):
    out={}
    sources=[r['source'] for _,r in sorted(measure.items())]
    for view,origin in ORIGINS.items():
        local=[]; subtract=[]; delta=[]; errors=[]; counts=[]; direct=[]
        for d,entry in sorted(measure.items()):
            v=entry['views'][view]
            rec=reported['by_date'][d][view]
            M={}
            valid=True
            whole=[]
            for key in ('subtract','local'):
                rows=v['rows']
                cases=np.array([[t[key]['case'] for t in image] for image in rows])
                valid=valid&(cases=='direct')
                whole.append(int((cases=='whole').sum()))
                scores=np.array([[t[key]['scores'] for t in image] for image in rows])
                assert scores.shape==(12,3 if g==2 else 4,12)
                assert np.isfinite(scores).all()
                M[key]=win(scores)
                diag=M[key][np.arange(12),:,np.arange(12)]
                # Independent check of diagonal ranks by direct pair comparison.
                c=diag.shape[1]
                target=scores[np.arange(12),:,np.arange(12)][...,None]
                brute=((target>scores).sum(-1)+.5*((target==scores).sum(-1)-1))/11
                assert np.allclose(diag,brute)
                assert abs(diag.mean()-rec[key])<1.e-12
            gain=M['local']-M['subtract']
            direct.extend(gain[np.arange(12),:,np.arange(12)][valid].tolist())
            counts.append(whole)
            assert rec['tracks']==12*c and rec['full_image']==whole
            local.append(M['local'][np.arange(12),:,np.arange(12)].mean())
            subtract.append(M['subtract'][np.arange(12),:,np.arange(12)].mean())
            delta.append(gain.mean(1))
            assert abs(rec['gain']-(local[-1]-subtract[-1]))<1.e-12
            point=v['translation']
            assert point==rec['estimate']
            errors.append(np.linalg.norm(np.array([point['x'],point['y']])-origin))
            assert abs(rec['error_px']-errors[-1])<1.e-12
        summary=shuffle(delta,sources,g)
        summary.update(local=np.mean(local),subtract=np.mean(subtract),days=len(errors),
                       median_error=np.median(errors),full_image=np.sum(counts,0),
                       direct_pairs=len(direct),direct_gain=np.mean(direct))
        for k,r in reported['summary'][view].items():
            np.testing.assert_allclose(summary[k],r,rtol=0.,atol=1.e-12)
        checks=dict(absolute=summary['local']>=.80,gain=summary['gain']>=.18,
            alignment=summary['median_error']<=32,permutation=summary['randomization']<=.01,
            all_days=bool(np.all(np.array(local)>subtract)))
        assert reported['checks'][view]==checks
        out[view]=summary
    assert reported['verdict']=='PASS' and all(all(v.values()) for v in reported['checks'].values())
    return out

def temporal(images,rows,decoded,view):
    # Same image, landmark positions from center vs preceding/following
    # or first/last video frame. Compare on shared valid support.
    ranks=[]
    kept=0
    for i,(_,j) in enumerate(decoded):
        pos=rows[i][view][[j,j-1,j+1,0,-1]]+ORIGINS[view]
        grid=np.floor(np.nan_to_num(pos,nan=-1.e6)/4).astype(np.int32)-6
        ok=((grid>=0)&(grid<images.shape[:0:-1])).all((-1,0))
        track=[]
        for t,mask in enumerate(ok):
            if not mask.any():
                continue
            v=grid[:,t,mask]
            scores=images[:,v[:,:,1],v[:,:,0]].sum(-1).T
            track.append(win(scores)[:,i])
            kept+=1
        ranks.append(np.mean(track,0))
    return dict(zip(['center','preceding','following','first','last'],np.mean(ranks,0)),tracks=kept)

def run(root):
    files=['PROTOCOL.md','videos.json']+[f'bp{g:02d}.{t}.json' for g in GROUPS for t in ('measurements','result')]
    pins={f:digest((root/'vision'/f).read_bytes().replace(b'\r\n',b'\n')) for f in files}
    if (HERE/'inputs.json').exists():
        assert read(HERE/'inputs.json')==pins,'Input hashes differ from the audited set'
    videos=load(root)
    results={}
    for g in GROUPS:
        prefix=root/'vision'/('bp%02d'%g)
        measurements=read(prefix.with_suffix('.measurements.json'))
        results_json=read(prefix.with_suffix('.result.json'))
        locked=verify(measurements,results_json,g)
        panels,delta=pixel_panel(root,videos,measurements)
        sources=[r['source'] for _,r in sorted(measurements.items())]
        summary={}
        for view in ORIGINS:
            sub=[v[view] for v in panels.values()]
            t=shuffle(delta[view],sources,g)
            for k in ('local','unshifted','peak','adversarial_peak'):
                t[k]=np.mean([w[k] for w in sub])
            for k in ('markers','retained','tracks'):
                t[k]=sum(w[k] for w in sub)
            for k in ('near','displaced'):
                t[k]=np.mean([w[k]['rank'] for w in sub])
            t['temporal']={k:np.mean([w['temporal'][k] for w in sub])
                           for k in ('center','preceding','following','first','last')}
            t['spatial']={k:{m:np.mean([w['spatial'][k][m] for w in sub]) for m in ['own','other']}
                          for k in sub[0]['spatial']}
            summary[view]=t
        results[str(g)]=dict(locked=locked,edges=summary,days=panels)
    write('inputs.json',pins)
    write('replay.json',results)

if __name__=='__main__':
    run(root_path(sys.argv[1] if len(sys.argv)>1 else None))
