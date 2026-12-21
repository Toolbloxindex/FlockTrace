"""Independent short-audio checker. Run python -B verify.py [ROOT] [--local]."""
import argparse, collections, hashlib, json, os, re, struct
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
elif hasattr(os,'nice'):
    os.nice(10)
if not __debug__:
    raise RuntimeError('Assertions are required')
import numpy as np

HERE=Path(__file__).resolve().parent
N=33625
FS=24414.0625
PIN={
    'bench/PROTOCOL.md':'b301fbfec99f28e60cfe5903c3ec41ef6dbac3a10361974fb0f5b33659962928',
    'recovery/PROTOCOL.md':'960adfc8da299c2ee42aeeb8ae38c0ffc4f0bd6a430fd0e108691a214d89402a',
    'recovery/selection.json':'b4886f87d3a1ff867020c8a6b01300c870a39e93ed490f001d614ed77265b112',
    'bench/recovered.json':'98058534383bd9a0542af13460e026530ad1d2265fdfe46fd2e88087bef6c871',
    'bench/parts.json':'03196b48ac9ba1e6de1a726a6930d15dd1dc5a4597f435b19fc56b3b5c0b4909',
    'bench/crosswalk.npz':'6cdb21de020db15013da64f1ec0eaf78992c5eed3445d78cae2fbbfbfba8a236'
}
def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def save(name,raw):
    (HERE/name).write_text(json.dumps(raw,indent=2,sort_keys=True,allow_nan=False,
                         default=lambda x:x.tolist())+'\n',encoding='utf8')

def find_root(explicit):
    opts=[Path(explicit)] if explicit else [HERE.parent,HERE.parent.parent/'FlockTrace']
    for p in opts:
        if (p/'bench/recovered.json').is_file():
            return p
    raise FileNotFoundError('Specify FlockTrace root')

def index(root):
    for name,pin in PIN.items():
        data=(root/name).read_bytes()
        if name.endswith(('.md','.json')):
            data=data.replace(b'\r\n',b'\n')
        assert sha(data)==pin, name
    select=read(root/'recovery/selection.json')
    with np.load(root/'bench/crosswalk.npz',allow_pickle=False) as t:
        assert set(t.files)=={'path','time','size','legacy'}
        x=dict(t)
    assert x['path'].shape==x['size'].shape==x['legacy'].shape==(N,)
    assert x['time'].shape==(N,2) and np.isfinite(x['time']).all()
    assert x['time'].dtype==np.float32
    assert np.array_equal(np.sort(x['legacy']),np.arange(N))
    path=x['path'].astype(str)
    assert len(set(path))==N and (x['size']>=0).all()
    group=[];source=[]
    for p,(a,b) in zip(path,x['time'].astype(float)):
        mat=re.fullmatch(r'audio/(juvExpBP0[125])/(BP_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_\d{6}_\d{7})_(\d+)\.wav',p)
        assert mat and 0<=a<b
        g,s,f=mat.groups()
        assert int(f)==(int(a*47)+int(b*47))//2
        group.append(g);source.append(s)
    x.update(path=path,group=np.array(group),source=np.array(source),
             day=np.array([s[3:13] for s in source]))
    assert len(set(source))==len(set(zip(group,source)))
    ids=set();files=set();hashes=set()
    for part in ('pilot','confirmation'):
        for r in select[part]:
            i=r['row']
            g,s=r['group'],r['source']
            assert s not in files and i not in ids and r['short'][1] not in hashes
            ids.add(i);files.add(s);hashes.add(r['short'][1])
            assert (g,s,r['path'])==(group[i],source[i],path[i])
            assert r['onset']==float(x['time'][i,0]) and r['offset']==float(x['time'][i,1])
            assert r['short'][0]==int(x['size'][i])>0 and re.fullmatch('[a-f0-9]{64}',r['short'][1])
            if part=='pilot':
                assert r['mirror'][0]=='padded/'+path[i][:-4]+'_p2000.wav'
    assert len(ids)==627 and len(select['confirmation'])==603
    return x,select

def check_cache(root,x,select):
    base=root/'cache'
    names=read(base/'layout/names.json')
    assert names==list(x['path'])
    times=read(base/'layout/times.json')[:N]
    assert len(times)==N
    margins=collections.Counter()
    for i,r in enumerate(times):
        assert tuple(map(float,x['time'][i]))==(r['event_onset_sec'],r['event_offset_sec'])
        assert (r['experiment'],r['date'],r['video_stem'])==(x['group'][i],x['day'][i],x['source'][i])
        margins[r['n_frames']-int(47*r['event_offset_sec'])+int(47*r['event_onset_sec'])]+=1
    objects={}
    for g in select['coverage']:
        for r in read(base/('ordinary/'+g+'.json')):
            assert r['type']=='file' and r['size']==r['lfs']['size']
            assert r['path'] not in objects and r['path'].split('/')[1]==g
            objects[r['path']]=[r['size'],r['lfs']['oid']]
    assert set(objects)==set(x['path'][x['size']>0])
    for p,n in zip(x['path'],x['size']):
        assert int(n)==objects.get(p,[0])[0]
    for stage in ('pilot','confirmation'):
        for e in select[stage]:
            assert objects[e['path']]==e['short']
    return dict(names=len(names),times=len(times),listed=len(objects),frame_margins=dict(margins),
                unique_objects=len({q[1] for q in objects.values()}),pinned_file_matches=627)

def packets(root,x):
    plan=read(root/'bench/parts.json')
    frozen=read(root/'bench/recovered.json')
    base=root/'cache/benchmark'
    assert len(plan)==len(frozen['columns'])==23 and frozen['n']==N
    assert len(frozen['packets'])==225
    rows=[];total=0;packet_hashes=[];audio_bytes=0
    program=other=None
    for j,s in enumerate(plan):
        note=read(base/f'note{j:02}.json')
        assert note['shard']==s['shard']==j and s['base']==len(rows)
        assert s['rows']==note['n']
        end=len(rows)+s['rows']
        paths='\n'.join(p[:-4]+'_p2000.wav' for p in x['path'][len(rows):end])
        assert sha(paths.encode())==s['paths']
        assert set(note['columns'])==set(s['intervals'])
        intervals=[]
        for k,(a,b,h) in s['intervals'].items():
            if k=='audio':
                assert h is None
                h=frozen['columns'][str(j)]
                audio_bytes+=b-a
            assert h==note['columns'][k] and 0<=a<b
            intervals.append((a,b))
            total+=b-a
        intervals.sort()
        assert all(p[1]<=q[0] for p,q in zip(intervals,intervals[1:]))
        if j==0:
            program=note['program']
            other=note['bytes']-total
        assert note['program']==program and note['bytes']==note['bound']==total+other
        assert program['bench/parts.json']==PIN['bench/parts.json']
        for name,h in sorted(note['packets'].items()):
            assert name==f'packet{len(packet_hashes):03}.npz'
            f=base/name
            assert sha(f.read_bytes())==h==frozen['packets'][len(packet_hashes)]
            packet_hashes.append(h)
            with np.load(f,allow_pickle=False) as z:
                ids=z['ids'];n=z['n'];truth=z['digest'];ctrl=z['controls']
            m=len(ids)
            assert m>0 and np.array_equal(ids,np.arange(len(rows),len(rows)+m))
            assert n.shape==(m,2) and np.all(n[:,1]>=n[:,0]) and (n>0).all()
            assert truth.shape==(m,32) and ctrl.shape==(m,64) and truth.dtype==ctrl.dtype==np.uint8
            for y,c,(short,long) in zip(truth,ctrl,n):
                rows.append([y.tobytes().hex(),c[:32].tobytes().hex(),c[32:].tobytes().hex(),int(short),int(long)])
        assert len(rows)==end
    assert len(rows)==N and packet_hashes==frozen['packets'] and total==44983330396
    d=sha(json.dumps(rows,separators=(',',':')).encode())
    assert d==frozen['sound']
    return rows,dict(rows=len(rows),packets=len(packet_hashes),notes=len(plan),
       sound=d,long_range_bytes=total,audio_bytes=audio_bytes,
       extra_initial_bytes=other,same_number_as_legacy=int((x['legacy']==np.arange(N)).sum()),
       distinct_crops=len({v[0] for v in rows}),matches_roll=sum(v[0]==v[2] for v in rows),
       matches_rounded=sum(v[0]==v[1] for v in rows))

def riff(data):
    """Preserve each little-endian 4-byte word. No audio decoding library."""
    magic,size,tag=struct.unpack_from('<4sI4s',data)
    assert magic==b'RIFF' and size+8==len(data) and tag==b'WAVE'
    pos=12; seen={}
    while pos<len(data):
        code,n=struct.unpack_from('<4sI',data,pos)
        pos+=8
        assert code not in seen and pos+n<=len(data)
        seen[code]=memoryview(data)[pos:pos+n]
        pos+=n+(n&1)
    assert pos==len(data)
    fmt,ch,hz,rate,width,bits=struct.unpack_from('<HHIIHH',seen[b'fmt '])
    assert (fmt,ch,hz,rate,width,bits)==(3,5,24414,488280,20,32)
    raw=seen[b'data']
    frames,rem=divmod(len(raw),20)
    assert rem==0 and frames>0 and struct.unpack_from('<I',seen[b'fact'])[0]==frames
    assert np.isfinite(np.frombuffer(raw,'<f4')).all()
    words=np.frombuffer(raw,'V4').reshape(frames,5)
    channels=[words[:,k].tobytes() for k in range(5)]
    return channels,frames,len(data)-len(raw)

def crop(a,b,n):
    """Half-open indices measured from the first sample of the padded segment."""
    A,B=round(a*1000),round(b*1000)
    assert abs(a*1000-A)<.02 and abs(b*1000-B)<.02
    u,v=A/1000.,B/1000.
    z=max(0.,u-2)
    def interval(t):
        m=int(z*t)
        return int((u-.010)*t)-m,int((v+.010)*t)-m
    raw=interval(FS)
    q=round(min(a,2.)*FS)
    exact=lambda ms:ms*3125//128
    start=exact(max(A-2000,0))
    # Exploratory alternative. For full context trim 1.99 seconds
    # from each end. Near a recording boundary estimate relative to
    # the available lead-in, with a one-frame allowance for rounding.
    trim=round(1.99*FS)
    lead=min(2.,A/1000.)
    span=lead+(B-A)/1000.
    t0=round((lead-.010)*FS)
    t1=n-trim if abs(n-(span+2)*FS)<=1 else round((span+.010)*FS)
    c={'main':raw,'rounded':(q-round(.010*FS),q+round((b-a+.010)*FS)),
       'trim':(trim,max(trim,n-trim)),'trim_edges':(t0,max(t0,t1)),
       'header_rate':interval(24414),
       'integer_ms':(exact(A-10)-start,exact(B+10)-start),
       'direct_f32_times':(int((a-.010)*FS)-int(max(0.,a-2)*FS),
                           int((b+.010)*FS)-int(max(0.,a-2)*FS))}
    return raw,{k:(min(max(0,l),n),min(max(0,r),n)) for k,(l,r) in c.items()}

def impossible(channels,displacement):
    """If equal-length crops overlapped, equality would require periodicity."""
    s=4*abs(displacement)
    return 0<s<len(channels[0]) and any(c[s:]!=c[:-s] for c in channels)

def group_stats(items,rows,x,folder,seen):
    out=collections.Counter()
    by_group=collections.defaultdict(collections.Counter)
    headers=collections.Counter()
    for entry in items:
        i=entry['row'];g=entry['group']
        size,pin=entry['short']
        data=(folder/pin).read_bytes()
        assert len(data)==size and sha(data)==pin
        channels,n,header=riff(data)
        headers[header]+=1
        ref=sha(b''.join(channels))
        moved=sha(b''.join(c[-4:]+c[:-4] for c in channels))
        assert ref not in seen
        seen.add(ref)
        guess,base,roll,k,long=rows[i]
        raw,idx=crop(*map(float,x['time'][i]),long)
        a,b=idx['main']
        same=ref==guess
        counts=dict(total=1,exact=int(same),same_length=int(n==k),rounded_exact=int(ref==base),
                    shifted_exact=int(ref==roll),roll_consistent=int(roll==moved),
                    bytes=size,frames=n,clipped=int(raw!=idx['main']))
        for key,(l,r) in idx.items():
            equal=(l,r)==(a,b)
            counts[key+'_equal_bounds']=int(equal)
            if same and not equal:
                assert r-l!=n or impossible(channels,l-a)
            if key=='rounded' and same:
                assert (ref==base)==equal
                if a<=l<=r<=b:
                    assert sha(b''.join(c[(l-a)*4:(r-a)*4] for c in channels))==base
        out.update(counts)
        by_group[g].update(counts)
    return dict(total=dict(out),groups={g:dict(v) for g,v in by_group.items()},
                container_overhead_bytes=dict(headers))

def groups(x,sel,mask):
    c=collections.Counter()
    for part in ('pilot','confirmation'):
        c[part]=sum(mask[r['row']] for r in sel[part])
    c['sources']=len(set(x['source'][mask]))
    c['dates']=len(set(x['day'][mask]))
    c['rows']=int(mask.sum())
    return dict(c)

def evidence(x,sel,rows):
    # Recalculate indices without using any WAV bytes.
    size=np.array([v[3:] for v in rows])
    n,long=size.T
    timing=x['time'].astype(float)
    A,B=np.rint(timing*1000.).astype(int).T
    requested=[]; proposals=collections.defaultdict(list)
    for (a,b),m in zip(timing,long):
        before,options=crop(a,b,int(m))
        requested.append(before)
        for k,r in options.items():
            proposals[k].append(r)
    requested=np.asarray(requested)
    proposal={k:np.asarray(z) for k,z in proposals.items()}
    y=proposal['main']
    assert np.array_equal(n,y[:,1]-y[:,0])
    rounded=np.all(proposal['rounded']==y,axis=1)
    assert np.array_equal(rounded,[v[0]==v[1] for v in rows])
    listed=x['size']>0
    assert (x['size'][listed]==20*n[listed]+112).all()
    unsized=(requested[:,1]-requested[:,0])*20+112
    clipped=np.any(y!=requested,axis=1)
    test=np.zeros(N,bool)
    test[[r['row'] for r in sel['confirmation']]]=True
    assert test.sum()==603
    pilot=np.zeros(N,bool)
    pilot[[r['row'] for r in sel['pilot']]]=True
    date=x['day'];source=x['source']
    parts={}
    for g,c in sel['coverage'].items():
        mask=x['group']==g
        missing=mask&~listed
        absent_sha=sha(('\n'.join(sorted(x['path'][missing]))+'\n').encode())
        assert absent_sha==c['absent_names_hash']
        assert mask.sum()==c['expected'] and missing.sum()==c['missing']
        assert (mask&listed).sum()==c['listed']
        assert (mask&test).sum()==c['replication'] and (mask&pilot).sum()==c['pilot']
        assert (mask&listed&(x['size']==unsized)).sum()==c['length_match']
        parts[g]=dict(all=groups(x,sel,mask),listed=groups(x,sel,mask&listed),
            missing=groups(x,sel,missing),confirmation=groups(x,sel,mask&test))
    masks=dict(all=np.ones(N,bool),listed=listed,missing=~listed,confirmation=test,pilot=pilot)
    alt={}
    for k,z in proposal.items():
        wrong=np.any(z!=y,axis=1)
        same=z[:,1]-z[:,0]==n
        alt[k]={key:dict(n=int(w.sum()),same_indices=int((~wrong&w).sum()),
            wrong_length=int((~same&w).sum()),shift_only=int((wrong&same&w).sum()))
            for key,w in masks.items()}
    dates={}
    for d in sorted(set(date)):
        w=date==d
        dates[d]=dict(n=w.sum(),missing=(w&~listed).sum(),selected=(w&test).sum(),
                     rounded_failures=(w&test&~rounded).sum())
    assert len(set(source[test]))==603
    notlisted=~np.isin(source,source[listed])
    covered=np.isin(source,source[test])
    # Number of idealized independent units with zero observed failures.
    # This sensitivity cannot be used as a guarantee for missing files.
    units=dict(recording=603,calendar_day=len(dates),group=len(parts))
    for g in parts:
        units[g]=int((test&(x['group']==g)).sum())
    risk={k:dict(units=m,one_sided_95_upper=1-.05**(1/m)) for k,m in units.items()}
    # 3,125 and 128 are coprime. A millisecond count gives an exact
    # sample boundary if and only if it is divisible by 128.
    tie_counts={}
    for k,j,t in [('left',A-10,A/1000.-.010),('right',B+10,B/1000.+.010),
                  ('origin',np.maximum(0,A-2000),np.maximum(0.,A/1000.-2.))]:
        residual=(t*FS).astype(int)-j*3125//128
        assert ((residual==0)|((residual==-1)&(j%128==0))).all()
        tie_counts[k]=int((residual==-1).sum())
    actual=(B-A)/1000.+np.minimum(A/1000.,2)+2
    tail=long<actual*FS-1
    risks={}
    for label,flag in [('onset_lt_2s',A<2000),('short_tail',tail),('clipped',clipped),
                       ('millisecond_lt_40',B-A<40),('millisecond_gt_500',B-A>500),
                       ('integer_differs',np.any(proposal['integer_ms']!=y,axis=1))]:
        risks[label]={p:int((flag&w).sum()) for p,w in masks.items()}
    clipped_rows=[dict(row=i,listed=bool(listed[i]),lost=int(requested[i,1]-y[i,1]))
                  for i in np.flatnonzero(clipped)]
    # Most favorable possible lookup table on these very cases. Predicting
    # duration here means the number of short frames, with two inputs only.
    bucket=collections.defaultdict(collections.Counter)
    full=test&(A>=2000)&(abs(long-actual*FS)<=1)
    for i in np.flatnonzero(full):
        bucket[B[i]-A[i],long[i]][n[i]]+=1
    bound=dict(full=int(full.sum()),keys=len(bucket),ambiguous=sum(len(c)>1 for c in bucket.values()),
               oracle_correct=sum(max(c.values()) for c in bucket.values()))
    witness=[]
    for i in [465,2303]:
        assert full[i] and B[i]-A[i]==73 and long[i]==99438
        end=(B[i]/1000.+.010)*FS
        witness.append(dict(row=i,start_ms=A[i],duration_ms=B[i]-A[i],long=long[i],
            frames=n[i],reference_bytes=x['size'][i],bounds=y[i],integer=proposal['integer_ms'][i],
            absolute_right_before_floor=float(end),exact_ms_right=(B[i]+10)*3125/128))
    assert n[465]!=n[2303]
    return dict(groups=parts,dates=dates,risks=risks,alternatives=alt,
        missing_same_recording_as_confirmation=groups(x,sel,~listed&covered),
        no_listed_paths_in_recording=groups(x,sel,notlisted),
        every_full_index_length_consistent=True,listed_matching_size_after_clip=int(listed.sum()),
        listed_matching_size_before_clip=int((listed&(x['size']==unsized)).sum()),
        clipped_rows=clipped_rows,idealized_zero_failure=risk,duration_lookup=bound,
        exact_ties_rounded_below=tie_counts,
        witness=witness)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',nargs='?')
    parser.add_argument('--local',action='store_true',help='Also check cached layout and short-file listings')
    parser.add_argument('--pilot',action='store_true',help='Also check the 24 earlier pilot WAVs')
    args=parser.parse_args()
    root=find_root(args.root)
    x,sel=index(root)
    rows,seal=packets(root,x)
    checks=evidence(x,sel,rows)
    seen=set()
    folder=root/'cache/pads/original'
    d=group_stats(sel['confirmation'],rows,x,folder,seen)
    v=d['total']
    passed=(v['exact']==v['total']==603 and v['rounded_exact']<=512 and v['shifted_exact']==0)
    assert v['roll_consistent']==v['exact']
    assert v['bytes']<100_000_000
    if args.local:
        save('local.json',check_cache(root,x,sel))
    if args.pilot:
        save('pilot.json',group_stats(sel['pilot'],rows,x,folder,seen))
    result=dict(pins=PIN,seal=seal,confirmation=d,passed=passed,index=checks)
    save('replay.json',result)
    print(seal['sound'])
    print('Confirmation',v['exact'],v['rounded_exact'],v['shifted_exact'],'passed',passed)
    if not passed:
        raise SystemExit(1)

if __name__=='__main__':
    main()
