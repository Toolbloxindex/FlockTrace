"""Load the two named evaluations only. Never fetch data or call study code."""
from pathlib import Path
import io,hashlib,json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent
FS=24414.0625
STRIDE=256
DT=STRIDE/FS
GRID=np.array([[200,-1550,200],[1200,-950,600]],float)
PARTS={'pilot':('juvExpBP01',4,524,26,158),'bp02':('juvExpBP02',3,1820,113,631)}
DAYS={'pilot':['2021-08-07','2021-08-08','2021-08-09'],'bp02':['2022-05-24','2022-05-25','2022-05-26']}
# Principal order only affects the display name for tied rivals.
TIMINGS=['learn','intensity','flux','phase','delayed','boost']
LOCATORS=['field','phase','peak','posterior','prior','window']
MAIN='learn_field'
BASE=[a+'_'+b for a in TIMINGS[1:] for b in LOCATORS[1:]]
HYB=['learn_'+b for b in LOCATORS[1:]]+[a+'_field' for a in TIMINGS[1:]]
METHODS=[MAIN]+BASE+HYB+['reverse','shift']
assert len(set(METHODS))==38

def project(path=None):
    if path:
        return Path(path).resolve()
    for p in (HERE.parent,HERE.parent.parent/'FlockTrace'):
        if (p/'stream/events.json').is_file():
            return p
    raise FileNotFoundError('Specify the FlockTrace root')

def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,v):
    (HERE/(name+'.json')).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False,
             default=lambda x:x.tolist())+'\n',encoding='utf8')
def counts(a):
    x=np.asarray(a)
    return dict(n=len(x),median=np.median(x),min=x.min(),max=x.max(),mean=x.mean())

def forecasts(root,part):
    stream=root/'stream'
    m=read(stream/'manifest.json')
    for f in ('stream/events.json','stream/anchors.json','stream/main.json','stream/PROTOCOL.md'):
        assert sha(root/f)==m[f]
    assert sha(stream/'manifest.json')=='a520d1d67573081a936ed5e42485f77f11eb21d7a9d78258843c2181fb8d003b'
    assert sha(stream/'transfer.lock.json')=='4ea8f7506a23789c1dc62886d29c27b238ee8d6267f44ccc961cb3bcf3f32656'
    assert sha(stream/'TRANSFER.md')=='a9dcaa2f52dad551b9731a91076065504a04328aaa548a9236450c8789a98e07'
    assert sha(stream/part/'training.json')=={
        'pilot':'91dfae8425fd7f1dccad846cff0568c360ca9083b65305bf61183057e9a3b844',
        'bp02':'31108a23a15f95ad3e45ca9c7c11321fade9945dd6a6f2ca39e492e98e8116a0'}[part]
    model='3ba557ed0f6ae3c5c46eb3a9a70b8b133ae8ae34efca1a060d03dc7eaeb63f58'
    assert sha(stream/'pilot/final.npz')==model
    info=read(stream/part/'training.json')
    assert info['part']==part and info['sha256']==model and info['steps']==(1250 if part=='pilot' else 0)
    names=['calls0.npz'] if part=='pilot' else ['calls0.npz','calls1.npz','calls2.npz']
    assert set(names)==set(info['packets'])
    stored={}
    for nm in names:
        p=stream/part/nm
        assert sha(p)==info['packets'][nm]
        with np.load(p,allow_pickle=False) as data:
            z=dict(data)
            assert set(z)==set(METHODS[:-1])|{'ids','origin','lengths'}
            for j,i in enumerate(z['ids']):
                i=int(i)
                assert i not in stored
                stored[i]=(int(z['lengths'][j]),float(z['origin'][j]),
                           np.stack([z[k][j] for k in METHODS[:-1]]))
    return stored

def selected(root):
    stream=root/'stream'
    anchors=read(stream/'anchors.json')['cases']
    labels=read(stream/'events.json')
    ids=set()
    paths={}
    rows=set()
    cases={}
    for part,(group,nbird,ntarget,nsource,nwindow) in PARTS.items():
        packets=forecasts(root,part)
        items=anchors[part]
        assert len(items)==len(packets)==nwindow
        assert {k for k,*_ in items}==set(packets)
        q=[]
        for i,path,base,end in items:
            assert i not in ids
            ids.add(i)
            events=labels[str(i)]
            date=events[0]['date']
            source=events[0]['source']
            assert date in DAYS[part] and date in source and source in path and group in path
            assert int(path.split('_')[-2])==(int(base*47)+int(end*47))//2
            length,origin,z=packets[i]
            assert z.shape==(37,12,4) and z.dtype.kind=='i'
            times=z[:,:,0].astype(int)
            assert np.all(times>=4) and np.all(times<=length//STRIDE-4)
            assert (z[:,:,1:]>=GRID[0]).all() and (z[:,:,1:]<=GRID[1]).all()
            assert np.min(np.diff(np.sort(times,axis=1),axis=1))>=8
            for tm in TIMINGS:
                columns=[METHODS.index(tm+'_'+ll) for ll in LOCATORS]
                assert np.all(times[columns]==times[columns[:1]])
            shift=z[0].copy()
            shift[:,0]=(shift[:,0]+round(1./DT))%(length//STRIDE)
            v=np.concatenate([z,shift[None]]).astype(float)
            v[:,:,0]*=DT
            rec=dict(id=i,base=base,end=end,date=date,source=source,origin=origin,length=length,
                     left=base-origin,right=base-origin+length/FS,pred=v,targets=[])
            assert .0<=origin<=2.001 and abs((origin-.01)*FS-round((origin-.01)*FS))<1e-5
            for t in events:
                assert t['path'] not in paths and t['row'] not in rows
                assert t['source']==source and t['date']==date and source in t['path'] and group in t['path']
                a,b=t['a'],t['b']
                gap=max(base-b,a-end,0.)
                assert .20<=gap<=1.80 and b-a>=.040 and a>=base-1.85 and b<=end+1.85
                assert rec['left']<=a<b<=rec['right']
                assert not t['path'].endswith('_p2000.wav')
                ref=dict(item=t['row'],start=a,stop=b,gap=gap,side='before' if b<base else 'after',
                         lo=a-rec['left'],hi=b-rec['left'])
                rec['targets'].append(ref)
                paths[t['path']]=(part,rec,ref)
                rows.add(t['row'])
            q.append(rec)
        assert len(set(r['source'] for r in q))==nsource and sum(len(r['targets']) for r in q)==ntarget
        cases[part]=q
    return cases,paths

def join(root,paths):
    # The predicate is applied before conversion to Python or loading any NumPy arrays.
    fields=['audio_path','video_stem','date','experiment','n_frames','id','bird_name','bird_color',
            'vocalizer_idx','keypoints_3d']
    spec=read(root/'stream/main.json')
    assert spec['revision']=='d8c4d256864474d1d58810c25ac9c9c4b01d8db2'
    seen=set()
    seen_id=set()
    names={k:{} for k in PARTS}
    colors={k:{} for k in PARTS}
    for obj in spec['files']:
        p=root/'cache/ordinary'/Path(obj['name']).name
        assert p.stat().st_size==obj['size']
        for part,(group,k,*_) in PARTS.items():
            wanted=[path for path,v in paths.items() if v[0]==part]
            tab=pq.read_table(p,columns=fields,use_threads=False,pre_buffer=False,
                  filters=[('experiment','=',group),('audio_path','in',wanted)])
            assert set(tab['audio_path'].to_pylist())<=set(wanted)
            for raw in tab.to_pylist():
                key=raw['audio_path']
                assert key not in seen and raw['id'] not in seen_id
                seen.add(key); seen_id.add(raw['id'])
                expected,rec,t=paths[key]
                assert expected==part and raw['experiment']==group
                assert raw['date']==rec['date'] and raw['video_stem']==rec['source']
                ident=raw['id'].split('/')
                assert ident[:2]==[group,rec['source']] and ident[-1]==raw['bird_name']
                assert Path(key).stem==rec['source']+'_'+ident[-2]
                slot=int(raw['vocalizer_idx'])
                assert 0<=slot<k and names[part].setdefault(slot,raw['bird_name'])==raw['bird_name']
                assert colors[part].setdefault(slot,str(raw['bird_color']))==str(raw['bird_color'])
                pose=np.load(io.BytesIO(raw['keypoints_3d']),allow_pickle=False)
                assert pose.shape==(raw['n_frames'],k,5,3) and np.isfinite(pose).all()
                left,right=int(47*t['start']),int(47*t['stop'])
                assert int(ident[-2])==(left+right)//2 and len(pose)==right-left+3
                curve=pose[:,:,0].astype(float)
                loc=np.median(curve,axis=0)
                drift=np.linalg.norm(curve[:,slot]-loc[slot],axis=1)
                bounds=np.maximum(np.maximum(GRID[0]-loc[slot],loc[slot]-GRID[1]),0.)
                t.update(slot=slot,all=loc,beak=loc[slot],track=curve[:,slot],drift=drift.max(),
                         mean=curve[:,slot].mean(axis=0),outside=np.linalg.norm(bounds),
                         frame=int(ident[-2]),frames=raw['n_frames'])
    assert seen==set(paths)
    assert all(len(set(names[p].values()))==PARTS[p][1] for p in PARTS)
    assert all(len(set(colors[p].values()))==PARTS[p][1] for p in PARTS)
    assert not set(names['pilot'].values())&set(names['bp02'].values())

def groups(cases):
    out={}
    for i,r in enumerate(cases):
        out.setdefault(r['source'],[]).append(i)
    return out

def inventory(cases):
    t=[v for w in cases for v in w['targets']]
    off=[(w['origin']-min(2,w['base']))*1.e6 for w in cases]
    assert np.abs(off).max()<=1.e6/FS
    prev=[]
    ties=0
    overlaps=0
    repeat=[]
    for ix in groups(cases).values():
        for i in ix:
            w=cases[i]
            for a in w['targets']:
                options=sorted((max(v['base']-a['stop'],a['start']-v['end'],0.),v['id'])
                               for v in (cases[j] for j in ix))
                assert options[0]==(a['gap'],w['id'])
                ties+=int(sum(o[0]==a['gap'] for o in options)>1)
                overlaps+=sum(max(a['start'],b['start'])<min(a['stop'],b['stop'])
                              for b in w['targets'] if b['item']<a['item'])
                repeat.append(sum(cases[j]['left']<=a['start'] and cases[j]['right']>=a['stop']
                                  for j in ix))
            prev.append(int(any(j<i and min(w['right'],cases[j]['right'])>
                                max(w['left'],cases[j]['left']) for j in ix)))
    summed=sum(w['length']/FS for w in cases)
    unique=0.
    for ix in groups(cases).values():
        stop=-np.inf
        for a,b in sorted((cases[i]['left'],cases[i]['right']) for i in ix):
            unique+=max(0.,b-max(a,stop));stop=max(b,stop)
    return dict(n=len(t),windows=len(cases),files=len(groups(cases)),origins_us=counts(off),
        window_seconds=counts([r['length']/FS for r in cases]),duration=counts([r['stop']-r['start'] for r in t]),
        frames=counts([r['frames'] for r in t]),gap=counts([r['gap'] for r in t]),
        targets_per_window=counts([len(w['targets']) for w in cases]),ambiguous_anchor_ties=ties,
        prior_window_overlap=sum(prev),total_seconds=summed,distinct_seconds=unique,
        repeated_targets=int(sum(np.array(repeat)>1)),appearances=sum(repeat),
        temporal_intersections=overlaps,frame_midpoint_checks=len(t)+len(cases),frame_length_checks=len(t),
        outside_grid=int(sum(v['outside']>0 for v in t)),
        outside_75=int(sum(v['outside']>75 for v in t)),max_motion=counts([v['drift'] for v in t]),
        motion_over_75=int(sum(v['drift']>75 for v in t)))
def load(root):
    cases,paths=selected(root)
    join(root,paths)
    return cases
if __name__=='__main__':
    import sys
    d={k:inventory(v) for k,v in load(project(*sys.argv[1:])).items()}
    save('inventory',d)
    print(d)
