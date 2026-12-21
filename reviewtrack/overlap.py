"""Direct overlap check. Two RF fields help distinguish similar visual frames."""
from audit import np, DATES, BANK, pq, Path, io, sha

def overlap(root):
    test_days=sum(DATES.values(),[])
    dates=test_days+list(BANK.values())
    rows={d:{} for d in dates}
    keys={d:[] for d in dates}
    cols=['date','video_stem','audio_path','keypoints_3d','radio_powRA','radio_thetaA']
    for src in sorted((root/'cache/ordinary').glob('v33da-*.parquet')):
        t=pq.read_table(src,use_threads=False,pre_buffer=False,filters=[('date','in',dates)],columns=cols)
        for rec in t.to_pylist():
            x,y,z=(np.load(io.BytesIO(rec[k]),allow_pickle=False) for k in cols[3:])
            n=len(x)
            sig=np.column_stack([x.reshape(n,-1),y.T,z.T])
            stamps=[sha(a.tobytes()) for a in sig]
            d=rec['date']
            suffix=int(Path(rec['audio_path']).stem.rsplit('_',1)[1])
            keys[d].append((rec['video_stem'],suffix))
            row=rows[d].setdefault(rec['video_stem'],{})
            assert suffix not in row
            row[suffix]=stamps
    train=set(a for d in BANK.values() for series in rows[d].values() for sig in series.values() for a in sig)
    info={}
    for d in test_days:
        values={}
        for src,series in rows[d].items():
            old=None
            for start,sig in sorted(series.items()):
                assert train.isdisjoint(sig)
                rec=dict(suffix=start,shared=0,numerical_lag_disagrees=False,
                         nonpositive_lag=False,current_center_in_previous=False)
                if old is not None:
                    common=set(sig).intersection(old)
                    if common:
                        point=min(common)
                        jump=old.index(point)-sig.index(point)
                        rec.update(shared=len(common),numerical_lag_disagrees=start-prev!=jump,
                                   nonpositive_lag=jump+len(sig)//2-len(old)//2<=0,
                                   current_center_in_previous=sig[len(sig)//2] in old)
                values[(src,start)]=rec
                old=sig
                prev=start
        for key in rec:
            info[d+'_'+key]=np.array([values[k][key] for k in keys[d]])
    return info
