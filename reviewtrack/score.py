"""Regrade all archived methods with independent resampling and extra challenges."""
from audit import BANK,DATES,ORDER,CTRL,HERE,read,checksum,norm,packet,save,root_path,np

def same(a,b,path=''):
    if isinstance(a,dict):
        assert set(a)==set(b),(path,set(a)^set(b))
        for k,v in a.items():
            same(v,b[k],path+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b)
        for i,v in enumerate(a):
            same(v,b[i],path+'/'+str(i))
    elif isinstance(a,(str,int,bool)):
        assert a==b,(path,a,b)
    else:
        np.testing.assert_allclose(a,b,rtol=0.,atol=2e-11,err_msg=path)

def group_data(base,dates):
    table={}
    common=None
    for d in dates:
        p=packet(base/'forecasts'/('day-'+d+'.npz'))
        r=packet(base/'reference'/('reference-'+d+'.npz'))
        f=packet(base/'forecasts'/('guess-'+d+'.npz'))
        names=f.pop('method').tolist()
        if common is not None:
            assert common==names
        common=names
        assert np.all(np.sort(f['assignment'],-1)==np.arange(r['order'].shape[1]))
        target=np.take_along_axis(p['pos'],r['order'][...,None],axis=1)
        n=len(target)
        data=dict(day=np.repeat(d,n),file=p['recording'],rail=r['rail'].any(1),order=r['order'],
                  prediction=f['assignment'][:,names.index('joint')],
                  right=f['assignment']==r['order'][:,None,:],margin=f['margin'],sep=f['separation'])
        for key in ['fixed']+[a+'_'+b for a in ('both','phase','power') for b in ('position','median')]:
            data[key]=norm(f[key].astype(float)-target)
        for k,v in data.items():
            table.setdefault(k,[]).append(v)
    return common,{k:np.concatenate(v) for k,v in table.items()}

def best_sets(names):
    return {'controls':[j for j,k in enumerate(names) if k in CTRL],
            'single':[names.index('net_power'),names.index('net_phase')],
            'all':[j for j,k in enumerate(names) if k!='joint']}

def resample(src,hits,g,names):
    _,index,n=np.unique(src,return_inverse=True,return_counts=True)
    m=len(n)
    main=names.index('joint')
    totals=np.stack([np.bincount(index,col) for col in hits.T],-1)
    rates=totals/n[:,None]
    gen=np.random.default_rng(5764481+g)
    w=gen.multinomial(m,[1/m]*m,size=20000)
    out={}
    interval=lambda x:np.percentile(x,[2.5,97.5])
    for key,base,boot in [('pooled',hits.mean(0),(w@totals)/(w@n)[:,None]),
                          ('files',rates.mean(0),w@rates/m)]:
        o=out[key]=dict(rate=base[main],interval=interval(boot[:,main]))
        for family,cols in best_sets(names).items():
            winner=max(cols,key=lambda j:base[j])
            o[family]=dict(best=names[winner],score=base[winner],
                         delta=base[main]-base[winner],
                         interval=interval(boot[:,main]-boot[:,cols].max(1)))
    return out

def location(d):
    return dict(mean_mm=d.mean(),median_mm=np.median(d),p90_mm=np.percentile(d,90),
                within_100=(d<=100).mean(),scenes=len(d))

def registered(base,part,names,data):
    g=int(part[-1])
    truth=read(base/'reference'/(part+'.json'))
    days=DATES[part]
    n,m=data['order'].shape
    right=data['right']
    allgood=right.all(2)
    a=names.index('joint')
    q={}
    q.update(n=n,m=m,group=g,files=len(np.unique(data['file'])),
             forecasts=checksum(base/'forecasts'/(part.split('-')[0]+'.json')))
    q['comparisons']=resample(data['file'],allgood,g,names)
    q['metrics']={name:dict(correct=col.sum(),rate=col.mean(),per_tag=o.mean(),by_tag=o.sum(0))
            for name,col,o in zip(names,allgood.T,right.swapaxes(0,1))}
    q['locations']={k:dict(location(data[k]),each=[location(v) for v in data[k].T])
                    for k in ('fixed','both_position','both_median','power_position',
                              'power_median','phase_position','phase_median')}

    def on(ii):
        v=allgood[ii]
        if len(v)==0:
            return dict(n=0)
        return dict(n=len(v),hits=v[:,a].sum(),accuracy=v[:,a].mean(),
                    per_tag=right[ii,a].mean(),all_counts=dict(zip(names,v.sum(0))))
    rank=np.argsort(-data['margin'],kind='stable')
    q['subset']={key:on(ii) for key,ii in dict(close=data['sep']<100,apart=data['sep']>=100,
             top_half=rank[:n//2],bottom_half=rank[n//2:],with_rail=data['rail'],clear=~data['rail']).items()}
    q['date']={}
    for d in days:
        ii=data['day']==d
        path=base/'reference'/('reference-'+d+'.npz')
        x=packet(path)
        q['date'][d]=dict(on(ii),matrix=x['correlations'],map=x['joint'],
                    map_correct=np.array_equal(x['joint'],ORDER[g]),
                    files=len(np.unique(data['file'][ii])),rail=data['rail'][ii].sum(),
                    joint_positions=location(data['both_position'][ii]),reference_sha=checksum(path))
    pooled=q['comparisons']['pooled']
    primary=q['metrics']['joint']
    q['days_won']=sum(x['hits']>x['all_counts'][pooled['controls']['best']] for x in q['date'].values())
    positive=lambda label:all(e[label]['interval'][0]>0 for e in q['comparisons'].values())
    q['gates']=dict(coverage=n>=800 and q['files']>=14,accuracy=primary['rate']>=.7,
              per_tag=primary['per_tag']>=.82,margin=pooled['controls']['delta']>=.20,
              cluster=positive('controls'),dates=q['days_won']*2>len(days),
              mapping=all(v['map_correct'] for v in q['date'].values()))
    q['accept']=all(q['gates'].values())
    q['superiority']=q['accept'] and pooled['all']['delta']>=.04 and positive('all')
    same(q,truth,part)
    print(part,n,q['files'],primary['correct'],q['accept'],q['superiority'],flush=True)
    return dict(n=n,files=q['files'],joint=primary,gates=q['gates'],accept=q['accept'],
                superiority=q['superiority'],comparisons=q['comparisons'],days_won=q['days_won'])

def exploratory(base,part,names,data,dates,extra):
    joint=names.index('joint')
    hit=data['right'].all(-1)
    n,m=data['order'].shape
    ident=data['right'][:,joint]
    sep=data['sep']
    src=data['file']
    just=lambda key:np.concatenate([extra[d+'_'+key] for d in dates])
    previous=just('previous')
    own=just('own')
    anytag=just('any')
    dt=just('dt')
    use=dt>0
    controls=best_sets(names)['controls']
    all_alt=best_sets(names)['all']
    def conditional(ii):
        if not ii.any():
            return dict(n=0)
        hits=hit[ii].sum(0)
        k=max(controls,key=lambda j:hits[j])
        other=max(all_alt,key=lambda j:hits[j])
        out=dict(n=ii.sum(),files=len(np.unique(src[ii])),joint=hits[joint],tag_rate=ident[ii].mean(),
                 best_control=names[k],control_hits=hits[k],best_alt=names[other],alt_hits=hits[other])
        if np.all(use[ii]):
            out.update(stale=previous[ii].sum(),stale_only=np.sum(previous[ii]&~hit[ii,joint]),
                       now_only=np.sum(hit[ii,joint]&~previous[ii]))
        return out
    sub=dict(full=np.ones(n,dtype=bool),sep_lt50=sep<50,sep_50_to100=(sep>=50)&(sep<100),
             sep_lt100=sep<100,sep_100_to200=(sep>=100)&(sep<200),sep_ge200=sep>=200,
             all_own_lt25=(own<25).all(1),all_any_lt25=(anytag<25).all(1),
             all_any_lt50=(anytag<50).all(1),all_own_lt50=(own<50).all(1),
             one_own_ge100=(own>=100).any(1),two_own_ge100=(own>=100).sum(1)>=2,
             one_any_ge100=(anytag>=100).any(1),two_any_ge100=(anytag>=100).sum(1)>=2,
             two_any_ge50=(anytag>=50).sum(1)>=2,one_any_ge200=(anytag>=200).any(1),
             repeated=(dt>0),first=(dt==0),
             refresh_shared=just('shared')>0,
             refresh_disjoint=use&(just('shared')==0),
             disjoint_short=use&(just('shared')==0)&(dt<10))
    sub.update({d:data['day']==d for d in dates})
    aux=conditions(base,part,dates,data,extra,dt)
    def prior(upper,lower=0):
        return use&(aux['lag']<upper)&(aux['lag']>=lower)
    sub.update(gap_lt10=prior(10),gap_10_to49=prior(50,10),gap_50_to249=prior(250,50),gap_ge250=prior(np.inf,250),
               thinned=aux['thinned'],fast=use&(aux['step']>=100),still=use&(aux['step']<25),
               crowded_novel=(sep<100)&((own>=100).sum(1)>=2),
               gap_bottom=data['margin']<=np.percentile(data['margin'],10))
    rates={k:conditional(ii) for k,ii in sub.items()}
    files,inverse,count=np.unique(src,return_counts=True,return_inverse=True)
    byfile=np.array([np.bincount(inverse,weights=col) for col in hit.T]).T
    # Delete one whole recording. Re-select the strongest control for each omission.
    leave=(byfile.sum(0)-byfile)/(n-count[:,None])
    margin=leave[:,joint]-leave[:,controls].max(1)
    balance=byfile/count[:,None]
    fc=balance[:,joint]-balance[:,controls].max(1)
    standard=hit[:,joint]
    stale=np.stack([standard,previous],axis=1)
    matched=use
    stats=resample_pairs(src[matched],stale[matched],30107+int(part[-1]))
    propagated=np.stack([standard,aux['past_visual']],axis=1)
    carry=resample_pairs(src[matched],propagated[matched],30107+int(part[-1]))
    for label,ii in sub.items():
        if ii.any() and np.all(use[ii]):
            rates[label]['oracle_previous_visual']=aux['oracle_previous_visual'][ii].sum()
            rates[label]['predicted_previous_visual']=aux['past_visual'][ii].sum()
    err=~standard
    gap=data['margin']
    wp=aux['closest_pair_swap']
    return dict(subgroups=rates,novelty=dict(nearest_any_percentiles=np.percentile(anytag,[50,90,95,99,100]),
                nearest_own_percentiles=np.percentile(own,[50,90,95,99,100]),
                candidate_exact_train=(anytag==0).sum(),tag_lt25=(anytag<25).sum(),
                far_tag_n=(own>=100).sum(),far_tag_correct=ident[own>=100].sum(),
                repeated_radio=aux['radio'],repeated_xyz=aux['xyz']),
                byfile=dict(max_scene_share=count.max()/n,median_n=np.median(count),
                delta_range_leave_one_recording=[margin.min(),margin.max()],
                win_tie_loss_vs_file_oracle=[(fc>0).sum(),(fc==0).sum(),(fc<0).sum()]),
                stale_difference=stats,carry_difference=carry,lag_index_median=np.median(aux['lag'][use]),
                overlapping_pairs=(just('shared')>0).sum(),max_frames_shared=just('shared').max(),
                lag_mismatch=just('numerical_lag_disagrees').sum(),nonpositive_lag=just('nonpositive_lag').sum(),
                current_center_in_previous=just('current_center_in_previous').sum(),
                misses=err.sum(),tag_errors_per_scene=np.bincount((~ident).sum(1),minlength=m+1),
                nearest_two_swaps=wp.sum(),nearest_two_swaps_close=wp[sep<100].sum(),
                n_tied_assignment=(gap==0).sum(),min_gap=gap.min(),min_sep=sep.min())

def resample_pairs(src,hits,seed):
    files,idx,n=np.unique(src,return_inverse=True,return_counts=True)
    z=np.bincount(idx,weights=hits[:,0].astype(int)-hits[:,1])
    m=len(files)
    w=np.random.default_rng(seed).multinomial(m,[1/m]*m,size=10000)
    return dict(delta=z.sum()/n.sum(),interval=np.quantile((w@z)/(w@n),[.025,.975]))


def conditions(base,part,dates,data,extra,dt):
    from audit import view,choose
    o=data['order']
    n,m=o.shape
    p=[];z=[];suffix=[]
    def features(d):
        x=view(base,d)
        return x['pos'],x['rf']
    for d in dates:
        x,r=features(d)
        p.append(x);z.append(r)
        suffix.append(extra[d+'_suffix'])
    src=data['file']
    ref=features(BANK[int(part[-1])])
    positions=np.concatenate(p)
    p=np.take_along_axis(positions,o[...,None],axis=1)
    z=np.concatenate(z)
    at=np.concatenate(suffix)
    idx=np.arange(n)
    prev=idx.copy()
    thinned=np.zeros(n,dtype=bool)
    for f in np.unique(src):
        ii=idx[src==f]
        jj=ii[np.argsort(at[ii])]
        prev[jj[1:]]=jj[:-1]
        prev_keep=-10**9
        for j in jj:
            if at[j]>=prev_keep+250:
                thinned[j]=True
                prev_keep=at[j]
    assert np.array_equal(at-at[prev],dt)
    # The integer suffix acts only as a within-file order and approximate spacing index.
    moved=norm(p-p[prev]).max(1)
    # Give a hypothetical tracker perfect identities at the previous observation.
    # No current radio. Match current sorted positions by minimum total displacement.
    cost=norm(p[prev,:,None]-positions[:,None])
    oracle=np.all(choose(-cost)[0]==o,axis=1)
    # One step from predicted, rather than perfect, previous identities.
    # Infer a previous full assignment with that observation's radio and pose.
    assigned=np.take_along_axis(positions,data['prediction'][...,None],axis=1)
    carry=np.all(choose(-norm(assigned[prev,:,None]-positions[:,None]))[0]==o,axis=1)
    i,j=np.triu_indices(m,1)
    near=norm(p[:,i]-p[:,j]).argmin(1)
    miss=~data['right'][:,data['main']]
    swap=miss[idx,i[near]]&miss[idx,j[near]]&(miss.sum(1)==2)
    def repeat(a,b):
        seen={row.tobytes() for r in b for row in r}
        rows=[row.tobytes() for r in a for row in r]
        return dict(train_equal=sum(t in seen for t in rows),
               test_extra=len(rows)-len(set(rows)),test_extra_full=n-len({r.tobytes() for r in a}))
    return dict(lag=dt,thinned=thinned,step=moved,oracle_previous_visual=oracle,past_visual=carry,
             closest_pair_swap=swap,radio=repeat(z,ref[1]),xyz=repeat(p,ref[0]))

def check(root,extra):
    base=root/'radio'
    from overlap import overlap
    extra.update(overlap(root))
    result={}
    for part,dates in DATES.items():
        names,data=group_data(base,dates)
        data['main']=names.index('joint')
        score=registered(base,part,names,data)
        result[part]=dict(registered=score,challenge=exploratory(base,part,names,data,dates,extra))
    combo=[result[key]['registered'] for key in ('pilot-1','stress-1')]
    result['all_test_BP01']=dict(n=sum(k['n'] for k in combo),joint=sum(k['joint']['correct'] for k in combo))
    save('metrics',result)
    return result
