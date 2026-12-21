"""Independent tree, cross-fit and camera-feature replay with scikit-learn."""
from audit import BANK,DATES,HERE,view,sha,predict,packet,read,save,norm,root_path,choose,np,models,neighbors,design
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
import sklearn

def anatomy(x):
    p=x['pose'].astype(float)
    ref=p[:,:,2]
    n,m=ref.shape[:2]
    flat=lambda z:z.reshape(n,m,-1)
    i,j=np.triu_indices(5,1)
    lens=norm(p[:,:,i]-p[:,:,j])
    near=np.sort(norm(ref[:,:,None]-ref[:,None]),axis=2)[:,:,1:]
    return np.concatenate([flat(p),flat(p-ref[:,:,None]),lens,near],axis=-1)

def camera(bank,test):
    labels=np.tile(np.arange(bank['pos'].shape[1]),len(bank['pos']))
    out={d:{} for d in test}
    for model in ['forest_where','forest_bones','boost_bones']:
        if model.startswith('forest'):
            clf=ExtraTreesClassifier(n_jobs=1,n_estimators=180,min_samples_leaf=4,random_state=371865)
        else:
            clf=HistGradientBoostingClassifier(max_leaf_nodes=15,min_samples_leaf=24,
                  learning_rate=.075,random_state=371865,max_iter=96,l2_regularization=1.5,early_stopping=False)
        def x(u):
            v=anatomy(u) if model.endswith('bones') else u['pos']
            return v.reshape(-1,v.shape[2])
        clf.fit(x(bank),labels)
        for day,q in test.items():
            n,m=q['pos'].shape[:2]
            p=clf.predict_proba(x(q)).reshape(n,m,m).swapaxes(1,2)
            out[day][model]=choose(np.log(p.clip(1e-8)))[0]
        del clf
    return out

def chunks(bank,q,cols=slice(None)):
    t=bank['rf'][...,cols]; z=q['rf'][...,cols]
    fw=np.stack([neighbors(z[:,r],t[:,r],16)[0] for r in range(t.shape[1])],1)
    rv=np.stack([neighbors(q['u'],p,16)[0] for p in bank['u'].swapaxes(0,1)],1)
    for i in range(0,len(z),128):
        ii=np.arange(i,min(len(z),i+128))
        yield ii,design(bank,q,t,z,fw,rv,ii,ii)

def summary(x):
    s=np.concatenate([x[...,0,:],x.mean(-2),x.max(-2),x.min(-2)],axis=-1)
    h=s.reshape(x.shape[:3]+(-1,))
    return np.concatenate([h,h-h.mean(1,keepdims=True),h-h.mean(2,keepdims=True)],-1)

def train(base,g,data):
    n,m=data['pos'].shape[:2]
    src=data['recording']
    folds=np.array([int(sha(('near|'+f).encode())[:8],16)%6 for f in src])
    fit=np.empty((n,m,m,384),dtype='f')
    bins=[]
    holdouts={}
    if g==1:
        for mode,cols in [('both',slice(None)),('phase',slice(12)),('power',slice(12,None))]:
            holdouts[mode]=(cols,models(base,mode),np.zeros(3,dtype=int))
    for j in range(6):
        choose_fold=np.flatnonzero(folds==j)
        bins.append([len(np.unique(src[choose_fold])),len(choose_fold)])
        assert not set(src[choose_fold])&set(src[folds!=j])
        def pick(i):
            return {k:data[k][i] for k in ('pos','axis','u','rf')}
        b=pick(folds!=j)
        u=pick(choose_fold)
        for idx,x in chunks(b,u):
            fit[choose_fold[idx]]=summary(x)
            if g==1:
                for a,w in enumerate(holdouts['both'][1]):
                    holdouts['both'][2][a]+=np.all(predict(x,w).argmax(-1)==np.arange(m),1).sum()
        if g==1:
            for mode in ('phase','power'):
                cols,weights,count=holdouts[mode]
                for _,x in chunks(b,u,cols):
                    for a,w in enumerate(weights):
                        count[a]+=np.all(predict(x,w).argmax(-1)==np.arange(m),1).sum()
    stats={}
    if g==1:
        ref=read(base/'models/summary.json')['models']
        for k,(_,__,v) in holdouts.items():
            for seed,total in zip([77123,221109,613921],v):
                file=f'{k}-{seed}.npz'
                stats[file]=dict(rows_correct=total,recorded=ref[file]['calibration_hit'])
                assert stats[file]['rows_correct']==stats[file]['recorded'],stats
    y=np.broadcast_to(np.eye(m,dtype='i'),(n,m,m)).ravel()
    tree=HistGradientBoostingClassifier(early_stopping=False,max_leaf_nodes=13,min_samples_leaf=36,
             learning_rate=.079,l2_regularization=1.5,max_iter=135,random_state=65109)
    tree.fit(fit.reshape(-1,384),y)
    return tree,dict(calibration=stats,fold_file_scene_counts=bins)

def check_trees(root):
    base=root/'radio'
    results={'sklearn':sklearn.__version__}
    for g,d in BANK.items():
        bank=view(base,d)
        dates=[d for part,dates in DATES.items() if int(part[-1])==g for d in dates]
        test={a:view(base,a) for a in dates}
        guesses=camera(bank,test)
        local,folds=train(base,g,bank)
        if g==1:
            original=local
        result=results[str(g)]={**folds,'assignment_mismatches':{}}
        for day,q in test.items():
            a=packet(base/'forecasts'/('guess-'+day+'.npz'))
            names=a['method'].tolist()
            guesses[day].update({name:np.empty_like(a['assignment'][:,0]) for name in ('tree_local','tree_source')})
            for i,z in chunks(bank,q):
                x=summary(z).reshape(-1,384)
                for name,model in [('tree_local',local),('tree_source',original)]:
                    guesses[day][name][i]=choose(model.decision_function(x).reshape(z.shape[:3]))[0]
            r={name:int(np.any(v!=a['assignment'][:,names.index(name)],1).sum()) for name,v in guesses[day].items()}
            print(day,r,flush=True)
            result['assignment_mismatches'][day]=r
    save('trees',results)
    return results

if __name__=='__main__':
    check_trees(root_path())
