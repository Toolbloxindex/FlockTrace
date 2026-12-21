"""Run with python -B replay.py [FlockTrace_root]. No network or third-party code from the study."""
import os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
if not __debug__:
    raise RuntimeError('Assertions are required. Run without -O.')

from inputs import project,load,save,inventory
from grade import selfcheck,score_all,panel
from agreement import verify
from position import diagnostic,synthetic,compare_space
from sensitivity import analyze
import rigid

def main():
    selfcheck()
    synthetic()
    rigid.selfcheck()
    root=project(*sys.argv[1:])
    batches=load(root)
    out={k:{} for k in ('inventory','scores','agreement','position','sensitivity')}
    for k,q in batches.items():
        out['inventory'][k]=inventory(q)
        scores=score_all(q)
        result=panel(q,scores)
        out['scores'][k]=result
        out['agreement'][k]=verify(root,k,q,scores,result)
        out['sensitivity'][k]=analyze(q,scores)
        out['position'][k]=diagnostic(q)
        out['position'][k]['shared_map']=rigid.partitioned(q)
        t=out['position'][k]
        assert t['summary']['strict']==result['strict']['hit']
        assert t['summary']['time']==t['shared_map']['timed']==result['variants']['time']['hit']
        assert t['translation']['lower']>=t['summary']['strict']
        assert t['translation']['upper']<=t['shared_map']['rigid']['upper']
        for group in ('translation','translation_per_date','translation_per_recording'):
            assert t[group]['lower']==t[group]['witness_hits']==t[group]['upper']
        print(k,out['agreement'][k]['decision'],result['strict']['hit'],result['strict']['n'],
              'translation range',t['translation']['lower'],t['translation']['upper'],flush=True)
    out['space']=compare_space(batches)
    for k,v in out.items():
        save(k,v)
    print('All checks passed.')

if __name__=='__main__':
    main()
