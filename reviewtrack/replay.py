"""From the repository root, python -B reviewtrack/replay.py."""
from audit import network_check,root_path,packet,read,verify_seals,HERE,DATES
from score import check
from trees import check_trees
from threadpoolctl import threadpool_limits

def validate(root,net,tree):
    assert verify_seals(root)==read(HERE/'inputs.json')
    for part,dates in DATES.items():
        seen=tree[part[-1]]['assignment_mismatches']
        for d in dates:
            r=net[d]
            names=packet(root/'radio/forecasts'/('guess-'+d+'.npz'))['method']
            independent={**r['assignment_mismatches'],**seen[d]}
            assert len(independent)==len(names)==33 and set(independent)==set(names)
            assert not any(independent.values()),(d,independent)
            assert not any(r['auxiliary_mismatches'].values()),d
            assert r['logit_max']<2e-5 and r['margin_max']<4e-5,(d,r)
    print("All 33 assignment paths match. All registered scores and gates reproduced.")

def replay():
    root=root_path()
    with threadpool_limits(1):
        net,aux=network_check(root)
        check(root,aux)
        tree=check_trees(root)
        validate(root,net,tree)
if __name__=='__main__':
    replay()
