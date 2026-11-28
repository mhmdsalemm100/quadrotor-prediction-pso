"""Additive frozen-pipeline controls; only this directory receives outputs."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import sys,json,hashlib,time,inspect,argparse
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
os.environ['NUMBA_CACHE_DIR']=str(ROOT/'runtime_cache')
sys.path.insert(0,str(ROOT.parent/'benchmark_extension'))
import study_extension as s
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
NEW=ROOT.parent/'new_configuration_validation'
OLD_REFERENCE=s.OLD
METHODS=['random_baseline','lhs_baseline','obl_baseline','chaotic_baseline','nominal_neighborhood']
SEEDS=[590101,590102,590103]
BASE_INITIAL=s.initial
BASE_OPTIMIZE=s.optimize

def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2));temp.replace(p)

def initial(method,seed,inputs):
    baseline=s.b.encode(s.b.baseline(),s.b.original.config())
    if method=='nominal_neighborhood':
        x=np.random.default_rng(seed).random((64,8))
        x[0]=baseline
        x[1:33]=np.clip(baseline+np.random.default_rng(seed+910000).normal(0,.025,(32,8)),0,1)
    else:
        x=BASE_INITIAL(method,seed,inputs).copy();x[0]=baseline
    return x

def optimize(method,seed,inputs,objective,budget=1800):
    return BASE_OPTIMIZE(method.removesuffix('_baseline'),seed,inputs,objective,budget)

def setup():
    s.ROOT=ROOT;s.OLD=NEW;s.CHECKPOINTS=[1800]
    s.initial=initial;s.optimize=optimize

def prepare():
    assert not (ROOT/'protocol.json').exists(), 'Protocol already exists; use run to resume.'
    protocol=s.read(NEW/'protocol.json'); hashes=protocol['frozen_hashes'].copy()
    for folder in [ROOT.parent/'benchmark_extension'/'runs',NEW/'runs']:
        for p in folder.rglob('*'):
            if p.is_file():hashes[str(p.resolve())]=s.sha(p)
    for p in NEW.glob('Drone_*/reference_*'):
        if p.is_file():hashes[str(p.resolve())]=s.sha(p)
    for base in [NEW,OLD_REFERENCE]:
        for name in ['plants.json','inputs.json','protocol.json']:
            p=base/name;hashes[str(p.resolve())]=s.sha(p)
    for name in ['plants.json','inputs.json']:
        save(ROOT/name,s.read(NEW/name))
    save(ROOT/'protocol.json',dict(methods=METHODS,seeds=SEEDS,budget=1800,runs=150,particles=64,dimensions=8,
        frozen_hashes=hashes,source_optimizer_sha256=s.sha(ROOT.parent/'benchmark_extension/study_extension.py'),
        initializer='Generic pool identical to original, except pool row 0 replaced by encoded nominal baseline. OBL retains all other 127 candidates, charges all 128, then selects best 64; baseline need not survive screening but its evaluation participates in global best. No additional opposite is created for baseline.',
        nominal_neighborhood='Baseline + 32 clipped Gaussian perturbations sigma .025 in normalized log coordinates, rng seed+910000; rows 33:64 identical to guided global particles (default_rng(seed)).',
        optimizer='Original optimize function called unchanged; same velocity/update RNG, inertia, c1,c2, clipping, cache, and 1800 budget.',
        reference_root=str(NEW.resolve()),first_set_reference_root=str(OLD_REFERENCE),
        validation='Full original metrics evaluated only for final controller, excluded from optimizer evaluation budget.',
        statistics='Five two-sided paired Wilcoxon tests vs frozen hybrid. Seed level: 30 pairs. Plant level: arithmetic mean final cost across three seeds, 10 pairs. Holm separately across five comparisons for each level. Also retain original-style whole-plant sign-flip log-ratio sensitivity.',
        tolerance='1.00,1.05,1.10 multiply reference mean and worst settling. Feasibility and local/combined robustness criteria unchanged. Existing seven arms on both sets; five new controls on Drone_41-50 only. First-set new controls marked not run.',
        hardware_runs=0,retraining=False))

def selftest():
    inputs=s.read(NEW/'inputs.json')['rows']['Drone_41'];baseline=s.b.encode(s.b.baseline(),s.b.original.config())
    setup()
    for method in METHODS:
        z,x,v,pool=optimize(method,SEEDS[0],inputs,lambda u:np.sum((u-.37)**2),1800)
        assert np.array_equal(pool[0],baseline)
        original=BASE_INITIAL(method.removesuffix('_baseline') if method!='nominal_neighborhood' else 'hybrid',SEEDS[0],inputs)
        if method=='nominal_neighborhood':assert np.array_equal(pool[33:],original[33:])
        else:assert np.array_equal(pool[1:],original[1:])
        assert np.array_equal(v,np.random.default_rng(SEEDS[0]+1000000).uniform(-.1,.1,(64,8)))
        if method=='obl_baseline':
            assert np.array_equal(z[:128,4:],pool)
            assert np.array_equal(x,pool[np.argsort(z[:128,2],kind='stable')[:64]])
    print('SELFTEST PASS: all five initializers, original optimizer, 1800 unique evaluations and OBL accounting',flush=True)

def worker(job):
    setup()
    stem=ROOT/'runs'/job[0]['id']/f'{job[2]}_{job[1]}'
    assert not stem.with_suffix('.json').exists(), 'Never overwrite completed run'
    return s.run_one(job)

def run(workers):
    p=s.read(ROOT/'protocol.json')
    assert all(s.sha(path)==h for path,h in p['frozen_hashes'].items()), 'Frozen input changed'
    plants=s.read(ROOT/'plants.json');inputs=s.read(ROOT/'inputs.json')['rows']
    jobs=[(d,seed,m,inputs[d['id']]) for d in plants for seed in SEEDS for m in METHODS]
    jobs=[j for j in jobs if not (ROOT/'runs'/j[0]['id']/f'{j[2]}_{j[1]}.json').exists()]
    np.random.default_rng(20261127).shuffle(jobs);done=150-len(jobs)
    save(ROOT/'status.json',dict(stage='RUNNING',completed=done,total=150))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(worker,j) for j in jobs]):
            result=f.result();done+=1
            save(ROOT/'status.json',dict(stage='RUNNING',completed=done,total=150,last=result))
            print(done,'/150',result,flush=True)
    save(ROOT/'status.json',dict(stage='SIMULATIONS_COMPLETE',completed=150,total=150))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','test','run']);parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='test':selftest()
    else:run(args.workers)
