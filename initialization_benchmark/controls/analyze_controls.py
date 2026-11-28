"""Audit and analyze completed controls and stored benchmark metrics. No optimization."""
from pathlib import Path
import sys,csv,json,itertools
sys.dont_write_bytecode=True
import run_controls as c
import numpy as np
from scipy.stats import wilcoxon
R=c.ROOT;s=c.s

def csvout(name,rows):
    with (R/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def passed(m,ref,t):
    return bool(m['training_feasible'] and ref['training_feasible'] and m['mean_settling_s']<=t*ref['mean_settling_s'] and m['worst_settling_s']<=t*ref['worst_settling_s'] and m['local_passes']>=ref['local_passes'] and m['combined_passes']>=ref['combined_passes'])

def holm(p):
    out=np.empty(len(p));previous=0
    for rank,i in enumerate(np.argsort(p)):
        previous=max(previous,min(1,float(p[i])*(len(p)-rank)));out[i]=previous
    return out

def wp(a,b):return 1. if np.array_equal(a,b) else float(wilcoxon(a,b,alternative='two-sided',method='auto').pvalue)

def main():
    protocol=s.read(R/'protocol.json');plants=s.read(R/'plants.json');inputs=s.read(R/'inputs.json')['rows']
    cfg=s.b.original.config();baseline=s.b.encode(s.b.baseline(),cfg)
    records=[]
    for d in plants:
        for seed in c.SEEDS:
            ref=s.read(c.NEW/d['id']/f'reference_{seed}.json')
            for m in c.METHODS:
                stem=R/'runs'/d['id']/f'{m}_{seed}';r=s.read(stem.with_suffix('.json'))
                with np.load(stem.with_suffix('.npz')) as a:
                    z=a['ledger'];pool=a['initial_pool'];x=a['initial'];v=a['velocity']
                    assert z.shape==(1800,12) and np.isfinite(z).all()
                    assert np.array_equal(z[:,0],np.arange(1,1801))
                    assert np.array_equal(z[:,3],np.minimum.accumulate(z[:,2]))
                    assert len(np.unique(z[:,4:].round(13),axis=0))==1800
                    assert np.all((z[:,4:]>=0)&(z[:,4:]<=1))
                    assert np.array_equal(pool,c.initial(m.removesuffix('_baseline'),seed,inputs[d['id']]))
                    assert np.array_equal(pool[0],baseline)
                    assert np.array_equal(v,np.random.default_rng(seed+1000000).uniform(-.1,.1,(64,8)))
                    if m=='obl_baseline':
                        assert np.array_equal(z[:128,4:],pool)
                        assert np.array_equal(x,pool[np.argsort(z[:128,2],kind='stable')[:64]])
                    else:assert np.array_equal(x,pool)
                    if m=='nominal_neighborhood':
                        guided=c.BASE_INITIAL('hybrid',seed,inputs[d['id']]);assert np.array_equal(pool[33:],guided[33:])
                    f=r['checkpoints'][-1];bestrow=z[np.argmin(z[:,2])]
                    assert f['evaluations']==r['evaluations']==1800
                    assert np.isclose(f['fitness'],z[-1,3],rtol=1e-12,atol=1e-12)
                    assert np.allclose(f['gains'],s.b.decode(bestrow[4:],cfg),rtol=1e-12,atol=1e-12)
                    assert f['passed']==passed(f,ref,1.05)
                    assert (r['plant'],r['seed'],r['method'])==(d['id'],seed,m)
                    records.append(dict(plant=d['id'],seed=seed,method=m,**f))
    assert len(records)==150
    assert all(s.sha(p)==h for p,h in protocol['frozen_hashes'].items())
    audit=dict(status='PASS',runs=150,missing_runs=0,failed_or_incomplete_runs=0,optimizer_evaluations=270000,budget_per_run=1800,obl_screening_evaluations_per_run=128,unchanged_frozen_files=len(protocol['frozen_hashes']),original_results_unchanged=True,hardware_runs=0)
    c.save(R/'AUDIT.json',audit)
    csvout('new_runs.csv',[{k:v for k,v in row.items() if k!='gains'} for row in records])
    names=[p['name'] for p in cfg['parameters']]
    csvout('final_gains.csv',[dict(plant=r['plant'],seed=r['seed'],method=r['method'],**dict(zip(names,r['gains']))) for r in records])
    datasets=[('Drone_31-40',R.parent/'benchmark_extension',Path(protocol['first_set_reference_root']),[48001,48002,48003]),('Drone_41-50',c.NEW,c.NEW,c.SEEDS)]
    sensitivity=[];perrun=[];by_method={};comparison=[]
    for cohort,folder,refs,seeds in datasets:
        ids=sorted({p.name for p in (folder/'runs').glob('Drone_*')})
        for method in s.METHODS+c.METHODS:
            present=method in s.METHODS or cohort=='Drone_41-50'
            rows=[]
            if present:
                source=folder if method in s.METHODS else R
                for plant in ids:
                    for seed in seeds:
                        result=s.read(source/'runs'/plant/f'{method}_{seed}.json');met=result['checkpoints'][-1]
                        ref=s.read(refs/plant/f'reference_{seed}.json')
                        assert met['passed']==passed(met,ref,1.05)
                        rows.append((plant,seed,met,ref))
                        for tol in [1.,1.05,1.1]:
                            perrun.append(dict(cohort=cohort,plant=plant,seed=seed,method=method,tolerance=tol,passed=passed(met,ref,tol),final_cost=met['fitness'],mean_settling_s=met['mean_settling_s'],worst_settling_s=met['worst_settling_s'],reference_mean_settling_s=ref['mean_settling_s'],reference_worst_settling_s=ref['worst_settling_s'],training_feasible=met['training_feasible'],reference_training_feasible=ref['training_feasible'],local_passes=met['local_passes'],reference_local_passes=ref['local_passes'],combined_passes=met['combined_passes'],reference_combined_passes=ref['combined_passes']))
            for tol in [1.,1.05,1.1]:
                sensitivity.append(dict(cohort=cohort,method=method,tolerance=tol,passes=sum(passed(m,r,tol) for _,_,m,r in rows) if present else 'not run',runs=len(rows),status='available' if present else 'not run'))
            if cohort=='Drone_41-50':
                costs=np.array([m['fitness'] for _,_,m,_ in rows]);by_method[method]=costs
                comparison.append(dict(method=method,passes=sum(m['passed'] for _,_,m,_ in rows),runs=30,median_final_cost=float(np.median(costs)),q25=float(np.quantile(costs,.25)),q75=float(np.quantile(costs,.75))))
    csvout('comparison_all_12_arms.csv',comparison);csvout('tolerance_sensitivity.csv',sensitivity);csvout('tolerance_per_run.csv',perrun)
    tests=[];h=by_method['hybrid'];signs=np.array(list(itertools.product([-1,1],repeat=10)))
    for m in c.METHODS:
        other=by_method[m];hm=h.reshape(10,3).mean(axis=1);om=other.reshape(10,3).mean(axis=1)
        clusters=np.log(h/other).reshape(10,3).mean(axis=1)
        tests.append(dict(comparator=m,seed_pairs=30,seed_wilcoxon_p=wp(h,other),plant_pairs=10,plant_wilcoxon_p=wp(hm,om),plant_signflip_p=float(np.mean(abs(signs@clusters/10)>=abs(clusters.mean())-1e-14)),hybrid_seed_wins=int((h<other).sum()),hybrid_seed_ties=int((h==other).sum()),hybrid_plant_wins=int((hm<om).sum())))
    for key in ['seed_wilcoxon','plant_wilcoxon','plant_signflip']:
        for row,p in zip(tests,holm([r[key+'_p'] for r in tests])):row[key+'_holm_p']=float(p)
    csvout('hybrid_vs_controls_statistics.csv',tests)
    c.save(R/'summary.json',dict(audit=audit,comparison=comparison,tests=tests,tolerance=sensitivity))
    lines=['FROZEN INITIALIZATION CONTROLS','', 'Audit PASS: 150/150 runs, exactly 1800 unique evaluations each (270000 total). OBL includes 128 screening evaluations. Existing results and frozen inputs unchanged.','', 'Drone_41-50, final quality tolerance 1.05','Method | Passes / 30 | Median final cost']
    lines += [f"{r['method']} | {r['passes']}/30 | {r['median_final_cost']:.8f}" for r in comparison]
    lines += ['', 'Paired hybrid comparisons (two-sided, five-comparison Holm families):','Comparator | Seed Holm p | Plant Holm p']
    lines += [f"{r['comparator']} | {r['seed_wilcoxon_holm_p']:.6g} | {r['plant_wilcoxon_holm_p']:.6g}" for r in tests]
    for cohort,_,_,_ in datasets:
        lines+=['',cohort+' tolerance sensitivity','Method | 1.00 | 1.05 | 1.10']
        for method in s.METHODS+c.METHODS:
            values=[r['passes'] for r in sensitivity if r['cohort']==cohort and r['method']==method]
            lines += [method+' | '+' | '.join(str(v) for v in values)]
    lines+=['','No optimizations or simulations were rerun for tolerance sensitivity. First-set new controls are not run. Plant-level Wilcoxon uses arithmetic mean final costs across three seeds. Original-style log-ratio sign-flip results are provided separately. No hardware trials or model retraining.']
    (R/'RESULTS.txt').write_text('\n'.join(lines));print('\n'.join(lines),flush=True)
    c.save(R/'status.json',dict(stage='AUDIT_AND_ANALYSIS_COMPLETE',completed=150,total=150,audit='PASS'))
if __name__=='__main__':main()
