"""Verify archived numerical evidence without importing PyTorch or running a simulator."""
import argparse, ast, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import trapezoid
from scipy.signal import welch

REPO=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def selected_functions(path,names,namespace):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names]
    exec(compile(tree,str(path),'exec'),namespace)
def main(root):
    identity=json.loads((root/'run_identity.json').read_text())
    assert identity['run_id']=='d9256752d7cda39bd493'
    for name,value in identity['sources'].items():
        assert sha(REPO/'codex_project/elcon'/name)==value,name
    repository_manifest=REPO/'MANIFEST_SHA256.json'
    if repository_manifest.exists():
        for name,row in json.loads(repository_manifest.read_text()).items():
            p=REPO/name
            assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],name
    manifest=root.parent/'MANIFEST_SHA256.json'
    if not manifest.exists():raise FileNotFoundError('Release manifest is required: '+str(manifest))
    files=json.loads(manifest.read_text())
    for name,row in files.items():
        p=root.parent/name
        assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],name
    methods=['catenary_qp','dob_qp','residual_qp','always_on_hybrid_qp','slow_fast_composite_qp']
    scenarios=['nominal','slow_uncertainty','transition_chirp','fast_dynamics','mixed_disturbance','boundary_constraints']
    ns=dict(np=np,pd=pd,stats=stats,trapezoid=trapezoid,welch=welch,CFG=identity['config'],MASTER_SEED=identity['master_seed'],
        PROPOSED=methods[-1],FIXED=methods[:-1],ORDINARY=scenarios[:-1],TMIN=150.,TMAX=1500.)
    selected_functions(REPO/'codex_project/elcon/metrics.py',{'rms','vector_rms','bandpower_xyz','summarize_control','metric_rows','bootstrap_ci','holm','signed_test','paired_statistics'},ns)
    selected_functions(REPO/'codex_project/elcon/experiments.py',{'read_episode'},ns)
    logs=sorted((root/'data/test').glob('*/*.csv.gz')); assert len(logs)==600
    metrics=pd.DataFrame([ns['summarize_control'](ns['read_episode'](p)) for p in logs])
    assert metrics.episode_completed.sum()==598
    saved=pd.read_csv(root/'tables/control_metrics_by_trial.csv',keep_default_na=False)
    keys=['scenario','method','trial']; fresh=metrics.set_index(keys).sort_index(); saved=saved.set_index(keys).sort_index()[fresh.columns]
    numeric=fresh.columns.difference(['termination_reason'])
    saved[numeric]=saved[numeric].replace('',np.nan).apply(pd.to_numeric)
    pd.testing.assert_frame_equal(fresh,saved,check_dtype=False,rtol=1e-9,atol=1e-12)
    summary,pairs=ns['paired_statistics'](metrics)
    for df,name in ((summary,'paired_control_statistics'),(pairs,'paired_trial_differences')):
        pd.testing.assert_frame_equal(df,pd.read_csv(root/f'tables/{name}.csv'),check_dtype=False,rtol=1e-9,atol=1e-11)
    vibration,_=ns['paired_statistics'](metrics,outcomes=('primary_pos_rmse','vibration_bandpower_m2'))
    vibration=vibration[vibration.outcome=='vibration_bandpower_m2'].reset_index(drop=True)
    vibration=vibration.rename(columns={n:n+'2' for n in vibration if n.endswith('_m')})
    pd.testing.assert_frame_equal(vibration,pd.read_csv(root/'tables/paired_vibration_statistics.csv'),check_dtype=False,rtol=1e-9,atol=1e-11)
    predictions=pd.read_csv(root/'tables/prediction_metrics.csv')
    with np.load(root/'data/predictions.npz',allow_pickle=False) as arrays:
        for row in predictions.itertuples(index=False):
            target=arrays[f'{row.split}_target']
            pred=np.zeros_like(target) if row.seed==-1 else arrays[f'{row.split}_{row.model}_{row.seed}']
            calculated=ns['metric_rows'](target,pred,row.model,row.split,row.seed,arrays[f'{row.split}_trajectory_index'])
            for name,value in calculated.items():
                if name not in {'model','split','seed'}:np.testing.assert_allclose(value,getattr(row,name),rtol=1e-9,atol=1e-11)
    probes=pd.read_csv(root/'tables/validation_excitation_map.csv'); accepted=probes[probes.status=='accepted']; assert len(accepted)==25
    for row in accepted.itertuples(index=False):
        with np.load(root/f'data/probe/{row.seed}.npz',allow_pickle=False) as arrays:
            for kind in ('param','dynamic','total'):
                for interval,label in ((slice(0,3),'force_rms_N'),(slice(3,6),'moment_rms_Nm')):
                    np.testing.assert_allclose(ns['vector_rms'](arrays[kind][:,interval]),getattr(row,f'{kind}_{label}'),rtol=1e-9)
            ratio=ns['vector_rms'](arrays['dynamic'][:,:3])/max(ns['vector_rms'](arrays['total'][:,:3]),1e-9)
            np.testing.assert_allclose(ratio,row.dynamic_fraction,rtol=1e-9)
    with np.load(root/'data/identification.npz',allow_pickle=False) as a,np.load(root/'data/scalers.npz',allow_pickle=False) as s:
        for prefix,key,axis in (('feat','features',(0,1)),('yl','ylocal',(0,1)),('yw','ywrench',0)):
            values=a['train__'+key].astype(np.float64); sd=values.std(axis=axis); sd=np.where(sd<1e-8,1.,sd)
            np.testing.assert_allclose(values.mean(axis=axis),s[prefix+'_mean'],atol=1e-12,rtol=1e-9)
            np.testing.assert_allclose(sd,s[prefix+'_std'],atol=1e-12,rtol=1e-9)
    result=dict(run_id=identity['run_id'],source_hashes=len(identity['sources']),release_files=len(files),main_trials=len(metrics),completed=int(metrics.episode_completed.sum()),paired_rows=len(pairs),prediction_summaries=len(predictions),accepted_probes=len(accepted),training_normalizers='matched training-only moments')
    print(json.dumps(result,indent=2)); return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);a=p.parse_args();main(a.data.resolve())
