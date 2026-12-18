"""Calibrate a fixed-density steel graph; run beside revised mesh_convergence.py.
Use config.GRAPH for density by default. Both objectives share identical trial results
within this execution, but each has its own GP, budget and candidate rankings.
"""

from pathlib import Path
from datetime import datetime
import time
import json
import argparse
import traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtr
PROBE_NAMES = ("TC_0", "TC_1", "TC_2", "TC_3")
import mesh_convergence as mesh_study
from mesh_convergence import RANDOM_SEED
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

PROJECT_DIR = Path(__file__).resolve().parents[2]
MESH_DIR = PROJECT_DIR / 'Validation/Results/MeshConvergence'
OUTPUT_DIR = PROJECT_DIR / 'Validation/Results/Calibration'

TC_COLUMNS = ('ch0', 'ch1', 'ch2', 'ch3')

# Optimization settings
METHOD = 'bayesian'
OBJECTIVES = ('worst', 'pooled')
EVALUATIONS_PER_OBJECTIVE = {'worst': 30, 'pooled': 30}
OBJECTIVE = 'worst'  # Assigned by main; do not edit.
TOP_CANDIDATES = 10

# Figure output settings.
FIGURE_FOLDER_NAME = "Figures"
FIGURE_DPI = 300
SHOW_FIGURES = False  # Keep False for unattended calibration.
# Reuse identical full simulations across the two searches within this run.
REUSE_SHARED_EVALUATIONS = True

# Density stays fixed. Default uses config.GRAPH['node_density'].
DENSITY_SOURCE = 'config'  # 'config' or 'mesh_csv'
MESH_SELECTION_FILE = MESH_DIR / 'selected_density.csv'
# For a TC_2_and_3 selection, set the full path to that group's selected_density.csv.
# The CSV choice changes the density only, not the four-channel objective.

# Parameter bounds
BOUND_MODE = 'physical'

EPSILON_BOUNDS = (3e-3, 15e-3)  # m
GAIN_BOUNDS = (1e5, 1e8)        # m^-2

# Dimensionless parameter bounds
ETA_BOUNDS = (1.0, 4.0)
LOG_GAMMA_BOUNDS = (-1.0, 3.0)

# Bayesian optimization
N_INITIAL = 10
MAX_PROPOSALS = 150
OPT_SEED = 42

# Grid search
GRID_ETA = np.linspace(*ETA_BOUNDS, 7)
GRID_LOG_GAMMA = np.linspace(*LOG_GAMMA_BOUNDS, 6)

# Thermocouple response
APPLY_SENSOR_RESPONSE = True
TC_RESPONSE_TIME_S = 2.0
TC_RESPONSE_FRACTION = 0.6321205588
TC_TAU_S = -TC_RESPONSE_TIME_S / np.log1p(-TC_RESPONSE_FRACTION)

# Thermocouple accuracy
TC_ACCURACY_C = 4.0 * 5/9
TC_ACCURACY_MAX_C = (533-32)*5/9
TC_MAX_C = (900-32)*5/9

# Calibration requirements
MIN_COVERAGE = 0.95
MIN_SAMPLES = 3
MAX_ACCEPTABLE_TC_RMSE_C = TC_ACCURACY_C


def preflight(settings):
    """Use the mesh study's identical feasibility screen without launching it.

    The revised mesh script defers imports until main(); initialize those
    dependencies explicitly because calibration calls preflight directly.
    """
    from config import BUILD, GRAPH
    import simulation_runner as runner
    mesh_study.GRAPH = GRAPH
    mesh_study.BUILD = BUILD
    mesh_study.runner = runner
    mesh_study.cKDTree = cKDTree
    mesh_study.connected_components = connected_components
    return mesh_study.preflight(settings)


def selected_mesh():
    from config import GRAPH
    if DENSITY_SOURCE == 'config':
        d = float(GRAPH['node_density'])
        epsilon, gain = float(GRAPH['epsilon']), float(GRAPH['gain'])
        provenance = 'config.GRAPH'
    elif DENSITY_SOURCE == 'mesh_csv':
        df = pd.read_csv(MESH_SELECTION_FILE)
        if len(df) != 1 or 'node_density' not in df:
            raise ValueError('Expected exactly one selected-density row')
        chosen = df.iloc[0]
        d = float(chosen['node_density'])
        epsilon = float(chosen.get('epsilon_m', GRAPH['epsilon']))
        gain = float(chosen.get('gain', GRAPH['gain']))
        provenance = str(MESH_SELECTION_FILE)
        print('Mesh selection source:', provenance)
        print('Mesh convergence applies only to the original graph parameters.')
    else:
        raise ValueError("DENSITY_SOURCE must be 'config' or 'mesh_csv'")
    if not np.isfinite([d, epsilon, gain]).all() or min(d,epsilon,gain)<=0:
        raise ValueError('Density, epsilon and gain must be positive and finite')
    h = d**(-1/3)*1e-3
    settings = dict(density=d, node_density=d, epsilon_m=epsilon, gain=gain,
                    characteristic_spacing_mm=h*1000, eta=epsilon/h,
                    gamma=gain*h**2)
    result = preflight(settings)
    if 'n_nodes' not in result or result.get('status') == 'memory cap':
        raise ValueError(f"Selected density cannot be screened: {result.get('status')}")
    if not result['feasible']:
        if result.get('status') != 'disconnected':
            raise ValueError(f"Selected graph not feasible: {result.get('status')}")
        print('Starting graph is disconnected; searching epsilon within bounds.')
    result.update(node_density=d, density_source=provenance)
    print(f'Fixed node density: {d:g} nodes/mm³; {result["n_nodes"]} nodes')
    print('Recheck numerical convergence after calibration.')
    return pd.Series(result)


def run_simulation(**kwargs):
    # Load the thermal solver only when a new evaluation is required.
    from simulation_runner import run_simulation as solve
    return solve(**kwargs)


def find_data_file():
    checked = []
    for root in (PROJECT_DIR, *list(PROJECT_DIR.parents)[:4]):
        for pass_folder in ("Pass_1", "Pass1"):
            candidate = (root / "A36Steel_Info" / "ThermalData" /
                         "Processed" / pass_folder / "Thermocouples_Pass1.csv")
            checked.append(candidate)
            if candidate.is_file():
                return candidate
    raise FileNotFoundError("Thermocouples_Pass1.csv not found. Checked:\n" +
                            "\n".join(str(p) for p in checked))


def load_experimental_data():
    path = find_data_file()
    df = pd.read_csv(path)
    required = ["RelativeTime_s", "IsDepositing", *TC_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    df["RelativeTime_s"] = pd.to_numeric(df["RelativeTime_s"], errors="coerce")
    for col in TC_COLUMNS:
        # Boolean FALSE and blank entries are missing, NOT 0 degrees Celsius.
        df[col] = pd.to_numeric(
            df[col].replace({True: np.nan, False: np.nan,
                             "TRUE": np.nan, "FALSE": np.nan,
                             "true": np.nan, "false": np.nan}),
            errors="coerce",
        )
    df["IsDepositing"] = (df["IsDepositing"].astype(str).str.strip()
                          .str.lower().isin(("true", "1")))
    df = df.loc[df["RelativeTime_s"].notna() &
                (df["RelativeTime_s"] >= 0)].copy()
    df = (df.groupby("RelativeTime_s", as_index=False)
          .agg({**{col: "mean" for col in TC_COLUMNS}, "IsDepositing": "max"})
          .sort_values("RelativeTime_s").reset_index(drop=True))
    print(f"Experimental file: {path}")
    for col in TC_COLUMNS:
        print(f"  {col}: {df[col].notna().sum()} valid readings")
    if not any(df[col].notna().any() for col in TC_COLUMNS):
        raise ValueError("No usable experimental thermocouple measurements.")
    return df



def sensor_response(t, y):
    t, y = np.asarray(t, float), np.asarray(y, float)
    if t.ndim != 1 or len(t)<2 or y.shape != (len(t),4) or not np.isfinite(t).all() or not np.isfinite(y).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid simulation history')
    if not APPLY_SENSOR_RESPONSE:
        return y.copy()
    z = y.copy()
    for i, dt in enumerate(np.diff(t), 1):
        a = -np.expm1(-dt/TC_TAU_S)
        # Exact first-order response to linearly interpolated surface temperature.
        z[i] = (1-a)*z[i-1] + a*y[i-1] + (1-a*TC_TAU_S/dt)*(y[i]-y[i-1])
    return z


def accuracy_band(temp):
    temp = np.asarray(temp, float)
    # Above 533 F the percentage is assumed relative to Fahrenheit reading.
    return np.where((temp>=0)&(temp<=TC_ACCURACY_MAX_C), TC_ACCURACY_C,
                    np.where((temp>TC_ACCURACY_MAX_C)&(temp<=TC_MAX_C),
                             .0075*(temp*9/5+32)*5/9, np.nan))


def metrics(experimental, t, y):
    t, y = np.asarray(t, float), np.asarray(y, float)
    if t.ndim != 1 or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or y.shape != (len(t),4):
        raise ValueError('Invalid simulation history')
    et = experimental.RelativeTime_s.to_numpy(float)
    row, errors, rmses, percentage_errors = {}, [], [], []
    for k, ch in enumerate(TC_COLUMNS):
        obs = experimental[ch].to_numpy(float)
        valid = np.isfinite(obs) & np.isfinite(et)
        q, measured = et[valid], obs[valid]
        predicted = np.interp(q,t,y[:,k],left=np.nan,right=np.nan)
        ok = np.isfinite(predicted)
        if len(q)<MIN_SAMPLES or ok.sum()<max(MIN_SAMPLES,MIN_COVERAGE*len(q)):
            raise ValueError(f'Insufficient coverage for {ch}')
        q, measured, predicted = q[ok], measured[ok], predicted[ok]
        e = predicted-measured
        rmse = float(np.sqrt(np.mean(e**2)))
        errors.extend(e); rmses.append(rmse)
        # Supplementary Celsius MAPE for literature comparison: omit zero /
        # near-zero denominators, disclose sample counts; not an objective.
        mape_valid = np.abs(measured)>1e-6
        pe = 100*np.abs(e[mape_valid]/measured[mape_valid])
        percentage_errors.extend(pe)
        row[f'{ch}_MAE_C'] = float(np.mean(np.abs(e)))
        row[f'{ch}_MAPE_Celsius_pct'] = float(np.mean(pe)) if len(pe) else np.nan
        row[f'{ch}_MAPE_samples'] = len(pe)
        band = accuracy_band(measured)
        rated = np.isfinite(band)
        row[f'{ch}_within_accuracy_pct'] = float(100*np.mean(np.abs(e[rated])<=band[rated])) if rated.any() else np.nan
        row[f'{ch}_rated_samples'] = int(rated.sum())
        row.update({f'{ch}_RMSE_C':rmse, f'{ch}_bias_C':float(e.mean()),
                    f'{ch}_peak_error_C':float(predicted.max()-measured.max()),
                    f'{ch}_peak_time_error_s':float(q[np.argmax(predicted)]-q[np.argmax(measured)]),
                    f'{ch}_coverage':float(ok.mean()), f'n_{ch}':len(e)})
    row.update(RMSE_C=float(np.sqrt(np.mean(np.square(errors)))), mean_TC_RMSE_C=float(np.mean(rmses)), worst_TC_RMSE_C=float(max(rmses)), samples_compared=len(errors))
    row['MAE_C']=float(np.mean(np.abs(errors)))
    row['MAPE_Celsius_pct']=float(np.mean(percentage_errors)) if percentage_errors else np.nan
    row['MAPE_samples']=len(percentage_errors)
    row['objective_C']=row[{'worst':'worst_TC_RMSE_C','mean':'mean_TC_RMSE_C','pooled':'RMSE_C'}[OBJECTIVE]]
    return row


def save_fig(fig, name, out):
    figures = Path(out) / FIGURE_FOLDER_NAME
    figures.mkdir(parents=True, exist_ok=True)
    path = figures / name
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"Saved figure: {path.resolve()}", flush=True)
        if SHOW_FIGURES:
            plt.show(block=True)
    finally:
        plt.close(fig)
    return path


def save_best(experimental, r, t, y, raw, out):
    pd.DataFrame([r]).to_csv(out/'best_parameters.csv',index=False)
    np.savez_compressed(out/'best_fit_probe_history.npz',time=t,temperature=y,raw_temperature=raw,probe_names=np.asarray(PROBE_NAMES),epsilon=r['epsilon_m'],gain=r['gain'],rmse=r['RMSE_C'])
    plot_fit(experimental, r, t, y, raw, out)


def plot_fit(experimental, r, t, y, raw, out, filename="best_fit_thermocouples.png", label="Best tested fit"):
    fig, axes=plt.subplots(2,2,figsize=(13,8),sharex=True)
    for k,ax in enumerate(axes.flat):
        ch=TC_COLUMNS[k]
        obs=experimental[ch].to_numpy(float); band=accuracy_band(obs)
        ax.fill_between(experimental.RelativeTime_s.to_numpy(float),obs-band,obs+band,color='gray',alpha=.2,label='Manufacturer accuracy')
        ax.plot(experimental.RelativeTime_s,obs,label='Experimental',color='black')
        ax.plot(t,raw[:,k],label='Raw surface prediction',color='tab:blue',alpha=.65)
        ax.plot(t,y[:,k],label='Sensor-adjusted prediction' if APPLY_SENSOR_RESPONSE else 'Simulated',color='tab:red')
        ax.set(title=f'{PROBE_NAMES[k]} / {ch}: RMSE {r[ch+"_RMSE_C"]:.2f} °C',xlabel='Time since deposition start (s)',ylabel='Temperature (°C)'); ax.grid(alpha=.3); ax.legend()
    fig.suptitle(f"{label}: epsilon={r['epsilon_mm']:.3f} mm, gain={r['gain']:.3g}, {r.get('objective', OBJECTIVE)} RMSE={r['objective_C']:.3f} °C")
    save_fig(fig, filename, out)


def plot_progress(rows,out):
    df=pd.DataFrame(rows); good=df[df.status=='ok'].copy()
    if good.empty: return
    fig,ax=plt.subplots(); ax.plot(good.evaluation,good.objective_C,'o',label='Evaluated'); ax.plot(good.evaluation,good.objective_C.cummin(),label='Best so far'); ax.set(xlabel='Evaluation (new or reused simulation)',ylabel='Objective (°C)'); ax.legend(); save_fig(fig,'optimization_progress.png',out)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ch,ax in zip(TC_COLUMNS,axes.flat):
        sc=ax.scatter(good.eta,good.log_gamma,c=good[ch+'_RMSE_C']); fig.colorbar(sc,ax=ax,label='RMSE (°C)'); ax.set(xlabel='eta',ylabel='log10(gamma)',title=ch)
    save_fig(fig,'individual_tc_parameter_maps.png',out)
    fig,ax=plt.subplots(); sc=ax.scatter(good.eta,good.log_gamma,c=good.objective_C); fig.colorbar(sc,ax=ax,label='Objective (°C)'); ax.set(xlabel='eta',ylabel='log10(gamma)'); save_fig(fig,'objective_parameter_map.png',out)
    pd.DataFrame([good.loc[good[ch+'_RMSE_C'].idxmin()].to_dict() | {'optimized_channel':ch} for ch in TC_COLUMNS]).to_csv(out/'individual_tc_best_candidates.csv',index=False)


def export_candidates(rows, out):
    df=pd.DataFrame(rows)
    good=df[df.status=='ok'].copy()
    if good.empty:
        pd.DataFrame([dict(status='no_feasible_result', objective=OBJECTIVE)]).to_csv(out/'candidate_recommendation.csv', index=False)
        return
    rank=good.sort_values(['objective_C','worst_TC_RMSE_C','RMSE_C']).reset_index(drop=True)
    rank.insert(0,'rank',np.arange(1,len(rank)+1))
    rank.head(TOP_CANDIDATES).to_csv(out/'top_candidates.csv',index=False)
    accepted=rank[rank.fit_accepted.eq(True)] if MAX_ACCEPTABLE_TC_RMSE_C is not None else rank.iloc[:0]
    accepted.to_csv(out/'accepted_candidates.csv',index=False)
    best=rank.iloc[0].to_dict()
    if MAX_ACCEPTABLE_TC_RMSE_C is None:
        recommendation='best_tested_threshold_disabled'
        selected=best
    elif not accepted.empty:
        recommendation='meets_all_TC_RMSE_threshold'
        selected=accepted.iloc[0].to_dict()
    else:
        recommendation='best_available_not_accepted'
        selected=best
    selected.update(recommendation_status=recommendation,
                    acceptance_threshold_C=MAX_ACCEPTABLE_TC_RMSE_C,
                    best_objective_C=best['objective_C'])
    pd.DataFrame([selected]).to_csv(out/'candidate_recommendation.csv',index=False)


def calibrate_graph(experimental, mesh, out, shared_cache=None):
    d=float(mesh.node_density); h=d**(-1/3)*1e-3
    lo=np.array([ETA_BOUNDS[0],LOG_GAMMA_BOUNDS[0]]); hi=np.array([ETA_BOUNDS[1],LOG_GAMMA_BOUNDS[1]])
    if BOUND_MODE == 'physical': 
        lo = np.array([ EPSILON_BOUNDS[0] / h, np.log10(GAIN_BOUNDS[0] * h**2)])
        hi = np.array([ EPSILON_BOUNDS[1] / h, np.log10(GAIN_BOUNDS[1] * h**2)])
    elif BOUND_MODE != 'dimensionless':
        raise ValueError('Unknown BOUND_MODE')
    if not np.isfinite([lo,hi]).all() or np.any(hi<=lo) or lo[0]<=0:
        raise ValueError('Invalid bounds')
    print('Effective epsilon bounds (mm):',lo[0]*h*1000,hi[0]*h*1000)
    print('Effective gain bounds (m^-2):',10**lo[1]/h**2,10**hi[1]/h**2)
    rng=np.random.default_rng(OPT_SEED)
    if METHOD=='bayesian':
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern
    elif METHOD!='grid': raise ValueError('Unknown METHOD')
    if OBJECTIVE not in ('worst','mean','pooled'): raise ValueError('Unknown OBJECTIVE')
    anchor=np.array([float(mesh.eta),np.log10(float(mesh.gamma))]); anchor=np.clip(anchor,lo,hi)
    grid=iter((np.array([a,b]) for a in np.linspace(lo[0],hi[0],len(GRID_ETA)) for b in np.linspace(lo[1],hi[1],len(GRID_LOG_GAMMA))))
    rows=[]; seen=[]; X=[]; Y=[]; best=np.inf; attempts=0
    if shared_cache is None: shared_cache={}
    fresh=0
    for proposal in range(1,MAX_PROPOSALS+1):
        if attempts>=EVALUATIONS_PER_OBJECTIVE[OBJECTIVE]: break
        if METHOD=='grid':
            x=next(grid,None)
            if x is None: break
        else:
            if attempts>=EVALUATIONS_PER_OBJECTIVE[OBJECTIVE]: break
            if not seen: x=anchor
            elif len(X)<N_INITIAL: x=rng.uniform(lo,hi)
            else:
                gp=GaussianProcessRegressor(kernel=ConstantKernel(1.0)*Matern(length_scale=[.3,.3],nu=1.5),alpha=1e-6,normalize_y=True,random_state=OPT_SEED,n_restarts_optimizer=2)
                gp.fit(np.asarray(X),Y)
                pool=rng.random((4096,2)); mu,s=gp.predict(pool,return_std=True)
                improvement=min(Y)-mu-.01; z=improvement/np.maximum(s,1e-12)
                ei=improvement*ndtr(z)+s*np.exp(-z*z/2)/np.sqrt(2*np.pi)
                # Avoid repeated proposals, including previously rejected graphs.
                for old in seen: ei[np.linalg.norm(pool-old,axis=1)<.015]=-np.inf
                x=lo+(hi-lo)*pool[np.argmax(ei)]
        u=(x-lo)/(hi-lo)
        if any(np.linalg.norm(u-v)<1e-8 for v in seen): continue
        seen.append(u); eta,lg=map(float,x); gamma=10**lg; eps=eta*h; gain=gamma/h**2
        r=dict(proposal=proposal,node_density=d,density=d,characteristic_spacing_mm=h*1000,eta=eta,log_gamma=lg,gamma=gamma,epsilon_m=eps,epsilon_mm=eps*1000,gain=gain,objective=OBJECTIVE,seed=RANDOM_SEED)
        started=time.perf_counter()
        try:
            f=preflight(r); r.update(f)
            if not f['feasible']: r['status']='rejected: '+f['status']
            elif int(f['n_nodes'])!=int(mesh.n_nodes): r['status']='rejected: mesh node count changed'
            else:
                attempts+=1; r['evaluation']=attempts
                key=(float(d),float(eps),float(gain),RANDOM_SEED)
                cached=REUSE_SHARED_EVALUATIONS and key in shared_cache
                if cached:
                    sim=shared_cache[key]
                else:
                    fresh+=1
                    sim=run_simulation(node_density=d,epsilon=eps,gain=gain,seed=RANDOM_SEED)
                r['reused_simulation']=bool(cached)
                r['new_full_simulations_so_far']=fresh
                if sim['n_nodes']!=f['n_nodes'] or sim['n_components_full_graph']!=1 or sim['isolated_nodes']!=0: raise ValueError('Runner graph failed feasibility check')
                # Store only small probe histories and diagnostics, never the graph/eigenvectors.
                if REUSE_SHARED_EVALUATIONS and not cached:
                    shared_cache[key]={k:sim[k] for k in ('n_nodes','n_components_full_graph','isolated_nodes','time','temperature','total_seconds')}
                t,raw=sim['time'],sim['temperature']; y=sensor_response(t,raw); r.update(metrics(experimental,t,y)); r['status']='ok'; r['total_seconds']=sim['total_seconds']
                X.append(u); Y.append(r['objective_C'])
                r['fit_accepted']=('not assessed' if MAX_ACCEPTABLE_TC_RMSE_C is None else r['worst_TC_RMSE_C']<=MAX_ACCEPTABLE_TC_RMSE_C)
                np.savez_compressed(out/f'history_{attempts:03d}.npz',time=t,temperature=y,raw_temperature=raw,probe_names=np.asarray(PROBE_NAMES),density=d,epsilon_m=eps,gain=gain,seed=RANDOM_SEED,tau_s=TC_TAU_S if APPLY_SENSOR_RESPONSE else 0.0)
                pd.DataFrame({'time_s':t,**{ch:y[:,k] for k,ch in enumerate(TC_COLUMNS)},**{ch+'_raw':raw[:,k] for k,ch in enumerate(TC_COLUMNS)}}).to_csv(out/f'history_{attempts:03d}.csv',index=False)
                if r['objective_C']<best: best=r['objective_C']; save_best(experimental,r,t,y,raw,out)
        except Exception as exc:
            r['status']=f'error: {exc}'; traceback.print_exc(limit=2)
        r['wall_seconds']=time.perf_counter()-started; rows.append(r)
        pd.DataFrame(rows).to_csv(out/'graph_calibration_results.csv',index=False)
        print(f"Proposal {proposal}, attempts {attempts}: eta={eta:.3f}, gain={gain:.3g}, {r['status']}, objective={r.get('objective_C',np.nan):.3f}",flush=True)
        export_candidates(rows,out)
        plot_progress(rows,out)
    if not np.isfinite(best): raise RuntimeError('No feasible calibration result; inspect candidate CSV')
    print('Best tested objective:',best,'°C.')
    print('New full simulations for this objective:',fresh)
    rec = pd.read_csv(out/'candidate_recommendation.csv').iloc[0]
    print('Recommendation:',rec['recommendation_status'])
    if rec['recommendation_status']=='meets_all_TC_RMSE_threshold':
        best_row=pd.read_csv(out/'best_parameters.csv').iloc[0]
        if int(rec['evaluation'])!=int(best_row['evaluation']):
            with np.load(out/f"history_{int(rec['evaluation']):03d}.npz",allow_pickle=False) as data:
                plot_fit(experimental,rec,data['time'],data['temperature'],data['raw_temperature'],
                         out,filename='accepted_candidate_thermocouples.png',label='Best accepted fit')
    print('Recheck convergence with calibrated parameters before validation.')


def replot(source=None):
    """Rebuild figures from completed trial histories and CSVs; never solve again."""
    global APPLY_SENSOR_RESPONSE, TC_ACCURACY_C, TC_ACCURACY_MAX_C, TC_MAX_C
    if source is None:
        runs=sorted(p for p in OUTPUT_DIR.glob('*') if p.is_dir()
                    and (p/'calibration_settings.json').is_file())
        if not runs:
            raise FileNotFoundError(f"No saved calibration runs under {OUTPUT_DIR}")
        source=runs[-1]
    else:
        source=Path(source)
        if not source.is_dir():
            source=OUTPUT_DIR/source
    source=source.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    settings_path=source/'calibration_settings.json'
    settings=json.loads(settings_path.read_text(encoding='utf-8')) if settings_path.exists() else {}
    snapshot=source/'experimental_thermocouples.csv'
    if snapshot.is_file():
        experimental=pd.read_csv(snapshot)
    else:
        print("Warning: older run lacks experimental snapshot; using current source CSV.")
        experimental=load_experimental_data()
    dst=source/'PostProcessing'/f'plots_{datetime.now():%Y%m%d_%H%M%S_%f}'
    dst.mkdir(parents=True)
    old=(APPLY_SENSOR_RESPONSE, TC_ACCURACY_C, TC_ACCURACY_MAX_C, TC_MAX_C)
    try:
        APPLY_SENSOR_RESPONSE=settings.get('sensor_response',APPLY_SENSOR_RESPONSE)
        TC_ACCURACY_C=settings.get('tc_accuracy_C',TC_ACCURACY_C)
        TC_ACCURACY_MAX_C=settings.get('tc_accuracy_max_C',TC_ACCURACY_MAX_C)
        TC_MAX_C=settings.get('tc_max_C',TC_MAX_C)
        for objective in ('worst','pooled','mean'):
            folder=source/objective
            results=folder/'graph_calibration_results.csv'
            if not results.is_file():
                continue
            rows=pd.read_csv(results)
            if 'status' not in rows or not rows.status.eq('ok').any():
                continue
            out=dst/objective
            out.mkdir()
            plot_progress(rows,out)
            # Select the best completed tested candidate from the original CSV.
            best=rows.loc[rows.status.eq('ok')].sort_values(
                ['objective_C','worst_TC_RMSE_C','RMSE_C']).iloc[0]
            history=folder/f"history_{int(best['evaluation']):03d}.npz"
            if not history.exists():
                print(f"Warning: missing history {history}; skipping best-fit figure.")
                continue
            with np.load(history,allow_pickle=False) as data:
                plot_fit(experimental,best,data['time'],data['temperature'],
                         data['raw_temperature'],out)
            # Plot the threshold-accepted selection too, if different from best objective.
            rec_path=folder/'candidate_recommendation.csv'
            if rec_path.is_file():
                rec=pd.read_csv(rec_path).iloc[0]
                if (rec.get('recommendation_status')=='meets_all_TC_RMSE_threshold'
                        and int(rec['evaluation'])!=int(best['evaluation'])):
                    candidate_path=folder/f"history_{int(rec['evaluation']):03d}.npz"
                    if candidate_path.is_file():
                        with np.load(candidate_path,allow_pickle=False) as data:
                            plot_fit(experimental,rec,data['time'],data['temperature'],
                                     data['raw_temperature'],out,
                                     filename='accepted_candidate_thermocouples.png',
                                     label='Best accepted fit')
    finally:
        APPLY_SENSOR_RESPONSE, TC_ACCURACY_C, TC_ACCURACY_MAX_C, TC_MAX_C=old
    print(f"Replotted saved calibration results: {dst}")
    return dst


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replot',action='store_true',help='Rebuild figures without running simulations')
    parser.add_argument('--source-run',help='Saved calibration folder name or full path')
    parser.add_argument('--show-figures',action='store_true',help='Display each saved figure')
    args=parser.parse_args()
    SHOW_FIGURES=SHOW_FIGURES or args.show_figures
    if args.replot or args.source_run:
        replot(args.source_run)
        raise SystemExit(0)
    from config import BUILD
    from simulation_runner import PROBE_NAMES as runner_probe_names
    mesh=selected_mesh(); experimental=load_experimental_data()
    out=OUTPUT_DIR/f'{METHOD}_{datetime.now():%Y%m%d_%H%M%S_%f}'; out.mkdir(parents=True)
    print('STL:',BUILD['stl_file'],'Selected density:',mesh.node_density,'Output:',out)
    print('Verify STL, probe coordinates, and time synchronization before interpreting calibration.')
    if not OBJECTIVES or any(o not in ('worst','pooled','mean') for o in OBJECTIVES):
        raise ValueError('Invalid OBJECTIVES')
    if tuple(runner_probe_names) != PROBE_NAMES:
        raise ValueError('Verify experimental channel mapping')
    if len(set(OBJECTIVES))!=len(OBJECTIVES) or any(EVALUATIONS_PER_OBJECTIVE.get(o,0)<1 for o in OBJECTIVES):
        raise ValueError('Set a positive evaluation budget for each distinct objective')
    if TOP_CANDIDATES<1 or N_INITIAL<1 or MAX_PROPOSALS<1:
        raise ValueError('Invalid optimization settings')
    metadata=dict(density=float(mesh.node_density), density_source=str(mesh.density_source),
                  objectives=list(OBJECTIVES), evaluations_per_objective=EVALUATIONS_PER_OBJECTIVE,
                  reuse_shared_evaluations=REUSE_SHARED_EVALUATIONS, bound_mode=BOUND_MODE,
                  epsilon_bounds_m=EPSILON_BOUNDS, gain_bounds=GAIN_BOUNDS,
                  eta_bounds=ETA_BOUNDS, log_gamma_bounds=LOG_GAMMA_BOUNDS,
                  random_seed=RANDOM_SEED,opt_seed=OPT_SEED,
                  sensor_response=APPLY_SENSOR_RESPONSE,response_time_s=TC_RESPONSE_TIME_S,
                  response_fraction=TC_RESPONSE_FRACTION,tau_s=TC_TAU_S,
                  accuracy_threshold_C=MAX_ACCEPTABLE_TC_RMSE_C)
    metadata.update(tc_accuracy_C=TC_ACCURACY_C,tc_accuracy_max_C=TC_ACCURACY_MAX_C,
                    tc_max_C=TC_MAX_C,figure_dpi=FIGURE_DPI,
                    figure_folder_name=FIGURE_FOLDER_NAME,top_candidates=TOP_CANDIDATES,
                    n_initial=N_INITIAL,max_proposals=MAX_PROPOSALS,
                    min_coverage=MIN_COVERAGE,min_samples=MIN_SAMPLES,
                    stl_file=str(BUILD['stl_file']),n_nodes=int(mesh.n_nodes))
    experimental.to_csv(out/'experimental_thermocouples.csv',index=False)
    (out/'calibration_settings.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    comparison=[]
    shared_cache={}
    for OBJECTIVE in OBJECTIVES:
        folder=out/OBJECTIVE; folder.mkdir()
        try:
            calibrate_graph(experimental,mesh,folder,shared_cache)
        except Exception as exc:
            traceback.print_exc()
            comparison.append(dict(objective=OBJECTIVE,status=str(exc)))
            continue
        row=pd.read_csv(folder/'candidate_recommendation.csv').iloc[0].to_dict()
        comparison.append(row)
        pd.DataFrame(comparison).to_csv(out/'objective_comparison.csv',index=False)
    pd.DataFrame(comparison).to_csv(out/'objective_comparison.csv',index=False)
