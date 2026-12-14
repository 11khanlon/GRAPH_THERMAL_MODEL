"""Calibrate a selected steel graph mesh; run beside revised mesh_convergence.py.
Requires scipy, numpy, pandas, matplotlib and scikit-learn (Bayesian mode).
"""
from pathlib import Path
from datetime import datetime
import time
import traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtr
from config import BUILD
from simulation_runner import run_simulation, PROBE_NAMES
from mesh_convergence import preflight, RANDOM_SEED

PROJECT_DIR = Path(__file__).resolve().parents[2]
MESH_DIR = PROJECT_DIR / 'Validation/Results/MeshConvergence'
OUTPUT_DIR = PROJECT_DIR / 'Validation/Results/Calibration'
TC_COLUMNS = ('ch0', 'ch1', 'ch2', 'ch3')
METHOD = 'bayesian'  # or 'grid'
OBJECTIVE = 'worst'  # worst, mean, pooled
ETA_BOUNDS = (1.0, 4.0)
LOG_GAMMA_BOUNDS = (-1.0, 3.0)
N_INITIAL = 6
MAX_EVALUATIONS = 16  # full simulation attempts, including failures
MAX_PROPOSALS = 100
OPT_SEED = 42
MIN_COVERAGE = 0.95
MIN_SAMPLES = 3
# Optional predeclared fit acceptance threshold, not a convergence tolerance.
MAX_ACCEPTABLE_TC_RMSE_C = None
GRID_ETA = np.linspace(*ETA_BOUNDS, 7)
GRID_LOG_GAMMA = np.linspace(*LOG_GAMMA_BOUNDS, 6)


def selected_mesh():
    df = pd.read_csv(MESH_DIR / 'selected_density.csv')
    if len(df) != 1:
        raise ValueError('Expected one confirmed selected mesh')
    r = df.iloc[0]
    for key in ('passes_tolerance', 'feasible'):
        if str(r[key]).lower() != 'true':
            raise ValueError(f'Selected mesh did not pass {key}')
    d = float(r['node_density'])
    if not np.isfinite(d) or d <= 0:
        raise ValueError('Invalid selected density')
    return r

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



def metrics(experimental, t, y):
    t, y = np.asarray(t, float), np.asarray(y, float)
    if t.ndim != 1 or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or y.shape != (len(t),4):
        raise ValueError('Invalid simulation history')
    et = experimental.RelativeTime_s.to_numpy(float)
    row, errors, rmses = {}, [], []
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
        row.update({f'{ch}_RMSE_C':rmse, f'{ch}_bias_C':float(e.mean()),
                    f'{ch}_peak_error_C':float(predicted.max()-measured.max()),
                    f'{ch}_peak_time_error_s':float(q[np.argmax(predicted)]-q[np.argmax(measured)]),
                    f'{ch}_coverage':float(ok.mean()), f'n_{ch}':len(e)})
    row.update(RMSE_C=float(np.sqrt(np.mean(np.square(errors)))), mean_TC_RMSE_C=float(np.mean(rmses)), worst_TC_RMSE_C=float(max(rmses)), samples_compared=len(errors))
    row['objective_C']=row[{'worst':'worst_TC_RMSE_C','mean':'mean_TC_RMSE_C','pooled':'RMSE_C'}[OBJECTIVE]]
    return row


def save_best(experimental, r, t, y, out):
    pd.DataFrame([r]).to_csv(out/'best_parameters.csv',index=False)
    np.savez_compressed(out/'best_fit_probe_history.npz',time=t,temperature=y,epsilon=r['epsilon_m'],gain=r['gain'],rmse=r['RMSE_C'])
    fig, axes=plt.subplots(2,2,figsize=(13,8),sharex=True)
    for k,ax in enumerate(axes.flat):
        ch=TC_COLUMNS[k]
        ax.plot(experimental.RelativeTime_s,experimental[ch],label='Experimental',color='black')
        ax.plot(t,y[:,k],label='Simulated',color='tab:red')
        ax.set(title=f'{PROBE_NAMES[k]} / {ch}: RMSE {r[ch+"_RMSE_C"]:.2f} °C',xlabel='Time since deposition start (s)',ylabel='Temperature (°C)'); ax.grid(alpha=.3); ax.legend()
    fig.suptitle(f"Best tested fit: epsilon={r['epsilon_mm']:.3f} mm, gain={r['gain']:.3g}, {OBJECTIVE} RMSE={r['objective_C']:.3f} °C")
    fig.tight_layout(); fig.savefig(out/'best_fit_thermocouples.png',dpi=180); plt.close(fig)


def plot_progress(rows,out):
    df=pd.DataFrame(rows); good=df[df.status=='ok'].copy()
    if good.empty: return
    fig,ax=plt.subplots(); ax.plot(good.evaluation,good.objective_C,'o',label='Evaluated'); ax.plot(good.evaluation,good.objective_C.cummin(),label='Best so far'); ax.set(xlabel='Full simulation attempt',ylabel='Objective (°C)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'optimization_progress.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ch,ax in zip(TC_COLUMNS,axes.flat):
        sc=ax.scatter(good.eta,good.log_gamma,c=good[ch+'_RMSE_C']); fig.colorbar(sc,ax=ax,label='RMSE (°C)'); ax.set(xlabel='eta',ylabel='log10(gamma)',title=ch)
    fig.tight_layout(); fig.savefig(out/'individual_tc_parameter_maps.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(); sc=ax.scatter(good.eta,good.log_gamma,c=good.objective_C); fig.colorbar(sc,ax=ax,label='Objective (°C)'); ax.set(xlabel='eta',ylabel='log10(gamma)'); fig.tight_layout(); fig.savefig(out/'objective_parameter_map.png',dpi=180); plt.close(fig)
    pd.DataFrame([good.loc[good[ch+'_RMSE_C'].idxmin()].to_dict() | {'optimized_channel':ch} for ch in TC_COLUMNS]).to_csv(out/'individual_tc_best_candidates.csv',index=False)


def calibrate_graph(experimental, mesh, out):
    d=float(mesh.node_density); h=d**(-1/3)*1e-3
    lo=np.array([ETA_BOUNDS[0],LOG_GAMMA_BOUNDS[0]]); hi=np.array([ETA_BOUNDS[1],LOG_GAMMA_BOUNDS[1]])
    rng=np.random.default_rng(OPT_SEED)
    if METHOD=='bayesian':
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern
    elif METHOD!='grid': raise ValueError('Unknown METHOD')
    if OBJECTIVE not in ('worst','mean','pooled'): raise ValueError('Unknown OBJECTIVE')
    anchor=np.array([float(mesh.eta),np.log10(float(mesh.gamma))]); anchor=np.clip(anchor,lo,hi)
    grid=iter((np.array([a,b]) for a in GRID_ETA for b in GRID_LOG_GAMMA))
    rows=[]; seen=[]; X=[]; Y=[]; best=np.inf; attempts=0
    for proposal in range(1,MAX_PROPOSALS+1):
        if METHOD=='grid':
            x=next(grid,None)
            if x is None: break
        else:
            if attempts>=MAX_EVALUATIONS: break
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
                sim=run_simulation(node_density=d,epsilon=eps,gain=gain,seed=RANDOM_SEED)
                if sim['n_nodes']!=f['n_nodes'] or sim['n_components_full_graph']!=1 or sim['isolated_nodes']!=0: raise ValueError('Runner graph failed feasibility check')
                t,y=sim['time'],sim['temperature']; r.update(metrics(experimental,t,y)); r['status']='ok'; r['total_seconds']=sim['total_seconds']
                X.append(u); Y.append(r['objective_C'])
                r['fit_accepted']=('not assessed' if MAX_ACCEPTABLE_TC_RMSE_C is None else r['worst_TC_RMSE_C']<=MAX_ACCEPTABLE_TC_RMSE_C)
                pd.DataFrame({'time_s':t,**{ch:y[:,k] for k,ch in enumerate(TC_COLUMNS)}}).to_csv(out/f'history_{attempts:03d}.csv',index=False)
                if r['objective_C']<best: best=r['objective_C']; save_best(experimental,r,t,y,out)
        except Exception as exc:
            r['status']=f'error: {exc}'; traceback.print_exc(limit=2)
        r['wall_seconds']=time.perf_counter()-started; rows.append(r)
        pd.DataFrame(rows).to_csv(out/'graph_calibration_results.csv',index=False)
        print(f"Proposal {proposal}, attempts {attempts}: eta={eta:.3f}, gain={gain:.3g}, {r['status']}, objective={r.get('objective_C',np.nan):.3f}",flush=True)
    plot_progress(rows,out)
    if not np.isfinite(best): raise RuntimeError('No feasible calibration result; inspect candidate CSV')
    print('Best tested objective:',best,'°C. Recheck convergence with calibrated parameters before validation.')


if __name__=='__main__':
    mesh=selected_mesh(); experimental=load_experimental_data()
    out=OUTPUT_DIR/f'{METHOD}_{datetime.now():%Y%m%d_%H%M%S_%f}'; out.mkdir(parents=True)
    print('STL:',BUILD['stl_file'],'Selected density:',mesh.node_density,'Output:',out)
    print('Verify STL, probe coordinates, and time synchronization before interpreting calibration.')
    calibrate_graph(experimental,mesh,out)
