#Calibrate a selected steel graph mesh; run beside revised mesh_convergence.py.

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
from mesh_convergence import preflight, RANDOM_SEED, settings_for_density

PROJECT_DIR = Path(__file__).resolve().parents[2]
MESH_DIR = PROJECT_DIR / 'Validation/Results/MeshConvergence'
OUTPUT_DIR = PROJECT_DIR / 'Validation/Results/Calibration'

TC_COLUMNS = ('ch0', 'ch1', 'ch2', 'ch3')

# Optimization settings
METHOD = 'bayesian'
OBJECTIVES = ('worst',)
EVALUATIONS_PER_OBJECTIVE = {'worst': 16, 'pooled': 16}
OBJECTIVE = 'worst'

# Parameter bounds
BOUND_MODE = 'physical'

EPSILON_BOUNDS = (3e-3, 15e-3)  # m
GAIN_BOUNDS = (1e5, 1e8)        # m^-2

# Dimensionless parameter bounds
ETA_BOUNDS = (1.0, 4.0)
LOG_GAMMA_BOUNDS = (-1.0, 3.0)

# Bayesian optimization
N_INITIAL = 6
MAX_PROPOSALS = 100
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


def selected_mesh():
    path = MESH_DIR / 'selected_density_test.csv'

    df = pd.read_csv(path)
    d = float(df.iloc[0]['node_density'])

    settings = settings_for_density(d)
    result = preflight(settings)

    if not result['feasible']:
        raise ValueError('Selected graph is not feasible')

    result['node_density'] = d

    print(f'Using manual test density: {d}')
    print('WARNING: Mesh convergence not established.')

    return pd.Series(result)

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
        band = accuracy_band(measured)
        rated = np.isfinite(band)
        row[f'{ch}_within_accuracy_pct'] = float(100*np.mean(np.abs(e[rated])<=band[rated])) if rated.any() else np.nan
        row[f'{ch}_rated_samples'] = int(rated.sum())
        row.update({f'{ch}_RMSE_C':rmse, f'{ch}_bias_C':float(e.mean()),
                    f'{ch}_peak_error_C':float(predicted.max()-measured.max()),
                    f'{ch}_peak_time_error_s':float(q[np.argmax(predicted)]-q[np.argmax(measured)]),
                    f'{ch}_coverage':float(ok.mean()), f'n_{ch}':len(e)})
    row.update(RMSE_C=float(np.sqrt(np.mean(np.square(errors)))), mean_TC_RMSE_C=float(np.mean(rmses)), worst_TC_RMSE_C=float(max(rmses)), samples_compared=len(errors))
    row['objective_C']=row[{'worst':'worst_TC_RMSE_C','mean':'mean_TC_RMSE_C','pooled':'RMSE_C'}[OBJECTIVE]]
    return row


def save_best(experimental, r, t, y, raw, out):
    pd.DataFrame([r]).to_csv(out/'best_parameters.csv',index=False)
    np.savez_compressed(out/'best_fit_probe_history.npz',time=t,temperature=y,raw_temperature=raw,probe_names=np.asarray(PROBE_NAMES),epsilon=r['epsilon_m'],gain=r['gain'],rmse=r['RMSE_C'])
    fig, axes=plt.subplots(2,2,figsize=(13,8),sharex=True)
    for k,ax in enumerate(axes.flat):
        ch=TC_COLUMNS[k]
        obs=experimental[ch].to_numpy(float); band=accuracy_band(obs)
        ax.fill_between(experimental.RelativeTime_s.to_numpy(float),obs-band,obs+band,color='gray',alpha=.2,label='Manufacturer accuracy')
        ax.plot(experimental.RelativeTime_s,obs,label='Experimental',color='black')
        ax.plot(t,raw[:,k],label='Raw surface prediction',color='tab:blue',alpha=.65)
        ax.plot(t,y[:,k],label='Sensor-adjusted prediction' if APPLY_SENSOR_RESPONSE else 'Simulated',color='tab:red')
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
                sim=run_simulation(node_density=d,epsilon=eps,gain=gain,seed=RANDOM_SEED)
                if sim['n_nodes']!=f['n_nodes'] or sim['n_components_full_graph']!=1 or sim['isolated_nodes']!=0: raise ValueError('Runner graph failed feasibility check')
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
        plot_progress(rows,out)
    if not np.isfinite(best): raise RuntimeError('No feasible calibration result; inspect candidate CSV')
    print('Best tested objective:',best,'°C. Recheck convergence with calibrated parameters before validation.')


if __name__=='__main__':
    mesh=selected_mesh(); experimental=load_experimental_data()
    out=OUTPUT_DIR/f'{METHOD}_{datetime.now():%Y%m%d_%H%M%S_%f}'; out.mkdir(parents=True)
    print('STL:',BUILD['stl_file'],'Selected density:',mesh.node_density,'Output:',out)
    print('Verify STL, probe coordinates, and time synchronization before interpreting calibration.')
    if not OBJECTIVES or any(o not in ('worst','pooled','mean') for o in OBJECTIVES):
        raise ValueError('Invalid OBJECTIVES')
    if tuple(PROBE_NAMES) != ('TC_0','TC_1','TC_2','TC_3'):
        raise ValueError('Verify experimental channel mapping')
    comparison=[]
    for OBJECTIVE in OBJECTIVES:
        folder=out/OBJECTIVE; folder.mkdir()
        try:
            calibrate_graph(experimental,mesh,folder)
        except Exception as exc:
            traceback.print_exc()
            comparison.append(dict(objective=OBJECTIVE,status=str(exc)))
            continue
        row=pd.read_csv(folder/'best_parameters.csv').iloc[0].to_dict()
        comparison.append(row)
        pd.DataFrame(comparison).to_csv(out/'objective_comparison.csv',index=False)
    pd.DataFrame(comparison).to_csv(out/'objective_comparison.csv',index=False)
