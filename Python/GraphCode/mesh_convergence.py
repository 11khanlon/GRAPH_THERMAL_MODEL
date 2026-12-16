"""
Numerical feasibility and successive-resolution convergence (no experimental data)
Run beside config.py and simulation_runner.py. Review STL and settings first
"""
from __future__ import annotations
import sys
import time
import traceback
from pathlib import Path
from datetime import datetime
from contextlib import redirect_stdout, redirect_stderr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from config import GRAPH, BUILD
import simulation_runner as runner

PROBE_NAMES = runner.PROBE_NAMES
PROBE_GROUPS = {
    "All_Thermocouples": ("TC_0", "TC_1", "TC_2", "TC_3"),
    "TC_2_and_3": ("TC_2", "TC_3")}

# Study settings (density in nodes/mm³, epsilon in meters).
NODE_DENSITIES = [.01, .025, .05, .075, .10, .125, .15, .175, .20] 
#[.01, .011, .012, .013, .014, .015]

MAX_NODES = 40000
MAX_SINGLE_MATRIX_GIB = 12.0  # One dense matrix, not total RAM.
RANDOM_SEED = 12345
EPSILON_SPACING_RATIO = 2.0
SCALE_EPSILON_WITH_SPACING = True
SCALE_GAIN_WITH_SPACING = True  # Hypothesis: g*h² constant.
GAIN_REFERENCE_DENSITY = .10  # Density associated with GRAPH['gain']; verify
TC_ACCURACY_F = 4.0
TC_ACCURACY_C = TC_ACCURACY_F * 5.0 / 9.0
TOLERANCE_FACTOR = 1.0
RMSE_TOLERANCE_C = TOLERANCE_FACTOR * TC_ACCURACY_C
PEAK_DIFFERENCE_TOLERANCE_C = TOLERANCE_FACTOR * TC_ACCURACY_C
COMPARISON_DT_S = .25
MIN_COMMON_SAMPLES = 6
REQUIRED_CONSECUTIVE_PASSES = 2
EARLY_STOP = False
PREFLIGHT_ONLY = False
PROJECT_DIR = Path(__file__).resolve().parents[2]
ROOT = PROJECT_DIR / 'Validation' / 'Results' / 'MeshConvergence'
RUN_ID = datetime.now().strftime('simulation_%Y%m%d_%H%M%S_%f')
OUTPUT_DIR = ROOT / 'MeshConvergenceData' / RUN_ID


def write_csv(table, path):
    tmp = path.with_suffix('.tmp')
    table.to_csv(tmp,index=False)
    tmp.replace(path)


def recommendation(status, selected=None, out=OUTPUT_DIR):
    write_csv(pd.DataFrame([dict(status=status, node_density=None if selected is None else selected['density'])]), out/'recommendation.csv')


def save_history(r):
    path = OUTPUT_DIR / f"history_{r['density']:g}.npz"
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, time=r['time'], temperature=r['temperature'],
            probe_names=np.asarray(PROBE_NAMES), density=r['density'],
            epsilon_m=r['epsilon_m'], gain=r['gain'], seed=RANDOM_SEED)
    tmp.replace(path)


def finest_plots(results, names, out):
    if len(results)<2: return
    fine=results[-1]; rows=[]; pairs=[]
    for coarse in results[:-1]:
        try: m,t,e=compare(coarse,fine,names)
        except ValueError as exc:
            print('Finest comparison skipped:',exc); continue
        m['RMSE_vs_finest_C']=m.pop('RMSE_vs_next_C')
        rows.append(dict(density=coarse['density'],n_nodes=coarse['n_nodes'],**m))
        pairs.append((coarse['density'],t,e))
    if not rows: return
    table=pd.DataFrame(rows)
    write_csv(table,out/'finest_reference_summary.csv')
    line_plot(table,'n_nodes',[f'{p}_RMSE_C' for p in names]+['RMSE_vs_finest_C'],'rmse_vs_finest.png','RMSE vs finest completed (°C)',RMSE_TOLERANCE_C, out=out)
    for mode in ('all','extremes'):
        fig,axes=plt.subplots((len(names)+1)//2,2,figsize=(12,4*((len(names)+1)//2)),sharex=True,squeeze=False)
        for k,ax in enumerate(axes.flat):
            if mode=='all':
                for d,t,e in pairs: ax.plot(t,e[:,k],label=f'{d:g} vs {fine["density"]:g}')
                ax.set_ylabel('Coarse − finest (°C)')
            else:
                for r in (results[0],fine): ax.plot(r['time'],r['temperature'][:,k],label=f'{r["density"]:g}')
                ax.set_ylabel('Temperature (°C)')
            ax.set(title=names[k],xlabel='Time (s)'); ax.legend(); ax.grid(alpha=.3)
        save_fig(fig,'error_vs_finest_time.png' if mode=='all' else 'smallest_vs_highest_density.png',out)


def settings_for_density(density):
    h_mm = density ** (-1/3)
    h_m = h_mm * 1e-3
    epsilon = EPSILON_SPACING_RATIO*h_m if SCALE_EPSILON_WITH_SPACING else float(GRAPH['epsilon'])
    gain = float(GRAPH['gain'])
    if SCALE_GAIN_WITH_SPACING:
        gain *= (density / GAIN_REFERENCE_DENSITY)**(2/3)
    return dict(density=density, characteristic_spacing_mm=h_mm,
                epsilon_m=epsilon, gain=gain, eta=epsilon/h_m,
                gamma=gain*h_m**2)


def preflight(settings):
    """Build the same full graph as the runner, but never solve eigenvectors.
    Supports the previously supplied runner's material factory and the newer
    runner exposing SubstrateMaterial/WireMaterial. No material fallback.
    """
    old_graph, old_rng = dict(GRAPH), np.random.get_state()
    start = time.perf_counter()
    row = dict(settings)
    try:
        GRAPH.update(node_density=settings['density'], epsilon=settings['epsilon_m'], gain=settings['gain'])
        np.random.seed(RANDOM_SEED)
        if hasattr(runner, '_material_class'):
            substrate = runner._material_class(runner.SUBSTRATE_MATERIAL_CLASS)()
            wire = runner._material_class(runner.WIRE_MATERIAL_CLASS)()
        else:
            substrate, wire = runner.SubstrateMaterial(), runner.WireMaterial()
        geometry = runner.Geometry(BUILD['stl_file'], substrate_material=substrate, wire_material=wire)
        geometry.build_blocks()
        generator = runner.NodeGenerator(geometry)
        generator.generate()
        nodes = generator.nodes
        n = len(nodes)
        if n < 2:
            raise ValueError('Fewer than two nodes')
        row.update(n_nodes=n, matrix_GiB=8*n*n/1024**3)
        xyz = np.asarray([node.position for node in nodes], dtype=float)
        nn = cKDTree(xyz).query(xyz, k=2)[0][:,1]*1000
        row.update(mean_nn_mm=float(nn.mean()), max_nn_mm=float(nn.max()),
                   p95_nn_mm=float(np.percentile(nn,95)))
        if n > MAX_NODES or row['matrix_GiB'] > MAX_SINGLE_MATRIX_GIB:
            row.update(feasible=False, status='memory cap')
            return row
        graph = runner.ThermalGraph(nodes)
        graph.build()
        a = graph.A.tocsr(copy=True)
        a.setdiag(0)
        a.eliminate_zeros()
        c, labels = connected_components(a, directed=False)
        degree = np.diff(a.indptr)
        row.update(n_components_full_graph=int(c), isolated_nodes=int((degree==0).sum()),
                   largest_component_fraction=float(np.bincount(labels).max()/n),
                   mean_neighbors=float(degree.mean()), min_neighbors=int(degree.min()),
                   feasible=bool(c==1 and np.all(degree>0)))
        row['status'] = 'feasible' if row['feasible'] else 'disconnected'
        return row
    finally:
        row['preflight_seconds'] = time.perf_counter()-start
        GRAPH.clear(); GRAPH.update(old_graph)
        np.random.set_state(old_rng)


def compare(coarse, fine, names=PROBE_NAMES):
    a, b = np.asarray(coarse['time']), np.asarray(fine['time'])
    x, y = np.asarray(coarse['temperature']), np.asarray(fine['temperature'])
    for t, z in [(a,x),(b,y)]:
        if z.shape != (len(t),len(names)) or not np.isfinite(z).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
            raise ValueError('Invalid temperature history')
    if not np.allclose([a[0],a[-1]],[b[0],b[-1]],rtol=0,atol=1e-6):
        raise ValueError('Simulation time windows differ; check geometry/time settings')
    lo, hi = max(a[0],b[0]), min(a[-1],b[-1])
    t = np.linspace(lo,hi,max(2,int(np.ceil((hi-lo)/COMPARISON_DT_S))+1))
    if len(t)<MIN_COMMON_SAMPLES: raise ValueError('Too few comparison samples')
    u = np.column_stack([np.interp(t,a,x[:,k]) for k in range(len(names))])
    v = np.column_stack([np.interp(t,b,y[:,k]) for k in range(len(names))])
    error = u-v
    rmse = np.sqrt(np.mean(error**2,axis=0))
    peak = np.abs(x.max(axis=0)-y.max(axis=0))
    row = dict(reference_density=fine['density'], common_samples=len(t),
               RMSE_vs_next_C=float(np.sqrt(np.mean(error**2))),
               max_TC_RMSE_C=float(rmse.max()), max_peak_difference_C=float(peak.max()),
               pair_pass=bool(rmse.max()<=RMSE_TOLERANCE_C and peak.max()<=PEAK_DIFFERENCE_TOLERANCE_C))
    for k,name in enumerate(names):
        row[f'{name}_RMSE_C']=rmse[k]; row[f'{name}_peak_difference_C']=peak[k]
    return row,t,error


def save_fig(fig,name,out=OUTPUT_DIR):
    fig.tight_layout(); fig.savefig(out/name,dpi=180); plt.close(fig)


def line_plot(table,x,ys,name,ylabel,threshold=None,out=OUTPUT_DIR):
    fig,ax=plt.subplots(figsize=(9,5))
    for y in ys:
        if y in table and table[y].notna().any(): ax.plot(table[x],table[y], 'o-',label=y)
    if threshold is not None: ax.axhline(threshold,ls='--',label='Tolerance')
    ax.set(xlabel=x,ylabel=ylabel); ax.grid(alpha=.3)
    if ax.get_legend_handles_labels()[0]: ax.legend()
    save_fig(fig,name,out)


def plots(feas, results, summary, pairs, names, out):
    for ys,name,label in [(['n_components_full_graph','isolated_nodes'],'connectivity_vs_density.png','Count'),(['largest_component_fraction'],'largest_component_vs_density.png','Fraction'),(['mean_neighbors','min_neighbors'],'neighbors_vs_density.png','Neighbors'),(['characteristic_spacing_mm','mean_nn_mm','max_nn_mm','p95_nn_mm'],'spacing_vs_density.png','Spacing (mm)'),(['matrix_GiB'],'memory_vs_nodes.png','One dense matrix (GiB)')]:
        x='n_nodes' if name.startswith('memory') else 'density'
        if x in feas: line_plot(feas,x,ys,name,label,out=out)
    if not results: return
    line_plot(summary,'n_nodes',['total_seconds','graph_seconds'],'runtime_vs_nodes.png','Wall time (s)',out=out)
    line_plot(summary,'n_nodes',[f'{p}_RMSE_C' for p in names]+['RMSE_vs_next_C'],'convergence_rmse.png','RMSE vs next density (°C)',RMSE_TOLERANCE_C,out=out)
    for mode,name in [('history','tc_histories_by_density.png'),('error','temperature_error_vs_time.png')]:
        fig,axes=plt.subplots((len(names)+1)//2,2,figsize=(12,4*((len(names)+1)//2)),sharex=True,squeeze=False)
        for k,ax in enumerate(axes.flat):
            if mode=='history':
                for r in results: ax.plot(r['time'],r['temperature'][:,k],label=f"{r['density']:g}")
            else:
                for label,t,e in pairs: ax.plot(t,e[:,k],label=label)
                ax.axhline(0,color='black',ls='--',lw=1)
            ax.set(title=names[k],xlabel='Simulation time (s)',ylabel='Temperature (°C)' if mode=='history' else 'Coarse − fine (°C)'); ax.grid(alpha=.3)
            if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
        save_fig(fig,name,out)
    if pairs:
        fig,ax=plt.subplots(figsize=(9,5))
        for label,t,e in pairs: ax.plot(t,np.sqrt(np.mean(e**2,axis=1)),label=label)
        ax.set(xlabel='Simulation time (s)',ylabel='Instantaneous RMSE across TCs (°C)'); ax.legend(); ax.grid(alpha=.3)
        save_fig(fig,'rmse_vs_time.png',out)


def analyze_group(feas, results, status, names, out, final=False):
    out.mkdir(parents=True, exist_ok=True)
    indices = [PROBE_NAMES.index(p) for p in names]
    subset = [{**r, 'temperature': r['temperature'][:, indices]} for r in results]
    by_density = {r['density']: r for r in subset}
    rows, pairs, streak, previous, selected = [], [], 0, None, None
    failed = any(str(x['status']).startswith(('failed', 'preflight failed')) for x in status)
    for f in feas:
        d = f['density']
        if d not in by_density:
            previous = None; streak = 0
            continue
        r = by_density[d]
        row = {**f, **{k:v for k,v in r.items() if k not in ('time','temperature')},
               'passes_tolerance':False, 'pair_pass':False}
        rows.append(row)
        if previous is not None:
            prior, prior_row = previous
            try:
                metrics,t,e = compare(prior,r,names)
            except ValueError as exc:
                print('Comparison failed:',exc); failed=True; streak=0
            else:
                prior_row.update(metrics)
                pairs.append((f"{prior['density']:g} vs {d:g}",t,e))
                write_csv(pd.DataFrame({'time_s':t, **{p:e[:,k] for k,p in enumerate(names)}}),
                          out/f"error_{prior['density']:g}_vs_{d:g}.csv")
                streak = streak+1 if metrics['pair_pass'] else 0
                if streak >= REQUIRED_CONSECUTIVE_PASSES:
                    candidate = rows[-REQUIRED_CONSECUTIVE_PASSES-1]
                    candidate['passes_tolerance'] = True
                    if selected is None: selected = candidate
        previous = (r,row)
    summary = pd.DataFrame(rows)
    write_csv(summary,out/'mesh_convergence_summary.csv')
    plots(pd.DataFrame(feas),subset,summary,pairs,names,out)
    finest_plots(subset,names,out)
    if final and selected is not None and not failed:
        selection = pd.DataFrame([{**selected,'node_density':selected['density'],
                                   'run_id':RUN_ID,'probe_group':out.name}])
        write_csv(selection,out/'selected_density.csv')
        recommendation('recommended',selected,out)
        print(out.name, 'selected density:',selected['density'])
        return selection
    recommendation('none recommended — convergence not established or simulation failed' if final else 'incomplete — none recommended',out=out)
    return None


def main():
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    for name in ['selected_density.csv','mesh_convergence_summary.csv']:
        (ROOT/name).unlink(missing_ok=True)
    for group,names in PROBE_GROUPS.items():
        if not names or any(p not in PROBE_NAMES for p in names):
            raise ValueError(f'Invalid probe group: {group}')
        out=OUTPUT_DIR/group; out.mkdir(exist_ok=True)
        recommendation('incomplete — none recommended',out=out)
    densities=sorted(set(map(float,NODE_DENSITIES)))
    if len(densities)<REQUIRED_CONSECUTIVE_PASSES+1 or min(densities)<=0:
        raise ValueError('Insufficient positive densities for confirmation')
    print('STL:',BUILD['stl_file'])
    feas=[]; results=[]; status=[]
    for d in densities:
        s=settings_for_density(d)
        print('Preflight:',s,flush=True)
        try: f=preflight(s)
        except Exception as exc:
            traceback.print_exc(); f=dict(s,feasible=False,status=f'preflight failed: {exc}')
        feas.append(f); write_csv(pd.DataFrame(feas),OUTPUT_DIR/'feasibility_summary.csv')
    if EARLY_STOP: print('EARLY_STOP ignored for grouped study; all feasible densities are evaluated.')
    for f in feas:
        d=f['density']
        if PREFLIGHT_ONLY or not f['feasible']:
            status.append(dict(node_density=d,status='preflight only' if PREFLIGHT_ONLY else f['status']))
        else:
            try:
                r=runner.run_simulation(node_density=d,epsilon=f['epsilon_m'],gain=f['gain'],seed=RANDOM_SEED)
                if r['n_nodes']!=f['n_nodes'] or r['n_components_full_graph']!=1 or r['isolated_nodes']!=0:
                    raise ValueError('Runner graph differs from feasible preflight')
                pd.DataFrame({'time_s':r['time'],**{p:r['temperature'][:,k] for k,p in enumerate(PROBE_NAMES)}}).to_csv(OUTPUT_DIR/f'tc_history_density_{d:g}.csv',index=False)
                save_history(r); results.append(r)
                status.append(dict(node_density=d,status='ok'))
            except Exception as exc:
                traceback.print_exc(); status.append(dict(node_density=d,status=f'failed: {exc}'))
        write_csv(pd.DataFrame(status),OUTPUT_DIR/'case_status.csv')
        for group,names in PROBE_GROUPS.items():
            analyze_group(feas,results,status,names,OUTPUT_DIR/group)
    selections={group:analyze_group(feas,results,status,names,OUTPUT_DIR/group,final=True)
                for group,names in PROBE_GROUPS.items()}
    all_selection=selections.get('All_Thermocouples')
    if all_selection is not None:
        write_csv(all_selection,ROOT/'selected_density.csv')
    write_csv(pd.read_csv(OUTPUT_DIR/'All_Thermocouples'/'mesh_convergence_summary.csv'),ROOT/'mesh_convergence_summary.csv') if results else None
    print('Calibration is separate. Recheck convergence after calibration.')


if __name__=='__main__':
    log_dir=ROOT/'Logs'; log_dir.mkdir(parents=True,exist_ok=True)
    log=log_dir/f"{RUN_ID}.txt"
    class Tee:
        def __init__(self,*streams): self.streams=streams
        def write(self,message):
            for stream in self.streams: stream.write(message); stream.flush()
            return len(message)
        def flush(self):
            for stream in self.streams: stream.flush()
    with log.open('w',encoding='utf-8') as f:
        with redirect_stdout(Tee(sys.stdout,f)),redirect_stderr(Tee(sys.stderr,f)):
            try: main()
            except BaseException:
                traceback.print_exc()
                for group in PROBE_GROUPS:
                    out=OUTPUT_DIR/group
                    if out.exists():
                        (out/'selected_density.csv').unlink(missing_ok=True)
                        recommendation('interrupted or failed — none recommended',out=out)
                (ROOT/'selected_density.csv').unlink(missing_ok=True)
                raise
    print('Log:',log)
