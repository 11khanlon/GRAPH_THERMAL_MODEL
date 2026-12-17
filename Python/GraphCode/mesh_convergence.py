"""
Numerical feasibility and successive-resolution convergence (no experimental data)
Run beside config.py and simulation_runner.py. Review STL and settings first.
New study: python mesh_convergence.py
Reanalysis: python mesh_convergence.py --postprocess --source-run "simulation_..."
Reanalysis requires only NumPy, pandas and Matplotlib (no solver imports).
"""
from __future__ import annotations
import sys
import argparse
import json
import time
import traceback
from pathlib import Path
from datetime import datetime
from contextlib import redirect_stdout, redirect_stderr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# Solver imports are intentionally deferred until a NEW simulation.
PROBE_NAMES = ("TC_0", "TC_1", "TC_2", "TC_3")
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

# Reanalysis never calls the thermal solver or modifies original run files.
# Set MODE = "postprocess" and SOURCE_RUN to a saved simulation folder name
# or full path. None automatically chooses the newest run with saved histories.
MODE = "simulate"             # "simulate" or "postprocess"
SOURCE_RUN = None
UPDATE_PLOTS_DURING_RUN = False  # Raw histories/status always saved immediately.

# Figure settings. CSV/NPZ files stay in their existing locations.
FIGURE_FOLDER_NAME = "Figures"
FIGURE_DPI = 300
SHOW_FIGURES = False  # True: show each saved figure; close its window to continue.

# Alternative criteria: keep original criterion available for comparison.
RELATIVE_RMSE_TOLERANCE_PCT = 5.0
MIN_REFERENCE_EXCURSION_C = 1.0
RMSE_CHANGE_TOLERANCE_C = 0.25
RMSE_CHANGE_TOLERANCE_PCT = 5.0
TOLERANCE_FACTORS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
# "absolute": original per-TC RMSE + peak; "relative": relative RMSE + peak;
# "absolute_and_finest": original plus finest reference at same tolerance;
# "absolute_and_stable": original plus absolute RMSE stabilization.
# Stabilization alone is deliberately never a selection rule.
SELECTION_RULE = "absolute"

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
    line_plot(table,'n_nodes',[f'{p}_RMSE_C' for p in names]+['RMSE_vs_finest_C'],'rmse_vs_finest_pooled.png','RMSE vs finest completed (°C)',RMSE_TOLERANCE_C, out=out)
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
        if not hasattr(runner, 'SubstrateMaterial') and hasattr(runner, '_material_class'):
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
        if len(t)<2 or z.shape != (len(t),len(names)) or not np.isfinite(z).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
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
    excursion = np.ptp(y, axis=0)
    relative = np.divide(100.0*rmse, excursion, out=np.full_like(rmse,np.nan),
                         where=excursion>=MIN_REFERENCE_EXCURSION_C)
    for k,name in enumerate(names):
        row[f'{name}_reference_excursion_C'] = excursion[k]
        row[f'{name}_relative_RMSE_pct'] = relative[k]
    row['max_relative_RMSE_pct'] = float(relative.max()) if np.isfinite(relative).all() else np.nan
    row['relative_pass'] = bool(np.isfinite(relative).all() and
                                np.all(relative<=RELATIVE_RMSE_TOLERANCE_PCT))
    return row,t,error


def save_fig(fig, name, out=OUTPUT_DIR):
    """Save all figures separately from CSVs, and optionally display them."""
    figures_dir = Path(out) / FIGURE_FOLDER_NAME
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figures_dir / name

    try:
        fig.tight_layout()
        fig.savefig(figure_path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"Saved figure: {figure_path.resolve()}", flush=True)

        if SHOW_FIGURES:
            plt.show(block=True)
    finally:
        plt.close(fig)

    return figure_path


def line_plot(table,x,ys,name,ylabel,threshold=None,out=OUTPUT_DIR):
    fig,ax=plt.subplots(figsize=(9,5))
    for y in ys:
        if x in table and y in table and table[y].notna().any(): ax.plot(table[x],table[y], 'o-',label=y)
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


def save_analysis_settings(out, densities, source, complete):
    keys = ('TC_ACCURACY_F', 'TC_ACCURACY_C', 'TOLERANCE_FACTOR',
            'RMSE_TOLERANCE_C', 'PEAK_DIFFERENCE_TOLERANCE_C',
            'RELATIVE_RMSE_TOLERANCE_PCT', 'MIN_REFERENCE_EXCURSION_C',
            'RMSE_CHANGE_TOLERANCE_C', 'RMSE_CHANGE_TOLERANCE_PCT',
            'COMPARISON_DT_S', 'MIN_COMMON_SAMPLES', 'REQUIRED_CONSECUTIVE_PASSES',
            'TOLERANCE_FACTORS', 'SELECTION_RULE', 'FIGURE_FOLDER_NAME', 'FIGURE_DPI', 'SHOW_FIGURES')
    settings = {k: globals()[k] for k in keys}
    settings.update(source_run=str(source), planned_densities=list(densities),
                    complete=bool(complete), probe_groups=PROBE_GROUPS)
    (out/'analysis_settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')


def consecutive_candidate(rows, predicate):
    """Smallest coarse density starting a consecutive sequence of passes."""
    streak = 0
    for i, row in enumerate(rows):
        streak = streak+1 if predicate(row) else 0
        if streak >= REQUIRED_CONSECUTIVE_PASSES:
            return rows[i-REQUIRED_CONSECUTIVE_PASSES+1]
    return None


def extra_plots(summary, sensitivity, names, out):
    if summary.empty:
        return
    specifications = [
        ('absolute_rmse_vs_density.png', 'RMSE_C', 'RMSE vs next density (°C)', RMSE_TOLERANCE_C),
        ('peak_difference_vs_density.png', 'peak_difference_C', 'Peak difference (°C)', PEAK_DIFFERENCE_TOLERANCE_C),
        ('relative_rmse_vs_density.png', 'relative_RMSE_pct', 'RMSE / finer temperature excursion (%)', RELATIVE_RMSE_TOLERANCE_PCT),
        ('rmse_change_vs_density.png', 'RMSE_change_C', 'Change in successive RMSE (°C)', RMSE_CHANGE_TOLERANCE_C),
        ('rmse_percent_change_vs_density.png', 'RMSE_change_pct', 'Change in successive RMSE (%)', RMSE_CHANGE_TOLERANCE_PCT),
        ('rmse_vs_finest.png', 'RMSE_vs_finest_C', 'RMSE vs finest completed (°C)', RMSE_TOLERANCE_C),
    ]
    for filename, suffix, ylabel, threshold in specifications:
        line_plot(summary, 'density', [f'{p}_{suffix}' for p in names], filename, ylabel, threshold, out)
    line_plot(summary, 'total_seconds' if 'total_seconds' in summary else 'density',
              ['max_TC_RMSE_C','RMSE_vs_next_C'], 'accuracy_vs_runtime.png',
              'RMSE vs next density (°C)', RMSE_TOLERANCE_C, out) if 'total_seconds' in summary and summary['total_seconds'].notna().any() else None
    cols = ['absolute_pass','relative_with_peak_pass','stabilization_pass',
            'percent_stabilization_pass','finest_pass','selection_pair_pass']
    matrix = summary[cols].astype(float).to_numpy().T
    fig, ax = plt.subplots(figsize=(max(9, len(summary)*.8), 5))
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(['#be5353','#4b9163']); cmap.set_bad('#c8c8c8')
    ax.imshow(np.ma.masked_invalid(matrix), vmin=0,vmax=1,aspect='auto',cmap=cmap)
    ax.set_xticks(range(len(summary)), [f'{d:g}' for d in summary.density])
    ax.set_yticks(range(len(cols)), [c.replace('_',' ') for c in cols])
    ax.set_xlabel('Coarse density (nodes/mm³)')
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val=matrix[i,j]
            ax.text(j,i,'N/A' if np.isnan(val) else 'PASS' if val else 'FAIL',ha='center',va='center',fontsize=8)
    save_fig(fig,'convergence_criteria_matrix.png',out)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(sensitivity.tolerance_C,sensitivity.candidate_density,'o-',label='Absolute RMSE + peak')
    ax.plot(sensitivity.tolerance_C,sensitivity.candidate_with_finest_density,'s--',label='Also require finest agreement')
    ax.set(xlabel='Tolerance (°C)',ylabel='Smallest candidate density (nodes/mm³)')
    if sensitivity.candidate_density.isna().all() and sensitivity.candidate_with_finest_density.isna().all():
        ax.text(.5,.5,'No candidate at tested tolerances',transform=ax.transAxes,ha='center')
    ax.grid(alpha=.3); ax.legend(); save_fig(fig,'tolerance_sensitivity.png',out)


def analyze_group(feas, results, status, names, out, final=False, source_id=None):
    out.mkdir(parents=True, exist_ok=True)
    indices = [PROBE_NAMES.index(p) for p in names]
    subset = sorted([{**r, 'temperature': r['temperature'][:, indices]} for r in results],
                    key=lambda r:r['density'])
    by_density = {r['density']: r for r in subset}
    rows, pairs, previous, previous_metrics = [], [], None, None
    status_by_density={float(x['node_density']):x['status'] for x in status}
    failed = any(str(x['status']).startswith(('failed', 'preflight failed')) for x in status)
    for f in sorted(feas,key=lambda x:x['density']):
        d = f['density']
        r = by_density.get(d)
        row = {**f, **({k:v for k,v in r.items() if k not in ('time','temperature')} if r else {}),
               'case_status':status_by_density.get(d,'not run'),
               'passes_tolerance':False, 'pair_pass':False,
               **{k:np.nan for k in ('absolute_pass','relative_with_peak_pass','stabilization_pass',
                                    'percent_stabilization_pass','finest_pass','selection_pair_pass')}}
        rows.append(row)
        if r is None:
            previous = previous_metrics = None
            continue
        if previous is not None:
            prior, prior_row = previous
            try:
                metrics,t,e = compare(prior,r,names)
            except ValueError as exc:
                print('Comparison failed:',exc); failed=True; previous_metrics=None
            else:
                prior_row.update(metrics)
                prior_row['absolute_pass'] = metrics['pair_pass']
                prior_row['relative_with_peak_pass'] = bool(metrics['relative_pass'] and metrics['max_peak_difference_C']<=PEAK_DIFFERENCE_TOLERANCE_C)
                if previous_metrics is not None:
                    changes=[]; pct_changes=[]
                    for p in names:
                        old=previous_metrics[f'{p}_RMSE_C']; new=metrics[f'{p}_RMSE_C']
                        change=abs(new-old)
                        pct=100*change/old if old>1e-12 else (0.0 if change<=1e-12 else np.nan)
                        prior_row[f'{p}_RMSE_change_C']=change
                        prior_row[f'{p}_RMSE_change_pct']=pct
                        changes.append(change); pct_changes.append(pct)
                    prior_row['stabilization_pass']=bool(max(changes)<=RMSE_CHANGE_TOLERANCE_C)
                    prior_row['percent_stabilization_pass']=bool(np.isfinite(pct_changes).all() and max(pct_changes)<=RMSE_CHANGE_TOLERANCE_PCT)
                previous_metrics=metrics
                pairs.append((f"{prior['density']:g} vs {d:g}",t,e))
                write_csv(pd.DataFrame({'time_s':t, **{p:e[:,k] for k,p in enumerate(names)}}),
                          out/f"error_{prior['density']:g}_vs_{d:g}.csv")
        previous = (r,row)

    if len(subset)>1:
        fine=subset[-1]
        for row in rows:
            r=by_density.get(row['density'])
            if r is None or r is fine:
                continue   # self-error is not convergence evidence
            try:
                m,_,_=compare(r,fine,names)
            except ValueError:
                failed=True
                continue
            row['finest_density']=fine['density']
            row['RMSE_vs_finest_C']=m['RMSE_vs_next_C']
            row['max_TC_RMSE_vs_finest_C']=m['max_TC_RMSE_C']
            row['finest_max_peak_difference_C']=m['max_peak_difference_C']
            row['finest_pass']=m['pair_pass']
            for p in names:
                row[f'{p}_RMSE_vs_finest_C']=m[f'{p}_RMSE_C']

    def yes(row,key):
        value=row.get(key)
        return isinstance(value,(bool,np.bool_)) and bool(value)
    rules={
        'absolute':lambda r:yes(r,'absolute_pass'),
        'relative':lambda r:yes(r,'relative_with_peak_pass'),
        'absolute_and_finest':lambda r:yes(r,'absolute_pass') and yes(r,'finest_pass'),
        'absolute_and_stable':lambda r:yes(r,'absolute_pass') and yes(r,'stabilization_pass')}
    if SELECTION_RULE not in rules:
        raise ValueError(f'Unexpected SELECTION_RULE: {SELECTION_RULE}')
    for row in rows:
        if 'RMSE_vs_next_C' in row:
            row['selection_pair_pass']=rules[SELECTION_RULE](row)
    selected=consecutive_candidate(rows,rules[SELECTION_RULE])
    if selected is not None:
        selected['passes_tolerance']=True
    alternatives=[]
    for rule,predicate in rules.items():
        candidate=consecutive_candidate(rows,predicate)
        alternatives.append(dict(rule=rule,candidate_density=None if candidate is None else candidate['density'],
                                 formal_recommendation=bool(final and not failed and candidate is not None)))
    write_csv(pd.DataFrame(alternatives),out/'criterion_recommendations.csv')
    sensitivity=[]
    for factor in TOLERANCE_FACTORS:
        tol=factor*TC_ACCURACY_C
        def pair_ok(r):
            return r.get('max_TC_RMSE_C',np.inf)<=tol and r.get('max_peak_difference_C',np.inf)<=tol
        def fine_ok(r):
            return pair_ok(r) and r.get('max_TC_RMSE_vs_finest_C',np.inf)<=tol and r.get('finest_max_peak_difference_C',np.inf)<=tol
        a=consecutive_candidate(rows,pair_ok); b=consecutive_candidate(rows,fine_ok)
        sensitivity.append(dict(tolerance_factor=factor,tolerance_C=tol,
               candidate_density=np.nan if a is None else a['density'],
               candidate_with_finest_density=np.nan if b is None else b['density']))
    sensitivity=pd.DataFrame(sensitivity)
    write_csv(sensitivity,out/'tolerance_sensitivity.csv')
    summary = pd.DataFrame(rows)
    write_csv(summary,out/'mesh_convergence_summary.csv')
    if not summary.empty:
        plots(pd.DataFrame(feas),subset,summary,pairs,names,out)
        finest_plots(subset,names,out)
        extra_plots(summary,sensitivity,names,out)
    if final and selected is not None and not failed:
        selection = pd.DataFrame([{**selected,'node_density':selected['density'],
                                   'run_id':source_id or RUN_ID,'probe_group':out.name,
                                   'selection_rule':SELECTION_RULE}])
        write_csv(selection,out/'selected_density.csv')
        recommendation('recommended',selected,out)
        print(out.name, 'selected density:',selected['density'])
        return selection
    recommendation('none recommended — convergence not established or simulation failed' if final else 'incomplete — none recommended',out=out)
    return None


def postprocess(source=None):
    base=ROOT/'MeshConvergenceData'
    if source is None:
        runs=sorted(p for p in base.glob('simulation_*') if any(p.glob('history_*.npz')))
        if not runs:
            raise FileNotFoundError(f'No saved histories under {base}')
        source=runs[-1]
    else:
        source=Path(source)
        if not source.is_dir(): source=base/source
    source=source.resolve()
    if not source.is_dir(): raise FileNotFoundError(source)
    out=source/'PostProcessing'/datetime.now().strftime('analysis_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    feas=pd.read_csv(source/'feasibility_summary.csv').to_dict('records')
    status=pd.read_csv(source/'case_status.csv').to_dict('records')
    if not feas: raise ValueError('No saved feasibility records')
    status_by_density={float(r['node_density']):str(r['status']) for r in status}
    settings_file=source/'analysis_settings.json'
    settings=json.loads(settings_file.read_text(encoding='utf-8')) if settings_file.exists() else {}
    planned=settings.get('planned_densities', [r['density'] for r in feas])
    complete=(set(map(float,planned))=={float(r['density']) for r in feas}
              and settings.get('complete',True))
    results=[]
    # Recover runtime metadata from group summary for runs made with an older script.
    old_summary=source/'All_Thermocouples'/'mesh_convergence_summary.csv'
    old={}
    if old_summary.exists() and old_summary.stat().st_size>1:
        table=pd.read_csv(old_summary)
        old={float(row['density']):row for row in table.to_dict('records')} if 'density' in table else {}
    for f in feas:
        d=float(f['density']); state=status_by_density.get(d)
        if state is None or state=='preflight only' or state.startswith(('failed','preflight failed')):
            complete=False
        if state!='ok':
            if f.get('feasible') is True: complete=False
            continue
        try:
            if f.get('feasible') != True or f['n_components_full_graph']!=1 or f['isolated_nodes']!=0:
                raise ValueError('Saved graph failed connectivity checks')
            with np.load(source/f'history_{d:g}.npz',allow_pickle=False) as data:
                names=list(data['probe_names'].astype(str))
                if not set(PROBE_NAMES).issubset(names): raise ValueError('Missing probe names')
                r={**f,'density':d,'time':np.asarray(data['time'],float),
                   'temperature':np.asarray(data['temperature'],float)[:,[names.index(p) for p in PROBE_NAMES]]}
                for key,expected in [('density',d),('epsilon_m',f['epsilon_m']),('gain',f['gain'])]:
                    if not np.isclose(float(data[key]),expected,rtol=1e-9,atol=1e-12): raise ValueError(f'History metadata mismatch: {key}')
                if len(r['time'])<2 or r['temperature'].shape!=(len(r['time']),len(PROBE_NAMES)) or not np.isfinite(r['temperature']).all() or not np.isfinite(r['time']).all() or np.any(np.diff(r['time'])<=0):
                    raise ValueError('Invalid saved history')
            metadata=source/f'case_metadata_{d:g}.csv'
            extra=pd.read_csv(metadata).iloc[0].to_dict() if metadata.exists() else old.get(d,{})
            for key in ('graph_seconds','total_seconds'):
                if key in extra: r[key]=extra[key]
            results.append(r)
        except Exception as exc:
            print(f'Cannot load density {d:g}: {exc}')
            complete=False
    save_analysis_settings(out, planned, source,complete)
    for group,names in PROBE_GROUPS.items():
        analyze_group(feas,results,status,names,out/group,final=complete,source_id=source.name)
    print(f'Reanalysis complete. Original results unchanged. Saved to: {out}')
    if not complete: print('Incomplete or failed source study: no formal recommendation.')
    if not settings: print('Older source: planned densities inferred from saved feasibility table.')
    return out


def main():
    global GRAPH, BUILD, runner, cKDTree, connected_components
    from config import GRAPH, BUILD
    import simulation_runner as runner
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    if tuple(runner.PROBE_NAMES) != PROBE_NAMES:
        raise ValueError("Runner probe names/order differ from configured PROBE_NAMES.")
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
    save_analysis_settings(OUTPUT_DIR, densities, source=OUTPUT_DIR, complete=False)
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
                write_csv(pd.DataFrame([{**f, **{k:v for k,v in r.items() if k not in ('time','temperature')}}]),
                          OUTPUT_DIR/f'case_metadata_{d:g}.csv')
                save_history(r); results.append(r)
                status.append(dict(node_density=d,status='ok'))
            except Exception as exc:
                traceback.print_exc(); status.append(dict(node_density=d,status=f'failed: {exc}'))
        write_csv(pd.DataFrame(status),OUTPUT_DIR/'case_status.csv')
        if UPDATE_PLOTS_DURING_RUN:
            for group,names in PROBE_GROUPS.items():
                analyze_group(feas,results,status,names,OUTPUT_DIR/group)
    selections={group:analyze_group(feas,results,status,names,OUTPUT_DIR/group,final=True)
                for group,names in PROBE_GROUPS.items()}
    all_selection=selections.get('All_Thermocouples')
    if all_selection is not None:
        write_csv(all_selection,ROOT/'selected_density.csv')
    write_csv(pd.read_csv(OUTPUT_DIR/'All_Thermocouples'/'mesh_convergence_summary.csv'),ROOT/'mesh_convergence_summary.csv') if results else None
    save_analysis_settings(OUTPUT_DIR, densities, source=OUTPUT_DIR, complete=True)
    print('Simulation results:', OUTPUT_DIR)
    print('Calibration is separate. Recheck convergence after calibration.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--postprocess', action='store_true', help='Analyze saved histories without solving again')
    parser.add_argument('--source-run', help='Saved run directory or simulation folder name')
    parser.add_argument('--show-figures', action='store_true', help='Display each figure after saving it')
    args=parser.parse_args()
    SHOW_FIGURES = SHOW_FIGURES or args.show_figures
    if args.postprocess or args.source_run or MODE=='postprocess':
        postprocess(args.source_run or SOURCE_RUN)
        sys.exit(0)
    if MODE!='simulate': raise ValueError(f'Invalid MODE: {MODE}')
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
