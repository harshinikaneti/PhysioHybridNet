"""
tables_v3.py -- writes results/paper/numbers.tex, results/paper/tables/*.tex and results/figure_data/*.json for version_3
from results/summary_v3.json (analyze_v3.py), results/conv_v1.json (conv_v1.py),
results/robust_v3.json (robust_attn_v3.py) and results/latency_v3_*.json (latency_v3.py).
No number in the paper is typed by hand: the text uses \\V{group}{measure}; an undefined value
prints as a bold ?? so that it cannot go unnoticed.
"""
import json, os, glob
import numpy as np
from analyze_v3 import metrics, LABEL, PAL, MK, LS, MAIN, CL

RES = './results'; PAPER = './results/paper'; FIG = './results/figure_data'; CACHE = './cache'
os.makedirs(os.path.join(PAPER, 'tables'), exist_ok=True); os.makedirs(FIG, exist_ok=True)
S = json.load(open(os.path.join(RES, 'summary_v3.json')))
M = []
def V(g, k, v): M.append('\\expandafter\\def\\csname v@%s@%s\\endcsname{%s}' % (g, k, v))
pc = lambda x, p=1: f'{100 * x:.{p}f}'
pm = lambda m, s, p=1: f'{100 * m:.{p}f}'   # version_6: mean over seeds only, no spread
SH = {'cnn': 'CNN', 'cnn_rr': 'CNN+RR', 'cnn_lstm': 'CNN-LSTM', 'cnn_trans': 'CNN-Transformer (A)',
      'phn_g': 'PHN-G (proposed)', 'phn_t': 'PHN-T (proposed, D)', 'phn_t_nogate': 'Cross attention, no gate (B)',
      'cnn_trans_gate': 'Direct read out + gate (C)'}
def write(name, d): json.dump(d, open(os.path.join(FIG, name + '.json'), 'w'), indent=1)
def tab(name, lines): open(os.path.join(PAPER, 'tables', name + '.tex'), 'w').write('\n'.join(lines) + '\n')
def style(m): return dict(color=PAL[m], marker=MK[m], line=LS[m], proposed=m in ('phn_t', 'phn_g'))

# ------------------------------------------------------------------ macros for every group
for g, o in S.items():
    if not isinstance(o, dict) or 'DS2S' not in o: continue
    D, X = o['DS2S'], o['SVDB']
    V(g, 'n', o['n_seeds']); V(g, 'params', f'{o["params"]/1e3:.1f}k')
    for k in ['acc', 'macro', 'nsv']:
        V(g, k, pc(D[k][0]) + '\\%'); V(g, k + 'N', pc(D[k][0])); V(g, k + 'SD', pc(D[k][1]))
    for c, nm in enumerate(CL):
        for k in ['se', 'ppv', 'f1']:
            V(g, f'{nm}_{k}', pc(D[k][0][c]) + '\\%'); V(g, f'{nm}_{k}N', pc(D[k][0][c])); V(g, f'{nm}_{k}SD', pc(D[k][1][c]))
    V(g, 'svdb_nsv', pc(X['nsv'][0]) + '\\%'); V(g, 'svdb_nsvSD', pc(X['nsv'][1])); V(g, 'svdb_acc', pc(X['acc'][0]) + '\\%')
    for c, nm in enumerate(CL[:3]):
        for k in ['se', 'ppv', 'f1', 'sp', 'fpr']:
            V(g, f'svdb_{nm}_{k}', pc(X[k][0][c]) + '\\%'); V(g, f'svdb_{nm}_{k}SD', pc(X[k][1][c]))
    for k, (lo, hi) in o.get('ci_DS2S', {}).items():
        V(g, 'ci_' + k, f'[{pc(lo)}, {pc(hi)}]')
    for k, (lo, hi) in o.get('ci_SVDB', {}).items():
        V(g, 'ci_svdb_' + k, f'[{pc(lo)}, {pc(hi)}]')
    for k, d in o.get('diff_vs_phn_t', {}).items():
        V(g, 'd_' + k, f'{100 * d["mean"]:+.1f}'); V(g, 'dci_' + k, f'[{100 * d["ci"][0]:+.1f}, {100 * d["ci"][1]:+.1f}]')
        V(g, 'dp_' + k, f'{d["p_boot"]:.3f}')
sc = S.get('s_concentration')
if sc:
    V('sconc', 'rec', sc['record']); V('sconc', 'n', f"{sc['n']:,}".replace(',', '{,}')); V('sconc', 'tot', f"{sc['total']:,}".replace(',', '{,}'))
    V('sconc', 'pct', pc(sc['n'] / sc['total']) + '\\%')
    for g, o in S.items():
        w = o.get('DS2S_wo_' + sc['record']) if isinstance(o, dict) else None
        if w:
            for q in ['se', 'ppv', 'f1']: V(g, 'wo_S_' + q, pc(w[q][0]) + '\\%'); V(g, 'wo_S_' + q + 'SD', pc(w[q][1]))
            V(g, 'wo_nsv', pc(w['nsv'][0]) + '\\%')
for nm, d in S.get('fusion_2x2', {}).items():
    for k, v in d.items():
        V('fx', nm + '_' + k, f'{100 * v["mean"]:+.1f}'); V('fx', nm + '_' + k + '_ci', f'[{100 * v["ci"][0]:+.1f}, {100 * v["ci"][1]:+.1f}]')
        V('fx', nm + '_' + k + '_p', f'{v["p_boot"]:.3f}')

# ------------------------------------------------------------------ data table
cc = {}
for sp in ['DS1', 'DS2', 'DS1S', 'DS2S', 'SVDB']:
    d = np.load(os.path.join(CACHE, sp + '.npz')); m = d['valid'] & (d['label'] < 4)
    cc[sp] = dict(ann=np.bincount(d['label'], minlength=5)[:4].tolist(), tgt=np.bincount(d['label'][m], minlength=4).tolist(),
                  nrec=len(d['record_names']))
for c, nm in enumerate(CL): V('train', nm, f'{cc["DS1S"]["tgt"][c]:,}'.replace(',', '{,}')); V('test', nm, f'{cc["DS2S"]["tgt"][c]:,}'.replace(',', '{,}'))
n = np.array(cc['DS1S']['tgt'], float); w = (1 - 0.9999) / (1 - 0.9999 ** n); al = 4 * w / w.sum()
M.append('\\newcommand{\\AlphaVec}{%s}' % ',\\,'.join(f'{x:.3f}' for x in al))
for c, nm in enumerate(CL): M.append('\\newcommand{\\Train%s}{%s}' % (nm, f'{cc["DS1S"]["tgt"][c]:,}'.replace(',', '{,}')))
L = [r'\begin{table}[!htb]\centering\caption{Target beats per AAMI class (annotated beats in parentheses).}\label{tab:data}',
     r'\setlength{\tabcolsep}{3pt}\resizebox{\columnwidth}{!}{\begin{tabular}{lrrrrr}\toprule',
     r'Set (records) & N & S & V & F & Total\\\midrule',
     r'\multicolumn{6}{l}{\emph{Primary protocol (subject disjoint)}}\\']
for sp, lab in [('DS1S', 'DS1S train (23)'), ('DS2S', 'DS2S test (21)')]:
    t = cc[sp]['tgt']; L.append(f'{lab} & ' + ' & '.join(f'{x:,}' for x in t) + f' & {sum(t):,}\\\\')
L.append(r'\multicolumn{6}{l}{\emph{Conventional protocol~\cite{dechazal2004}}}\\')
for sp, lab in [('DS1', 'DS1 train (22)'), ('DS2', 'DS2 test (22)')]:
    t, a = cc[sp]['tgt'], cc[sp]['ann']
    L.append(f'{lab} & ' + ' & '.join(f'{x:,} ({y:,})' for x, y in zip(t, a)) + f' & {sum(t):,}\\\\')
t = cc['SVDB']['tgt']; L.append(r'\midrule ' + f'SVDB external (78) & ' + ' & '.join(f'{x:,}' for x in t) + f' & {sum(t):,}\\\\')
L += [r'\bottomrule\end{tabular}}\end{table}']
tab('tab_data', L)

# ------------------------------------------------------------------ main table (primary protocol)
L = [r'\begin{table*}[!t]\centering',
     r'\caption{Results on DS2S under the subject disjoint protocol (\%).}\label{tab:main}',
     r'\setlength{\tabcolsep}{2.3pt}\begin{tabular}{l cc cc cc cc ccc c}\toprule',
     r'& \multicolumn{2}{c}{N} & \multicolumn{2}{c}{S} & \multicolumn{2}{c}{V} & \multicolumn{2}{c}{F} & & \multicolumn{2}{c}{Macro $F_1$} & \\',
     r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){11-12}',
     r'Model & Se & +P & Se & +P & Se & +P & Se & +P & Acc & 4 classes & N,S,V & 95\% CI (N,S,V)\\\midrule']
for k in ['cnn', 'cnn_rr', 'cnn_lstm', 'cnn_trans', 'phn_g', 'phn_t']:
    if k not in S: continue
    D = S[k]['DS2S']; cells = []
    for c in range(4): cells += [pm(D['se'][0][c], D['se'][1][c]), pm(D['ppv'][0][c], D['ppv'][1][c])]
    cells += [pm(*D['acc']), pm(*D['macro']), pm(*D['nsv'])]
    ci = S[k]['ci_DS2S']['nsv']; cells.append(f'[{pc(ci[0])}, {pc(ci[1])}]')
    L.append(SH[k].replace(' (proposed, D)', ' (proposed)') + ' & ' + ' & '.join(cells) + '\\\\')
    if k == 'cnn_trans': L.append('\\midrule')
L += [r'\bottomrule\end{tabular}\end{table*}']
tab('tab_main', L)

# ------------------------------------------------------------------ conventional protocol (version_1 models) vs primary protocol
if os.path.exists(os.path.join(RES, 'conv_v1.json')):
    C = json.load(open(os.path.join(RES, 'conv_v1.json')))
    L = [r'\begin{table}[!htb]\centering\caption{Effect of the shared subject of records 201 and 202 (\%).}\label{tab:conv}',
         r'\setlength{\tabcolsep}{2.2pt}\resizebox{\columnwidth}{!}{\begin{tabular}{l ccc ccc}\toprule',
         r'& \multicolumn{3}{c}{Macro $F_1$} & \multicolumn{3}{c}{S $F_1$}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'Model & DS2 & DS2$\setminus$202 & DS2S$^{\ast}$ & DS2 & DS2$\setminus$202 & DS2S$^{\ast}$\\\midrule']
    for k in ['cnn', 'cnn_rr', 'cnn_lstm', 'cnn_trans', 'phn_g', 'phn_t']:
        if k not in C: continue
        a = [metrics(x['cm_DS2']) for x in C[k]]; b = [metrics(x['cm_DS2_no202']) for x in C[k]]
        ma, mb = np.mean([x['macro'] for x in a]), np.mean([x['macro'] for x in b])
        sa, sb = np.mean([x['f1'][1] for x in a]), np.mean([x['f1'][1] for x in b])
        g = 'conv_' + k
        V(g, 'macro', pc(ma) + '\\%'); V(g, 'macro_no202', pc(mb) + '\\%'); V(g, 'S_f1', pc(sa) + '\\%'); V(g, 'S_f1_no202', pc(sb) + '\\%')
        V(g, 'dmacro', f'{100 * (mb - ma):+.1f}'); V(g, 'dS', f'{100 * (sb - sa):+.1f}')
        for c, nm in enumerate(CL):
            for q in ['se', 'ppv', 'f1']:
                V(g, f'{nm}_{q}N', pc(np.mean([x[q][c] for x in a])))
        V(g, 'accN', pc(np.mean([x['acc'] for x in a])))
        new_m = S[k]['DS2S']['macro'][0] if k in S else float('nan'); new_s = S[k]['DS2S']['f1'][0][1] if k in S else float('nan')
        L.append(f'{SH[k].replace(" (proposed, D)", " (proposed)").replace(" (A)", "")} & {pc(ma)} & {pc(mb)} & {pc(new_m)} & {pc(sa)} & {pc(sb)} & {pc(new_s)}\\\\')
    L += [r'\bottomrule\multicolumn{7}{l}{\footnotesize $^{\ast}$Retrained on DS1S (record 202 added to training).}\end{tabular}}\end{table}']
    tab('tab_conv', L)
    gaps = [abs(np.mean([metrics(x['cm_DS2_no202'])['macro'] for x in C[k]]) - np.mean([metrics(x['cm_DS2'])['macro'] for x in C[k]])) for k in C]
    M.append('\\newcommand{\\ConvMaxGap}{%.1f}' % (100 * max(gaps)))

# ------------------------------------------------------------------ 2x2 fusion table
FX = [('cnn_trans', 'A', 'direct', 'no'), ('phn_t_nogate', 'B', 'cross attention', 'no'),
      ('cnn_trans_gate', 'C', 'direct', 'yes'), ('phn_t', 'D', 'cross attention', 'yes')]
if all(k in S for k, *_ in FX):
    L = [r'\begin{table}[!htb]\centering\caption{Fusion ablation on DS2S and SVDB (\%); D is PHN-T.}\label{tab:fusion}',
         r'\setlength{\tabcolsep}{2.2pt}\resizebox{\columnwidth}{!}{\begin{tabular}{cll ccc cc}\toprule',
         r'& & & \multicolumn{3}{c}{DS2S} & \multicolumn{2}{c}{SVDB}\\\cmidrule(lr){4-6}\cmidrule(lr){7-8}',
         r'& Read out & Gate & S Se & S $F_1$ & N,S,V $F_1$ & S Se & N,S,V $F_1$\\\midrule']
    for k, a, r, g in FX:
        D, X = S[k]['DS2S'], S[k]['SVDB']
        L.append(f'{a} & {r} & {g} & {pm(D["se"][0][1], D["se"][1][1])} & {pm(D["f1"][0][1], D["f1"][1][1])} & {pm(*D["nsv"])} & '
                 f'{pm(X["se"][0][1], X["se"][1][1])} & {pm(*X["nsv"])}\\\\')
    F = S['fusion_2x2']
    L.append(r'\midrule\multicolumn{8}{l}{\emph{Paired bootstrap differences, mean [95\% CI]}}\\')
    for nm, lab in [('xattn_without_gate', 'B$-$A: query, no gate'), ('xattn_with_gate', 'D$-$C: query, with gate'),
                    ('gate_with_direct', 'C$-$A: gate, direct'), ('gate_with_xattn', 'D$-$B: gate, with query')]:
        f = F[nm]
        cell = lambda k: f'{100 * f[k]["mean"]:+.1f} [{100 * f[k]["ci"][0]:+.1f}, {100 * f[k]["ci"][1]:+.1f}]'
        L.append(f'\\multicolumn{{3}}{{l}}{{{lab}}} & & {cell("DS2S_S_f1")} & {cell("DS2S_nsv")} & & {cell("SVDB_nsv")}\\\\')
    L += [r'\bottomrule\end{tabular}}\end{table}']
    tab('tab_fusion', L)

# ------------------------------------------------------------------ ablations
AB = [('PHN-T (full)', 'phn_t'), ('w/o RR embedding', 'abl_norr'), ('w/o context ($L{=}1$)', 'L1'),
      ('raw RR only (no log ratios)', 'abl_raw'), ('CE loss instead of (\\ref{eq:loss})', 'abl_ce')]
L = [r'\begin{table}[!htb]\centering\caption{Ablation of PHN-T on DS2S (\%).}\label{tab:abl}',
     r'\setlength{\tabcolsep}{2.4pt}\resizebox{\columnwidth}{!}{\begin{tabular}{lcccccc}\toprule',
     r'Variant & $n$ & S $F_1$ & V $F_1$ & F $F_1$ & Macro $F_1$ & SVDB$^{\dagger}$\\\midrule']
for nm, k in AB:
    if k not in S: continue
    D, X = S[k]['DS2S'], S[k]['SVDB']
    L.append(f'{nm} & {S[k]["n_seeds"]} & {pm(D["f1"][0][1], D["f1"][1][1])} & {pm(D["f1"][0][2], D["f1"][1][2])} & '
             f'{pm(D["f1"][0][3], D["f1"][1][3])} & {pm(*D["macro"])} & {pm(*X["nsv"])}\\\\')
L += [r'\bottomrule\multicolumn{7}{l}{\footnotesize $^{\dagger}$Macro $F_1$ over N, S, V on SVDB (external).}\end{tabular}}\end{table}']
tab('tab_abl', L)

# ------------------------------------------------------------------ cross validation and context sweep
cv = S.get('cv', {})
for k, v in cv.items():
    V('cv', k, pc(v['mean']) + '\\%'); V('cv', k + 'n', v['n'])
if 'cv_selected' in S:
    sel = S['cv_selected']; M.append('\\newcommand{\\CVsel}{%s$}' % sel.replace('_', ', ').replace('L', '$L{=}').replace(', K', '$, $K{=}'))
    V('cv', 'selL', sel.split('_')[0][1:]); V('cv', 'selK', sel.split('_')[1][1:])
L = [r'\begin{table}[!htb]\centering\caption{Cross validation of $L$ and $K$ inside DS1S, and test results (\%).}\label{tab:cv}',
     r'\setlength{\tabcolsep}{3pt}\resizebox{\columnwidth}{!}{\begin{tabular}{lcccc}\toprule',
     r'Setting & CV (DS1S) & DS2S N,S,V $F_1$ & DS2S macro $F_1$ & SVDB N,S,V $F_1$\\\midrule']
for L_ in [1, 4, 8, 16, 32]:
    g = 'phn_t' if L_ == 16 else f'L{L_}'
    cvk = f'L{L_}_K10'
    cvv = pc(cv[cvk]['mean']) + ('' if cv[cvk]['n'] == 3 else f' ({cv[cvk]["n"]}/3)') if cvk in cv else '--'
    if g in S:
        D, X = S[g]['DS2S'], S[g]['SVDB']
        L.append(f'$L={L_}$, $K=10$ & {cvv} & {pm(*D["nsv"])} & {pm(*D["macro"])} & {pm(*X["nsv"])}\\\\')
for K in [5, 15, 20]:
    cvk = f'L16_K{K}'
    if cvk in cv: L.append(f'$L=16$, $K={K}$ & {pc(cv[cvk]["mean"])} & n.t. & n.t. & n.t.\\\\')
L += [r'\bottomrule\multicolumn{5}{l}{\footnotesize n.t. = not trained on the full training set.}\end{tabular}}\end{table}']
tab('tab_cv', L)
Ls, f1, f1s, sf, sfs, sx, sxs = [], [], [], [], [], [], []
for L_ in [1, 4, 8, 16, 32]:
    g = 'phn_t' if L_ == 16 else f'L{L_}'
    if g not in S: continue
    Ls.append(L_); D, X = S[g]['DS2S'], S[g]['SVDB']
    f1.append(D['nsv'][0]); f1s.append(D['nsv'][1]); sx.append(X['nsv'][0]); sxs.append(X['nsv'][1])
cvL = [(int(k[1:].split('_')[0]), v['mean']) for k, v in cv.items() if k.endswith('_K10') and v['n'] == 3]
cvL.sort()
ser = [dict(label='DS2S (test)', kind='errorbar', x=Ls, y=f1, err=f1s, color=PAL['phn_t'], marker='o', proposed=True),
       dict(label='SVDB (external)', kind='errorbar', x=Ls, y=sx, err=sxs, color=PAL['cnn_trans'], marker='d', line='-.')]
if cvL: ser.append(dict(label='DS1S cross validation', x=[a for a, b in cvL], y=[b for a, b in cvL], color=PAL['phn_g'], marker='s', line='--'))
gctx = []
if 1 in Ls and 16 in Ls:
    y1, y16 = f1[Ls.index(1)], f1[Ls.index(16)]
    V('gain', 'ctx', f'{100 * (y16 - y1):.1f}')
    ser.append(dict(kind='ref', id='L1level', x=[1, 32], y=[y1, y1], color=[0.55, 0.55, 0.55]))
    gctx.append(dict(type='ygap', **{'from': 'DS2S (test)'}, to='L1level', at=16, pos='left', text=f'+{100 * (y16 - y1):.1f} pts with context'))
if len(cvL) >= 3:
    c8 = [b_ for a_, b_ in cvL if a_ >= 8]
    gctx.append(dict(type='ellipse', center=[16, float(np.mean(c8))], radii=[0.21, 0.05], color=PAL['phn_g'],
                     text='CV: no clear winner', text_at=[2.3, 0.722], ha='center'))
write('fig_context_length', dict(name='fig_context_length', layout='col', xscale='log', xlabel='Context length {\\itL} (beats)',
      ylabel='Macro {\\itF}_1 (N, S, V)', xticks=Ls, xticklabels=[str(x) for x in Ls], xlim=[0.8, 40], series=ser, gains=gctx))

# ------------------------------------------------------------------ SVDB per class + confusion matrix + S context
L = [r'\begin{table}[!htb]\centering\caption{External validation on SVDB (\%).}\label{tab:svdb}',
     r'\setlength{\tabcolsep}{2.2pt}\resizebox{\columnwidth}{!}{\begin{tabular}{l ccc ccc c}\toprule',
     r'& \multicolumn{3}{c}{S} & \multicolumn{3}{c}{V} & \\\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
     r'Model & Se & +P & Sp & Se & +P & Sp & N,S,V $F_1$\\\midrule']
for k in ['cnn', 'cnn_rr', 'cnn_lstm', 'cnn_trans', 'phn_g', 'phn_t']:
    if k not in S: continue
    X = S[k]['SVDB']
    L.append(f'{SH[k].replace(" (proposed, D)", " (proposed)").replace(" (A)", "")} & {pc(X["se"][0][1])} & {pc(X["ppv"][0][1])} & {pc(X["sp"][0][1])} & '
             f'{pc(X["se"][0][2])} & {pc(X["ppv"][0][2])} & {pc(X["sp"][0][2])} & {pm(*X["nsv"])}\\\\')
L += [r'\bottomrule\end{tabular}}\end{table}']
tab('tab_svdb', L)
if 'phn_t' in S:
    for nm, key in [('SVDB', 'cm_SVDB_sum'), ('DS2S', 'cm_DS2S_sum')]:
        cm = np.array(S['phn_t'][key], float) / S['phn_t']['n_seeds']
        for i, a in enumerate(CL):
            for j, b in enumerate(CL): V('cm' + nm, a + b, f'{cm[i, j]:,.0f}'.replace(',', '{,}'))
        rows = cm[:3] if nm == 'SVDB' else cm
        for i, a in enumerate(CL[:len(rows)]):
            V('cm' + nm, a + 'rowpct', '/'.join(f'{100 * x / rows[i].sum():.1f}' for x in rows[i]))
    cm = np.array(S['phn_t']['cm_SVDB_sum'], float) / S['phn_t']['n_seeds']
    V('cmSVDB', 'StoN', pc(cm[1, 0] / cm[1].sum()) + '\\%'); V('cmSVDB', 'StoV', pc(cm[1, 2] / cm[1].sum()) + '\\%')
    V('cmSVDB', 'NtoS', pc(cm[0, 1] / cm[0].sum()) + '\\%')
    L = [r'\begin{table}[!htb]\centering\caption{Confusion matrices of PHN-T (rows: true class).}\label{tab:cm}',
         r'\setlength{\tabcolsep}{3.5pt}\begin{tabular}{l rrrr | rrrr}\toprule',
         r'& \multicolumn{4}{c|}{DS2S} & \multicolumn{4}{c}{SVDB}\\',
         r'True & N & S & V & F & N & S & V & F\\\midrule']
    a2 = np.array(S['phn_t']['cm_DS2S_sum'], float) / S['phn_t']['n_seeds']
    for i, c in enumerate(CL):
        r3 = ' & '.join(f'{x:,.0f}' for x in cm[i]) if i < 3 else '\\multicolumn{4}{c}{(23 beats, not scored)}'
        L.append(f'{c} & ' + ' & '.join(f'{x:,.0f}' for x in a2[i]) + f' & {r3}\\\\')
    L += [r'\bottomrule\end{tabular}\end{table}']
    tab('tab_cm', L)
    pdist = S.get('pred_dist', {})
    if pdist:
        for nm in ['DS2S', 'SVDB']:
            t = np.array(pdist[nm + '_true'], float); p = np.array(pdist[nm + '_pred'], float)
            V('pd' + nm, 'Strue', pc(t[1] / t.sum(), 2) + '\\%'); V('pd' + nm, 'Spred', pc(p[1] / p.sum(), 2) + '\\%')
            V('pd' + nm, 'Vtrue', pc(t[2] / t.sum(), 2) + '\\%'); V('pd' + nm, 'Vpred', pc(p[2] / p.sum(), 2) + '\\%')
ctx = S.get('s_context', {})
if ctx:
    n = ctx['_n']
    for nm in ['DS2S', 'SVDB']:
        V('sctx', nm + '_niso', f'{n[nm]["isolated"]:,}'.replace(',', '{,}')); V('sctx', nm + '_nrun', f'{n[nm]["run"]:,}'.replace(',', '{,}'))
        V('sctx', nm + '_frun', pc(n[nm]['run'] / (n[nm]['run'] + n[nm]['isolated']), 0) + '\\%')
    L = [r'\begin{table}[!htb]\centering\caption{S sensitivity (\%); an S beat is in a run when the beat before it is also S.}\label{tab:sctx}',
         r'\setlength{\tabcolsep}{3pt}\resizebox{\columnwidth}{!}{\begin{tabular}{l cc cc}\toprule',
         f'& \\multicolumn{{2}}{{c}}{{DS2S}} & \\multicolumn{{2}}{{c}}{{SVDB}}\\\\\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}',
         f'Model & isolated ({n["DS2S"]["isolated"]:,}) & in run ({n["DS2S"]["run"]:,}) & isolated ({n["SVDB"]["isolated"]:,}) & in run ({n["SVDB"]["run"]:,})\\\\\\midrule']
    for k in ['cnn_rr', 'cnn_lstm', 'cnn_trans', 'phn_t_nogate', 'cnn_trans_gate', 'phn_g', 'phn_t']:
        if k not in ctx: continue
        c = ctx[k]
        L.append(f'{SH[k].replace(" (proposed, D)", " (proposed)")} & {pm(*c["DS2S"]["isolated"])} & {pm(*c["DS2S"]["run"])} & {pm(*c["SVDB"]["isolated"])} & {pm(*c["SVDB"]["run"])}\\\\')
        for nm in ['DS2S', 'SVDB']:
            for q in ['isolated', 'run']: V('sctx', f'{k}_{nm}_{q}', pc(c[nm][q][0]) + '\\%')
    L += [r'\bottomrule\end{tabular}}\end{table}']
    tab('tab_sctx', L)

# ------------------------------------------------------------------ learning curves
cur = S.get('curves', {})
if cur:
    ser_l, ser_f = [], []
    for k in ['phn_t', 'phn_g', 'cnn_trans', 'cnn_lstm', 'cnn_rr', 'cnn']:
        if k not in cur: continue
        c = cur[k]; ep = list(range(1, len(c['loss']) + 1))
        ser_l.append(dict(label=LABEL[k], x=ep, y=c['loss'], **{**style(k), 'marker': 'none'}))
        mu, sd = np.array(c['f1']), np.array(c['f1_sd'])
        ser_f.append(dict(kind='band', x=c['ep_f1'], lo=(mu - sd).tolist(), hi=(mu + sd).tolist(), color=PAL[k], alpha=0.12))
        ser_f.append(dict(label=LABEL[k], x=c['ep_f1'], y=mu.tolist(), **style(k)))
        V('curve_' + k, 'final_loss', f'{c["loss"][-1] * 1e3:.2f}')
        V('curve_' + k, 'f1_last20', f'{100 * min(mu[-4:]):.1f} to {100 * max(mu[-4:]):.1f}')
    write('fig_train_loss', dict(name='fig_train_loss', layout='pair', xlabel='Epoch', ylabel='Training loss (focal)', yscale='log', series=ser_l, legend='northeast'))
    base = max([k for k in ['phn_g', 'cnn_trans', 'cnn_lstm', 'cnn_rr', 'cnn'] if k in cur], key=lambda k: cur[k]['f1'][-1])
    gap = 100 * (cur['phn_t']['f1'][-1] - cur[base]['f1'][-1]); V('gain', 'curve', f'{gap:.1f}'); V('gain', 'curvebase', LABEL[base])
    gcur = [dict(type='ygap', **{'from': LABEL['phn_t']}, to=LABEL[base], at=cur['phn_t']['ep_f1'][-1], pos='right', text=f'+{gap:.1f} pts')]
    write('fig_ds2_f1_curve', dict(name='fig_ds2_f1_curve', layout='pair', xlabel='Epoch', ylabel='DS2S macro {\\itF}_1', series=[x for x in ser_f if x.get('kind') != 'band'], legend='southeast', ylim=[0.2, 0.9], xlim=[2, 70], xticks=[10, 20, 30, 40, 50, 60], gains=gcur))

# ------------------------------------------------------------------ noise
rb = os.path.join(RES, 'robust_v3.json')
if os.path.exists(rb):
    R = json.load(open(rb))
    SN = [24, 18, 12, 6, 0, -6]
    for nz in ['em', 'ma', 'bw']:
        ser = []
        for k in ['phn_t', 'phn_g', 'cnn_trans', 'cnn_lstm', 'cnn_rr']:
            if k not in R or k not in S: continue
            pts = [(s, R[k][f'{nz}_{s}']['nsv'][0], R[k][f'{nz}_{s}']['nsv'][1]) for s in SN if f'{nz}_{s}' in R[k]] + [(30, S[k]['DS2S']['nsv'][0], S[k]['DS2S']['nsv'][1])]
            pts.sort()
            ser.append(dict(label=LABEL[k], kind='errorbar', x=[p[0] for p in pts], y=[p[1] for p in pts], err=[p[2] for p in pts], **style(k)))
            for s in SN:
                q = R[k].get(f'{nz}_{s}')
                if q is None: continue
                tag = {24: 'p24', 18: 'p18', 12: 'p12', 6: 'p6', 0: 'z0', -6: 'm6'}[s]
                V(f'nz_{k}', f'{nz}{tag}', pc(q['nsv'][0]) + '\\%'); V(f'nz_{k}', f'{nz}{tag}SD', pc(q['nsv'][1]))
                V(f'nz_{k}', f'{nz}{tag}_Sse', pc(q['se'][0][1]) + '\\%'); V(f'nz_{k}', f'{nz}{tag}_Vse', pc(q['se'][0][2]) + '\\%')
                V(f'nz_{k}', f'{nz}{tag}_Sf1', pc(q['f1'][0][1]) + '\\%'); V(f'nz_{k}', f'{nz}{tag}_Nse', pc(q['se'][0][0]) + '\\%')
                V(f'nz_{k}', f'{nz}{tag}_drop', f'{100 * (S[k]["DS2S"]["nsv"][0] - q["nsv"][0]):.1f}')
        gz = 100 * (R['phn_t'][f'{nz}_0']['nsv'][0] - R['cnn_trans'][f'{nz}_0']['nsv'][0]); V('gain', f'{nz}0', f'{gz:.1f}')
        gn = [dict(type='ygap', **{'from': LABEL['phn_t']}, to=LABEL['cnn_trans'], at=0, pos='left', text=f'+{gz:.1f}')]
        write(f'fig_noise_{nz}', dict(name=f'fig_noise_{nz}', layout='trio', xlabel='SNR (dB)', ylabel='DS2S macro {\\itF}_1 (N, S, V)',
              xticks=[-6, 0, 6, 12, 18, 24, 30], xticklabels=['-6', '0', '6', '12', '18', '24', 'clean'], xlim=[-8, 32], series=ser, legend='auto', gains=gn))
    L = [r'\begin{table}[!htb]\centering\caption{Sensitivity and $F_1$ under electrode motion noise (\%).}\label{tab:noise}',
         r'\footnotesize\setlength{\tabcolsep}{3.2pt}\begin{tabular}{l r ccc c c}\toprule',
         r'Model & SNR (dB) & N Se & S Se & V Se & S $F_1$ & N,S,V $F_1$\\\midrule']
    SHN = {'cnn_lstm': 'CNN-LSTM', 'cnn_trans': 'CNN-Transf.', 'phn_g': 'PHN-G', 'phn_t': 'PHN-T'}
    for k in ['cnn_lstm', 'cnn_trans', 'phn_g', 'phn_t']:
        if k not in R: continue
        rows = [('clean', S[k]['DS2S'])] + [(f'{s} dB', R[k][f'em_{s}']) for s in [12, 6, 0, -6] if f'em_{s}' in R[k]]
        for i, (lab, q) in enumerate(rows):
            nm_ = SHN[k] if i == 0 else ''
            lab = lab.replace(' dB', '').replace('-', '$-$')
            L.append(f'{nm_} & {lab} & {pm(q["se"][0][0], q["se"][1][0])} & {pm(q["se"][0][1], q["se"][1][1])} & {pm(q["se"][0][2], q["se"][1][2])} & '
                     f'{pm(q["f1"][0][1], q["f1"][1][1])} & {pm(*q["nsv"])}\\\\')
        L.append('\\midrule' if k != 'phn_t' else '')
    L += [r'\bottomrule\end{tabular}\end{table}']
    tab('tab_noise', L)
    A = R.get('attention_gate', {})
    if 'phn_t' in A and 'profile' in A['phn_t']:
        pr = A['phn_t']['profile']; names = ['N', 'S', 'V', 'F']
        cols = [[0.35, 0.35, 0.35], PAL['phn_t'], PAL['phn_g'], PAL['cnn_trans']]
        ser = [dict(label=f'{c} beats', x=list(range(16)), y=pr[c], color=cols[i], marker=mk, line=ls, proposed=(c == 'S'))
               for i, (c, mk, ls) in enumerate(zip(names, ['o', 's', 'd', '^'], ['-', '--', '-.', ':']))]
        write('fig_attention_profile', dict(name='fig_attention_profile', layout='col', xlabel='Relative position {\\it\\delta} = {\\iti} - {\\itj} (beats)',
              ylabel='Mean cross attention weight', xticks=[0, 3, 6, 9, 12, 15], xlim=[-0.5, 15.5], series=ser))
        for c in names: V('att', c + '0', f'{pr[c][0]:.2f}')
        gm, gs = A['phn_t']['gate_mean'], A['phn_t']['gate_std']
        write('fig_gate', dict(name='fig_gate', layout='col', xlabel='True beat class (AAMI)', ylabel='Mean gate {\\itg} (morphology weight)',
              xticks=[1, 2, 3, 4], xticklabels=names, xlim=[0.4, 4.6], ylim=[0, 1],
              series=[dict(kind='bar', x=[1, 2, 3, 4], y=gm, color=PAL['phn_t']),
                      dict(kind='errorbar', x=[1, 2, 3, 4], y=gm, err=gs, color=[0, 0, 0], marker='none', line='none')]))
        for i, c in enumerate(names): V('gate', c, f'{gm[i]:.2f}')
        if 'cnn_trans_gate' in A:
            for i, c in enumerate(names): V('gateC', c, f'{A["cnn_trans_gate"]["gate_mean"][i]:.2f}')

# ------------------------------------------------------------------ latency (both machines)
LT = {}
for f in sorted(glob.glob(os.path.join(RES, 'latency_v3_*.json'))):
    LT[os.path.basename(f)[11:-5]] = json.load(open(f))
if LT:
    hosts = list(LT)
    for h in hosts:
        mch = LT[h]['_machine']; tag = 'x' if 'x86' in mch['machine'] else 'a'
        M.append('\\newcommand{\\Host%sname}{%s}' % (tag.upper(), (mch.get('Model name') or mch['machine']).replace('_', '\\_').replace('(R)', '').replace('  ', ' ')))
        M.append('\\newcommand{\\Host%splat}{%s}' % (tag.upper(), mch['platform'].replace('_', '\\_')))
        for k in MAIN + ['phn_t_nogate', 'cnn_trans_gate']:
            if k in LT[h]:
                o = LT[h][k]; V(f'lat{tag}', k, f'{o["lat_ms_mean"]:.2f}'); V(f'lat{tag}', k + 'p95', f'{o["lat_ms_p95"]:.2f}')
        if 'lat_ms_mean' in LT[h].get('phn_t', {}).get('int8', {}):
            q = LT[h]['phn_t']['int8']; V(f'lat{tag}', 'int8', f'{q["lat_ms_mean"]:.2f}'); V(f'lat{tag}', 'int8agree', pc(q['agree_first600']) + '\\%')
            if 'DS2S_cm' in q:
                a, b = metrics(q['DS2S_cm']), metrics(LT[h]['phn_t']['fp32_DS2S_cm'])
                V(f'lat{tag}', 'int8nsv', pc(a['nsv']) + '\\%'); V(f'lat{tag}', 'fp32nsv', pc(b['nsv']) + '\\%')
        sg = LT[h].get('_signal_side')
        if sg:
            for kk in ['preprocess', 'refine', 'rr', 'full_beat_pipeline']: V(f'sig{tag}', kk, f'{sg[kk + "_ms_per_beat"]:.3f}')
    h0 = [h for h in hosts if 'x86' in LT[h]['_machine']['machine']]
    h0 = h0[0] if h0 else hosts[0]
    L0 = LT[h0]
    err = max(v['stream_max_abs_err'] for k, v in L0.items() if not k.startswith('_'))
    e = f'{err:.1e}'.split('e'); M.append('\\newcommand{\\StreamErr}{$%s\\times10^{%d}$}' % (e[0], int(e[1])))
    dd = L0['_decision_delay_DS2S']
    for k in ['median_s', 'p95_s', 'p99_s', 'max_s']: V('delay', k, f'{dd[k]:.2f}')
    V('delay', 'frac_next', pc(dd['frac_next_R_dominates']) + '\\%'); V('delay', 'n_long', dd['n_delta_above_3s'])
    T = [r'\begin{table}[!htb]\centering\caption{Complexity, latency per beat (ms) and DS2S macro $F_1$ (\%).}\label{tab:lat}',
         r'\setlength{\tabcolsep}{2.2pt}\resizebox{\columnwidth}{!}{\begin{tabular}{lrr rr rr r}\toprule',
         r'& & & \multicolumn{2}{c}{x86 core} & \multicolumn{2}{c}{ARM core (M3 Pro)} & \\\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
         r'Model & Params & MFLOPs & mean & p95 & mean & p95 & $F_1$\\\midrule']
    hx = [h for h in hosts if 'x86' in LT[h]['_machine']['machine']]; ha = [h for h in hosts if 'x86' not in LT[h]['_machine']['machine']]
    for k in ['cnn', 'cnn_rr', 'cnn_lstm', 'cnn_trans', 'phn_t_nogate', 'cnn_trans_gate', 'phn_g', 'phn_t']:
        if k not in L0 or k not in S: continue
        o = L0[k]
        cx = f'{LT[hx[0]][k]["lat_ms_mean"]:.2f} & {LT[hx[0]][k]["lat_ms_p95"]:.2f}' if hx and k in LT[hx[0]] else 'n.m. & n.m.'
        ca = f'{LT[ha[0]][k]["lat_ms_mean"]:.2f} & {LT[ha[0]][k]["lat_ms_p95"]:.2f}' if ha and k in LT[ha[0]] else 'n.m. & n.m.'
        T.append(f'{SH[k].replace(" (proposed, D)", " (proposed)")} & {o["params"]/1e3:.1f}k & {o["flops_per_beat"]/1e6:.2f} & {cx} & {ca} & {pc(S[k]["DS2S"]["nsv"][0])}\\\\')
        V('cx', k + '_flops', f'{o["flops_per_beat"]/1e6:.2f}'); V('cx', k + '_params', f'{o["params"]/1e3:.1f}k'); V('cx', k + '_kb', f'{o["size_kb_fp32"]:.0f}')
    if 'int8' in L0.get('phn_t', {}):
        cx = f'{LT[hx[0]]["phn_t"]["int8"]["lat_ms_mean"]:.2f} & {LT[hx[0]]["phn_t"]["int8"]["lat_ms_p95"]:.2f}' if hx else 'n.m. & n.m.'
        ca = f'{LT[ha[0]]["phn_t"]["int8"]["lat_ms_mean"]:.2f} & {LT[ha[0]]["phn_t"]["int8"]["lat_ms_p95"]:.2f}' if ha and 'lat_ms_mean' in LT[ha[0]].get('phn_t', {}).get('int8', {}) else 'n.m. & n.m.'
        T.append(f'PHN-T, INT8 linear layers & & & {cx} & {ca} & \\\\')
    T += [r'\bottomrule\multicolumn{8}{l}{\footnotesize p95: 95th percentile; n.m.: not measured; INT8: 8 bit integer.}\end{tabular}}\end{table}']
    tab('tab_lat', T)
    ser = []
    for k in ['phn_t', 'phn_g', 'cnn_trans', 'cnn_lstm', 'cnn_rr', 'cnn']:
        if k in L0 and k in S:
            ser.append(dict(label=LABEL[k], kind='errorbar', x=[L0[k]['lat_ms_mean']], y=[S[k]['DS2S']['nsv'][0]], err=[S[k]['DS2S']['nsv'][1]],
                            color=PAL[k], marker=MK[k], line='none', proposed=k in ('phn_t', 'phn_g')))
    gl = 100 * (S['phn_t']['DS2S']['nsv'][0] - S['cnn_trans']['DS2S']['nsv'][0]); dl = L0['phn_t']['lat_ms_mean'] - L0['cnn_trans']['lat_ms_mean']
    V('gain', 'lat', f'{gl:.1f}'); V('gain', 'latms', f'{dl:.2f}')
    glat = [dict(type='callout', point=[L0['phn_t']['lat_ms_mean'], S['phn_t']['DS2S']['nsv'][0]], text_at=[0.62, 0.70],
                 text=f'+{gl:.1f} pts over CNN-Transformer', color=PAL['phn_t']),
            dict(type='ellipse', center=[0.68, 0.836], radii=[0.33, 0.05], color=[0.35, 0.35, 0.35], text='best N,S,V {\\itF}_1')]
    write('fig_acc_latency', dict(name='fig_acc_latency', layout='col', xlabel='Streaming latency per beat (ms, one x86 core)',
          ylabel='DS2S macro {\\itF}_1 (N, S, V)', series=ser, xscale='log', xlim=[0.2, 1.5], ylim=[0.56, 0.9], lock_ylim=True, legend='southeast',
          xticks=[0.2, 0.3, 0.5, 0.7, 1.0, 1.5], xticklabels=['0.2', '0.3', '0.5', '0.7', '1.0', '1.5'], gains=glat))
# ------------------------------------------------------------------ literature table (conventional protocol)
if os.path.exists(os.path.join(RES, 'conv_v1.json')):
    g = 'conv_phn_t'
    L = [r'\begin{table}[!htb]\centering',
         r'\caption{Published interpatient results on DS1$\rightarrow$DS2 and PHN-T (\%).}',
         r'\label{tab:lit}', r'\setlength{\tabcolsep}{2.0pt}\resizebox{\columnwidth}{!}{\begin{tabular}{lccccccc}\toprule',
         r'Method & S Se & S +P & S $F_1$ & V Se & V +P & V $F_1$ & Acc\\\midrule',
         r'de Chazal \emph{et al.}~\cite{dechazal2004} & 75.9 & 38.5 & n.r. & 77.7 & 81.9 & n.r. & n.r. \\',
         r"Llamedo \& Mart\'inez~\cite{llamedo2011} & 77 & 39 & n.r. & 81 & 87 & n.r. & 93 \\",
         r'Niu \emph{et al.}~\cite{niu2020} & n.r. & n.r. & 76.6 & n.r. & n.r. & 89.7 & 96.4 \\\midrule',
         r'PHN-T (proposed, DS1$\rightarrow$DS2) & \V{%s}{S_seN} & \V{%s}{S_ppvN} & \V{%s}{S_f1N} & \V{%s}{V_seN} & \V{%s}{V_ppvN} & \V{%s}{V_f1N} & \V{%s}{accN} \\' % ((g,) * 7),
         r'\bottomrule\end{tabular}}\end{table}']
    tab('tab_lit', L)
# ------------------------------------------------------------------ generated sentences
cvv = S.get('cv', {})
if 'cv_selected' in S and 'L16_K10' in cvv:
    sel = S['cv_selected']; a_, b_ = cvv[sel]['mean'], cvv['L16_K10']['mean']
    if sel == 'L16_K10':
        txt = (f'This is the a priori setting, which scores {pc(b_)}\\% on the held out folds; the other settings score between '
               f"{pc(min(v['mean'] for k, v in cvv.items() if v['n'] == 3))}\\% and {pc(max(v['mean'] for k, v in cvv.items() if v['n'] == 3 and k != sel))}\\%.")
    else:
        txt = (f'It scores {pc(a_)}\\% on the held out folds against {pc(b_)}\\% for the a priori setting $L{{=}}16$, $K{{=}}10$, a difference of '
               f'{float(pc(a_)) - float(pc(b_)):.1f} points from one seed per fold.')
    M.append('\\newcommand{\\CVsentence}{%s}' % txt)
else:
    M.append('\\newcommand{\\CVsentence}{[VALUE NEEDED: cross validation incomplete]}')
ha_ = [h for h in LT if 'x86' not in LT[h]['_machine']['machine']] if LT else []
if ha_ and 'phn_t' in LT[ha_[0]]:
    o = LT[ha_[0]]['phn_t']
    M.append('\\newcommand{\\LatARMsentence}{ and %.2f\\,ms on the ARM core (95th percentile %.2f\\,ms).}' % (o['lat_ms_mean'], o['lat_ms_p95']))
else:
    M.append('\\newcommand{\\LatARMsentence}{. [VALUE NEEDED: ARM (M3 Pro) latency not measured, the laptop was offline].}')
if not LT:
    M.append('\\providecommand{\\HostXname}{[VALUE NEEDED]}\\providecommand{\\HostXplat}{[VALUE NEEDED]}\\providecommand{\\StreamErr}{[VALUE NEEDED]}')
audit = os.path.join(RES, 'audit_tests.json')
if os.path.exists(audit): M.append('\\newcommand{\\AuditN}{%d}' % json.load(open(audit))['total'])
from prep import cv_folds
d = np.load(os.path.join(CACHE, 'DS1S.npz')); nm = [str(x) for x in d['record_names']]
M.append('\\newcommand{\\CVfolds}{%s}' % '; '.join('fold %d: %s' % (i + 1, ', '.join(f)) for i, f in enumerate(cv_folds(nm, d, 3))))
# ------------------------------------------------------------------ version_12: frozen RR reference
fz = os.path.join(RES, 'frozen_v12.json')
if os.path.exists(fz):
    Z = json.load(open(fz))
    for g in ['phn_t', 'frz']:
        D, X = Z[g]['DS2S'], Z[g]['SVDB']
        V('frz', g + '_nsv', pc(D['nsv'][0]) + '\\%'); V('frz', g + '_macro', pc(D['macro'][0]) + '\\%')
        V('frz', g + '_S_f1', pc(D['f1'][0][1]) + '\\%'); V('frz', g + '_S_se', pc(D['se'][0][1]) + '\\%')
        V('frz', g + '_svdb_nsv', pc(X['nsv'][0]) + '\\%'); V('frz', g + '_svdb_S_se', pc(X['se'][0][1]) + '\\%')
        V('frz', g + '_svdb_S_ppv', pc(X['ppv'][0][1]) + '\\%'); V('frz', g + '_svdb_S_f1', pc(X['f1'][0][1]) + '\\%')
        for nm in ['DS2S', 'SVDB']:
            for q in ['isolated', 'run']: V('frz', f'{g}_{nm}_{q}', pc(Z[g]['sctx_' + nm][q][0]) + '\\%')
    for k, v in Z['diff'].items():
        d_ = Z['frz'][k.split('_')[0]]; b_ = Z['phn_t'][k.split('_')[0]]
        if k.endswith('nsv'): dm = d_['nsv'][0] - b_['nsv'][0]
        else:
            c_, q_ = k.split('_')[1:]; dm = d_[q_][0][CL.index(c_)] - b_[q_][0][CL.index(c_)]
        V('frz', 'd_' + k, f'{100 * dm:+.1f}'); V('frz', 'dci_' + k, f'[{100 * v["ci"][0]:+.1f}, {100 * v["ci"][1]:+.1f}]')
hdr = ['% numbers.tex -- generated by code/tables_v3.py; do not edit by hand', '\\makeatletter',
       '\\providecommand{\\V}[2]{\\@ifundefined{v@#1@#2}{\\textbf{??}}{\\csname v@#1@#2\\endcsname}}', '\\makeatother']
open(os.path.join(PAPER, 'numbers.tex'), 'w').write('\n'.join(hdr + M) + '\n')
print('numbers.tex:', len(M), 'macros; tables:', sorted(os.listdir(os.path.join(PAPER, 'tables'))))
