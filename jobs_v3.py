"""jobs_v3.py -- the version_3 experiment grid (subject disjoint protocol DS1S -> DS2S, 60 epochs,
last epoch model, no selection on test data).  Each job: (name, train.py arguments).
Order = priority.  Used by run_v3.py (local worker pool) and by the resumable sliced runner."""
EP = 60
S = ['--train', 'DS1S', '--test', 'DS2S']
J = []
# 1) main comparison, five seeds (A = cnn_trans, D = phn_t)
for s in range(5):
    for m in ['phn_t', 'cnn_trans', 'phn_t_nogate', 'cnn_trans_gate', 'cnn_lstm', 'phn_g', 'cnn_rr', 'cnn']:
        J.append((f'S_{m}_L16_s{s}', S + ['--model', m, '--seed', str(s), '--monitor', '5']))
# 2) patient wise 3 fold CV inside DS1S: context length L and local RR reference K (one seed)
for f in range(3):
    for L in [4, 8, 16, 32]:
        J.append((f'CV_phn_t_L{L}_K10_f{f}', ['--train', 'DS1S', '--fold', str(f), '--model', 'phn_t', '--L', str(L), '--monitor', '0']))
    for K in [5, 15, 20]:
        J.append((f'CV_phn_t_L16_K{K}_f{f}', ['--train', 'DS1S', '--fold', str(f), '--model', 'phn_t', '--cache', f'./cache_K{K}', '--monitor', '0']))
# 3) context length sweep on the test protocol, five seeds
for s in range(5):
    for L in [4, 8, 32]:
        J.append((f'S_phn_t_L{L}_s{s}', S + ['--model', 'phn_t', '--L', str(L), '--seed', str(s), '--monitor', '0']))
    J.append((f'S_abl_noctx_L1_s{s}', S + ['--model', 'abl_noctx', '--seed', str(s), '--monitor', '0']))
# 4) remaining ablations, five seeds
for s in range(5):
    J.append((f'S_abl_norr_L16_s{s}', S + ['--model', 'abl_norr', '--seed', str(s), '--monitor', '0']))
    J.append((f'S_phn_t_raw_L16_s{s}', S + ['--model', 'phn_t', '--rr', 'raw', '--seed', str(s), '--monitor', '0']))
    J.append((f'S_phn_t_ce_L16_s{s}', S + ['--model', 'phn_t', '--loss', 'ce', '--seed', str(s), '--monitor', '0']))
JOBS = [(n, a + ['--epochs', str(EP), '--tag', n]) for n, a in J]
