"""Evaluate CovComp-DOA vs implemented baselines; generate all paper figures and results.json.
Baselines implemented here: Sample-MUSIC, Diagonal-Loading MUSIC, Ledoit-Wolf-style Shrinkage MUSIC,
Forward-Backward MUSIC, ESPRIT (LS), Grid-OMP sparse DOA. Ablations toggle CovComp components.
"""
import os, json, time, itertools
import numpy as np, torch
torch.set_num_threads(1)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from model import CovCompNet, music_spectrum, pick_peaks, steering_matrix
from data import make_dataset, gen_sample, M, K

GRID = np.arange(-60, 60.01, 0.5)
FIG = 'figs'; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'figure.dpi': 150})

def rmse_match(true, est):
    C = np.abs(true[:, None] - est[None, :]); r, c = linear_sum_assignment(C)
    return float(np.sqrt(np.mean(C[r, c] ** 2))), float(np.max(C[r, c]))

def esprit(R):
    w, V = np.linalg.eigh(R); Us = V[:, -K:]
    U1, U2 = Us[:-1], Us[1:]
    Phi, *_ = np.linalg.lstsq(U1, U2, rcond=None)
    ev = np.linalg.eigvals(Phi)
    return np.sort(np.rad2deg(np.arcsin(np.clip(-np.angle(ev) / np.pi, -1, 1))))

def omp_doa(R):
    A = steering_matrix(GRID, M); best = []
    r = np.diag(R).copy(); sel = []
    Rd = R.copy()
    # greedy on covariance fitting (vectorized upper triangle)
    idxs = []
    resid = Rd.copy()
    for _ in range(K):
        scores = np.array([np.abs(a.conj() @ resid @ a) for a in A.T])
        i = int(np.argmax(scores)); idxs.append(i)
        selA = A[:, idxs]
        P, *_ = np.linalg.lstsq(selA, Rd, rcond=None)
        resid = Rd - selA @ P
    return np.sort(GRID[idxs])

def fb_average(R):
    J = np.fliplr(np.eye(M)); return 0.5 * (R + J @ R.conj() @ J)

def baseline_cov(R, name):
    if name == 'Sample': return R
    if name == 'DiagLoad': return R + 0.1 * np.trace(R).real / M * np.eye(M)
    if name == 'Shrinkage':
        mu = np.trace(R).real / M; return 0.75 * R + 0.25 * mu * np.eye(M)
    if name == 'FB': return fb_average(R)
    raise ValueError(name)

def load_net():
    net = CovCompNet(); net.load_state_dict(torch.load('results/covcomp.pt')); net.eval(); return net

def covcomp_cov(net, R, ablate=None):
    x = torch.tensor(R[None], dtype=torch.complex64)
    if ablate == 'noMLP':
        pass
    with torch.no_grad():
        if ablate == 'shrinkOnly':
            tr = np.trace(R).real / M; return 0.8 * R + 0.2 * tr * np.eye(M)
        if ablate == 'noDamp':
            # run net but gamma forced via copy
            import copy; n2 = copy.deepcopy(net)
            with torch.no_grad():
                for p in n2.log_gamma: p.fill_(-8.0)
            out = n2(torch.tensor(R.real[None], dtype=torch.float32), torch.tensor(R.imag[None], dtype=torch.float32))
        else:
            out = net(torch.tensor(R.real[None], dtype=torch.float32), torch.tensor(R.imag[None], dtype=torch.float32))
    return out[0].numpy()

def eval_set(net, suite, n=120, T=16, snr_db=10.0, seed=777):
    Rs, _, Ang = make_dataset(n, suite, seed, T=T, snr_db=snr_db)
    methods = ['Sample', 'DiagLoad', 'Shrinkage', 'FB', 'ESPRIT', 'OMP', 'CovComp']
    res = {m: [] for m in methods}; res_max = {m: [] for m in methods}; fail = {m: 0 for m in methods}
    spectra_example = None
    for i in range(n):
        R = Rs[i].astype(np.complex128); true = Ang[i]
        covs = {}
        for m in ['Sample', 'DiagLoad', 'Shrinkage', 'FB']: covs[m] = baseline_cov(R, m)
        covs['CovComp'] = covcomp_cov(net, Rs[i]).astype(np.complex128)
        for m in methods:
            try:
                if m == 'ESPRIT': est = esprit(covs.get(m, R))
                elif m == 'OMP': est = omp_doa(R)
                else: est = pick_peaks(music_spectrum(covs[m], K, GRID), GRID, K)
                r, mx = rmse_match(true, est); res[m].append(r); res_max[m].append(mx)
                if mx > 5: fail[m] += 1
            except Exception:
                fail[m] += 1
        if i == 0:
            spectra_example = {m: music_spectrum(covs[m], K, GRID) for m in ['Sample', 'Shrinkage', 'CovComp']}
            spectra_example['true'] = true
    out = {m: {'rmse': float(np.mean(res[m])) if res[m] else float('nan'),
               'median': float(np.median(res[m])) if res[m] else float('nan'),
               'fail_rate': fail[m] / n} for m in methods}
    return out, spectra_example

def main():
    net = load_net(); results = {}; t0 = time.time()
    # main table per suite
    for suite in ['A', 'B', 'C']:
        r, spec = eval_set(net, suite)
        results[f'suite_{suite}'] = r
        plt.figure(figsize=(3.2, 2.2))
        for m, ls in [('Sample', '--'), ('Shrinkage', ':'), ('CovComp', '-')]:
            plt.plot(GRID, 10 * np.log10(spec[m] + 1e-9), ls, label=m)
        for a in spec['true']: plt.axvline(a, color='k', alpha=0.3)
        plt.xlabel('Angle (deg)'); plt.ylabel('MUSIC spectrum (dB)'); plt.legend(fontsize=6); plt.tight_layout()
        plt.savefig(f'{FIG}/fig_spectrum_{suite}.png'); plt.close()
        print(suite, {k: round(v['rmse'], 2) for k, v in r.items()}, flush=True)
    # SNR sweep (suite A)
    snrs = [-5, 0, 5, 10, 15, 20]; sweep = {}
    for snr in snrs:
        r, _ = eval_set(net, 'A', n=60, snr_db=float(snr), seed=555)
        sweep[str(snr)] = r
    results['snr_sweep_A'] = sweep
    for suite_mark, key in [('A', 'snr')]:
        pass
    plt.figure(figsize=(3.2, 2.2))
    for m in ['Sample', 'Shrinkage', 'ESPRIT', 'CovComp']:
        plt.plot(snrs, [sweep[str(s)][m]['rmse'] for s in snrs], 'o-', label=m)
    plt.xlabel('SNR (dB)'); plt.ylabel('DOA RMSE (deg)'); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig(f'{FIG}/fig_rmse_snr.png'); plt.close()
    # snapshot sweep
    Ts = [4, 8, 16, 32, 64]; tsweep = {}
    for T in Ts:
        r, _ = eval_set(net, 'A', n=60, T=T, seed=444); tsweep[str(T)] = r
    results['snapshot_sweep_A'] = tsweep
    plt.figure(figsize=(3.2, 2.2))
    for m in ['Sample', 'Shrinkage', 'FB', 'CovComp']:
        plt.plot(Ts, [tsweep[str(t)][m]['rmse'] for t in Ts], 'o-', label=m)
    plt.xlabel('Snapshots T'); plt.ylabel('DOA RMSE (deg)'); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig(f'{FIG}/fig_rmse_snapshots.png'); plt.close()
    # coherent + calibration sweeps reuse suite B/C at varying SNR (2 more curves)
    for suite in ['B', 'C']:
        sw = {}
        for snr in snrs:
            r, _ = eval_set(net, suite, n=60, snr_db=float(snr), seed=333); sw[str(snr)] = r
        results[f'snr_sweep_{suite}'] = sw
        plt.figure(figsize=(3.2, 2.2))
        for m in ['Sample', 'Shrinkage', 'CovComp']:
            plt.plot(snrs, [sw[str(s)][m]['rmse'] for s in snrs], 'o-', label=m)
        plt.xlabel('SNR (dB)'); plt.ylabel('DOA RMSE (deg)'); plt.legend(fontsize=6); plt.tight_layout()
        plt.savefig(f'{FIG}/fig_rmse_snr_{suite}.png'); plt.close()
    # ablation (suite A+B mixed quick): variants via cov post-processing
    abl = {}
    for suite in ['A', 'B']:
        Rs, _, Ang = make_dataset(80, suite, 999)
        for variant in ['full', 'shrinkOnly', 'noDamp']:
            errs = []
            for i in range(80):
                Rc = covcomp_cov(net, Rs[i], ablate=None if variant == 'full' else variant).astype(np.complex128)
                est = pick_peaks(music_spectrum(Rc, K, GRID), GRID, K)
                errs.append(rmse_match(Ang[i], est)[0])
            abl[f'{suite}_{variant}'] = float(np.mean(errs))
    results['ablation'] = abl
    plt.figure(figsize=(3.2, 2.2))
    labels = ['full', 'shrinkOnly', 'noDamp']
    x = np.arange(3)
    plt.bar(x - 0.2, [abl[f'A_{l}'] for l in labels], 0.4, label='Suite A')
    plt.bar(x + 0.2, [abl[f'B_{l}'] for l in labels], 0.4, label='Suite B')
    plt.xticks(x, ['Full', 'Shrink only', 'No damping']); plt.ylabel('RMSE (deg)'); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig(f'{FIG}/fig_ablation.png'); plt.close()
    # covariance heatmaps + eigen + error hist + scatter + runtime (extra panels)
    rng = np.random.default_rng(0)
    Rs1, Rt1, Ang1 = make_dataset(1, 'B', 2024)
    Rc = covcomp_cov(net, Rs1[0])
    for name, Mat in [('sample', Rs1[0]), ('true', Rt1[0]), ('ours', Rc)]:
        plt.figure(figsize=(2.6, 2.2)); plt.imshow(np.abs(Mat), cmap='viridis')
        plt.colorbar(shrink=0.8); plt.title(f'|R| {name}'); plt.tight_layout()
        plt.savefig(f'{FIG}/fig_cov_{name}.png'); plt.close()
    plt.figure(figsize=(3.2, 2.2))
    for name, Mat in [('sample', Rs1[0]), ('true', Rt1[0]), ('ours', Rc)]:
        plt.plot(np.sort(np.linalg.eigvalsh(np.array(Mat)))[::-1], 'o-', label=name)
    plt.xlabel('Eigenvalue index'); plt.ylabel('Eigenvalue'); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig(f'{FIG}/fig_eigen.png'); plt.close()
    # error histogram + scatter from suite A eval
    Rs, _, Ang = make_dataset(120, 'A', 777)
    errs, trues, ests = [], [], []
    for i in range(120):
        Rc2 = covcomp_cov(net, Rs[i]).astype(np.complex128)
        est = pick_peaks(music_spectrum(Rc2, K, GRID), GRID, K)
        errs.extend(np.abs(np.sort(Ang[i]) - est)); trues.extend(np.sort(Ang[i])); ests.extend(est)
    plt.figure(figsize=(3.2, 2.2)); plt.hist(errs, bins=20); plt.xlabel('|DOA error| (deg)'); plt.ylabel('Count'); plt.tight_layout()
    plt.savefig(f'{FIG}/fig_err_hist.png'); plt.close()
    plt.figure(figsize=(3.2, 2.2)); plt.scatter(trues, ests, s=6); plt.plot([-50, 50], [-50, 50], 'r--')
    plt.xlabel('True DOA (deg)'); plt.ylabel('Estimated DOA (deg)'); plt.tight_layout()
    plt.savefig(f'{FIG}/fig_scatter.png'); plt.close()
    plt.figure(figsize=(3.2, 2.2))
    fails = [results[f'suite_{s}']['CovComp']['fail_rate'] for s in 'ABC']
    fails_s = [results[f'suite_{s}']['Sample']['fail_rate'] for s in 'ABC']
    x = np.arange(3); plt.bar(x - 0.2, fails_s, 0.4, label='Sample'); plt.bar(x + 0.2, fails, 0.4, label='CovComp')
    plt.xticks(x, ['A', 'B', 'C']); plt.ylabel('Failure rate (max err>5 deg)'); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig(f'{FIG}/fig_failure.png'); plt.close()
    # training curve
    hist = json.load(open('results/train_log.json'))
    plt.figure(figsize=(3.2, 2.2)); plt.plot(hist['history']['train'], label='train'); plt.plot(hist['history']['val'], label='val')
    plt.xlabel('Epoch'); plt.ylabel('Covariance MSE'); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig(f'{FIG}/fig_training.png'); plt.close()
    # runtime
    t1 = time.time()
    for i in range(50): covcomp_cov(net, Rs[i % len(Rs)])
    rt = (time.time() - t1) / 50 * 1000
    results['runtime_ms_per_cov'] = rt; results['eval_seconds'] = time.time() - t0
    results['train_log'] = hist
    json.dump(results, open('results/results.json', 'w'), indent=1)
    print('runtime ms', rt); print('saved results.json')

if __name__ == '__main__':
    main()
