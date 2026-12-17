"""Extra experiment: RMSE vs source separation (3 equally spaced sources, Suite A model)."""
import json, numpy as np, torch
torch.set_num_threads(1)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from model import music_spectrum, pick_peaks, steering_matrix
from eval import load_net, covcomp_cov, baseline_cov, rmse_match, GRID
from data import M, K

def trial(rng, sep, T=16, snr_db=10.0):
    angs = np.array([-sep, 0.0, sep]) + rng.uniform(-5, 5)
    A = steering_matrix(angs, M)
    S = (rng.standard_normal((K, T)) + 1j * rng.standard_normal((K, T))) / np.sqrt(2)
    X = A @ S
    npow = np.mean(np.abs(X) ** 2) / (10 ** (snr_db / 10))
    X = X + np.sqrt(npow / 2) * (rng.standard_normal((M, T)) + 1j * rng.standard_normal((M, T)))
    return (X @ X.conj().T / T).astype(np.complex64), angs

def main():
    net = load_net(); out = {}
    for sep in [4, 6, 8, 12, 20]:
        rng = np.random.default_rng(2025)
        errs = {'Sample': [], 'FB': [], 'CovComp': []}
        for _ in range(60):
            R, angs = trial(rng, sep)
            for m in errs:
                Rc = covcomp_cov(net, R).astype(np.complex128) if m == 'CovComp' else baseline_cov(R.astype(np.complex128), m)
                est = pick_peaks(music_spectrum(Rc, K, GRID), GRID, K)
                errs[m].append(rmse_match(angs, est)[0])
        out[str(sep)] = {m: float(np.mean(v)) for m, v in errs.items()}
        print(sep, out[str(sep)], flush=True)
    json.dump(out, open('results/sep_sweep.json', 'w'), indent=1)
    plt.figure(figsize=(3.2, 2.2))
    for m in ['Sample', 'FB', 'CovComp']:
        plt.plot([4, 6, 8, 12, 20], [out[str(s)][m] for s in [4, 6, 8, 12, 20]], 'o-', label=m)
    plt.xlabel('Source separation (deg)'); plt.ylabel('DOA RMSE (deg)'); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig('figs/fig_sep_sweep.png'); plt.close()

if __name__ == '__main__':
    main()
