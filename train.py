"""Train CovCompNet: minimize Frobenius reconstruction of true covariance (Algorithm 1, training loop)."""
import os, json, time
import numpy as np, torch
torch.set_num_threads(1)
from model import CovCompNet
from data import make_dataset

def to_t(R):
    return torch.tensor(R.real, dtype=torch.float32), torch.tensor(R.imag, dtype=torch.float32)

def main():
    seed = 42; torch.manual_seed(seed); np.random.seed(seed)
    suites = ['A', 'B', 'C']
    Xtr, Ytr, Xva, Yva = [], [], [], []
    for si, s in enumerate(suites):
        a, b, _ = make_dataset(500, s, seed + si); Xtr.append(a); Ytr.append(b)
        a, b, _ = make_dataset(150, s, seed + 100 + si); Xva.append(a); Yva.append(b)
    Xtr = np.concatenate(Xtr); Ytr = np.concatenate(Ytr)
    Xva = np.concatenate(Xva); Yva = np.concatenate(Yva)
    # Training target is the forward-backward averaged true covariance: FB averaging
    # decorrelates coherent sources, so the reconstruction objective matches the DOA task
    # (Algorithm 1, training loss). 
    def fb(Y):
        Mm = Y.shape[1]; J = np.fliplr(np.eye(Mm)).astype(Y.dtype)
        return 0.5 * (Y + J @ Y.conj() @ J)
    Ytr = fb(Ytr).astype(np.complex64); Yva = fb(Yva).astype(np.complex64)
    net = CovCompNet(); opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    hist = {'train': [], 'val': []}
    t0 = time.time()
    for ep in range(30):
        net.train(); perm = np.random.permutation(len(Xtr)); tot = 0.0
        for i in range(0, len(Xtr), 32):
            idx = perm[i:i + 32]
            xr, xi = to_t(Xtr[idx]); yr, yi = to_t(Ytr[idx])
            out = net(xr, xi)
            loss = ((out.real - yr) ** 2 + (out.imag - yi) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        sched.step()
        net.eval()
        with torch.no_grad():
            xr, xi = to_t(Xva); yr, yi = to_t(Yva)
            out = net(xr, xi)
            v = ((out.real - yr) ** 2 + (out.imag - yi) ** 2).mean().item()
        hist['train'].append(tot / len(Xtr)); hist['val'].append(v)
        print(f"epoch {ep+1} train {tot/len(Xtr):.5f} val {v:.5f}", flush=True)
    dt = time.time() - t0
    os.makedirs('results', exist_ok=True)
    torch.save(net.state_dict(), 'results/covcomp.pt')
    json.dump({'history': hist, 'train_seconds': dt, 'params': sum(p.numel() for p in net.parameters()),
               'seed': seed, 'train_n': int(len(Xtr)), 'val_n': int(len(Xva))},
              open('results/train_log.json', 'w'), indent=1)
    print(f"done {dt:.1f}s params={sum(p.numel() for p in net.parameters())}")

if __name__ == '__main__':
    main()
