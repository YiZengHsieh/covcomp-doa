"""CovComp-DOA: learned covariance completion for snapshot-deficient DOA estimation.
Unrolled layers: shrinkage -> eigenvalue soft-threshold (low-rank) -> off-diagonal damping.
Each layer's parameters are learned; an MLP predicts per-sample shrinkage from eigenvalue features.
Corresponds to Algorithm 1 in the paper.
"""
import torch
import torch.nn as nn

def steering_matrix(angles_deg, M):
    """ULA steering matrix (numpy-free, torch, complex via real ops handled outside)."""
    import numpy as np
    a = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    m = np.arange(M)
    A = np.exp(-1j * np.pi * np.outer(m, np.sin(a)))  # M x K
    return A

class CovCompNet(nn.Module):
    def __init__(self, M=12, layers=5, hidden=32):
        super().__init__()
        self.M = M; self.layers_n = layers
        # per-layer learnable scalars (Algorithm 1, steps 6-10)
        self.log_alpha = nn.Parameter(torch.full((layers,), -1.2))   # shrinkage weight
        self.log_tau = nn.Parameter(torch.full((layers,), -2.0))     # eigenvalue threshold
        self.log_gamma = nn.Parameter(torch.full((layers,), -3.5))   # off-diag damping for coherence (small init: damping is a correction, not the main path)
        # MLP predicting per-sample alpha offset from eigenvalue spread features (step 5)
        self.mlp = nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        for p in self.mlp.parameters():
            nn.init.normal_(p, std=0.05) if p.dim() > 1 else nn.init.zeros_(p)

    def forward(self, Rr, Ri):
        """Rr, Ri: (B,M,M) real/imag parts of sample covariance (normalized)."""
        B, M, _ = Rr.shape
        # eigenvalue features of Hermitian sample covariance (step 5)
        Rc = torch.complex(Rr, Ri)
        evals = torch.linalg.eigvalsh(Rc).real  # ascending
        feats = torch.stack([evals[:, -1], evals[:, 0], evals.mean(1),
                             evals[:, -1] - evals[:, -4]], dim=1)  # B x 4
        offset = 0.3 * torch.tanh(self.mlp(feats)).squeeze(-1)  # B
        X = Rc
        eye = torch.eye(M, dtype=torch.complex64).unsqueeze(0)
        J = torch.flip(eye, dims=[1])  # exchange matrix for forward-backward averaging
        for k in range(self.layers_n):
            # Step 6: forward-backward averaging (decorrelates coherent sources)
            X = 0.5 * (X + J @ X.conj() @ J)
            alpha = torch.sigmoid(self.log_alpha[k] + offset)  # B
            tau = torch.nn.functional.softplus(self.log_tau[k])
            gamma = torch.sigmoid(self.log_gamma[k])
            # Step 7: diagonal shrinkage toward scaled identity
            tr = torch.diagonal(X, dim1=1, dim2=2).real.mean(1)  # B
            a = alpha.view(B, 1, 1).to(torch.complex64)
            X = (1 - a) * X + a * tr.view(B, 1, 1).to(torch.complex64) * eye
            # Step 8: eigenvalue soft-thresholding (low-rank completion)
            ev, V = torch.linalg.eigh(X)
            ev_s = torch.relu(ev - tau)
            X = (V * ev_s.unsqueeze(1)) @ V.conj().transpose(1, 2)
            # Step 9: off-diagonal damping (decorrelates coherent sources, forward-backward-like)
            mask = 1.0 - torch.eye(M)
            damp = 1.0 - 0.5 * gamma * mask.unsqueeze(0)
            X = X * damp.to(torch.complex64)
            # Step 10: Hermitian symmetrization
            X = 0.5 * (X + X.conj().transpose(1, 2))
        return X

def music_spectrum(R, K, grid_deg):
    """MUSIC pseudo-spectrum from covariance R (numpy complex array)."""
    import numpy as np
    M = R.shape[0]
    w, V = np.linalg.eigh(R)
    En = V[:, :M - K]
    A = steering_matrix(grid_deg, M)  # M x G
    denom = np.sum(np.abs(En.conj().T @ A) ** 2, axis=0)
    spec = 1.0 / np.maximum(denom, 1e-12)
    return spec / spec.max()

def pick_peaks(spec, grid_deg, K):
    import numpy as np
    idx = []
    s = spec.copy()
    for _ in range(K):
        i = int(np.argmax(s)); idx.append(grid_deg[i])
        lo = max(0, i - 4); hi = min(len(s), i + 5); s[lo:hi] = 0
    return np.sort(np.array(idx))
