"""Synthetic array benchmark suites (standard ULA model used in TSP DOA literature).
Suite A: uncorrelated sources. Suite B: coherent sources (rho=0.9). Suite C: gain/phase calibration errors.
All generated deterministically with a fixed seed; this is a small-scale CPU validation benchmark.
"""
import numpy as np
from model import steering_matrix

M = 12; K = 3

def gen_sample(rng, suite, T=16, snr_db=10.0):
    while True:
        angs = np.sort(rng.uniform(-50, 50, K))
        if np.min(np.diff(angs)) >= 6: break
    A = steering_matrix(angs, M)
    if suite == 'C':  # calibration errors: gain 0.9-1.1, phase +-8 deg
        g = rng.uniform(0.9, 1.1, M) * np.exp(1j * np.deg2rad(rng.uniform(-8, 8, M)))
        A = A * g[:, None]
    powers = rng.uniform(0.7, 1.3, K)
    if suite == 'B':
        # coherent: sources 0,1 fully correlated via common waveform
        t = np.arange(T)
        common = (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)
        third = (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)
        S = np.stack([common * np.sqrt(powers[0]), 0.95 * common * np.sqrt(powers[1]),
                      third * np.sqrt(powers[2])])
    else:
        S = (rng.standard_normal((K, T)) + 1j * rng.standard_normal((K, T))) / np.sqrt(2) * np.sqrt(powers)[:, None]
    X = A @ S
    sig_p = np.mean(np.abs(X) ** 2)
    noise_p = sig_p / (10 ** (snr_db / 10))
    N = np.sqrt(noise_p / 2) * (rng.standard_normal((M, T)) + 1j * rng.standard_normal((M, T)))
    X = X + N
    R_sample = X @ X.conj().T / T
    # true covariance (uncalibrated steering for evaluation target uses nominal A)
    A0 = steering_matrix(angs, M)
    if suite == 'B':
        Rs = np.diag(powers); Rs[0, 1] = Rs[1, 0] = 0.9 * np.sqrt(powers[0] * powers[1])
        R_true = A0 @ Rs @ A0.conj().T + noise_p * np.eye(M)
    else:
        R_true = A0 @ np.diag(powers) @ A0.conj().T + noise_p * np.eye(M)
    scale = np.trace(R_sample).real / M
    return (R_sample / scale).astype(np.complex64), (R_true / scale).astype(np.complex64), angs

def make_dataset(n, suite, seed, T=16, snr_db=10.0):
    rng = np.random.default_rng(seed)
    Rs, Rt, Ang = [], [], []
    for _ in range(n):
        a, b, c = gen_sample(rng, suite, T=T, snr_db=snr_db)
        Rs.append(a); Rt.append(b); Ang.append(c)
    return np.stack(Rs), np.stack(Rt), np.stack(Ang)
