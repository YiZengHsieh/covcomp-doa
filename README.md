# CovComp-DOA

Learned covariance completion and adaptive subspace estimation for snapshot-deficient
direction-of-arrival (DOA) estimation (IEEE TSP manuscript, 2026-12-18).

## Method
`CovCompNet` (model.py) unrolls 5 layers of (i) MLP-predicted diagonal shrinkage,
(ii) eigenvalue soft-thresholding (low-rank covariance completion), and
(iii) off-diagonal damping for coherent sources, followed by MUSIC peak picking.
Algorithm 1 in the paper maps one-to-one to `model.py` / `train.py` / `eval.py`.

## Data
Three synthetic ULA benchmark suites generated deterministically in `data.py`
(seed 42): A uncorrelated sources, B coherent sources (rho=0.9),
C gain/phase calibration errors. M=12 sensors, K=3 sources, T=16 snapshots
(default), SNR 10 dB (default). Small-scale CPU validation only; a journal
submission must re-run at larger scale with recorded array data.

## Run
```
OMP_NUM_THREADS=1 ~/workspace/paper-env/bin/python train.py   # writes results/covcomp.pt, results/train_log.json
OMP_NUM_THREADS=1 ~/workspace/paper-env/bin/python eval.py    # writes results/results.json, figs/*.png
```

## License
MIT (see LICENSE).
