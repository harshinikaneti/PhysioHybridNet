# PhysioHybridNet

Code for the paper

> H. Kaneti, R. Dadi and Purushottama Rao K, "PhysioHybridNet: Causal Fusion of Rhythm and Morphology Conditioned on the Current Beat for Interpatient Arrhythmia Classification," submitted to *IEEE Access*.

PhysioHybridNet labels each heartbeat of an unseen patient while the electrocardiogram (ECG) arrives.
Every beat becomes one token that joins its waveform with RR interval features normalised to the patient.
A banded causal Transformer (PHN-T) or a gated recurrent unit (PHN-G) encodes the preceding beats, and the current beat queries this context through cross attention and a gate.
A label is ready once the next R peak is detected and at least 0.90 s have passed.

All code is Python (PyTorch). Every script is run from this folder, and all paths are relative to it.

## Requirements

- Python 3.10 or newer (tested with 3.10, 3.12 and 3.13)
- The packages in `requirements.txt` (PyTorch 2.5.1 was used for the paper)

```bash
pip install -r requirements.txt
```

A GPU is not needed. With one CPU thread, one 60 epoch training run takes about 20 minutes. `train.py` also uses CUDA or Apple MPS when available.

## Quick start

```bash
python download_data.py          # MIT-BIH Arrhythmia, Supraventricular and Noise Stress Test databases -> ./data (about 175 MB)
python prep.py                   # beat arrays -> ./cache (DS1, DS2, SVDB)
python prep.py --subject         # subject disjoint splits DS1S and DS2S
python test_audit.py             # 30 checks of the pipeline; expect "30/30 checks passed"
python train.py --model phn_t --train DS1S --test DS2S --epochs 60 --seed 0 --monitor 0
```

The last command trains PHN-T on DS1S and reports DS2S and SVDB results in `./results/runs/`.

## Reproducing the paper

| Step | Command | Output |
|---|---|---|
| 1. Data | `python download_data.py` | `data/mitdb`, `data/svdb`, `data/nstdb` |
| 2. All caches (clean, noisy, other K) | `bash prep_all.sh` | `cache/`, `cache_K5`, `cache_K15`, `cache_K20` |
| 3. Pipeline checks | `python test_audit.py` | `results/audit_tests.json` |
| 4. Main experiment grid (96 runs: 8 models x 5 seeds, ablations, context sweep, cross validation) | `python run_v3.py --workers 2` | `results/runs_v3/` |
| 5. Conventional DS1 to DS2 models (6 models x 5 seeds) | `python train.py --model <m> --seed <s>` for m in `phn_t phn_g cnn_trans cnn_lstm cnn_rr cnn`, s in 0..4 | `results/runs/` |
| 6. Frozen RR reference (Section IV-G) | `bash run_frz.sh` | `cache_frz/`, `results/runs_v12/` |
| 7. Analysis and bootstrap | `python analyze_v3.py`, `python analyze_v12.py`, `python conv_v1.py` | `results/*.json` |
| 8. Noise robustness, attention and gate | `python robust_attn_v3.py` | `results/robust_v3.json` |
| 9. Latency (run once per machine) | `python latency_v3.py --out results/latency_v3_<host>.json` | `results/latency_v3_<host>.json` |
| 10. Tables and numbers of the paper | `python tables_v3.py` | `results/paper/`, `results/figure_data/` |

`run_v3.py` resumes interrupted runs and skips finished ones, so it can be stopped and restarted. On machines that only allow short sessions, `run_sliced.py` advances each run by a fixed time budget per call.

No test or external record is used for training, tuning or model selection. Every run reports the model after its last epoch.

## Files

| File | Purpose |
|---|---|
| `download_data.py` | Downloads the three PhysioNet databases |
| `prep.py` | Filtering, R peak refinement, beat windows, RR descriptors, de Chazal and subject disjoint splits, noise addition, cross validation folds |
| `prep_all.sh` | Builds every cache used in the paper |
| `model.py` | PhysioHybridNet (PHN-T, PHN-G), the fusion variants of the ablation, and the baselines (CNN, CNN+RR, CNN-LSTM, CNN-Transformer) |
| `train.py` | Training on beat segments with warmup, class balanced focal loss, evaluation on full records |
| `jobs_v3.py` | The experiment grid of the paper |
| `run_v3.py`, `run_sliced.py` | Run the grid with a worker pool, or in time slices |
| `run_frz.sh` | Experiment with the frozen RR reference |
| `latency.py` | Exact streaming inference with key/value caches, FLOP and parameter counts |
| `latency_v3.py` | Latency, INT8 quantisation, signal processing cost and decision delay |
| `robust_attn_v3.py` | Noise robustness on NSTDB noise, attention profile and gate values |
| `analyze_v3.py`, `analyze_v12.py`, `conv_v1.py` | Metrics, patient bootstrap confidence intervals, paired comparisons |
| `tables_v3.py` | Writes the LaTeX tables, the numbers cited in the text, and the data behind the figures |
| `test_audit.py` | 30 automatic checks: class counts, causality, receptive field, streaming equivalence, loss, metrics, splits |

## Splits

| Split | Records | N / S / V / F target beats |
|---|---|---|
| DS1S (training) | DS1 of de Chazal et al. plus record 202 (23 records) | 47,883 / 998 / 3,807 / 415 |
| DS2S (internal test) | DS2 without record 202 (21 records) | 42,159 / 1,781 / 3,200 / 387 |
| SVDB (external test) | all 78 records | 162,194 / 12,194 / 9,937 / 23 |

Records 201 and 202 of the MIT-BIH Arrhythmia Database come from the same subject, so the usual DS1 and DS2 split shares one patient. DS1S and DS2S share none.

## Data and citations

The databases are open access on PhysioNet. If you use them, please cite:

- G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," *IEEE Eng. Med. Biol. Mag.*, vol. 20, no. 3, pp. 45 to 50, 2001.
- S. D. Greenwald, "Improved detection and classification of arrhythmias in noise-corrupted electrocardiograms using contextual information," Ph.D. thesis, Harvard and MIT Division of Health Sciences and Technology, 1990 (MIT-BIH Supraventricular Arrhythmia Database).
- G. B. Moody, W. E. Muldrow and R. G. Mark, "A noise stress test for arrhythmia detectors," *Computers in Cardiology*, vol. 11, pp. 381 to 384, 1984.
- A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation*, vol. 101, no. 23, pp. e215 to e220, 2000.
