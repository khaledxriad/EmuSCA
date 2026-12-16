# EmuSCA: Emulated Side-Channel Evaluation of Masked and Shuffled Kyber on Arm Cortex-M

## Description

EmuSCA (Emulated Side-Channel Analysis) is the code and data package that accompanies the article
"EmuSCA: Emulated Side-Channel Evaluation of Masked and Shuffled Kyber on Arm Cortex-M" (Khaled Riad,
King Faisal University). It emulates the data-dependent leakage of a 32-bit Arm Cortex-M core while a
bit-exact Kyber/ML-KEM arithmetic model runs (q = 3329, signed Montgomery arithmetic). It then compares four
implementation styles of the number-theoretic transform (NTT) and the coefficient multiplication under identical
conditions: unprotected, shuffled, masked, and masked-and-shuffled.

**Scope note.** Everything here is an *emulation* of the arithmetic with a value-based leakage model
(Hamming weight, plus a Hamming-distance term at the multiplication points, plus Gaussian noise). No hardware
was measured and the pipeline of a specific core is not modelled. Cycle counts come from an analytical
Cortex-M4 cost model for the operations that process the stored secret in a decapsulation (base multiplication and
inverse NTT; the forward NTT of the public operand is reported separately). Trace counts are per coefficient.
Three success notions are used and always named: coefficient up to sign, exact coefficient, and full key.

Repository: https://github.com/khaledxriad/EmuSCA | Zenodo archive: https://doi.org/10.5281/zenodo.24192866

## Dataset Information

All data in `data/` is produced by the scripts in `code/`; nothing is collected from hardware or external sources.

| Path | Content |
|---|---|
| `data/raw/*.npz` | Per-trial outcomes of the main sweeps (arrays `strict1`, `tol1`, `strict3`, `tol3` of shape trials x checkpoints, the checkpoint array `grid`, and the noise level `sigma`). Source of every crossing and interval. |
| `data/summary_mtd.csv` | 90% crossings (traces needed) with 95% bootstrap intervals, trial counts and the largest simulated trace count. |
| `data/e1_unprotected_sr.csv`, `e1_unprotected_mtd.csv` | Coarse-grid first-order CPA on unprotected code, noise sigma = 1, 2, 4, 8, 16: success rate and traces for 90% success (`MTD90`). |
| `data/e2_shuffle_sr.csv`, `e2_shuffle_mtd.csv` | Shuffling windows w = 1, 2, 4, 8, 16 at sigma = 2, fixed-slot (`MTD_fixed`) and integrating (`MTD_integrated`) attackers. |
| `data/e3a_*`, `e3b_*`, `e3c_*` | Second-order attack on masked code, with and without shuffling. `inf` means 90% success was not reached within the largest trace budget. |
| `data/e4_tvla_vs_N.csv`, `e4_tvla_layers.csv` | Maximum absolute value of the fixed-versus-random Welch t-statistic (threshold 4.5) versus traces per class and per forward-NTT layer. |
| `data/e4b_tvla_intt.csv`, `e4b_tvla_intt_layers.csv` | The same test applied to the inverse NTT. |
| `data/e5_validation.csv` | Closed-form predictions versus emulation. |
| `data/e6_cost.csv`, `e6b_cost_sensitivity.csv` | Analytical cycle counts per configuration (secret path of a decapsulation) and their sensitivity to the random-word cost R and the kernel scale f. |
| `data/e7_strict_e1.csv`, `e7_strict_e3.csv`, `e8_sign.csv` | Exact-key versus sign-tolerant success. |
| `data/e9_*.csv` | Theorem 1 inputs (rho_c, rho_g), the TVLA transition prediction, gamma sensitivity, and the Proposition 1 means. |
| `data/e10_firstorder_masked.csv` | First-order CPA against masked code (sigma = 2). |
| `data/log_*.txt` | Run logs, including run times of the sweeps. |
| `tables/*.tex` | The 21 LaTeX tables of the article, generated from `data/` by `code/summarize.py` and `code/summarize2.py` (see Tables below). |

## Code Information

| File | Purpose |
|---|---|
| `code/lbsca.py`, `code/engine.py`, `code/ntt_emul.py` | Kyber arithmetic (signed Montgomery), leakage model (HW + 0.25 HD + Gaussian noise), CPA / second-order CPA / TVLA engines, and the 896-butterfly NTT emulator. |
| `code/sweep.py` | Main sweeps with fine checkpoint grids; records strict and sign-tolerant success together and writes `data/raw/*.npz`. |
| `code/stats_util.py`, `code/summarize.py`, `code/summarize2.py` | Isotonic 90% crossings, bootstrap intervals, the summary CSVs, and the LaTeX tables in `tables/`. |
| `code/e1_unprotected.py` | Earlier experiment 1 (coarse grid; superseded by `sweep.py`, kept for closed-form checks). |
| `code/e2_shuffle.py` | Experiment 2: shuffling, fixed-slot and window-integrating attackers. |
| `code/e3_masked.py`, `code/e3c_masked_shuffled_s2.py` | Experiment 3: second-order attack on masked code, and masked plus shuffled. |
| `code/e4_tvla.py`, `code/e4b_tvla_intt.py` | Experiment 4: TVLA of the forward and inverse NTT. |
| `code/e5_validation.py` | Experiment 5: numerical check of the closed-form predictions. |
| `code/e6_cost.py` | Experiment 6: analytical Cortex-M4 cycle model. |
| `code/e7_strict.py`, `code/e8_sign.py` | Strict (exact key) versus sign-tolerant success. |
| `code/e9_theory_checks.py` | Theorem 1 inputs, TVLA transition prediction, gamma sensitivity, Proposition 1 means. |
| `code/e10_firstorder_masked.py` | First-order CPA against masked code. |
| `run_all.sh` | Runs the full pipeline in order. |

## Tables

`tables/` holds the 21 LaTeX tables of the article, one `tabular` environment per file (booktabs rules: `\toprule`, `\midrule`, `\bottomrule`). Include a table with `\input{tables/tab_mtd.tex}` inside a `table` float and load `booktabs` in the preamble. `tab_litover.tex` and `tab_littr.tex` contain `\cite{...}` keys, and `tab_val_noise.tex` uses `\ref{...}` labels (Lemma 1, Theorem 2), so these need the article's bibliography and labels.

Conventions used in all tables: `N` and "traces" are per coefficient; the 90% crossing is the smallest trace count at which the isotonic success curve reaches 90%; values in square brackets are 95% percentile bootstrap intervals; `$>N$` means that 90% success was not reached within the largest simulated trace budget `N`; an upper bound of `$\infty$` means that the bootstrap interval is open at the top; `$\sigma$` is the standard deviation of the Gaussian noise; `$w$` is the shuffling window; overhead is the ratio of cycles to the unprotected secret path (27,136 cycles). Everything is emulated or modelled; no table reports a hardware measurement.

| File | Content | Source |
|---|---|---|
| `tab_sr.tex` | Success rate of first-order CPA on unprotected code versus traces N and noise sigma = 1, 2, 4, 8, 16 | `summarize.py` |
| `tab_mtd.tex` | Traces for 90% success versus sigma: unprotected (first order), masked (second order) exact and up to sign, and the exact / unprotected ratio | `summarize.py` |
| `tab_sign.tex` | Exact versus up-to-sign success rate of the second-order attack on masked code at selected trace counts, sigma = 1 to 16 | `summarize.py` |
| `tab_shuf.tex`, `tab_shuf8.tex` | Shuffling windows w = 1, 2, 4, 8, 16 at sigma = 2 (`tab_shuf`) and w = 1, 2, 4, 8 at sigma = 8 (`tab_shuf8`): fixed-slot versus window-integrating attacker, with ratios to the unshuffled base | `summarize.py` |
| `tab_ms.tex`, `tab_ms_tol.tex` | Masked + shuffled at sigma = 2, w = 2, 4, 8: shared versus independent permutations, fixed-slot versus integrated attacker, exact coefficient (`tab_ms`) and up to sign (`tab_ms_tol`) | `summarize.py` |
| `tab_tvla.tex`, `tab_layers.tex` | Forward NTT TVLA: maximum abs(t) versus traces per class (500 to 20,000) with pass/fail at 4.5, and per NTT layer, for unprotected, shuffled (w = 8), masked (ideal), masked + transition leakage, and masked + transition leakage + shuffled butterflies | `data/e4_tvla_vs_N.csv`, `data/e4_tvla_layers.csv` |
| `tab_tvla_intt.tex`, `tab_tvla_intt_layers.tex` | The same TVLA applied to the inverse NTT, in total and per layer (with the scaling step) for unprotected, shuffled (w = 8) and masked (ideal) | `summarize2.py` |
| `tab_cost.tex` | Analytical Cortex-M4 cycle counts and overhead of every configuration, with and without the forward NTT of the public operand | `summarize2.py` |
| `tab_costsens.tex` | Sensitivity of the overhead to the random-word cost R = 10, 40, 100, 200 and the kernel scale f = 1.0, 0.6 | `summarize2.py` |
| `tab_sc.tex` | Security-cost trade-off: overhead, traces for 90% success and the gain over unprotected code (integrated attacker, sigma = 2) | `summarize2.py` |
| `tab_val_noise.tex`, `tab_val_shuffle.tex` | Numerical check of the closed forms: correlation under noise (Lemma 1, Theorem 2) and under shuffling (fixed-slot rho / w, integrated rho / sqrt(w)), simulated versus predicted | `data/e5_validation.csv` |
| `tab_thm1.tex` | Theorem 1 bound (inputs rho_c and rho_g) versus the observed 90% crossing at the same point and from three points | `summarize2.py` |
| `tab_tvlapred.tex`, `tab_gamma.tex` | TVLA transition-leakage prediction versus observed maximum abs(t) per class size, and the gamma sensitivity (gamma = 0.25, 0.5, 1.0) | `summarize2.py` |
| `tab_litover.tex` | Cycle overhead compared with published countermeasures (secret path of our model versus reported decapsulation or NTT overheads on Cortex-M4/M4F) | `summarize2.py` |
| `tab_littr.tex` | Traces needed in published attacks (Cortex-M4 measurements) versus our emulated attacks, by order of the attack | `summarize2.py` |

Regenerating the tables: run `python3 summarize.py` and then `python3 summarize2.py` from inside `code/` (after the sweeps, or on the shipped `data/raw/*.npz`); both overwrite the files in `tables/`. `summarize.py` also writes `data/summary_mtd.csv`, which `summarize2.py` reads. `tab_tvla.tex`, `tab_layers.tex` and `tab_val_shuffle.tex` are typeset directly from the CSV files named above and are not rewritten by these two scripts.

Two reading notes. First, the overhead columns model only the operations that process the stored secret (base multiplication and inverse NTT); "With public NTT" adds the forward NTT of the public operand. Second, rows of the literature tables that come from other papers are quoted from those papers and are not re-measured here; they use different devices and targets, so they are context and not a like-for-like comparison.


## Requirements

* Python 3.10 or newer
* NumPy >= 1.24, SciPy >= 1.10, Matplotlib >= 3.7 (see `requirements.txt`)
* No GPU and no special hardware

```bash
pip install -r requirements.txt
```

## Usage Instructions

1. Clone the repository and install the requirements:

   ```bash
   git clone https://github.com/khaledxriad/EmuSCA.git
   cd EmuSCA
   pip install -r requirements.txt
   ```

2. Run every script from inside `code/`. To reproduce the whole pipeline:

   ```bash
   cd code
   bash ../run_all.sh
   ```

3. To run a single experiment, pass the configuration name and, optionally, the number of trials:

   ```bash
   cd code
   python3 sweep.py unprot 100        # unprotected, first-order CPA
   python3 sweep.py mask16 40         # masked, sigma = 16
   python3 summarize.py               # recompute crossings and intervals from data/raw/*.npz
   python3 summarize2.py              # rebuild the LaTeX tables in tables/ (run after summarize.py)
   ```

   Available configurations for `sweep.py`: `unprot`, `shuf2`, `shuf8`, `mask`, `mask16`, `maskshuf_shared`,
   `maskshuf_indep`.

The sweeps are the slow part (minutes to hours; `data/log_sweep_*.txt` records the times). Every number reported
in the article can be recomputed from `data/raw/*.npz` with `summarize.py` and `summarize2.py`.

All scripts use fixed random seeds (the main seed is 3303). With the versions in `requirements.txt`, a re-run
gives the same outcomes on the same machine type; bit-for-bit identity across platforms is not claimed, because
the low-order bits of floating-point results can depend on the numerical library.

## Methodology

1. **Arithmetic model.** Kyber/ML-KEM coefficient arithmetic (q = 3329) with signed Montgomery reduction and a
   bit-exact 7-layer NTT/inverse NTT (896 butterflies).
2. **Leakage emulation.** Each intermediate value x produces a sample HW(x) + 0.25 * HD(x, x_prev) + Gaussian
   noise of standard deviation sigma (sigma = 1 to 16).
3. **Attacks.** First-order CPA on unprotected code; fixed-slot and window-integrating CPA against shuffled
   code; second-order CPA against masked code and masked-and-shuffled code. Success is scored as coefficient up
   to sign, exact coefficient, and full key.
4. **Leakage detection.** Fixed-versus-random Welch t-test (TVLA, threshold |t| = 4.5) versus traces per class
   and per NTT layer, for the forward and inverse transforms.
5. **Statistics.** Many independent trials per point (100; 60 for masked plus shuffled; 40 for masked at
   sigma = 16). The traces needed for 90% success is the smallest N at which the isotonic (monotone) success
   curve reaches 90%, with log-linear interpolation and 95% percentile bootstrap intervals (1000 resamples).
6. **Cost model.** An analytical Cortex-M4 cycle model of the secret-dependent part of a decapsulation
   (27,136 cycles unprotected at R = 40, f = 1), with a sensitivity study over R and f.
7. **Theory checks.** Exact enumerations and short simulations that compare the closed-form predictions
   (Theorem 1, Proposition 1, TVLA transition) with the emulation.

## Citations

Please cite the article and the archived software (see also `CITATION.cff`):

> K. Riad, "EmuSCA: Emulated Side-Channel Evaluation of Masked and Shuffled Kyber on Arm Cortex-M,"
> King Faisal University, 2026.

> K. Riad, *EmuSCA* (software and data), Zenodo, 2026. https://doi.org/10.5281/zenodo.24192866

## License & Contribution Guidelines

Released under the MIT License (see `LICENSE`). Copyright (c) 2026 Khaled Riad.

Contributions are welcome. To report a problem or suggest an improvement, open an issue on
https://github.com/khaledxriad/EmuSCA. For a code change, fork the repository, make the change on a branch,
confirm that the affected scripts still run from `code/`, and open a pull request that describes the change.
Please keep the random seeds and the data files in `data/` consistent with the scripts that produce them.
