# Quantum-Enhanced Feature Selection

Code for the diploma thesis *Quantum-Enhanced Feature Selection Methods for
Automated Classification and Applications* (Christos Dimas, School of ECE,
Technical University of Crete, 2026).

Feature selection is written as a QUBO and solved with a **qubit-efficient
Compressed VQA** (Tan et al., *Quantum* 5, 454, 2021), which lets a gate-model
circuit work on an **856-variable QUBO with 12 qubits**. Its subsets are compared
against a genetic algorithm on the same QUBO, the exact minimum from Gurobi, and
the SHAP top-k ranking used in practice. Three downstream classifiers
(Random Forest, RBF-SVM, quantum-kernel SVM) score each subset.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cdim31/quantum-feature-selection/blob/main/notebooks/demo.ipynb)
The [demo notebook](notebooks/demo.ipynb) runs the pipeline on public OpenML
data and reproduces the surrogate analysis in about 5 minutes. No installation
or licence is needed.

## The formulation

Relevance comes from TreeSHAP attributions of an XGBoost model, and redundancy
from pairwise mutual information. Both are min–max scaled to $[0, 1]$:

```math
F(\mathbf{x}) = -\sum_{i} \tilde{\Phi}_{i}\, x_{i} + \lambda \sum_{i \lt j} \tilde{I}_{ij}\, x_{i} x_{j},
\qquad x_{i} = 1 \Leftrightarrow \text{feature } i \text{ is selected}
```

With λ = 0 and top-k decoding, this returns exactly the SHAP baseline, so the
comparison works as a controlled ablation. The subset size k is enforced by the
decoder rather than by a penalty term, because the compressed encoding never
observes Σᵢ xᵢ.

The QUBO is only a surrogate for the target metric: degree-2 terms explain
R² = 0.895 of macro-F1 variance on a 12-feature window (thesis §6.4). For that
reason each solver returns a **pool of low-energy candidates**, and a validator
chooses among them by Random Forest macro-F1 on the validation split.

## Main results (industrial dataset, k = 15, λ = 0.2)

| Judge     | CVQA   | GA     | SHAP top-15 |
|-----------|--------|--------|-------------|
| Random Forest macro-F1 | 0.9480 | 0.9459 | 0.9455 |
| RBF-SVM macro-F1       | 0.9294 | 0.8967 | 0.8814 |
| QSVM macro-F1¹         | 0.8194 | 0.6386 | 0.5189 |

¹ Wide confidence intervals. The ZZFeatureMap couples features by column order,
so these scores mix subset quality with coupling topology.

- With Random Forest, all 961 features give 0.9482. Fifteen features already reach that ceiling.
- On the seed with the largest separation, Gurobi's exact QUBO minimum (−3.8646) scores
  0.887 under RBF-SVM, while CVQA scores 0.916 at a *higher* energy (−3.78). The
  encoding treats variables in different registers as independent, which acts as an
  implicit regularizer against the surrogate's error.
- On `ibm_kingston` (3 runs × 204,800 shots, no on-device optimisation), the noiseless
  subset was reproduced in 1 of 3 runs. In the other two, noise pulled the output back
  to the SHAP top-15.

**No quantum advantage is claimed.** The 12-qubit circuit is classically simulable,
and the effect comes from the encoding's restriction, not from speed-up.

## What is and isn't in this repository

| Included | Not included |
|----------|--------------|
| Full pipeline: SHAP filter, QUBO, GA / Gurobi / CVQA arms, validator, RF / RBF-SVM / QSVM judges | **The industrial dataset.** It is covered by a non-disclosure agreement, together with its column-specific cleaning code. `src/data/loader.py` provides the generic part of that preprocessing for any tabular dataset. |
| Benchmarks on any OpenML classification dataset (the 7 of Turati et al. (2022) by default) | **The Compressed VQA circuit** (`compressed_vqa.py`, `optimizationAlgorithm.py`). It was provided by the research group the thesis was carried out with. Without it, the CVQA arm is skipped and everything else runs (see `src/models/__init__.py`). |
| Walsh/Möbius surrogate analysis, noise models, IBM hardware execution and analysis | Results, trained parameters and hardware counts tied to the private dataset |

## Installation

Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Check the Gurobi setup with `python tests/test_gurobi_installation.py`.

## Setting up the quantum and Gurobi parts

| Component | Needed for | Works after `pip install`? |
|-----------|-----------|---------------------------|
| Qiskit Aer simulator | Max-Cut, Subset Sum, CVQA simulation, noise models | Yes, no account needed |
| QSVM judge | `seed-qsvm` mode | Yes. The kernel is computed exactly and classically (transfer matrix), so no simulator or hardware is involved |
| Compressed VQA solver | the CVQA arm, `noise` modes, Fig. 21, hardware runs | **No**, see below |
| Gurobi | `noise`, `noise-noiseless-only` and `sweep-k` modes (exact cost bounds), `src/evaluation/energy_landscape_rbf.py` (Fig. 47) | Small models only, see below |
| IBM Quantum hardware | `src/pipeline/run_hw.py`, `src/evaluation/hw_calibration.py` | **No**, needs an account |

`compare_openml`, `compare`, `baseline`, `shap`, `seed` and `seed-qsvm` need
neither the CVQA files nor a Gurobi licence. Without the CVQA files they run
the GA and SHAP arms.

### Compressed VQA solver

The circuit implementation is not distributed (see
[What is and isn't in this repository](#what-is-and-isnt-in-this-repository)).
To enable the CVQA arm, place `compressed_vqa.py` and `optimizationAlgorithm.py`
in `src/models/`. They are picked up automatically, and
`python -c "from src.models import CVQA_AVAILABLE; print(CVQA_AVAILABLE)"`
prints `True`.

You can also write your own implementation of the qubit-efficient encoding
(Tan et al., 2021). It must provide a class `CompressedVQA(qubo_matrix, layers, na)`
with:

- attributes `nc`, `na`, `nr`, `nq`, `layers`, `noise_model`, `cost_evolution`
  and `optimal_params`;
- methods `optimize(n_measurements, number_of_experiments, maxiter)`,
  `circuit(theta)`, `show_solution(shots)`, `diagnose(shots)`,
  `calculate_probabilities(counts)` and `compute_expectation(...)`.

`src/pipeline/benchmarks/subset_sum.py` (`solve_compressed`) contains a
self-contained minimal-encoding solver that shows the method.

### Gurobi

`pip install gurobipy` ships with a size-limited licence. It is enough for
small QUBOs such as the Turati datasets, but not for the 856-variable QUBO.
For larger problems you need a full licence:

- **Academic (free):** register at gurobi.com with a university email, request
  a *Named-User Academic* licence, and run `grbgetkey <key>` from the
  university network. This writes `gurobi.lic` to your home directory.
- **Servers, clusters, containers:** request an academic *Web License Service
  (WLS)* licence and place its `gurobi.lic` in your home directory, or point
  `GRB_LICENSE_FILE` to it.

### IBM Quantum hardware

1. Create an account at [quantum.cloud.ibm.com](https://quantum.cloud.ibm.com).
   Copy your API key and the CRN of your instance.
2. Save the credentials once. They are stored outside the repository, so
   never put them in code or commit them:

   ```python
   from qiskit_ibm_runtime import QiskitRuntimeService
   QiskitRuntimeService.save_account(channel="ibm_quantum_platform",
                                     token="<API_KEY>", instance="<CRN>",
                                     set_as_default=True)
   ```
3. You need a trained parameter vector `theta` and the QUBO matrix `q.npy`
   from a noiseless CVQA run, which requires the CVQA files. One thesis run
   (12 qubits, 204,800 shots) used about 56 s of QPU time. Check how many
   QPU minutes your plan includes.

## Usage

**OpenML datasets.** With no `--dataset`, this runs the seven datasets of
Turati et al. that the thesis validates against (§5.6; k = ⌈n/2⌉, λ = 0.2,
nₐ = 3, 4 layers). Any OpenML classification dataset also works, by name or ID:

```bash
python main.py --mode compare_openml                               # Turati's seven
python main.py --mode compare_openml --dataset wine vehicle        # by name
python main.py --mode compare_openml --dataset 1485 --k 15 --subsample 2000   # by ID (madelon)
python main.py --mode compare_openml --dataset credit-g --missing impute --target class
```

By default, rows with missing values are dropped, as in Turati et al.
`--missing impute` imputes them instead. Classes with fewer than 10 samples are
removed so the split can stay stratified. Datasets are cached in
`.openml_cache/` after the first download. Results go to `outputs/openml/`.

**Your own tabular dataset** (thesis Chapter 6 pipeline):

```bash
cp .env.example .env      # set DATA_PATH and TARGET_COLUMN
python main.py --mode baseline   # Random Forest on all features (ceiling)
python main.py --mode compare    # CVQA vs GA vs SHAP (+ Gurobi), all plots
python main.py --mode seed       # 10-seed comparison, RF + RBF-SVM judges
python main.py --mode seed-qsvm  # 15-seed comparison, QSVM judge
python main.py --mode mobius     # exhaustive 2^12-subset enumeration for the Walsh analysis
```

`python main.py --help` lists all modes. Each mode is described at the top of
`src/pipeline/runner.py`. Settings live in `config/params.yaml` (thesis Table 8).

**Solver benchmarks** (thesis §3.7–3.8):

```bash
python benchmark.py --mode max-cut      # QAOA vs hardware-efficient ansatz
python benchmark.py --mode subset-sum   # Figs. 19-20 run as-is; the Fig. 21 scaling study needs the CVQA files
```

**Analysis scripts** (run from the repo root):

| Script | Thesis |
|--------|--------|
| `analysis/plot_walsh_truncation.py` | Walsh variance decomposition, Fig. 38 |
| `analysis/plot_regret.py` | truncation regret, Table 6 |
| `analysis/plot_cost_cdf.py` | QUBO cost CDF of the candidates, Fig. 45 |
| `analysis/hw_analysis.py` | noise and hardware comparison, Table 15, Figs. 50–51 |

**IBM hardware.** First save your IBM Quantum account once with
`QiskitRuntimeService.save_account(...)`. Never commit the token. Then run:

```bash
python -m src.pipeline.run_hw --qubo q.npy --theta theta_best_na3_L4.npy --shots 205000
python analysis/hw_analysis.py --shots 205000
python -m src.evaluation.hw_calibration <JOB_ID>=counts_ibm_kingston_205000.json   # device calibration per job
```

## Repository layout

```
main.py / benchmark.py     entry points
config/                    params.yaml (Ch. 6), params_sweep.yaml (ancilla sweep, Table 7)
src/data/                  generic tabular loader, OpenML loader, Data container
src/features/              TreeSHAP relevance, QUBO construction and decoding
src/models/                CVQA wrapper, genetic algorithm, Gurobi, noise models
src/evaluation/            RF / SVM / QSVM judges, transfer-matrix quantum kernel, Möbius tools
src/pipeline/              runner (all modes), OpenML runner, hardware runner, Max-Cut / Subset Sum
src/visualization/         figures
analysis/                  standalone thesis analyses (Walsh, regret, cost CDF, hardware)
notebooks/demo.ipynb       Colab demo: OpenML comparison + Walsh surrogate analysis
```

The QSVM judge evaluates the ZZFeatureMap fidelity kernel exactly with a
transfer-matrix contraction (O(n) per entry, thesis Appendix A). See
`src/evaluation/helpers/fast_quantum_kernel.py`.

## Citation

```bibtex
@mastersthesis{dimas2026quantumfs,
  author = {Christos Dimas},
  title  = {Quantum-Enhanced Feature Selection Methods for Automated Classification and Applications},
  school = {School of Electrical and Computer Engineering, Technical University of Crete},
  type   = {Diploma thesis},
  year   = {2026}
}
```

## References

- B. Tan et al., *Qubit-efficient encoding schemes for binary optimisation problems*, Quantum 5, 454 (2021).
- G. Turati, M. Ferrari Dacrema, P. Cremonesi, *Feature Selection for Classification with QAOA*, IEEE QCE (2022).
- S. M. Lundberg, S.-I. Lee, *A Unified Approach to Interpreting Model Predictions*, NeurIPS (2017).
- V. Havlíček et al., *Supervised learning with quantum-enhanced feature spaces*, Nature 567 (2019).

## License

Released under the [MIT License](LICENSE). This covers the code in this
repository only; the withheld Compressed VQA implementation and the
industrial dataset are not part of it.
