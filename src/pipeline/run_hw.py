"""
src/pipeline/run_hw.py

Execute a simulation-trained Compressed VQA circuit on IBM Quantum hardware
(thesis Section 6.7.2). No optimisation runs on the device: the circuit uses
fixed parameters theta* from a noiseless run.

Writes two count files, consumed by `analysis/hw_analysis.py` and `--mode hw`:
    counts_pred_{backend}_{shots}{tag}.json   AerSimulator.from_backend prediction
    counts_{backend}_{shots}{tag}.json        hardware counts

Prerequisite: an IBM Quantum account saved once on your machine, e.g.

    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform",
                                      token="<YOUR_TOKEN>", instance="<YOUR_CRN>",
                                      set_as_default=True)

Never commit your token.

Usage:
    python -m src.pipeline.run_hw --qubo q.npy --theta theta_best_na3_L4.npy \
        --backend ibm_kingston --shots 205000 --tag _2
"""

import argparse
import json

import numpy as np
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from src.models import CompressedVQA


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--qubo", default="q.npy", help="QUBO matrix (.npy), unpadded")
    p.add_argument("--theta", default="theta_best_na3_L4.npy", help="trained parameters (.npy)")
    p.add_argument("--na", type=int, default=3)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--backend", default="ibm_kingston")
    p.add_argument("--shots", type=int, default=205000)
    p.add_argument("--tag", default="", help="suffix for repeated runs, e.g. _2")
    args = p.parse_args()

    # 1. Same CVQA object as in runner.py (zero-padding to a multiple of na)
    Q = np.load(args.qubo)
    pad = (-len(Q)) % args.na
    Q_padded = np.pad(Q, ((0, pad), (0, pad)))
    cvqa = CompressedVQA(qubo_matrix=Q_padded, layers=args.layers, na=args.na)
    theta = np.load(args.theta)
    assert theta.size == cvqa.nq * cvqa.layers, (theta.size, cvqa.nq, cvqa.layers)

    # 2. Transpile for the device
    backend = QiskitRuntimeService().backend(args.backend)
    isa = generate_preset_pass_manager(
        optimization_level=3, backend=backend, translation_method="translator"
    ).run(cvqa.circuit(theta))
    print(isa.count_ops())  # na=3, 4 layers on 856 variables: 33 cz, no swap

    stem = f"{args.backend}_{args.shots}{args.tag}"

    # 3. Device-noise-model prediction (runs locally)
    pred = AerSimulator.from_backend(backend).run(isa, shots=args.shots).result().get_counts()
    with open(f"counts_pred_{stem}.json", "w") as f:
        json.dump(pred, f)

    # 4. Hardware run (error suppression only, no mitigation)
    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = True
    sampler.options.twirling.enable_measure = True
    job = sampler.run([isa], shots=args.shots)
    print("JOB ID:", job.job_id())
    counts = job.result()[0].data.meas.get_counts()
    with open(f"counts_{stem}.json", "w") as f:
        json.dump(counts, f)


if __name__ == "__main__":
    main()
