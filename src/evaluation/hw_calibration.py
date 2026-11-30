"""
src/evaluation/hw_calibration.py

Archives, for each IBM Quantum job of the CVQA hardware experiment, the
device calibration that was live when the job ran (IBM stores it per job),
the physical qubits the submitted circuit used, and the circuit's gate
statistics: the per-device noise parameters of thesis Table 12.
Output: <results dir>/hw_jobs_<backend>.json.

Job IDs are printed by src/pipeline/run_hw.py. Run from the repo root (needs
the saved IBM account):
    python -m src.evaluation.hw_calibration JOB_ID=counts_ibm_kingston_205000.json [...]
"""

import os
import json
import numpy as np
from dotenv import load_dotenv
from qiskit_ibm_runtime import QiskitRuntimeService


load_dotenv()
RESULTS_DIR = os.path.dirname(os.environ.get("RESULTS_PATH", "outputs/results/sweep_results.csv"))
BACKEND = "ibm_kingston"
NA = 3   # ancilla qubits = the top NA logical qubits (first NA characters of each bitstring)


def _circuit_stats(circ) -> dict:
    """Depth (barriers excluded), 2q-gate count and 2q depth of a circuit."""
    no_barrier = lambda ins: ins.operation.name != "barrier"
    is_2q = lambda ins: ins.operation.num_qubits == 2 and no_barrier(ins)
    ops = circ.count_ops()
    return {"depth": circ.depth(filter_function=no_barrier),
            "two_qubit_gates": sum(1 for ins in circ.data if is_2q(ins)),
            "two_qubit_depth": circ.depth(filter_function=is_2q),
            "swaps": int(ops.get("swap", 0)),
            "ops": {k: int(v) for k, v in ops.items() if k != "barrier"}}

def _job_record(service, job_id: str, counts_file: str) -> dict:
    job = service.job(job_id)
    circ = job.inputs["pubs"][0][0]
    pub_shots = job.inputs["pubs"][0][2] if len(job.inputs["pubs"][0]) > 2 else None

    # logical qubit i is measured into clbit i (measure_all), so clbit order = logical order
    meas = sorted((circ.find_bit(ins.clbits[0]).index, circ.find_bit(ins.qubits[0]).index)
                  for ins in circ.data if ins.operation.name == "measure")
    phys = [q for _, q in meas]
    nq = len(phys)
    chain = [(phys[i], phys[i + 1]) for i in range(nq - 1)]   # CX ladder acts on logical i, i+1

    props = job.properties()
    qubits = {}
    for logical, q in enumerate(phys):
        qp = props.qubit_property(q)
        qubits[str(q)] = {
            "logical": logical,
            "role": "ancilla" if logical >= nq - NA else "register",
            "T1_us": qp["T1"][0] * 1e6, "T2_us": qp["T2"][0] * 1e6,
            "readout_error": qp["readout_error"][0],
            "p_meas1_prep0": qp["prob_meas1_prep0"][0],
            "p_meas0_prep1": qp["prob_meas0_prep1"][0],
            "sx_error": props.gate_error("sx", [q]),
            "sx_length_ns": props.gate_length("sx", [q]) * 1e9,
        }
    cz = {}
    for a, b in chain:
        for pair in ([a, b], [b, a]):
            try:
                cz[f"{a}-{b}"] = {"error": props.gate_error("cz", pair),
                                  "length_ns": props.gate_length("cz", pair) * 1e9}
                break
            except Exception:
                continue

    stats = _circuit_stats(circ)
    ts = job.metrics().get("timestamps", {})
    q_vals = lambda k: [v[k] for v in qubits.values()]
    return {
        "job_id": job_id, "counts_file": counts_file, "shots": pub_shots,
        "created": ts.get("created"), "running": ts.get("running"), "finished": ts.get("finished"),
        "quantum_seconds": job.metrics().get("usage", {}).get("quantum_seconds"),
        "calibration_time": str(props.last_update_date),
        "options": {"dynamical_decoupling": job.inputs["options"].get("dynamical_decoupling"),
                    "twirling": job.inputs["options"].get("twirling")},
        "logical_to_physical": phys,
        "circuit": {k: v for k, v in stats.items()},
        "qubits": qubits, "cz_chain": cz,
        "summary": {
            "T1_us_median": float(np.median(q_vals("T1_us"))),
            "T2_us_median": float(np.median(q_vals("T2_us"))),
            "T2_us_min": float(np.min(q_vals("T2_us"))),
            "sx_error_median": float(np.median(q_vals("sx_error"))),
            "readout_error_median": float(np.median(q_vals("readout_error"))),
            "p_meas1_prep0_median": float(np.median(q_vals("p_meas1_prep0"))),
            "p_meas0_prep1_median": float(np.median(q_vals("p_meas0_prep1"))),
            "cz_error_median": float(np.median([v["error"] for v in cz.values()])),
            "cz_error_max": float(np.max([v["error"] for v in cz.values()])),
            "cz_length_ns_median": float(np.median([v["length_ns"] for v in cz.values()])),
        },
    }


def archive_hw_jobs(jobs: dict, path: str | None = None) -> str:
    """jobs: {job_id: counts file that job produced}."""
    service = QiskitRuntimeService()
    records = []
    for job_id, counts_file in jobs.items():
        rec = _job_record(service, job_id, counts_file)
        records.append(rec)
        s = rec["summary"]
        print(f"[HW-Cal] {job_id} ({counts_file}) ran {rec['running']} | calib {rec['calibration_time']} | "
              f"qubits {rec['logical_to_physical']} | depth {rec['circuit']['depth']}, "
              f"2q {rec['circuit']['two_qubit_gates']}, swaps {rec['circuit']['swaps']} | "
              f"CZ med {s['cz_error_median']:.2e} (max {s['cz_error_max']:.2e}), "
              f"sx med {s['sx_error_median']:.2e}, RO med {s['readout_error_median']:.3f}, "
              f"T1/T2 med {s['T1_us_median']:.0f}/{s['T2_us_median']:.0f} us")
    path = path or os.path.join(RESULTS_DIR, f"hw_jobs_{BACKEND}.json")
    with open(path, "w") as f:
        json.dump({"backend": BACKEND, "jobs": records}, f, indent=2, default=str)
    print(f"[Results] Saved {path}")
    return path


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if not args or not all("=" in a for a in args):
        sys.exit(__doc__)
    archive_hw_jobs(dict(a.split("=", 1) for a in args))
