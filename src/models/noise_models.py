"""
Device noise model factory for the CVQA solver arm.

Model scope:
  - uniform across qubits (no per-qubit calibration spread)
  - no coupling map (no SWAP overhead)
  - no idle/delay relaxation (qubits waiting during another qubit's gate
    do not decohere)
  - depolarizing and thermal terms are composed, so decoherence is
    counted twice if depol_* is calibrated from reported hardware gate
    error. The model is phenomenological, not a device replica.
"""

from __future__ import annotations

from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError
from qiskit_aer.noise.errors import thermal_relaxation_error, depolarizing_error
 
 
def build_noise_model(
    enabled=False,
    # coherence times: How long the qubit survives
    t1_ns=200e3,              # energy relaxation 
    t2_ns=100e3,              # dephasing       
    # Gate durations: How long the qubit is exposed per gate
    gate_time_1q_ns=50.0,     # single-qubit gate
    gate_time_2q_ns=300.0,    # two-qubit gate. MUST be separate from the 1q
                              # value.
    # Depolarizing: Catch-all for everything else that goes wrong
    depol_1q=0.001,
    depol_2q=0.003,
    # Readout: Classical bit flip at measurement
    p_meas1_prep0=0.010,      # P(measured 1 | prepared 0)
    p_meas0_prep1=0.020,      # P(measured 0 | prepared 1). Larger, because T1
                              # decay during the readout window only pushes
                              # one direction: 1 -> 0.
    # Which gate names the errors attach to
    basis_1q=("u",),
    basis_2q=("cx",),
):
    """
    Returns a NoiseModel, or None if enabled=False.
 
    Returning None (not a zero-parameter model) keeps the noiseless arm a
    literal no-op, so all existing results stay reproducible.
    """
 
    # =================================================================
    # STEP 0: Switch, early exit
    # =================================================================
    if not enabled:
        return None
 
    # =================================================================
    # STEP 1: validation. Fail at config-load, not mid-experiment. Early exit
    # =================================================================
 
    # T2 can never exceed 2*T1: relaxation destroys phase as a side effect,
    # so dephasing can never be slower than twice the relaxation.
    if t2_ns > 2 * t1_ns:
        raise ValueError(
            f"Unphysical: T2={t2_ns} ns > 2*T1={2 * t1_ns} ns."
        )
 
    if min(t1_ns, t2_ns, gate_time_1q_ns, gate_time_2q_ns) <= 0:
        raise ValueError("All times must be positive (nanoseconds).")
 
    # Catches the classic mistake of passing microseconds.
    if gate_time_1q_ns > 1e3 or gate_time_2q_ns > 1e4:
        raise ValueError(
            "Gate times look like microseconds. This module expects nanoseconds."
        )
 
    for name, p in (
        ("depol_1q", depol_1q),
        ("depol_2q", depol_2q),
        ("p_meas1_prep0", p_meas1_prep0),
        ("p_meas0_prep1", p_meas0_prep1),
    ):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{name}={p} is not a probability.")
 
    # =================================================================
    # STEP 2: create the empty container.
    # =================================================================
    noise_model = NoiseModel()
 
    # =================================================================
    # STEP 3: Build the single-qubit error.
    #
    # Two separate physical effects, combined into one channel:
    #   - thermal relaxation (T1 and T2), which depends on gate duration
    #   - depolarizing, which does not
    # =================================================================
 
    thermal_1q = thermal_relaxation_error(
        t1_ns,
        t2_ns,
        gate_time_1q_ns,      # exposure time for ONE single-qubit gate
    )
 
    depol_error_1q = depolarizing_error(
        depol_1q,
        1,                    # <- acts on 1 qubit
    )
 
    # .compose() chains the two channels: first depolarize, then relax.
    error_1q = depol_error_1q.compose(thermal_1q)
 
    # =================================================================
    # STEP 4: Build the two-qubit error.
    #
    # A CX involves two qubits, so we need a 2-qubit channel.
    # =================================================================
 
    # Each of the two qubits relaxes independently during the gate.
    thermal_2q_single = thermal_relaxation_error(
        t1_ns,
        t2_ns,
        gate_time_2q_ns,      # note: the 2q duration
    )
 
    # .tensor() glues two 1-qubit channels into one 2-qubit channel:
    #   "qubit A gets this noise and qubit B gets this noise, independently"
    thermal_2q = thermal_2q_single.tensor(thermal_2q_single)
 
    depol_error_2q = depolarizing_error(
        depol_2q,
        2,                    # <- acts on 2 qubits
    )
 
    error_2q = depol_error_2q.compose(thermal_2q)
 
    # =================================================================
    # STEP 5: Build the readout error.
    #
    # Rows = the true state. Columns = what you measured.
    #
    #   [[ P(read 0 | true 0),  P(read 1 | true 0) ],
    #    [ P(read 0 | true 1),  P(read 1 | true 1) ]]
    # =================================================================
 
    readout_error = ReadoutError([
        [1.0 - p_meas1_prep0, p_meas1_prep0],
        [p_meas0_prep1,       1.0 - p_meas0_prep1],
    ])
 
    # =================================================================
    # STEP 6: Attach everything to gate names.
    # =================================================================
 
    # after every single-qubit gate, single-qubit errors
    noise_model.add_all_qubit_quantum_error(
        error_1q,
        list(basis_1q),
    )
 
    # after every two-qubit gate, two-qubit errors
    noise_model.add_all_qubit_quantum_error(
        error_2q,
        list(basis_2q),
    )
 
    # at every measurement, measurement errors
    noise_model.add_all_qubit_readout_error(
        readout_error,
    )
 
    return noise_model
 
 
def verify_noise_applies(noise_model, circuit):
    """
    Check that the gate names we attached noise to are the gate names the
    transpiler actually emits.
 
    Why this exists: if the transpiler stops emitting 'u' (different ansatz,
    different Aer version), the single-qubit noise silently does nothing and
    every "noisy" result is secretly half-noiseless. This turns that silent
    failure into a loud one.
    """
 
    if noise_model is None:
        return {"enabled": False, "ops": {}, "unmatched": set()}
 
    # Attaching the noise model restricts the simulator's gate set, which is
    # what makes the circuit's ry gates get rewritten into u gates.
    simulator = AerSimulator(noise_model=noise_model)
    transpiled = transpile(circuit, simulator)
 
    ops = dict(transpiled.count_ops())
 
    # gate names we attached noise to (drop 'measure', handled separately)
    noisy_names = set(noise_model.noise_instructions) - {"measure"}
 
    # names we declared but that never appear in the circuit
    unmatched = noisy_names - set(ops)
 
    if unmatched:
        raise RuntimeError(
            f"Noise declared on {sorted(unmatched)} but the transpiled circuit "
            f"contains only {sorted(ops)}. The noise model is a partial no-op."
        )
 
    return {"enabled": True, "ops": ops, "unmatched": unmatched}