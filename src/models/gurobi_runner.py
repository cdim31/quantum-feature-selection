"""
src/models/gurobi_runner.py

Responsible for:
Instantiating Gurobi, running optimization, and extracting the objective minimising feature set.
"""
import numpy as np
import gurobipy as gp
from gurobipy import GRB

def run_gurobi(
    qubo: np.ndarray,
    cost_evolution: list,
    secs: int = None,
    k: int = None
) -> tuple[float, float, list[int]]:
    """
    Runs Gurobi to find the exact min/max bounds of the QUBO matrix and 
    extracts the bitstring for the global minimum.
    
    Args:
        qubo: The QUBO matrix.
        cost_evolution: List of cost values from the quantum optimizer.
        k: Optional. If provided, strictly limits Gurobi to selecting exactly k features.
        
    Returns:
        c_min: The minimum cost bound.
        c_max: The maximum cost bound.
        best_bitstring: A list of 0s and 1s representing the optimal feature selection.
    """
    # Quantum optimizer trajectory
    cost_data = np.array(cost_evolution)
    # Variables
    nc_qubo = len(qubo)

    print(f"\n[Gurobi] Calculating exact min/max for QUBO of size {nc_qubo}x{nc_qubo}")

    # Initialize env (OutputFlag=0 for clean terminal)
    env = gp.Env(empty=True)

    # If hangs
    time_limit = secs if secs is not None else 120
    env.setParam("TimeLimit", time_limit) # long run on 600 => 10 mins

    env.start()
    model = gp.Model("QUBO_Bounds", env=env)
    
    # Using Gurobi Matrix API
    x = model.addMVar(shape=nc_qubo, vtype=GRB.BINARY, name="x")

    # Apply Cardinality Constraint if requested
    if k is not None:
        print(f"[Gurobi] Applying strict cardinality constraint: k={k}")
        model.addConstr(x.sum() == k, name="cardinality_constraint")

    # Quadratic objective x^T * Q * x
    Q = qubo.astype(np.float64)
    obj = x @ Q @ x

    best_bitstring = []

    try:
        # Find global minimum
        model.setObjective(obj, GRB.MINIMIZE)
        model.optimize()

        if model.Status in [GRB.OPTIMAL, GRB.TIME_LIMIT]:
            c_min_gurobi = model.ObjVal
            # Extract the binary values from the MVar, handle floating point precision
            best_bitstring = np.round(x.X).astype(int).tolist()
        else:
            raise RuntimeError(f"Gurobi failed to find minimum. Status: {model.Status}")
        
        # Find max
        model.setObjective(obj, GRB.MAXIMIZE)
        model.optimize()

        if model.Status in [GRB.OPTIMAL, GRB.TIME_LIMIT]:
            c_max_gurobi = model.ObjVal
        else:
            raise RuntimeError(f"Gurobi failed to find maximum. Status: {model.Status}")
        
    except gp.GurobiError as e:
        print(f"Gurobi Error: {e}")
        return None, None, []
    
    # Safety bounds
    c_min = min(c_min_gurobi, cost_data.min()) if len(cost_data) > 0 else c_min_gurobi
    c_max = max(c_max_gurobi, cost_data.max()) if len(cost_data) > 0 else c_max_gurobi

    return c_min, c_max, best_bitstring