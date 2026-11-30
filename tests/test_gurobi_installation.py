"""
Gurobi tester
"""
import gurobipy as gp
from gurobipy import GRB

def test_gurobi_installation():
    print("Initializing Gurobi environment...")
    
    try:
        # Creating an empty model automatically triggers the license check
        model = gp.Model("license_test")
        
        print("\n✅ SUCCESS: Gurobi is installed and the license is valid!")
        
        # Optionally, run a tiny optimization to ensure the solver works
        print("\nRunning a quick optimization test...")
        x = model.addVar(vtype=GRB.BINARY, name="x")
        model.setObjective(x, GRB.MAXIMIZE)
        model.optimize()
        
        if model.Status == GRB.OPTIMAL:
            print(f"\n✅ SUCCESS: Solver is working perfectly! (Objective Value: {model.ObjVal})")
            
    except gp.GurobiError as e:
        print("\n❌ FAILED: Gurobi Error Detected")
        print(f"Error Code {e.errno}: {e}")
        print("This usually means your license file is missing, expired, or not configured correctly.")
    except Exception as e:
        print("\n❌ FAILED: An unexpected error occurred")
        print(str(e))

if __name__ == "__main__":
    test_gurobi_installation()