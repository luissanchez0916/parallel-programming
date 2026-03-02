import numpy as np
from core.pso import PSO
from objectives.benchmarks import sphere

def main():
    dim = 10
    lower = np.full(dim, -5.12)
    upper = np.full(dim, 5.12)
    
    pso = PSO(
        objective=sphere,
        dim=dim,
        lower=lower,
        upper=upper,
        n_particles=50,
        max_iters=200,
        w=0.7298,
        c1=1.49618,
        c2=1.49618,
        tol=1e-10,
        stagnation_iters=30,
        seed=123
    )
    result = pso.run()
    print("=== PSO RESULT ===")
    print("Best fitness:", result["best_fitness"])
    print("Best position:", result["best_position"])
    print("Iterations:", result["iterations"])

    hist = result["history"]["best_fitness"]
    print("Last best_fitness values:", hist[-10:])

if __name__ == "__main__":
    main()