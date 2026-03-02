import numpy as np
from core.swarm import Swarm
from core.bounds import ClampBounds 
from core.evaluator import Evaluator

class PSO:
    """
    pso canónico para minimizar funciones contínuas en R**d
    """
    def __init__(self, objective, dim, lower, upper,
                 n_particles=50,
                 w=0.7298,
                 c1=1.49618,
                 c2=1.49618,
                 max_iters=200,
                 tol=None,
                 stagnation_iters=30,
                 v_init_scale=0.1,
                 seed=None):
        """"""
        
        self.objective = objective
        self.dim = dim

        self.lower = np.asarray(lower)
        self.upper = np.asarray(upper)

        self.n_particles = n_particles
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.max_iters = max_iters
        self.tol = tol
        self.stagnation_iters = stagnation_iters
        self.v_init_scale = v_init_scale
        
        self.range = self.upper - self.lower
        self.rng = np.random.default_rng(seed)
        self.bounds_policy = ClampBounds()
        self.evaluator = Evaluator(self.objective)
    
    def _init_swarm(self):
        """"""
        n = self.n_particles
        d = self.dim
        x = self.lower + self.rng.random((n, d)) * self.range
        v = (self.rng.random((n, d)) * 2.0 - 1.0) * (self.v_init_scale * self.range)
        f = self.evaluator.evaluate(x)
        
        pbest_x = x.copy()
        pbest_f = f.copy()
        best_index = np.argmin(pbest_f)
        gbest_x = pbest_x[best_index].copy()
        gbest_f = pbest_f[best_index]
        
        return Swarm(x,v,pbest_x,pbest_f,gbest_x,gbest_f,n,d)
    
    def run(self):
        """"""
        swarm = self._init_swarm()
        history = {
            "iter": [],
            "best_fitness": [],
            "mean_fitness" : [],
        }
        best_so_far = swarm.gbest_f
        no_improve = 0
        
        for it in range(self.max_iters):
            r1 = self.rng.random((swarm.n_particles, swarm.dim))
            r2 = self.rng.random((swarm.n_particles, swarm.dim))
            cognitive = self.c1 * r1 * (swarm.pbest_x - swarm.x)
            social = self.c2 * r2 * (swarm.gbest_x - swarm.x)
            
            swarm.v = self.w * swarm.v + cognitive + social
            swarm.x = swarm.x + swarm.v
            
            swarm.x, swarm.v = self.bounds_policy.apply(
                swarm.x, swarm.v, self.lower, self.upper
            )
            
            fitness = self.evaluator.evaluate(swarm.x)
            improved = fitness < swarm.pbest_f
            if np.any(improved):
                swarm.pbest_f[improved] = fitness[improved]
                swarm.pbest_x[improved] = swarm.x[improved]
            best_idx = int(np.argmin(swarm.pbest_f))
            current_best = float(swarm.pbest_f[best_idx])
            
            if current_best < swarm.gbest_f:
                swarm.gbest_f = current_best
                swarm.gbest_x = swarm.pbest_x[best_idx].copy()
            
            history["iter"].append(it)
            history["best_fitness"].append(float(swarm.gbest_f))
            history["mean_fitness"].append(float(np.mean(fitness)))
            
            if self.tol is not None:
                if best_so_far - swarm.gbest_f >= self.tol:
                    best_so_far = swarm.gbest_f
                    no_improve = 0
                else:
                    no_improve += 1
            else:
                if swarm.gbest_f < best_so_far:
                    best_so_far = swarm.gbest_f
                    no_improve = 0
                else:
                    no_improve += 1

            if self.stagnation_iters is not None and no_improve >= self.stagnation_iters:
                break

        return {
            "best_position": swarm.gbest_x,
            "best_fitness": swarm.gbest_f,
            "iterations": len(history["iter"]),
            "history": history
        }
            
     