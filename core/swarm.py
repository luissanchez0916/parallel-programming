import numpy as np

class Swarm:
    """
    Estado del enjambre
    x = posiciones 
    v = velocidades
    pbest_x = mejor posición histórica por partícula
    pbest_f = mejor fitness histórico por partícula
    gbest_x = mejor posicion global
    gbest_f = mejor fitness global
    n_particles = número de partículas
    dim = dimensión del pso
    """
    def __init__(self, x, v, pbest_x, pbest_f, gbest_x, gbest_f, n_particles, dim):
        self.x = x
        self.v = v
        self.pbest_x = pbest_x
        self.pbest_f = pbest_f
        self.gbest_x = gbest_x
        self.gbest_f = gbest_f
        
        self.n_particles = int(n_particles)
        self.dim = int(dim)
        
        