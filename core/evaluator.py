import numpy as np

class Evaluator:
    """
    Evaluación del fitness secuencial
    """
    
    def __init__(self, objective):
        self.objective = objective
    
    def evaluate(self, positions):
        n = positions.shape[0]
        fitness = np.empty(n)
        for i in range(n):
            fitness[i] = float(self.objective(positions[i]))
        
        return fitness        
    