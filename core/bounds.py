import numpy as np

class ClampBounds:
    """
    Política de límites (Clamp)
    Si una particula se sale del rango, se recorta.
    """
    
    def __init__(self, zero_velocity_on_clamp=True):
        self.zero_velocity_on_clamp = zero_velocity_on_clamp
        
    def apply(self, x, v, lower, upper):
        x2 = np.clip(x, lower, upper)
        if self.zero_velocity_on_clamp:
            mask = (x2 != x)
            if np.any(mask):
                v = v.copy()
                v[mask] = 0.0
        return x2, v
        
    