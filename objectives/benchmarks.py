import numpy as np

def sphere(x):
    """_summary_

    Args:
        x (_type_): _description_

    Returns:
        _type_: _description_
    """
    return float(np.sum(x*x))

def rosenbrock(x):
    """_summary_

    Args:
        x (_type_): _description_
    """
    xi = x[:-1]
    xnext = x[1:]
    return float(np.sum(100 * (xnext - xi * xi)**2 + (1 - xi)**2))

def rastrigin(x):
    """_summary_

    Args:
        x (_type_): _description_

    Returns:
        _type_: _description_
    """
    d = len(x)
    return float(10 * d + np.sum(x * x - 10 * np.cos(2 * np.pi * x)))

def ackley(x):
    """_summary_

    Args:
        x (_type_): _description_

    Returns:
        _type_: _description_
    """
    a = 20.0
    b = 0.2
    c = 2.0 * np.pi
    d = len(x)
    
    sum_sq = np.sum(x * x)
    sum_cos = np.sum(np.cos(c * x))
    term1 = -a * np.exp(-b * np.sqrt(sum_sq / d))
    term2 = -np.exp(sum_cos / d)
    
    return float(term1 + term2 + a + np.e)