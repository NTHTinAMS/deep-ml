import numpy as np

def exact_step(A, b, theta, d):
    if d.T @ A @ d == 0:
        return 0.0 
    g = A @ theta + b
    return - d.T @ (g) / (d.T @ A @ d)
    

def armijo_backtrack(f, grad, theta, d, eta0=1.0, c=1e-4, rho=0.5, max_halvings=60):
    eta = eta0

    for _ in range(max_halvings):
        if f(theta + eta * d) <= f(theta) + c * eta * d.T @ grad(theta):
            return eta
        eta *= rho
    return eta
    

def steepest_descent(f, grad, theta0, n_iter, rule="armijo", eta=0.1, A=None, b=None):
    # return iterates, shape (n_iter + 1, D)
    theta = np.array(theta0)
    res = [theta]
    for _ in range(n_iter):
        if rule == 'fixed':
            eta = eta
        elif rule == 'exact':
            eta = exact_step(A, b, theta, -grad(theta))
        elif rule == 'armijo':
            eta = armijo_backtrack(f, grad, theta, -grad(theta))
        
        theta = theta - eta * grad(theta) 
        res.append(theta)
    
    return np.array(res)
        
