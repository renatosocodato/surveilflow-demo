"""SurveilFlow Demo. One dimensionless time step on a periodic line."""
import argparse
import json
import numpy as np
from scipy.sparse import bmat, diags, eye
from scipy.sparse.linalg import spsolve

TOL = 1e-10
G = 0.5
DU, DS = 0.002, 0.006


def operators(n):
    if n < 4:
        raise ValueError("at least four sites required")
    identity = eye(n, format="csr")
    lap = n**2 * diags([1, 1, -2, 1, 1], [1-n, -1, 0, 1, n-1],
                        shape=(n, n), format="csr")
    return identity, lap


def system(old, forcing, dt):
    if dt <= 0 or len(old) % 2 or old.shape != forcing.shape:
        raise ValueError("invalid step or state")
    n = len(old)//2
    identity, lap = operators(n)
    def residual(z):
        u, s = z.reshape(2, n)
        rates = np.r_[DU*(lap@u) - u**3 + G*s, DS*(lap@s) - s + G*u]
        return z-old-dt*(rates+forcing)

    def jacobian(z):
        coupling = -dt*G*identity
        return bmat([[identity + dt*(diags(3*z[:n]**2)-DU*lap), coupling],
                     [coupling, (1+dt)*identity-dt*DS*lap]], format="csc")
    return residual, jacobian


def solve(old, forcing, dt, max_steps=30):
    residual, jacobian = system(old, forcing, dt)
    z = old.copy()
    trace = []
    for step in range(max_steps+1):
        r = residual(z)
        norm = float(np.linalg.norm(r))
        if not np.isfinite(norm):
            raise ValueError("nonfinite residual")
        row = dict(step=step, residual=norm, rejected=0)
        trace.append(row)
        if norm <= TOL:
            return z, trace
        if step == max_steps:
            break
        J = jacobian(z)
        direction = spsolve(J, -r)
        slope = float(r@(J@direction))
        if not np.isfinite(slope) or slope >= 0:
            raise RuntimeError("no descent direction")
        for cuts in range(21):
            alpha = 2.**(-cuts)
            trial = z+alpha*direction
            q = residual(trial)
            if q@q <= r@r+2e-4*alpha*slope:
                row.update(alpha=alpha, rejected=cuts)
                z = trial
                break
        else:
            raise RuntimeError("line search exhausted")
    raise RuntimeError("iteration limit reached")


def example(n=64, dt=1.0):
    # Closed-form discrete forcing via the exact Fourier eigenvalue.
    x = 2*np.pi*np.arange(n)/n
    u, s = 1.8+0.4*np.cos(x), 0.7+0.2*np.sin(x)
    lam = 4*(n*np.sin(np.pi/n))**2
    force = np.r_[u/dt + DU*lam*(u-1.8)+u**3-G*s,
                  s/dt + DS*lam*(s-0.7)+s-G*u]
    exact = np.r_[u,s]
    old = np.zeros_like(exact)
    z, trace = solve(old, force, dt)
    J = system(old, force, dt)[1](z)
    return dict(sites=n, dt=dt, unknowns=len(z), nonzeros=J.nnz,
                tolerance=TOL, max_error=float(np.max(np.abs(z-exact))), trace=trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=64)
    parser.add_argument("--dt", type=float, default=1.)
    args = parser.parse_args()
    print(json.dumps(example(args.sites, args.dt), indent=2, allow_nan=False))
