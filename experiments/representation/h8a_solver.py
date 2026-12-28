"""Covariance-preconditioned optimization of the H8-A objective."""

import numpy as np
from scipy.optimize import minimize

TOL = 1e-4


def basis(x, reg):
    gram = (x.T @ x) / len(x)
    eig, vec = np.linalg.eigh(gram)

    return vec / np.sqrt(
        reg + .25*np.maximum(eig,0)
    )[None,:]


def fit(fun, x, args, B, label=""):

    # Optimize in transformed coordinates while retaining
    # the original coefficients and regularization.
    def convert(z):
        return (B @ z.reshape(x.shape[1],2)).ravel()

    def transformed(z):
        value, grad = fun(convert(z), *args)

        return value, (
            B.T @ grad.reshape(x.shape[1],2)
        ).ravel()

    z = np.zeros(x.shape[1]*2)
    initial = transformed(z)[0]
    total = 0

    for attempt in range(1,4):

        result = minimize(
            transformed,
            z,
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter":800,
                "maxcor":30,
                "ftol":1e-12,
                "gtol":1e-7,
            },
        )

        total += result.nit
        z = result.x
        w = convert(z)

        value, grad = fun(w,*args)

        raw = np.max(np.abs(grad))
        scaled = np.max(np.abs(transformed(z)[1]))

        print(
            "OPT |",label,
            "attempt",attempt,
            "iters",result.nit,
            "loss",round(value,8),
            "raw_grad",f"{raw:.3g}",
            "scaled_grad",f"{scaled:.3g}",
            flush=True,
        )

        if (
            np.isfinite(w).all()
            and np.isfinite(value)
            and value <= initial + 1e-10
            and max(raw,scaled)<=TOL
        ):
            result.x = w
            result.fun = value
            result.jac = grad
            result.nit = total
            result.success = True
            result.message = (
                "Verified stationarity in both coordinate systems"
            )
            return result

    raise RuntimeError(
        f"{label}: stationarity not reached after {total} iterations "
        f"(raw={raw:.3g}, scaled={scaled:.3g})"
    )
