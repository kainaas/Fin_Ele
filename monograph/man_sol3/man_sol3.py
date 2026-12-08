import sys
sys.path.append("../src/")

from heat import *
import firedrake as fd
import numpy as np



if __name__ == "__main__":
    n = 32
    mesh = fd.RectangleMesh(nx=n, ny=n, Lx=1.0, Ly=1.0,)

    Vh = fd.FunctionSpace(mesh, 'CG', degree=1)
    x = fd.SpatialCoordinate(mesh)

    alpha = fd.Constant(1.0)
    ic = fd.Constant(1.0)
    source = fd.Constant(0.0)

    dbcs = [fd.DirichletBC(Vh, fd.Constant(0.0), sub_domain=3), fd.DirichletBC(Vh, fd.Constant(0.0), sub_domain=4)]
    nbcs = {
        1: fd.Constant(0.0),
        2: fd.Constant(0.0)
    }


    t_exact = fd.Constant(0.0)

    expression = fd.Constant(2.0 / np.pi) * sum(
        (
            fd.sin((2*k + 1) * np.pi * x[1])
            * fd.exp(-(2*k + 1)**2 * np.pi**2 * t_exact)
            / (2*k + 1)
            for k in range(50)
        ),
        fd.Constant(0.0)
    )

    def exact_sol(t):
        t_exact.assign(t)
        return expression
    T = (0.0, 2.0)
    dtlst = [0.025, 0.0125, 0.00625, 0.003125]

    for dt in dtlst:

        solve_heat_theta_method(
            mesh,
            Vh,
            0.5,
            dt,
            T,
            alpha,
            source,
            ic,
            dbcs,
            save_name=f"CN/CN_dt={dt}",
            steps_to_save=1,
            exact_sol=exact_sol,
        )

        solve_heat_theta_method(
            mesh,
            Vh,
            01.0,
            dt,
            T,
            alpha,
            source,
            ic,
            dbcs,
            save_name=f"IE/IE_dt={dt}",
            steps_to_save=1,
            exact_sol=exact_sol,
        )