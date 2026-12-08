import sys
sys.path.append("../src/")

import firedrake as fd
import numpy as np
from heat import *

if __name__ == "__main__":
    n = 32
    mesh = fd.RectangleMesh(nx=n, ny=n, Lx=np.pi, Ly=np.pi)

    Vh = fd.FunctionSpace(mesh, 'CG', degree=1)
    x = fd.SpatialCoordinate(mesh)

    alpha = fd.Constant(1.0)
    ic = fd.sin(x[0]) * fd.sin(x[1])
    source = lambda t: fd.exp(-t) * fd.sin(x[0]) * fd.sin(x[1])
    dbcs = [fd.DirichletBC(Vh, fd.Constant(0.0), sub_domain="on_boundary")]
    exact_sol = lambda t: fd.exp(-t) * fd.sin(x[0]) * fd.sin(x[1])

    T = (0.0, 1.0)

    dtlst = [0.05, 0.025, 0.0125, 0.00625, 0.003125]

    for dt in dtlst:
        solve_heat_theta_method(
            mesh,
            Vh,
            1.0,
            dt,
            T,
            alpha,
            source,
            ic,
            dbcs,
            save_name=f"IE/IE_dt={dt}",
            exact_sol=exact_sol,
        )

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
