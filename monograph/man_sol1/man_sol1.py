import sys
sys.path.append("../src/")

import firedrake as fd
import numpy as np
from heat import *

if __name__ == "__main__":
    n = 32
    mesh = fd.RectangleMesh(nx=n, ny=n, Lx=1.0, Ly=1.0)
    Vh = fd.FunctionSpace(mesh, 'CG', degree=1)
    x = fd.SpatialCoordinate(mesh)

    alpha = fd.Constant(1.0)
    f_t = lambda t: float(np.sin(2.0 * np.pi * t) * np.exp(-t))
    df_t = lambda t: float((2.0 * np.pi * np.cos(2.0 * np.pi * t) - np.sin(2.0 * np.pi * t)) * np.exp(-t))
    spatial = fd.Constant(100.0) + 10.0 * x[0] - 5.0 * x[1]

    exact_sol = lambda t: spatial * fd.Constant(f_t(t))
    ic = exact_sol(0.0)
    source = lambda t: spatial * fd.Constant(df_t(t))
    dbcs = lambda t: [fd.DirichletBC(Vh, exact_sol(t), sub_domain="on_boundary")]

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
            steps_to_save=1,
            exact_sol=exact_sol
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
            exact_sol=exact_sol
        )