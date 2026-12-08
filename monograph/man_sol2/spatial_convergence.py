import sys
sys.path.append("../src/")

import firedrake as fd
import numpy as np
from heat import solve_heat_theta_method


if __name__ == "__main__":
    nlst = [4, 8, 16, 32, 64]
    dt = 0.005
    T = (0.0, 0.2)
    alpha = fd.Constant(1.0)

    for n in nlst:
        mesh = fd.RectangleMesh(nx=n, ny=n, Lx=np.pi, Ly=np.pi)
        Vh = fd.FunctionSpace(mesh, "CG", degree=1)
        x = fd.SpatialCoordinate(mesh)

        ic = fd.sin(x[0]) * fd.sin(x[1])
        source = lambda t, x=x: fd.exp(-t) * fd.sin(x[0]) * fd.sin(x[1])
        exact_sol = lambda t, x=x: fd.exp(-t) * fd.sin(x[0]) * fd.sin(x[1])
        dbcs = [fd.DirichletBC(Vh, fd.Constant(0.0), sub_domain="on_boundary")]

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
            save_name=f"spatial_IE/IE_n={n}",
            steps_to_save=1,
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
            save_name=f"spatial_CN/CN_n={n}",
            steps_to_save=1,
            exact_sol=exact_sol,
        )
