import sys
sys.path.append("../src/")

import firedrake as fd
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


    T = (0.0, 0.2)
    dt = get_dt_explicit(mesh, alpha)

    print(dt)

    exact_sol = lambda t: fd.exp(-t) * fd.sin(x[0]) * fd.sin(x[1])

    # solve_heat_theta_method(
    #     mesh, 
    #     Vh, 
    #     0.0, 
    #     dt, 
    #     T, 
    #     alpha, 
    #     source, 
    #     ic, 
    #     dbcs, 
    #     save_name="heat_IE",
    #     steps_to_save=5,
    #     exact_sol=exact_sol
    # )

    solve_heat_heun(
        mesh,
        Vh,
        dt,
        T,
        alpha,
        source,
        ic,
        dbcs,
        save_name="heat_heun",
        steps_to_save=5,
        exact_sol=exact_sol
    )