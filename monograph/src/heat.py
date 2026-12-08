import numpy as np
import firedrake as fd
from firedrake.output import VTKFile
from io import TextIOWrapper

def _resolve_dbcs(dbc, t: float) -> list:
    if callable(dbc):
        bcs = dbc(t)
        return list(bcs) if isinstance(bcs, (list, tuple)) else [bcs]
    return [bc(t) if callable(bc) else bc for bc in dbc]


def solve_heat_theta_method(
    mesh, 
    Vh, 
    theta:float,
    dt: float,
    Ti: tuple[float, float],
    alpha, 
    f, 
    ic, 
    dbc: list, 
    nbc: dict|None = None, 
    save_name:str|None = None,
    steps_to_save: int = 1,
    exact_sol = None
):
    '''
    Solves the heat equation with theta method. Dirichlet and Neumann conditions must be constant

    Parameters
    ----------
    mesh: gmsh mesh
        mesh in which we're solving the equation.
    Vh: fd.FunctionSpace
        Chosen function space to get the result
    theta: float
        theta = 0 => explicit Euler. theta = 1 => implicit Euler. theta = 1/2 => Crank-Nicolson
    dt: float
        Timestep size
    Ti: tuple[float, float]
        The time interval. First field is the first time. SEcond field is the final time
    alpha: UFL expression
        Thermal diffusivity
    f: callable
        The source term of the PDE
    ic: UFL expression
        Initial condition of the IVP
    dbc: list | callable
        list of fd.DirichletBC (or callables/callable(t) returning fd.DirichletBCs)
    nbc: dict
        Dictionary with keys being where this bc is and value its UFL expression
    save_name: str|None
        If None, does not save the output for visualization. Else, saves the .pvd file
    steps_to_save: int
        Amount of consecutive steps until saving another frame for visualization
    exact_sol : callable -> UFL expression
        If given, plots the solution error and gives a .txt with the errors in every time step
    -----------
    Returns
        returns the solution
    '''

    outfile: VTKFile
    if not(save_name is None):
        outfile = VTKFile(save_name + ".pvd")

    #Defining spce to plot the results
    V_out = fd.FunctionSpace(mesh, 'CG', 1)
    
    #Creating the functions used in the functionals
    u_ = fd.Function(Vh)
    u, v = fd.TrialFunction(Vh), fd.TestFunction(Vh)
    x = fd.SpatialCoordinate(mesh)
    f_, f__ = fd.Function(Vh), fd.Function(Vh)

    u_out = fd.Function(V_out, name="Temperature")
    err_out = fd.Function(V_out, name="Error")

    #Project initial condition to the space we're working
    u_.project(ic)

    #Variable to hold result
    uh = fd.Function(Vh)

    u_out.project(u_)
 
    if not save_name is None and exact_sol is None:
        outfile.write(u_out, time=0.0)
    elif not save_name is None:
        err_out.project(fd.Constant(0.0))
        outfile.write(u_out, err_out, time=Ti[0])
    
    t = Ti[0] + dt
    Tf = Ti[1]

    f_.interpolate(f(Ti[0]))
    

    #Abstract form
    #Bilinear form
    a = (
        fd.inner(u, v) /dt + theta * alpha * fd.inner(fd.grad(u), fd.grad(v))
    ) * fd.dx
    #Linear form
    L = (
            (theta * f__ +  (1.0 - theta) * f_) * v
            + u_ * v / dt + (theta - 1.0) * alpha * fd.inner(fd.grad(u_), fd.grad(v))
        ) * fd.dx

    #Adding Neumann BCs
    if not(nbc is None):
        for key, val in nbc.items():
            L += fd.inner(v, val) * fd.ds(key)


    step = 1
    file: TextIOWrapper
    if not exact_sol is None and not save_name is None:
        file = open(save_name + ".csv", 'w')
        file.write("Time,L2Error,H1Error\n")
    while(t <= Tf):
        f__.interpolate(f(t))
        bcs_t = _resolve_dbcs(dbc, t)
        fd.solve(a == L, uh, bcs=bcs_t, solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})
        u_.assign(uh)
        f_.assign(f__)
        print(f"Time {t}, step done")

        if step % steps_to_save == 0 and exact_sol is None and (not save_name is None):
            u_out.project(uh)
            outfile.write(u_out, time=t)
            print("Output saved")
        if not exact_sol is None:
            exact = fd.Function(Vh)
            exact.interpolate(exact_sol(t))
            errorL2 = fd.errornorm(exact_sol(t), uh)
            errorH1 = fd.errornorm(exact_sol(t), uh, 'H1')

            u_out.project(uh)
            err_out.interpolate(uh - exact)

            if step % steps_to_save == 0 and (not save_name is None):
                outfile.write(u_out, err_out, time=t)
                print("Output saved")
                file.write(f"{t:.3},{errorL2:.6},{errorH1:.6}\n")

        step += 1
        t = Ti[0] + step * dt
        
    if not exact_sol is None: 
        file.close()








def solve_heat_heun(
    mesh, 
    Vh, 
    dt: float,
    Ti: tuple[float, float],
    alpha, 
    f, 
    ic, 
    dbc: list, 
    nbc: dict|None = None, 
    save_name:str|None = None,
    steps_to_save: int = 1,
    exact_sol = None
):
    '''
    Solves the heat equation with RK2 Heun method. Dirichlet and Neumann conditions must be constant.

    Parameters
    ----------
    mesh: gmsh mesh
        mesh in which we're solving the equation.
    Vh: fd.FunctionSpace
        Chosen function space to get the result
    dt: float
        Timestep size
    Ti: tuple[float, float]
        The time interval. First field is the first time. SEcond field is the final time
    alpha: UFL expression
        Thermal diffusivity
    f: callable
        The source term of the PDE
    ic: UFL expression
        Initial condition of the IVP
    dbc: list | callable
        list of fd.DirichletBC (or callables/callable(t) returning fd.DirichletBCs)
    nbc: dict
        Dictionary with keys being where this bc is and value its UFL expression
    save_name: str|None
        If None, does not save the output for visualization. Else, saves the .pvd file
    steps_to_save: int
        Amount of consecutive steps until saving another frame for visualization
    exact_sol : callable -> UFL expression
        If given, plots the solution error and gives a .txt with the errors in every time step
    -----------
    Returns
        returns the solution
    '''
    outfile: VTKFile
    if not(save_name is None):
        outfile = VTKFile(save_name + ".pvd")

    #Defining spce to plot the results
    V_out = fd.FunctionSpace(mesh, 'CG', 1)
    
    #Creating the functions used in the functionals
    K1, K2 = fd.Function(Vh), fd.Function(Vh)
    u0, u1 = fd.Function(Vh), fd.Function(Vh)
    u, v = fd.TrialFunction(Vh), fd.TestFunction(Vh)
    x = fd.SpatialCoordinate(mesh)
    f_proj = fd.Function(Vh)

    u_out = fd.Function(V_out, name="Temperature")
    err_out = fd.Function(V_out, name="Error")

    #Project initial condition to the space we're working
    u0.project(ic)

    u_out.project(u0)
 
    if not save_name is None and exact_sol is None:
        outfile.write(u_out, time=0.0)
    elif not save_name is None:
        err_out.project(fd.Constant(0.0))
        outfile.write(u_out, err_out, time=Ti[0])
    
    t = Ti[0]
    Tf = Ti[1]

    f_proj.interpolate(f(Ti[0]))
    

    #Abstract form
    #Bilinear form
    lhs = fd.inner(v, u) *fd.dx(degree=2)
    
    #Linear forms
    rhs1 = (fd.inner(f_proj, v) - alpha * fd.inner(fd.grad(u0), fd.grad(v))) * fd.dx(degree=2)

    #Adding Neumann BCs
    if not(nbc is None):
        for key, val in nbc.items():
            rhs1 += fd.inner(v, val) * fd.ds(key, degree=2)

    rhs2 = fd.replace(rhs1, {u0: u1})

    # Problem and solver definitions
    params = {"ksp_type": "preonly", "pc_type": "lu"}
    prob1 = fd.LinearVariationalProblem(lhs, rhs1, K1)
    solv1 = fd.LinearVariationalSolver(prob1, solver_parameters=params)
    
    prob2 = fd.LinearVariationalProblem(lhs, rhs2, K2)
    solv2 = fd.LinearVariationalSolver(prob2, solver_parameters=params)


    step = 1
    file: TextIOWrapper
    if not exact_sol is None and not save_name is None:
        file = open(save_name + ".csv", 'w')
        file.write("Time,L2Error,H1Error\n")
    while(t <= Tf):
        solv1.solve()
        u1.assign(u0 + dt * K1)
        bcs_next = _resolve_dbcs(dbc, t + dt)
        for bc in bcs_next:
            bc.apply(u1)
        
        f_proj.interpolate(f(t + dt))
        solv2.solve()
        
        u0.interpolate(u0 + fd.Constant(dt / 2.0) * (K1 + K2))
        for bc in bcs_next:
            bc.apply(u0)
        print(f"Time {t}, step done")

        if step % steps_to_save == 0 and exact_sol is None and (not save_name is None):
            u_out.project(u0)
            outfile.write(u_out, time=t)
            print("Output saved")
        if not exact_sol is None:
            exact = fd.Function(Vh)
            exact.project(exact_sol(t))
            errorL2 = fd.errornorm(exact_sol(t), u0)
            errorH1 = fd.errornorm(exact_sol(t), u0, 'H1')

            u_out.project(u0)
            err_out.interpolate(u0 - exact)

            if step % steps_to_save == 0 and (not save_name is None):
                outfile.write(u_out, err_out, time=t)
                print("Output saved")
                file.write(f"{t:.3},{errorL2:.6},{errorH1:.6}\n")

        step += 1
        t = Ti[0] + step * dt
    
    if not exact_sol is None:
        file.close()





def get_dt_explicit(mesh, alpha: float):
    DG0 = fd.FunctionSpace(mesh, "DG", 0)
    hsize = fd.Function(DG0)
    hsize.interpolate(fd.MinCellEdgeLength(mesh))
    delta_x = np.min(hsize.dat.data_ro)
    return float(delta_x**2 / (16 * alpha))


if __name__ == "__main__":
    n = 32
    mesh = fd.RectangleMesh(nx=n, ny=n, Lx=np.pi, Ly=np.pi)

    Vh = fd.FunctionSpace(mesh, 'CG', degree=1)
    x = fd.SpatialCoordinate(mesh)

    alpha = fd.Constant(1.0)
    ic = fd.Constant(1.0)
    source = lambda t: fd.Constant(0.0)
    dbcs = [fd.DirichletBC(Vh, fd.Constant(0.0), sub_domain="on_boundary")]
    T = (0.0, 10.0)

    dtlst = [0.5]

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
            save_name=f"Test/CN_dt={dt}",
            steps_to_save=1,
        )
