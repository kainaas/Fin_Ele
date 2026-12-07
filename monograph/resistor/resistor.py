import numpy as np
import firedrake as fd




# Propriedades do níquel-cromo
kappa = 12.0 #Condutividade térmica W/m*K
cp = 440.0 #Calor específico J/kg*K
rho = 8400.0 #Densidade kg/m³
rhoe = 1.08e-6 #Resistividade Ohm*m

alpha = kappa / (cp * rho)

# Propriedades geométricas do segmento helicoidal
L = 20.0 * np.sqrt(1.0e-4 + 1.0e-2) #Comprimento do segmento
r = 0.0005 #Raio
A = np.pi * r**2 #Área da seção transversal
V = A * L #Volume


# Propriedades da rede elétrica
U_RMS = 127.0 #Volts
R = rhoe * L / A #Resistência Ohms


#Parâmetros da simulação
dt = 0.02
theta = 1.0
save_name = "test"
T0 = 0.0
Tf = 10.0
steps_to_save = 1

# Valores das condições de contorno e iniciais
u_inf = 20.0 #Celsius
u_top = 20.0
u_bottom = 20.0

u0 = fd.Constant(20.0) #Condição inicial

# Termo fonte
source = fd.Constant(U_RMS**2 / (R * V * rho * cp))
def f(t):
    if t <= 2.0:
        return source
    else:
        return fd.Constant(0.0)

#Coeficiente de transferência de calor
cfc = fd.Constant(15000.0)
def h(t):
    if t <= 2.0:
        return cfc
    else:
        return fd.Constant(50.0)


mesh = fd.Mesh("../meshes/helix.msh")
Vh = fd.FunctionSpace(mesh, 'CG', degree=1)

#Defining space to plot the results
V_out = fd.FunctionSpace(mesh, 'CG', 1)



#Creating the functions used in the functionals
u_ = fd.Function(Vh)
u, v = fd.TrialFunction(Vh), fd.TestFunction(Vh)
f_now, f_last = fd.Function(Vh), fd.Function(Vh)
h_now, h_last = fd.Function(Vh), fd.Function(Vh)

#Variable to hold result
uh = fd.Function(Vh)

u_out = fd.Function(V_out, name="Temperature")

#Valores iniciais
u_.interpolate(u0)
f_last.assign(f(T0))
h_last.assign(h(T0))

# Criando arquivo para visualização
outfile = fd.VTKFile(save_name + ".pvd")
u_out.project(u_)
outfile.write(u_out, time=T0)


#Dirichlet BCs
dbcs = [
    fd.DirichletBC(Vh, fd.Constant(u_bottom), 3), #Section start
    fd.DirichletBC(Vh, fd.Constant(u_top), 4) #Section end
]


# Formas bilinear e linear
a = (
    fd.Constant(1.0 / dt) * fd.inner(u, v) * fd.dx + 
    fd.Constant(alpha) * theta * fd.inner(fd.grad(v), fd.grad(u)) * fd.dx +
    fd.Constant(theta / (rho * cp)) * (theta * h_now + (1 - theta) * h_last) * fd.inner(v, u) * fd.ds(2)
)

l = (
    fd.inner((theta * f_now + (1 - theta) * f_last),v) * fd.dx +
    fd.Constant(1.0 / (rho * cp)) * (theta * h_now + (1 - theta) * h_last) * fd.inner(v, u_inf - (1.0 - theta) * u_) * fd.ds(2) +
    fd.Constant(1.0 / dt) * fd.inner(v, u_) * fd.dx - 
    fd.Constant(alpha * (1.0 - theta)) * fd.inner(fd.grad(v), fd.grad(u_)) * fd.dx
)


# Definindo o problema
prob = fd.LinearVariationalProblem(a, l, uh, dbcs)
params = {"ksp_type": "preonly", "pc_type": "lu"}
solv = fd.LinearVariationalSolver(prob, solver_parameters=params)


# Loop principal
step = 1
t = T0 + dt

while t <= Tf:
    f_now.assign(f(t))
    h_now.assign(h(t))
    solv.solve()
    u_.assign(uh)
    f_last.assign(f_now)
    h_last.assign(h_now)

    print(f"Time {t}, step done")
    if step % steps_to_save == 0:
        u_out.project(uh)
        outfile.write(u_out, time=t)
        print("Output saved")
    step += 1
    t = T0 + step * dt