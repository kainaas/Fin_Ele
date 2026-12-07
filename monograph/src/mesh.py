
import numpy as np
import gmsh
import firedrake as fd


'''
Tag	Nome	        Região
1	Volume	        Interior do tubo
2	Lateral	        Superfície lateral
3	Section_Start	Seção transversal inicial
4	Section_End	    Seção transversal final
'''


# Parâmetros
A = 0.01          # escala
W = 10.0          # frequência
T0, T1 = -10.0, 10.0
N_PTS = 2000      # pontos da spline
R_TUBE = 0.0005    # raio do tubo
H = 0.0004        # tamanho dos elementos

# Tolerâncias
TOL = 1e-5
ANG_TOL = 1e-4


def gamma(t):
    return A * np.array([
        np.cos(W * t),
        t,
        np.sin(W * t)
    ])


def dgamma(t):
    return A * np.array([
        -W * np.sin(W * t),
        1.0,
        W * np.cos(W * t)
    ])


def unit_tangent(t):
    v = dgamma(t)
    return v / np.linalg.norm(v)


# Inicialização do Gmsh
gmsh.initialize()
gmsh.model.add("helix")

occ = gmsh.model.occ

# Geometria da hélice
t_values = np.linspace(T0, T1, N_PTS)

pts = [
    occ.addPoint(*gamma(t))
    for t in t_values
]

wire = occ.addWire([
    occ.addSpline(pts)
])

# Disco inicial
disc = occ.addDisk(
    *gamma(T0),
    R_TUBE,
    R_TUBE,
    zAxis=list(dgamma(T0))
)

# Extrusão ao longo da hélice
tube = occ.addPipe(
    [(2, disc)],
    wire,
    "Frenet"
)

# Remover disco original
occ.remove([(2, disc)], recursive=True)

occ.synchronize()


# Identificação do volume
vols = [
    tag for dim, tag in tube
    if dim == 3
]

gmsh.model.addPhysicalGroup(3, vols, 1)
gmsh.model.setPhysicalName(3, 1, "Volume")


# Identificação das superfícies de fronteira
bnd = gmsh.model.getBoundary(
    [(3, v) for v in vols],
    oriented=False,
    recursive=False
)

lateral = []
section_start = []
section_end = []

# Tangentes unitárias nas extremidades
t0 = unit_tangent(T0)
t1 = unit_tangent(T1)

p0 = gamma(T0)
p1 = gamma(T1)


# Classificação das superfícies
for dim, tag in bnd:

    if dim != 2:
        continue

    # Centro de massa da superfície
    com = np.array(
        occ.getCenterOfMass(dim, tag)
    )

    # Vetores relativos às extremidades
    v0 = com - p0
    v1 = com - p1

    # Distância axial em relação aos planos
    d0 = abs(np.dot(v0, t0))
    d1 = abs(np.dot(v1, t1))

    # Distância radial em relação ao eixo local
    r0 = np.linalg.norm(v0 - np.dot(v0, t0) * t0)
    r1 = np.linalg.norm(v1 - np.dot(v1, t1) * t1)

    # Identificação das seções transversais
    if d0 < TOL and r0 < R_TUBE * (1 + ANG_TOL):
        section_start.append(tag)

    elif d1 < TOL and r1 < R_TUBE * (1 + ANG_TOL):
        section_end.append(tag)

    else:
        lateral.append(tag)


# Criação dos grupos físicos
gmsh.model.addPhysicalGroup(2, lateral, 2)
gmsh.model.setPhysicalName(2, 2, "Lateral")

gmsh.model.addPhysicalGroup(2, section_start, 3)
gmsh.model.setPhysicalName(2, 3, "Section_Start")

gmsh.model.addPhysicalGroup(2, section_end, 4)
gmsh.model.setPhysicalName(2, 4, "Section_End")


# Verificação
print("Classificação das fronteiras:")
print(f"Lateral: {len(lateral)} superfícies")
print(f"Seção inicial: {len(section_start)} superfícies")
print(f"Seção final: {len(section_end)} superfícies")

if not section_start or not section_end:
    raise RuntimeError(
        "Não foi possível identificar as duas seções transversais."
    )

if not lateral:
    raise RuntimeError(
        "Não foi possível identificar a superfície lateral."
    )


# Geração da malha
gmsh.option.setNumber("Mesh.MeshSizeMax", H)
gmsh.option.setNumber("Mesh.MeshSizeMin", H)

gmsh.model.mesh.generate(3)

gmsh.write("../meshes/helix.msh")

gmsh.finalize()


# Importação no Firedrake
mesh = fd.Mesh("../meshes/helix.msh")

fd.VTKFile("../meshes/helix.pvd").write(mesh.coordinates)

print("Malha exportada com sucesso!")
