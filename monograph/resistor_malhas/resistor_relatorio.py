"""
Resistor helicoidal de NiCr: equação do calor com método theta (relatório final).

Evolução de monograph/resistor/resistor.py com:

  * Adaptação de voltagem: por padrão (--tensao densidade) a tensão é ajustada
    ao comprimento do fio, U = U_ref * L / L_ref, para manter a mesma densidade
    de potência q''' = U^2 / (rho_e L^2) do pôster em qualquer malha.
    Com --tensao fixa, usa U = U_ref como no pôster.
  * Três cenários de contorno (--cenario):
        dirichlet           u = u_pontas nas seções 3 e 4, Robin na lateral (2)
        neumann             pontas isoladas, Robin na lateral (2)
        isolada_robin       lateral isolada (Neumann 0), Robin nas pontas (3 e 4)
  * Método theta consistente com h_c(t); operadores fatorados uma vez por fase.
  * Diagnósticos: u_mean (volume DISCRETO), u_max, u_min, Q_in, Q_out pelo
    Robin, Q_out pelo gradiente, fluxo de Dirichlet / resíduo do balanço.
  * --autovalores: lambda_max e lambda_min de M^-1 A e dt_c = 2/lambda_max.
  * --perfil-radial: temperatura ao longo de um diâmetro da seção central.

Tags da malha: 1 volume, 2 lateral, 3 seção inicial, 4 seção final
"""

import argparse

PARAMS_SOLVER = {
    "lu": {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"},
    "cg": {"ksp_type": "cg", "pc_type": "hypre", "pc_hypre_type": "boomeramg",
           "ksp_rtol": 1e-10, "ksp_atol": 1e-12},
}
import json
import math
import pathlib

import numpy as np
import firedrake as fd

KAPPA = 12.0        # condutividade térmica [W/(m K)]
CP = 440.0          # calor específico [J/(kg K)]
RHO = 8400.0        # densidade [kg/m^3]
RHOE = 1.08e-6      # resistividade [Ohm m]
RHOCP = RHO * CP
ALPHA = KAPPA / RHOCP
R_TUBE = 0.0005     # raio do fio [m]
A_SECAO = math.pi * R_TUBE**2

A_HELICE, W_HELICE = 0.01, 10.0
L_REF = 20.0 * A_HELICE * math.sqrt(W_HELICE**2 + 1.0)   # fio do pôster, ~2,01 m

TAG_LATERAL, TAG_START, TAG_END = 2, 3, 4

CENARIOS = {
    #                  Dirichlet       Robin                    Neumann 0
    "dirichlet":     ((TAG_START, TAG_END), (TAG_LATERAL,)),
    "neumann":       ((),                   (TAG_LATERAL,)),
    "isolada_robin": ((),                   (TAG_START, TAG_END)),
}


def ler_geometria(malha, t0, t1):
    """Comprimento e parâmetros da hélice: do .json de mesh_helix.py ou de --t0/--t1."""
    js = pathlib.Path(malha).with_suffix(".json")
    if js.exists():
        d = json.loads(js.read_text())
        return d["comprimento_m"], d["t0"], d["t1"]
    if t0 is None or t1 is None:
        raise SystemExit(f"{js} não existe: informe --t0 e --t1 da malha.")
    return (t1 - t0) * A_HELICE * math.sqrt(W_HELICE**2 + 1.0), t0, t1


def tensao_e_fonte(L, modo, U_ref, fator):
    """Tensão aplicada e densidade de potência q''' = U^2/(rho_e L^2) [W/m^3]."""
    U = U_ref * L / L_REF if modo == "densidade" else U_ref
    q3 = fator * U**2 / (RHOE * L**2)
    R = RHOE * L / A_SECAO
    return U, R, q3


def main(a):
    L, t0, t1 = ler_geometria(a.malha, a.t0, a.t1)
    U, R, q3 = tensao_e_fonte(L, a.tensao, a.U_ref, a.fator_potencia)

    mesh = fd.Mesh(a.malha)
    Vh = fd.FunctionSpace(mesh, "CG", a.grau)
    n = fd.FacetNormal(mesh)
    V_h = fd.assemble(fd.Constant(1.0) * fd.dx(domain=mesh))
    tags_dir, tags_rob = CENARIOS[a.cenario]
    ds_rob = fd.ds(tags_rob)

    print(f"L = {L:.4f} m | U = {U:.3f} V | R = {R:.4f} Ohm | q''' = {q3:.4e} W/m^3")
    print(f"V_h = {V_h:.6e} m^3 (exato {A_SECAO * L:.6e}) | DOFs = {Vh.dim()}")
    print(f"cenário = {a.cenario}: Dirichlet {tags_dir}, Robin {tags_rob}")

    def f_val(t):       # fonte em K/s
        return q3 / RHOCP if t <= a.t_desliga else 0.0

    def hc_val(t):      # coeficiente de transferência de calor
        return a.hc_agua if t <= a.t_desliga else a.hc_ar

    bcs = [fd.DirichletBC(Vh, fd.Constant(a.u_pontas), tags_dir)] if tags_dir else []

    u, v = fd.TrialFunction(Vh), fd.TestFunction(Vh)
    u_ = fd.Function(Vh, name="u_n")
    uh = fd.Function(Vh, name="Temperature")
    u_.interpolate(fd.Constant(a.u0))
    for bc in bcs:
        bc.apply(u_)

    f_now, f_last = fd.Constant(f_val(0.0)), fd.Constant(f_val(0.0))
    h_last = fd.Constant(hc_val(0.0))
    h_mix = fd.Constant(hc_val(0.0))           # theta h_now + (1-theta) h_last
    th, dt = a.theta, a.dt
    uinf = fd.Constant(a.u_inf)
    # 1 - theta como Constant: com theta = 1 o float 0.0 faz o UFL reduzir o termo
    # a Zero sem domínio ("This integral is missing an integration domain")
    um_th = fd.Constant(1.0 - th)
    th_c = fd.Constant(th)          # idem para theta = 0 (Euler explícito)

    rhs = (
        fd.inner(u_, v) / dt * fd.dx
        - um_th * ALPHA * fd.inner(fd.grad(u_), fd.grad(v)) * fd.dx
        + (th_c * f_now + um_th * f_last) * v * fd.dx
        - um_th / RHOCP * h_last * u_ * v * ds_rob
        + h_mix / RHOCP * uinf * v * ds_rob
    )

    solvers = {}

    def solver_para(h_now):
        """Um solver (LU fatorado uma vez) por valor de h_c(t_{n+1})."""
        if h_now not in solvers:
            # h_c só muda uma vez (água -> ar) e não volta: descarta o solver
            # anterior para não manter duas fatorações/hierarquias AMG na memória
            solvers.clear()
            import gc
            gc.collect()
            lhs = (fd.inner(u, v) / dt * fd.dx
                   + th_c * ALPHA * fd.inner(fd.grad(u), fd.grad(v)) * fd.dx
                   + th_c * h_now / RHOCP * u * v * ds_rob)
            prob = fd.LinearVariationalProblem(lhs, rhs, uh, bcs=bcs, constant_jacobian=True)
            solvers[h_now] = fd.LinearVariationalSolver(
                prob, solver_parameters=PARAMS_SOLVER[a.solver])
        return solvers[h_now]

    if a.autovalores:
        espectro(Vh, u, v, ds_rob, bcs, a)

    int_u = lambda w: fd.assemble(w * fd.dx)
    q_rob = lambda w, h: h * fd.assemble((w - uinf) * ds_rob) if tags_rob else 0.0
    q_grad = lambda w: fd.assemble(-KAPPA * fd.dot(fd.grad(w), n) * fd.ds)

    saida = pathlib.Path(a.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    outfile = fd.VTKFile(str(saida.parent / (saida.name + ".pvd"))) if a.pvd_cada else None
    csv = open(saida.parent / (saida.name + ".csv"), "w")
    col_fim = "Q_dirichlet" if tags_dir else "residuo_balanco"
    csv.write(f"time,u_mean,u_max,u_min,Q_in,Q_out_robin,Q_out_grad,{col_fim},energia_J\n")

    def escreve(t, w, Qin, Qrob, Qd):
        Iu = int_u(w)
        csv.write(f"{t:.6g},{Iu / V_h:.6f},{w.dat.data_ro.max():.6f},{w.dat.data_ro.min():.6f},"
                  f"{Qin:.6f},{Qrob:.6f},{q_grad(w):.6f},{Qd:.6e},"
                  f"{RHOCP * (Iu - a.u_inf * V_h):.6f}\n")

    escreve(0.0, u_, RHOCP * f_val(0.0) * V_h, q_rob(u_, hc_val(0.0)), 0.0)
    if outfile:
        uh.assign(u_)
        outfile.write(uh, time=0.0)

    tempos_perfil = sorted(a.perfil_radial or [])
    if 0.0 in tempos_perfil:
        perfil_radial(u_, 0.0, t0, t1, saida)

    passo, t = 0, 0.0
    n_passos = int(round(a.T / dt))
    while passo < n_passos:
        t_old, t = t, (passo + 1) * dt
        hn, hl = hc_val(t), hc_val(t_old)
        f_now.assign(f_val(t)); f_last.assign(f_val(t_old))
        h_last.assign(hl); h_mix.assign(th * hn + (1.0 - th) * hl)

        E_old = int_u(u_)
        Qrob_old = q_rob(u_, hl)
        solver_para(hn).solve()

        # balanço discreto: rho cp d/dt int u = Q_in^theta - Q_robin^theta - Q_pontas
        Qin = RHOCP * f_val(t) * V_h
        Qin_th = RHOCP * V_h * (th * f_val(t) + (1 - th) * f_val(t_old))
        Qrob = q_rob(uh, hn)
        Qrob_th = th * Qrob + (1 - th) * Qrob_old
        dEdt = RHOCP * (int_u(uh) - E_old) / dt
        Qd = Qin_th - Qrob_th - dEdt
        u_.assign(uh)
        passo += 1

        escreve(t, uh, Qin, Qrob, Qd)
        if outfile and passo % a.pvd_cada == 0:
            outfile.write(uh, time=t)
        for tp in [tp for tp in tempos_perfil if abs(tp - t) < 0.5 * dt]:
            perfil_radial(uh, t, t0, t1, saida)

        umax = abs(uh.dat.data_ro).max()
        if not np.isfinite(umax) or umax > a.limite_explosao:
            print(f"t = {t:.5g}: max|u| = {umax:.3e} > {a.limite_explosao:g}, parando (instável).")
            break
        if passo % max(1, n_passos // 20) == 0:
            print(f"t = {t:8.4f} s  u_mean = {int_u(uh) / V_h:9.4f}  Q_in = {Qin:9.2f}  "
                  f"Q_robin = {Qrob:9.2f}  {col_fim} = {Qd:.3e}", flush=True)
    csv.close()


def perfil_radial(w, t, t0, t1, saida, n_pts=41):
    """u ao longo de um diâmetro da seção em s = (t0+t1)/2, na direção da normal principal."""
    s = 0.5 * (t0 + t1)
    c = A_HELICE * np.array([math.cos(W_HELICE * s), s, math.sin(W_HELICE * s)])
    N = np.array([-math.cos(W_HELICE * s), 0.0, -math.sin(W_HELICE * s)])
    rho = np.linspace(-0.98 * R_TUBE, 0.98 * R_TUBE, n_pts)
    pts = [tuple(c + r * N) for r in rho]
    vals = w.at(pts, tolerance=1e-10, dont_raise=True)
    arq = saida.parent / f"{saida.name}_perfil_t={t:g}.csv"
    with open(arq, "w") as fh:
        fh.write("rho_m,u\n")
        for r, val in zip(rho, vals):
            fh.write(f"{r:.6e},{'nan' if val is None else f'{float(val):.6f}'}\n")


def espectro(Vh, u, v, ds_rob, bcs, a):
    """lambda_min e lambda_max de M^-1 A sem os graus de Dirichlet, para h_c de água e de ar."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    def csr(form):
        P = fd.assemble(form).petscmat
        ip, ind, val = P.getValuesCSR()
        return sp.csr_matrix((val, ind, ip), shape=P.getSize())

    livres = np.ones(Vh.dim(), dtype=bool)
    for bc in bcs:
        livres[bc.nodes] = False
    M = csr(u * v * fd.dx)[livres][:, livres]
    K = csr(ALPHA * fd.inner(fd.grad(u), fd.grad(v)) * fd.dx)[livres][:, livres]
    B = csr(u * v * ds_rob)[livres][:, livres] / RHOCP

    linhas = ["fase,h_c,lambda_min,lambda_max,razao,dt_crit_explicito"]
    for fase, hc in (("agua", a.hc_agua), ("ar", a.hc_ar)):
        A_ = (K + hc * B).tocsc()
        lmax = spla.eigsh(A_, k=1, M=M.tocsc(), which="LM", return_eigenvectors=False)[0]
        lmin = spla.eigsh(A_, k=1, M=M.tocsc(), sigma=0.0, which="LM",
                          return_eigenvectors=False)[0]
        linhas.append(f"{fase},{hc},{lmin:.6e},{lmax:.6e},{lmax / lmin:.6e},{2.0 / lmax:.6e}")
        print(f"[{fase}] lambda_min = {lmin:.4e} 1/s, lambda_max = {lmax:.4e} 1/s, "
              f"razão = {lmax / lmin:.3e}, dt_c (Euler explícito/Heun) = {2.0 / lmax:.4e} s")
    arq = pathlib.Path(a.saida).parent / (pathlib.Path(a.saida).name + "_espectro.csv")
    arq.write_text("\n".join(linhas) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--malha", default="meshes/helix_M2.msh")
    ap.add_argument("--t0", type=float, default=None, help="só se a malha não tiver .json")
    ap.add_argument("--t1", type=float, default=None, help="só se a malha não tiver .json")
    ap.add_argument("--cenario", choices=CENARIOS, default="dirichlet")
    ap.add_argument("--grau", type=int, default=1, help="grau dos elementos de Lagrange")
    ap.add_argument("--theta", type=float, default=1.0, help="0 EE, 0.5 CN, 1 EI")
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--T", type=float, default=20.0, help="tempo final [s]")
    ap.add_argument("--t-desliga", type=float, default=2.0, help="fim do aquecimento [s]")
    ap.add_argument("--tensao", choices=("densidade", "fixa"), default="densidade",
                    help="densidade: U = U_ref L/L_ref (q''' do pôster); fixa: U = U_ref")
    ap.add_argument("--U-ref", type=float, default=127.0, help="tensão RMS de referência [V]")
    ap.add_argument("--fator-potencia", type=float, default=1.0,
                    help="multiplica q''' (útil no cenário isolada_robin)")
    ap.add_argument("--hc-agua", type=float, default=15000.0)
    ap.add_argument("--hc-ar", type=float, default=50.0)
    ap.add_argument("--u0", type=float, default=20.0)
    ap.add_argument("--u-inf", type=float, default=20.0)
    ap.add_argument("--u-pontas", type=float, default=20.0)
    ap.add_argument("--solver", choices=tuple(PARAMS_SOLVER), default="lu",
                    help="lu: MUMPS direto; cg: CG + BoomerAMG (malhas grandes)")
    ap.add_argument("--autovalores", action="store_true")
    ap.add_argument("--perfil-radial", type=float, nargs="*", default=None,
                    help="instantes em que salvar o perfil radial, ex.: 0 1 2 20")
    ap.add_argument("--pvd-cada", type=int, default=0, help="salva .pvd a cada N passos (0 = não)")
    ap.add_argument("--limite-explosao", type=float, default=1e4)
    ap.add_argument("--saida", default="resultados/run")
    main(ap.parse_args())
