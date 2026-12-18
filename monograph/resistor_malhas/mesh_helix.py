"""
Malha tetraédrica do fio helicoidal, parametrizada (relatório final).

Generaliza monograph/src/mesh.py: mesma construção (spline OCC + addPipe com
Frenet) e as MESMAS tags físicas, para que resistor_relatorio.py funcione com
qualquer malha gerada aqui.

Curva central:  gamma(s) = A (cos(W s), s, sin(W s)),  s em [T0, T1]
Raio do fio:    R_TUBE = 0.5 mm

Tags físicas
    1  Volume         interior do fio
    2  Lateral        superfície lateral
    3  Section_Start  seção transversal em s = T0
    4  Section_End    seção transversal em s = T1

Malhas do relatório
    M1 (original, pôster):  python mesh_helix.py --t0 -10 --t1 10 --h 4e-4    -o meshes/helix_M1.msh
    M2 (curta e refinada):  python mesh_helix.py --t0 -1  --t1 1  --h 1.25e-4 -o meshes/helix_M2.msh
    M3 (opcional, 3o nível): python mesh_helix.py --t0 -1 --t1 1  --h 1e-4    -o meshes/helix_M3.msh

Além do .msh, grava <saida>.json com as estatísticas usadas na comparação
entre malhas (nº de nós e tetraedros, volume e área lateral discretos contra
os exatos, arestas mín./máx., qualidade dos elementos).
"""

import argparse
import json
import math
import pathlib

import gmsh
import numpy as np

# Parâmetros fixos da geometria (iguais a monograph/src/mesh.py)
A = 0.01          # escala
W = 10.0          # frequência
R_TUBE = 0.0005   # raio do tubo
PTS_POR_UNIDADE = 100   # pontos da spline por unidade de s (2000 em [-10, 10])

# Tolerâncias da classificação das fronteiras
TOL = 1e-5
ANG_TOL = 1e-4

TAG_VOLUME, TAG_LATERAL, TAG_START, TAG_END = 1, 2, 3, 4


def gamma(t):
    return A * np.array([np.cos(W * t), t, np.sin(W * t)])


def dgamma(t):
    return A * np.array([-W * np.sin(W * t), 1.0, W * np.cos(W * t)])


def unit_tangent(t):
    v = dgamma(t)
    return v / np.linalg.norm(v)


def comprimento(t0, t1):
    """Comprimento exato da hélice: |gamma'| = A sqrt(W^2 + 1) é constante."""
    return (t1 - t0) * A * math.sqrt(W**2 + 1.0)


def _estatisticas(t0, t1, h):
    """Estatísticas da malha 3D já gerada (modelo gmsh ainda aberto)."""
    _, coords, _ = gmsh.model.mesh.getNodes()
    xyz = coords.reshape(-1, 3)
    tipos, tags_el, nos_el = gmsh.model.mesh.getElements(3)
    tets = np.concatenate([t for tp, t in zip(tipos, tags_el) if tp == 4])
    con = np.concatenate([n for tp, n in zip(tipos, nos_el) if tp == 4]).reshape(-1, 4)

    tag_para_idx = {int(tg): i for i, tg in enumerate(gmsh.model.mesh.getNodes()[0])}
    idx = np.vectorize(tag_para_idx.get)(con)
    p = xyz[idx]                                   # (n_tet, 4, 3)
    vol = np.abs(np.einsum("ij,ij->i", p[:, 1] - p[:, 0],
                           np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))) / 6.0
    arestas = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    comp = np.stack([np.linalg.norm(p[:, a] - p[:, b], axis=1) for a, b in arestas], axis=1)

    # área lateral discreta: triângulos do grupo físico 2
    area_lat = 0.0
    for ent in gmsh.model.getEntitiesForPhysicalGroup(2, TAG_LATERAL):
        tps, _, nds = gmsh.model.mesh.getElements(2, ent)
        for tp, nd in zip(tps, nds):
            if tp != 2:
                continue
            q = xyz[np.vectorize(tag_para_idx.get)(nd.reshape(-1, 3))]
            area_lat += 0.5 * np.linalg.norm(
                np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1).sum()

    qual = np.asarray(gmsh.model.mesh.getElementQualities(tets, "minSICN"))
    L = comprimento(t0, t1)
    V_ex = math.pi * R_TUBE**2 * L
    Alat_ex = 2 * math.pi * R_TUBE * L
    V_h = float(vol.sum())
    return {
        "t0": t0, "t1": t1, "h_alvo": h,
        "comprimento_m": L,
        "voltas": (t1 - t0) * W / (2 * math.pi),
        "n_nos": int(xyz.shape[0]),
        "n_tetraedros": int(len(tets)),
        "aresta_min_m": float(comp.min()),
        "aresta_max_m": float(comp.max()),
        "aresta_media_m": float(comp.mean()),
        "elementos_no_raio_aprox": R_TUBE / float(comp.mean()),
        "volume_discreto_m3": V_h,
        "volume_exato_m3": V_ex,
        "erro_rel_volume": (V_h - V_ex) / V_ex,
        "area_lateral_discreta_m2": float(area_lat),
        "area_lateral_exata_m2": Alat_ex,
        "erro_rel_area_lateral": (area_lat - Alat_ex) / Alat_ex,
        "qualidade_minSICN_min": float(qual.min()),
        "qualidade_minSICN_media": float(qual.mean()),
    }


def construir(t0=-1.0, t1=1.0, h=1.25e-4, saida="meshes/helix_M2.msh",
              n_pts=None, msh2=False, gui=False):
    n_pts = n_pts or max(200, int(PTS_POR_UNIDADE * (t1 - t0)))
    saida = pathlib.Path(saida)
    saida.parent.mkdir(parents=True, exist_ok=True)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.add("helix")
    occ = gmsh.model.occ

    pts = [occ.addPoint(*gamma(t)) for t in np.linspace(t0, t1, n_pts)]
    wire = occ.addWire([occ.addSpline(pts)])
    disc = occ.addDisk(*gamma(t0), R_TUBE, R_TUBE, zAxis=list(dgamma(t0)))
    tube = occ.addPipe([(2, disc)], wire, "Frenet")
    occ.remove([(2, disc)], recursive=True)
    occ.synchronize()

    vols = [tag for dim, tag in tube if dim == 3]
    gmsh.model.addPhysicalGroup(3, vols, TAG_VOLUME, name="Volume")

    bnd = gmsh.model.getBoundary([(3, v) for v in vols], oriented=False, recursive=False)
    tg0, tg1 = unit_tangent(t0), unit_tangent(t1)
    p0, p1 = gamma(t0), gamma(t1)
    lateral, start, end = [], [], []
    for dim, tag in bnd:
        if dim != 2:
            continue
        com = np.array(occ.getCenterOfMass(dim, tag))
        v0, v1 = com - p0, com - p1
        d0, d1 = abs(v0 @ tg0), abs(v1 @ tg1)
        r0 = np.linalg.norm(v0 - (v0 @ tg0) * tg0)
        r1 = np.linalg.norm(v1 - (v1 @ tg1) * tg1)
        if d0 < TOL and r0 < R_TUBE * (1 + ANG_TOL):
            start.append(tag)
        elif d1 < TOL and r1 < R_TUBE * (1 + ANG_TOL):
            end.append(tag)
        else:
            lateral.append(tag)
    if not (start and end and lateral):
        gmsh.finalize()
        raise RuntimeError("Não foi possível classificar as fronteiras "
                           f"(start={start}, end={end}, lateral={len(lateral)}).")

    gmsh.model.addPhysicalGroup(2, lateral, TAG_LATERAL, name="Lateral")
    gmsh.model.addPhysicalGroup(2, start, TAG_START, name="Section_Start")
    gmsh.model.addPhysicalGroup(2, end, TAG_END, name="Section_End")

    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.model.mesh.generate(3)
    if msh2:
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.write(str(saida))

    est = _estatisticas(t0, t1, h)
    est["arquivo"] = saida.name
    saida.with_suffix(".json").write_text(json.dumps(est, indent=2, ensure_ascii=False))
    for k, v in est.items():
        print(f"{k:28s} {v}")

    if gui:
        gmsh.fltk.run()
    gmsh.finalize()
    return est


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t0", type=float, default=-1.0, help="início do parâmetro s (padrão -1)")
    ap.add_argument("--t1", type=float, default=1.0, help="fim do parâmetro s (padrão 1)")
    ap.add_argument("--h", type=float, default=1.25e-4, help="tamanho dos elementos (padrão 1.25e-4)")
    ap.add_argument("--n-pts", type=int, default=None, help="pontos da spline (padrão 100 por unidade de s)")
    ap.add_argument("--msh2", action="store_true", help="salva em MSH 2.2")
    ap.add_argument("--gui", action="store_true", help="abre a GUI do gmsh")
    ap.add_argument("-o", "--saida", default="meshes/helix_M2.msh")
    a = ap.parse_args()
    construir(a.t0, a.t1, a.h, a.saida, a.n_pts, a.msh2, a.gui)
