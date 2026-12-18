# Resistor helicoidal: malhas e simulações do relatório

Código usado no relatório final do pôster do calor (equação do calor no fio
helicoidal de NiCr, método theta, Firedrake).

| Arquivo | O que faz |
|---|---|
| `mesh_helix.py` | gera a malha tetraédrica do fio (gmsh/OCC) e grava `<malha>.json` com as estatísticas |
| `resistor_relatorio.py` | resolve a equação do calor (cenários `dirichlet`, `neumann`, `isolada_robin`), grava CSV temporal, `.pvd` e perfis radiais; `--autovalores` calcula o espectro de M⁻¹A |
| `perfil_axial.py` | lê o `.pvd` e amostra u ao longo do eixo do fio; `--modo pontas` amostra 4 cm a partir de cada ponta e o fio inteiro |
| `perfil_radial_vtk.py` | perfil radial na seção central a partir do `.pvd` (para malhas grandes, sem `Function.at`) |
| `meshes/*.json` | estatísticas das malhas usadas (os `.msh` não estão no repositório: regenere com os comandos abaixo) |

Tags físicas da malha: 1 volume, 2 lateral, 3 seção inicial, 4 seção final.

## Ambiente

Firedrake 2026.10 com PETSc 3.26. Na máquina do relatório:

```bash
source /home/blue/usp/elementos-finitos/ativar-firedrake.sh
```

O script exporta `PETSC_DIR`, `PETSC_ARCH`, `HDF5_MPI=ON`,
`OMPI_MCA_btl=self,vader` (sem isso `import firedrake` trava) e
`OMP_NUM_THREADS=1`, e ativa o venv. Também é preciso `pip install vtk` para
`VTKFile` e para os scripts de perfil.

## Malhas

Hélice γ(s) = 0,01 (cos 10s, s, sin 10s), raio do fio 0,5 mm.

```bash
# hélice completa (s em [-10, 10], ~2,01 m), comparação de refinamento
python mesh_helix.py --t0 -10 --t1 10 --h 4e-4    -o meshes/helix_M1.msh   # pôster: 129k tets, ~16 s
python mesh_helix.py --t0 -10 --t1 10 --h 2.5e-4  -o meshes/helix_F2.msh   # 539k tets, ~1 min, 0,9 GB
python mesh_helix.py --t0 -10 --t1 10 --h 1.25e-4 -o meshes/helix_F3.msh   # 3,8M tets, ~6,5 min, 3,4 GB

# hélice curta (s em [-1, 1], ~0,2 m) e refinada
python mesh_helix.py --t0 -1 --t1 1 --h 1.25e-4 -o meshes/helix_M2.msh     # 382k tets, ~19 s
```

## Série curta: comparação de malhas usada no relatório

A comparação de refinamento do relatório é feita na hélice curta (s em [-1, 1],
L = 0,201 m). Com `--tensao densidade` (padrão) a tensão cai para
U = 127 · L/L_pôster = 12,7 V, mantendo q''' = 3,6966e9 W/m³ do pôster.

```bash
python mesh_helix.py --t0 -1 --t1 1 --h 4e-4    -o meshes/helix_S1.msh   # mesmo h do pôster: 12,9k tets, 1 s
python mesh_helix.py --t0 -1 --t1 1 --h 2.5e-4  -o meshes/helix_S2.msh   # 54k tets, 3 s
python mesh_helix.py --t0 -1 --t1 1 --h 1.25e-4 -o meshes/helix_M2.msh   # 382k tets, 19 s
python mesh_helix.py --t0 -1 --t1 1 --h 8e-5    -o meshes/helix_S4.msh   # 1,44M tets, 63 s, 1,1 GB

for m in S1 S2 M2 S4; do for c in dirichlet neumann; do
  python resistor_relatorio.py --malha meshes/helix_$m.msh --cenario $c \
      --perfil-radial 1 2 20 --pvd-cada 50 --saida resultados/${m}_$c
done; done
python perfil_axial.py --modo pontas --casos S1_dirichlet S1_neumann S2_dirichlet S2_neumann \
    M2_dirichlet M2_neumann S4_dirichlet S4_neumann
```

Todas com LU (MUMPS). Custo por passo: S1 ~0,01 s, S2 ~0,02 s, M2 ~0,08 s,
S4 ~0,3 s com pico de 2,7 GB (as seis rodadas S cabem juntas em ~7 GB).
Nos dados do relatório a M2 aparece com o prefixo `M2c_`.

## Hélice completa (s em [-10, 10]): M1 do pôster e F2

M1 continua como referência do pôster. A F3 (h = 1,25e-4 no fio inteiro, 3,8M
tets) foi interrompida em t = 5 s quando a comparação passou para a série curta;
seus dados não estão no repositório.

## Simulações (Euler implícito, dt = 0,02 s, T = 20 s, aquecimento até 2 s)

Por padrão a tensão é ajustada ao comprimento (`--tensao densidade`), mantendo a
densidade de potência do pôster em qualquer malha.

```bash
# M1 e F2: solver direto (MUMPS), padrão --solver lu
for m in M1 F2; do for c in dirichlet neumann; do
  python resistor_relatorio.py --malha meshes/helix_$m.msh --cenario $c \
      --perfil-radial 1 2 20 --pvd-cada 50 --saida resultados/${m}_$c
done; done

# F3: 870k graus de liberdade, LU não cabe na memória -> CG + BoomerAMG
for c in dirichlet neumann; do
  python resistor_relatorio.py --malha meshes/helix_F3.msh --cenario $c \
      --solver cg --pvd-cada 50 --saida resultados/F3_$c
done
python perfil_radial_vtk.py F3_dirichlet F3_neumann --tempos 1 2 20
```

Custo medido: M1 ~0,05 s/passo, F2 ~0,2 s/passo (1,3 GB), F3 com CG
~9–10 s/passo e ~4,5 GB (cerca de 3 h por cenário). Na F3 não use
`--perfil-radial` (o `Function.at` monta um índice espacial de 3,8M células e
estoura a memória): o perfil radial sai do `.pvd` com `perfil_radial_vtk.py`.

Perfis ao longo do fio (linha central, 4 cm a partir de cada ponta, e o fio
inteiro com 2001 pontos em t = 2 e 20 s):

```bash
python perfil_axial.py --modo pontas --casos M1_dirichlet M1_neumann F2_dirichlet F2_neumann F3_dirichlet F3_neumann
```

Use nomes de saída sem ponto (`F2_neumann`, não `F2_0.02`).

## Outros cenários e diagnósticos

```bash
python resistor_relatorio.py --malha meshes/helix_M2.msh --cenario isolada_robin --fator-potencia 0.03
python resistor_relatorio.py --malha meshes/helix_M2.msh --cenario neumann --autovalores --T 0
python resistor_relatorio.py --malha meshes/helix_M2.msh --cenario neumann --theta 0 --dt 9.72e-5 --T 0.05
```

`--theta`: 0 Euler explícito, 0,5 Crank–Nicolson, 1 Euler implícito.

Os dados usados nas figuras do relatório estão em `monograph/doc/report/dados/`.
