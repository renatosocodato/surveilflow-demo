# SurveilFlow Demo

[DOI 10.5281/zenodo.25418789](https://doi.org/10.5281/zenodo.25418789) · Renato Socodato · v0.1.0

**The first full Newton step fails the descent test. An eighth of that step works.** This small, standalone example shows how a sparse implicit solve behaves when the answer is known in advance.

## Reproduce the result

Use Python 3.14 in a fresh virtual environment. The reference run used Python 3.14.7 on a CPU.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python surveilflow.py
python -m unittest -v
```

Compare the output with [example.json](example.json). For 64 sites and a unit time step, 128 unknowns give 512 nonzero Jacobian entries. The six accepted fractions are 1/8, 1/2, 1, 1, 1, 1. Four trial steps were rejected. The Euclidean residual falls from 66.70 to about 2.4 × 10⁻¹⁴. Floating-point details vary. The stopping tolerance is 10⁻¹⁰. The tests also check the maximum error against a manufactured solution, every Jacobian column on a small grid, an unforced energy example and failure handling.

## One synthetic problem

A displacement-like field u and a signal s interact on a periodic unit line. All variables are dimensionless. This illustrative system is defined solely for this demo.

```
du/dt = 0.002 L u − u³ + 0.5 s + f
ds/dt = 0.006 L s − s  + 0.5 u + g
```

L is the centred periodic second difference divided by grid spacing squared. Starting at zero, choose the forcing so that one backward Euler step ends at u = 1.8 + 0.4 cos(2πx), s = 0.7 + 0.2 sin(2πx). The forcing uses the analytic discrete Fourier eigenvalue −4 n² sin²(π/n), independently of the assembled matrix. The solver chooses a step length using Armijo backtracking on half the squared norm, with coefficient 0.0001 and successive halvings. Each row of the trace records the residual before the proposed step. The final row records convergence.

The example checks one numerical technique. It contains no production code or experimental data and makes no claim about cell behaviour, time-discretisation accuracy or HPC performance.

## Em português

A primeira tentativa com o passo completo de Newton falha o critério de descida. O algoritmo aceita um oitavo do passo. Execute os comandos acima para reproduzir o exemplo sintético e comparar o resultado com example.json. A solução discreta é conhecida de antemão. Com 128 incógnitas e 512 entradas não nulas no jacobiano, seis passos aceites reduzem a norma do resíduo de 66,70 para cerca de 2,4 × 10⁻¹⁴. A tolerância é 10⁻¹⁰. O exemplo testa um método numérico e não permite inferir comportamento celular ou desempenho em supercomputadores.

Copyright 2026 Renato Socodato. Apache-2.0 applies only to the contents of this demo.
