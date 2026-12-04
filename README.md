# CS 2220 Final Project (PRJ-08): Pharmacokinetic Multi-Compartment Drug Concentration & Optimal Dosing Equilibrium

**Course:** CS 2220 — Numerical Methods in Computing (TROY-CS 2220 A)  
**Institution:** Troy University  
**Student:** Tôn Nữ Mỹ Ngọc (Roster #08)  
**Student ID:** `30200252568`  
**Domain:** Biomedical Engineering & Computational Pharmacology

---

## 1. Project Overview

Clinical drug dosing regimens must maintain plasma drug concentrations strictly between the **Minimum Effective Concentration (\(\text{MEC} = 4.0\text{ mg/L}\))** and the **Minimum Toxic Concentration (\(\text{MTC} = 16.0\text{ mg/L}\))**. This project implements an end-to-end, Object-Oriented Programming (OOP) computational pharmacokinetics platform in Python/NumPy from scratch to model oral antibiotic absorption, multi-organ steady-state equilibrium, therapeutic-window timing, sparse clinical blood-draw reconstruction, and numerical differentiation stability.

### Assigned Physiological & Model Parameters

- **Oral Dose & Bioavailability:** \(D*0 = 500\text{ mg}\), \(F*{\text{bio}} = 0.82\), \(V_d = 32.0\text{ L}\) (70 kg adult model)
- **Bateman Plasma Concentration Model (\(t \in [0, 24]\text{ h}\)):**

\[C(t) = 14.8e^{-0.42t} + 7.2e^{-0.085t} - 22.0e^{-1.45t} \quad [\text{mg/L}]\]

- **Steady-State Infusion Rate:** \(Q\_{\text{in}} = 35.0\text{ mg/h}\) across 5 physiological compartments (GI Tract, Central Plasma, Peripheral Muscle, Liver, Kidneys)

---

## 2. Repository Architecture

```text
cs2220-project-30200252568/
├── README.md                                              # Project overview, setup guide & key findings
├── requirements.txt                                       # Required Python packages
├── src/                                                   # Custom numerical solvers (written from scratch)
│   ├── model.py                                           # PharmacokineticModel class & compartmental matrices
│   ├── linear_solvers.py                                  # Gaussian Elimination (pivoting), LU, Jacobi, GS, SOR
│   ├── root_finders.py                                    # Bisection, Secant, Newton-Raphson & convergence order
│   ├── interpolation.py                                   # Lagrange, Newton divided differences & Chebyshev nodes
│   └── differentiation.py                                 # Forward/backward/central differences, h-sweep & Taylor
├── notebooks/
│   └── main_analysis.ipynb                                # Executed end-to-end computational workflow
├── data/                                                  # Exported Pandas CSV summary tables
├── figures/                                               # 6 Matplotlib PNGs (300 DPI) + 1 Bokeh HTML simulator
└── report/
    └── 08_30200252568_Ton_Nu_My_Ngoc_Final_Report.docx    # Final 15–20 page academic project report
```

---

## 3. Installation & Reproducibility Instructions

To reproduce all CSV datasets, verification benchmarks, high-resolution figures, and the interactive Bokeh dashboard from scratch:

```bash
# 1. Clone the public repository
git clone https://github.com
cd cs2220-project-30200252568

# 2. Install required dependencies
pip install -r requirements.txt

# 3. Execute the Jupyter Notebook top-to-bottom
jupyter nbconvert --to notebook --execute notebooks/main_analysis.ipynb --inplace
```

---

## 4. Key Numerical Findings & Verification Benchmarks

All custom numerical algorithms were verified against analytical derivatives, physical mass-conservation laws, and NumPy reference solvers:

| Workstream & Benchmark                               | Numerical Result                                                                                    | Verification Status                     |
| :--------------------------------------------------- | :-------------------------------------------------------------------------------------------------- | :-------------------------------------- | -------------------- | --------------------- |
| **Initial Plasma Boundary Condition**                | $C(0) = 0.0000000000000000\text{ mg/L}$                                                             | Passed ($< 10^{-15}$)                   |
| **5-Compartment Steady-State Conservation**          | $\sum \text{CL}_{\text{ext},i} C_i = 35.000000000000\text{ mg/h}$                                   | Passed ($= Q_{\text{in}}$)              |
| **Peak Concentration & Time ($C'(t)=0$)**            | $t_{\text{peak}} = 1.6626\text{ h}$, $C_{\max} = 11.4648\text{ mg/L}$                               | Passed ($                               | C'(t\_{\text{peak}}) | < 10^{-12}, C'' < 0$) |
| **Therapeutic Window ($C(t) \ge 4.0\text{ mg/L}$)**  | $t_{\text{on}} = 0.2546\text{ h}$, $t_{\text{off}} = 8.4421\text{ h}$, Duration $= 8.1875\text{ h}$ | Verified via Bisection, Secant & Newton |
| **Maximum Safe Dose Multiplier ($\text{MTC} = 16$)** | $1.3956\times$ ($697.79\text{ mg}$ max single oral dose)                                            | Verified                                |
| **Newton-Raphson Convergence Slope**                 | Empirical order $p \approx 2.00$                                                                    | Confirmed quadratic convergence         |
| **Chebyshev vs. Uniform Interpolation ($n=13$)**     | Eliminates late-clearance Runge oscillation ($[18, 24]\text{ h}$)                                   | Verified via Lagrange & Newton forms    |

---

## 5. Generated Visualizations (All 6 Figures)

### Fig 1: Plasma Concentration Profile & Therapeutic Window

![Fig 1 Therapeutic Window](figures/fig1_therapeutic_window.png)

### Fig 2: 5-Compartment Steady-State Organ Concentrations (Normal vs. 50% Hepatic Impairment)

![Fig 2 Organ Concentrations](figures/fig2_organ_concentrations.png)

### Fig 3: Iterative Solver Convergence on 15-Compartment Perfusion Model

![Fig 3 Iterative Convergence](figures/fig3_iterative_convergence.png)

### Fig 4: Root-Finding Error Comparison (Bisection, Secant, Newton-Raphson)

![Fig 4 Root Finding Error](figures/fig4_root_finding_error.png)

### Fig 5: Clinical Blood-Draw Interpolation (Uniform vs. Chebyshev Sampling)

![Fig 5 Interpolation Runge](figures/fig5_interpolation_runge.png)

### Fig 6: Finite-Difference Precision U-Curve & Taylor Approximations

![Fig 6 Finite Difference and Taylor](figures/fig6_fd_ucurve_taylor.png)

> **Interactive Simulator:** Download or open [`figures/bokeh_dosing_simulator.html`](figures/bokeh_dosing_simulator.html) in any modern web browser to interactively adjust oral dose multipliers and hepatic clearance impairment levels.
