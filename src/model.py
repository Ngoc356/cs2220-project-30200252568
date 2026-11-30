import numpy as np


class PharmacokineticModel:
    """
    Domain model for PRJ-08: Pharmacokinetic Multi-Compartment Drug Concentration
    & Optimal Dosing Equilibrium.
    """

    def __init__(self):
        # Assigned Oral & Physiological Parameters
        self.D0 = 500.0          # Oral dose (mg)
        self.F_bio = 0.82        # Bioavailability (dimensionless)
        self.Vd = 32.0           # Volume of distribution (L) for 70 kg adult
        self.ka = 1.45           # Absorption rate constant (/h)
        self.alpha = 0.42        # Distribution/fast elimination rate (/h)
        self.beta = 0.085        # Terminal elimination rate (/h)

        # Therapeutic Window Thresholds (mg/L)
        self.MEC = 4.0           # Minimum Effective Concentration
        self.MTC = 16.0          # Minimum Toxic Concentration

        # Steady-state Infusion Rate (mg/h)
        self.Q_in = 35.0

        # Compartment Names for 5-Compartment Physiological Model
        self.compartments_5 = [
            "GI Tract",
            "Central Plasma",
            "Peripheral Muscle",
            "Liver",
            "Kidneys",
        ]

    # -------------------------------------------------------------------------
    # Two-Compartment Oral Bateman Plasma Concentration & Analytical Derivatives
    # -------------------------------------------------------------------------
    def concentration(self, t, dose_multiplier=1.0):
        """
        Compute plasma concentration C(t) in mg/L for t in [0, 24] h.
        C(t) = dose_multiplier * [14.8*exp(-0.42*t) + 7.2*exp(-0.085*t) - 22.0*exp(-1.45*t)]
        """
        t_arr = np.asarray(t, dtype=float)
        c_val = dose_multiplier * (
            14.8 * np.exp(-self.alpha * t_arr)
            + 7.2 * np.exp(-self.beta * t_arr)
            - 22.0 * np.exp(-self.ka * t_arr)
        )
        return float(c_val) if np.ndim(t) == 0 else c_val

    def dC_dt(self, t, dose_multiplier=1.0):
        """First analytical derivative C'(t) in mg/(L*h)."""
        t_arr = np.asarray(t, dtype=float)
        dc = dose_multiplier * (
            -14.8 * self.alpha * np.exp(-self.alpha * t_arr)
            - 7.2 * self.beta * np.exp(-self.beta * t_arr)
            + 22.0 * self.ka * np.exp(-self.ka * t_arr)
        )
        return float(dc) if np.ndim(t) == 0 else dc

    def d2C_dt2(self, t, dose_multiplier=1.0):
        """Second analytical derivative C''(t) in mg/(L*h^2)."""
        t_arr = np.asarray(t, dtype=float)
        d2c = dose_multiplier * (
            14.8 * (self.alpha ** 2) * np.exp(-self.alpha * t_arr)
            + 7.2 * (self.beta ** 2) * np.exp(-self.beta * t_arr)
            - 22.0 * (self.ka ** 2) * np.exp(-self.ka * t_arr)
        )
        return float(d2c) if np.ndim(t) == 0 else d2c

    def d3C_dt3(self, t, dose_multiplier=1.0):
        """Third analytical derivative C'''(t) for Taylor expansion."""
        t_arr = np.asarray(t, dtype=float)
        d3c = dose_multiplier * (
            -14.8 * (self.alpha ** 3) * np.exp(-self.alpha * t_arr)
            - 7.2 * (self.beta ** 3) * np.exp(-self.beta * t_arr)
            + 22.0 * (self.ka ** 3) * np.exp(-self.ka * t_arr)
        )
        return float(d3c) if np.ndim(t) == 0 else d3c

    def d4C_dt4(self, t, dose_multiplier=1.0):
        """Fourth analytical derivative C^(4)(t) for 4th-order Taylor expansion."""
        t_arr = np.asarray(t, dtype=float)
        d4c = dose_multiplier * (
            14.8 * (self.alpha ** 4) * np.exp(-self.alpha * t_arr)
            + 7.2 * (self.beta ** 4) * np.exp(-self.beta * t_arr)
            - 22.0 * (self.ka ** 4) * np.exp(-self.ka * t_arr)
        )
        return float(d4c) if np.ndim(t) == 0 else d4c

    # -------------------------------------------------------------------------
    # Workstream A: 5-Compartment & 15-Compartment Steady-State Linear Systems
    # -------------------------------------------------------------------------
    def build_5compartment_system(self, hepatic_impairment=0.0):
        """
        Construct the 5x5 steady-state mass-balance system A * C = b.
        Inter-organ clearance rates Q_ij are within [0.05, 0.80] L/h.
        Total external elimination (Hepatic + Renal + GI loss) equals Q_in = 35 mg/h.

        Parameters
        ----------
        hepatic_impairment : float
            Fractional reduction in hepatic clearance (0.0 = normal, 0.5 = 50% impaired).

        Returns
        -------
        A : ndarray (5, 5)
            Strictly diagonally dominant transfer/clearance matrix (L/h).
        b : ndarray (5,)
            External infusion vector (mg/h).
        cl_ext : ndarray (5,)
            External elimination clearance vector per compartment (L/h) for mass-balance check.
        """
        if not (0.0 <= hepatic_impairment < 1.0):
            raise ValueError("hepatic_impairment must be in [0.0, 1.0).")

        # Inter-organ transfer clearances Q_ij (from compartment i to j, in L/h)
        # All values strictly within assigned range [0.05, 0.80] L/h
        Q = np.array([
            [0.00, 0.75, 0.00, 0.25, 0.00],  # 0: GI Tract -> Plasma (0.75), Liver first-pass (0.25)
            [0.10, 0.00, 0.65, 0.70, 0.80],  # 1: Central Plasma -> GI, Muscle, Liver, Kidneys
            [0.00, 0.60, 0.00, 0.05, 0.05],  # 2: Peripheral Muscle -> Plasma, Liver, Kidneys
            [0.05, 0.55, 0.05, 0.00, 0.15],  # 3: Liver -> GI (bile), Plasma, Muscle, Kidneys
            [0.00, 0.50, 0.05, 0.05, 0.00],  # 4: Kidneys -> Plasma, Muscle, Liver
        ], dtype=float)

        # External irreversible clearance from organs (L/h)
        cl_gi = 0.15
        cl_plasma = 0.10
        cl_muscle = 0.05
        cl_liver = 0.75 * (1.0 - hepatic_impairment)  # Hepatic metabolism reduced by impairment
        cl_kidney = 0.80                               # Renal excretion

        cl_ext = np.array([cl_gi, cl_plasma, cl_muscle, cl_liver, cl_kidney], dtype=float)

        # Assemble matrix A:
        # Row i: (Sum_j Q_ij + cl_ext_i) * C_i - Sum_j (Q_ji * C_j) = b_i
        n = 5
        A = np.zeros((n, n), dtype=float)
        for i in range(n):
            A[i, i] = np.sum(Q[i, :]) + cl_ext[i]
            for j in range(n):
                if i != j:
                    A[i, j] = -Q[j, i]

        # Steady-state infusion Q_in = 35.0 mg/h enters Central Plasma (index 1)
        b = np.zeros(n, dtype=float)
        b[1] = self.Q_in

        return A, b, cl_ext

    def build_15compartment_system(self, hepatic_impairment=0.0):
        """
        Construct an extended 15-compartment tissue-perfusion network A * C = b
        for iterative solver scalability benchmarking (Jacobi, Gauss-Seidel, SOR).
        """
        n = 15
        rng = np.random.default_rng(seed=2220)  # Fixed seed for full reproducibility

        # Generate sparse physiological inter-tissue perfusion rates in [0.05, 0.60] L/h
        Q = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i != j and (abs(i - j) <= 3 or i == 1 or j == 1):
                    Q[i, j] = rng.uniform(0.08, 0.45)

        # External clearances across organs (Compartment 1: Plasma, 3: Liver, 4: Kidneys)
        cl_ext = np.full(n, 0.12, dtype=float)
        cl_ext[1] = 0.25
        cl_ext[3] = 0.80 * (1.0 - hepatic_impairment)
        cl_ext[4] = 0.85

        A = np.zeros((n, n), dtype=float)
        for i in range(n):
            A[i, i] = np.sum(Q[i, :]) + cl_ext[i]
            for j in range(n):
                if i != j:
                    A[i, j] = -Q[j, i]

        b = np.zeros(n, dtype=float)
        b[1] = self.Q_in  # 35.0 mg/h central plasma infusion

        return A, b, cl_ext
