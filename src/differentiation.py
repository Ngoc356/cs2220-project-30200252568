import numpy as np


class DifferentiationAnalyzer:
    """
    Custom OOP numerical differentiation, step-size h-sweep floating-point
    error analyzer, and Taylor polynomial approximation suite.
    """

    @staticmethod
    def forward_diff_1st(f, t, h):
        """First-order forward difference O(h) for f'(t)."""
        return (f(t + h) - f(t)) / h

    @staticmethod
    def backward_diff_1st(f, t, h):
        """First-order backward difference O(h) for f'(t)."""
        return (f(t) - f(t - h)) / h

    @staticmethod
    def central_diff_1st(f, t, h):
        """Second-order central difference O(h^2) for f'(t)."""
        return (f(t + h) - f(t - h)) / (2.0 * h)

    @staticmethod
    def central_diff_2nd(f, t, h):
        """Second-order central difference O(h^2) for f''(t)."""
        return (f(t + h) - 2.0 * f(t) + f(t - h)) / (h ** 2)

    def h_sweep_analysis(self, f, df_exact, t0=1.0, h_min=1e-12, h_max=1e-1, num_points=60):
        """
        Sweep step size h logarithmically from h_min to h_max at t = t0 to expose
        truncation error vs. IEEE-754 floating-point round-off error (U-curve).
        """
        h_vals = np.logspace(np.log10(h_min), np.log10(h_max), num_points)
        exact_val = df_exact(t0)

        err_fwd = np.abs(self.forward_diff_1st(f, t0, h_vals) - exact_val)
        err_bwd = np.abs(self.backward_diff_1st(f, t0, h_vals) - exact_val)
        err_cen = np.abs(self.central_diff_1st(f, t0, h_vals) - exact_val)

        return {
            "h": h_vals,
            "err_forward": err_fwd,
            "err_backward": err_bwd,
            "err_central": err_cen,
            "opt_h_forward": float(h_vals[np.argmin(err_fwd)]),
            "min_err_forward": float(np.min(err_fwd)),
            "opt_h_central": float(h_vals[np.argmin(err_cen)]),
            "min_err_central": float(np.min(err_cen)),
        }

    @staticmethod
    def taylor_approximation(model, t_eval, t0, order=2):
        """
        Evaluate 2nd-, 3rd-, or 4th-order Taylor polynomial of C(t) expanded around t0.
        """
        if order not in (2, 3, 4):
            raise ValueError("Taylor order must be 2, 3, or 4.")

        dt = np.asarray(t_eval, dtype=float) - t0
        c0 = model.concentration(t0)
        c1 = model.dC_dt(t0)
        c2 = model.d2C_dt2(t0)

        approx = c0 + c1 * dt + 0.5 * c2 * (dt ** 2)
        if order >= 3:
            c3 = model.d3C_dt3(t0)
            approx = approx + (c3 / 6.0) * (dt ** 3)
        if order == 4:
            c4 = model.d4C_dt4(t0)
            approx = approx + (c4 / 24.0) * (dt ** 4)

        return float(approx) if np.ndim(t_eval) == 0 else approx
