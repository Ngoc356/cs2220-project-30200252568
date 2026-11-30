import numpy as np


class RootFinderSuite:
    """
    Custom OOP suite for nonlinear equation root finding f(x) = 0:
    Bisection, Secant, and Newton-Raphson methods with convergence-order tracking.
    """

    @staticmethod
    def empirical_convergence_order(history, root_exact):
        """
        Estimate empirical order of convergence p from |e_{k+1}| ~ C * |e_k|^p.
        Returns the mean slope across the asymptotic convergence regime.
        """
        errs = np.abs(np.asarray(history, dtype=float) - root_exact)
        errs = errs[errs > 1e-15]  # Filter out machine-precision floor
        if len(errs) < 4:
            return np.nan

        # Use last 3-4 clean steps before machine precision saturation
        log_e = np.log10(errs[:-1])
        log_e_next = np.log10(errs[1:])
        if len(log_e) >= 3:
            slope, _ = np.polyfit(log_e[-3:], log_e_next[-3:], 1)
            return float(slope)
        return float((log_e_next[-1] - log_e_next) / (log_e[-1] - log_e))

    def bisection(self, f, a, b, tol=1e-12, max_iter=200):
        """
        Find root of f(x) = 0 on bracket [a, b] using Bisection method.
        """
        fa = f(a)
        fb = f(b)
        if fa * fb > 0:
            raise ValueError(f"Root not bracketed on [{a}, {b}]: f(a)={fa}, f(b)={fb}")

        history = []
        c = a
        for _ in range(max_iter):
            c = 0.5 * (a + b)
            fc = f(c)
            history.append(c)

            if abs(fc) < tol or 0.5 * (b - a) < tol:
                break

            if fa * fc < 0:
                b = c
                fb = fc
            else:
                a = c
                fa = fc

        return {
            "method": "Bisection",
            "root": float(c),
            "f_val": float(f(c)),
            "iterations": len(history),
            "history": np.array(history),
        }

    def secant(self, f, x0, x1, tol=1e-12, max_iter=200):
        """
        Find root of f(x) = 0 using Secant method from two initial guesses x0, x1.
        """
        f0 = f(x0)
        f1 = f(x1)
        history = [x0, x1]

        for _ in range(max_iter):
            if abs(f1 - f0) < 1e-15:
                break
            x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
            f2 = f(x2)
            history.append(x2)

            if abs(f2) < tol and abs(x2 - x1) < tol:
                x1 = x2
                break

            x0, f0 = x1, f1
            x1, f1 = x2, f2

        return {
            "method": "Secant",
            "root": float(x1),
            "f_val": float(f(x1)),
            "iterations": len(history) - 2,
            "history": np.array(history),
        }

    def newton_raphson(self, f, df, x0, tol=1e-12, max_iter=100):
        """
        Find root of f(x) = 0 using Newton-Raphson method with analytical derivative df.
        """
        x = float(x0)
        history = [x]

        for _ in range(max_iter):
            fx = f(x)
            dfx = df(x)
            if abs(dfx) < 1e-15:
                raise ZeroDivisionError(f"Derivative near zero at x = {x}")

            x_next = x - fx / dfx
            history.append(x_next)

            if abs(f(x_next)) < tol and abs(x_next - x) < tol:
                x = x_next
                break
            x = x_next

        return {
            "method": "Newton-Raphson",
            "root": float(x),
            "f_val": float(f(x)),
            "iterations": len(history) - 1,
            "history": np.array(history),
        }
