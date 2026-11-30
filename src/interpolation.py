import numpy as np


class InterpolatorSuite:
    """
    Custom OOP polynomial interpolation suite implementing Lagrange and
    Newton divided-difference interpolants over Uniform and Chebyshev nodes.
    """

    @staticmethod
    def uniform_nodes(a, b, n):
        """Generate n+1 equally spaced nodes on [a, b] for degree-n polynomial."""
        return np.linspace(a, b, n + 1)

    @staticmethod
    def chebyshev_nodes(a, b, n):
        """
        Generate n+1 Chebyshev-Gauss-Lobatto / Chebyshev roots mapped onto [a, b]
        to minimize Runge oscillation near interval endpoints.
        """
        k = np.arange(n + 1)
        x_cheb = np.cos((2 * k + 1) * np.pi / (2 * (n + 1)))
        # Map from [-1, 1] to [a, b] in ascending order
        nodes = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb
        return np.sort(nodes)

    @staticmethod
    def lagrange_eval(x_nodes, y_nodes, x_eval):
        """
        Evaluate degree-n Lagrange interpolating polynomial at points x_eval.
        """
        x_nodes = np.asarray(x_nodes, dtype=float)
        y_nodes = np.asarray(y_nodes, dtype=float)
        x_eval_arr = np.atleast_1d(np.asarray(x_eval, dtype=float))

        n = len(x_nodes)
        p_eval = np.zeros_like(x_eval_arr, dtype=float)

        for i in range(n):
            L_i = np.ones_like(x_eval_arr, dtype=float)
            for j in range(n):
                if i != j:
                    L_i *= (x_eval_arr - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
            p_eval += y_nodes[i] * L_i

        return float(p_eval) if np.ndim(x_eval) == 0 else p_eval

    @staticmethod
    def newton_divided_diff_coeffs(x_nodes, y_nodes):
        """
        Compute Newton divided-difference coefficient table and return top diagonal.
        """
        x_nodes = np.asarray(x_nodes, dtype=float)
        n = len(x_nodes)
        dd_table = np.zeros((n, n), dtype=float)
        dd_table[:, 0] = np.asarray(y_nodes, dtype=float)

        for j in range(1, n):
            for i in range(n - j):
                dd_table[i, j] = (dd_table[i + 1, j - 1] - dd_table[i, j - 1]) / (
                    x_nodes[i + j] - x_nodes[i]
                )
        return dd_table[0, :]

    def newton_eval(self, x_nodes, y_nodes, x_eval):
        """
        Evaluate degree-n Newton interpolating polynomial via nested Horner's form.
        """
        x_nodes = np.asarray(x_nodes, dtype=float)
        coeffs = self.newton_divided_diff_coeffs(x_nodes, y_nodes)
        x_eval_arr = np.atleast_1d(np.asarray(x_eval, dtype=float))

        n = len(coeffs)
        p_eval = np.full_like(x_eval_arr, coeffs[-1], dtype=float)
        for k in range(n - 2, -1, -1):
            p_eval = p_eval * (x_eval_arr - x_nodes[k]) + coeffs[k]

        return float(p_eval) if np.ndim(x_eval) == 0 else p_eval

    @staticmethod
    def error_metrics(y_true, y_pred):
        """Compute L_inf (max pointwise) and L_2 (RMS) interpolation errors."""
        diff = np.abs(np.asarray(y_true) - np.asarray(y_pred))
        return {
            "max_error": float(np.max(diff)),
            "rms_error": float(np.sqrt(np.mean(diff ** 2))),
        }
