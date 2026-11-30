import time
import numpy as np


class LinearSolverSuite:
    """
    Custom OOP implementation of direct and iterative linear solvers for A * x = b.
    All numerical algorithms are written from scratch using NumPy arrays.
    """

    @staticmethod
    def residual_norm(A, x, b):
        """Compute Euclidean 2-norm of the residual ||A*x - b||_2."""
        r = A @ x - b
        return float(np.sqrt(np.sum(r ** 2)))

    @staticmethod
    def condition_number_2(A):
        """Compute 2-norm condition number cond_2(A) = sigma_max / sigma_min."""
        singular_values = np.linalg.svd(A, compute_uv=False)
        return float(singular_values[0] / singular_values[-1])

    # -------------------------------------------------------------------------
    # 1. Direct Solver: Gaussian Elimination with Partial Pivoting
    # -------------------------------------------------------------------------
    def gaussian_elimination_pivoting(self, A, b):
        """
        Solve A * x = b using Gaussian elimination with scaled/partial pivoting.
        """
        t_start = time.perf_counter()
        A_work = np.array(A, dtype=float, copy=True)
        b_work = np.array(b, dtype=float, copy=True)
        n = len(b_work)

        # Forward elimination with partial pivoting
        for k in range(n - 1):
            pivot_idx = k + int(np.argmax(np.abs(A_work[k:, k])))
            if abs(A_work[pivot_idx, k]) < 1e-15:
                raise ValueError("Matrix is singular or nearly singular.")

            if pivot_idx != k:
                A_work[[k, pivot_idx]] = A_work[[pivot_idx, k]]
                b_work[[k, pivot_idx]] = b_work[[pivot_idx, k]]

            for i in range(k + 1, n):
                factor = A_work[i, k] / A_work[k, k]
                A_work[i, k:] -= factor * A_work[k, k:]
                b_work[i] -= factor * b_work[k]

        # Back substitution
        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            sum_ax = np.dot(A_work[i, i + 1 :], x[i + 1 :])
            x[i] = (b_work[i] - sum_ax) / A_work[i, i]

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "method": "Gaussian Elimination (Pivoting)",
            "x": x,
            "iterations": 0,
            "residual": self.residual_norm(A, x, b),
            "runtime_ms": elapsed_ms,
        }

    # -------------------------------------------------------------------------
    # 2. Direct Solver: LU Factorization with Partial Pivoting (PA = LU)
    # -------------------------------------------------------------------------
    def lu_factorization(self, A, b):
        """
        Solve A * x = b via Doolittle PA = LU decomposition, followed by
        forward substitution (L*y = P*b) and back substitution (U*x = y).
        """
        t_start = time.perf_counter()
        U = np.array(A, dtype=float, copy=True)
        n = U.shape[0]
        L = np.eye(n, dtype=float)
        P = np.eye(n, dtype=float)

        for k in range(n - 1):
            pivot_idx = k + int(np.argmax(np.abs(U[k:, k])))
            if abs(U[pivot_idx, k]) < 1e-15:
                raise ValueError("Matrix is singular; LU factorization failed.")

            if pivot_idx != k:
                U[[k, pivot_idx]] = U[[pivot_idx, k]]
                P[[k, pivot_idx]] = P[[pivot_idx, k]]
                if k > 0:
                    L[[k, pivot_idx], :k] = L[[pivot_idx, k], :k]

            for i in range(k + 1, n):
                L[i, k] = U[i, k] / U[k, k]
                U[i, k:] -= L[i, k] * U[k, k:]

        # Forward substitution: L * y = P * b
        pb = P @ b
        y = np.zeros(n, dtype=float)
        for i in range(n):
            y[i] = pb[i] - np.dot(L[i, :i], y[:i])

        # Back substitution: U * x = y
        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - np.dot(U[i, i + 1 :], x[i + 1 :])) / U[i, i]

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "method": "LU Factorization (PA=LU)",
            "x": x,
            "iterations": 0,
            "residual": self.residual_norm(A, x, b),
            "runtime_ms": elapsed_ms,
        }

    # -------------------------------------------------------------------------
    # 3. Iterative Solver: Jacobi Method
    # -------------------------------------------------------------------------
    def jacobi(self, A, b, tol=1e-12, max_iter=5000):
        """
        Solve A * x = b using Jacobi iteration.
        Tracks residual norm at every iteration for convergence plotting.
        """
        t_start = time.perf_counter()
        n = len(b)
        x = np.zeros(n, dtype=float)
        D = np.diag(A)
        R = A - np.diagflat(D)

        history = []
        for k in range(1, max_iter + 1):
            x_new = (b - R @ x) / D
            res = self.residual_norm(A, x_new, b)
            history.append(res)

            if res < tol and np.max(np.abs(x_new - x)) < tol:
                x = x_new
                break
            x = x_new

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "method": "Jacobi Iteration",
            "x": x,
            "iterations": len(history),
            "residual": history[-1],
            "history": np.array(history),
            "runtime_ms": elapsed_ms,
        }

    # -------------------------------------------------------------------------
    # 4. Iterative Solver: Gauss-Seidel Method
    # -------------------------------------------------------------------------
    def gauss_seidel(self, A, b, tol=1e-12, max_iter=5000):
        """
        Solve A * x = b using Gauss-Seidel iteration with in-place updates.
        """
        t_start = time.perf_counter()
        n = len(b)
        x = np.zeros(n, dtype=float)

        history = []
        for k in range(1, max_iter + 1):
            x_old = x.copy()
            for i in range(n):
                s1 = np.dot(A[i, :i], x[:i])
                s2 = np.dot(A[i, i + 1 :], x_old[i + 1 :])
                x[i] = (b[i] - s1 - s2) / A[i, i]

            res = self.residual_norm(A, x, b)
            history.append(res)

            if res < tol and np.max(np.abs(x - x_old)) < tol:
                break

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "method": "Gauss-Seidel",
            "x": x,
            "iterations": len(history),
            "residual": history[-1],
            "history": np.array(history),
            "runtime_ms": elapsed_ms,
        }

    # -------------------------------------------------------------------------
    # 5. Iterative Solver: Successive Over-Relaxation (SOR)
    # -------------------------------------------------------------------------
    def sor(self, A, b, omega=1.15, tol=1e-12, max_iter=5000):
        """
        Solve A * x = b using Successive Over-Relaxation (SOR) with relaxation factor omega.
        """
        t_start = time.perf_counter()
        n = len(b)
        x = np.zeros(n, dtype=float)

        history = []
        for k in range(1, max_iter + 1):
            x_old = x.copy()
            for i in range(n):
                s1 = np.dot(A[i, :i], x[:i])
                s2 = np.dot(A[i, i + 1 :], x_old[i + 1 :])
                x_gs = (b[i] - s1 - s2) / A[i, i]
                x[i] = (1.0 - omega) * x_old[i] + omega * x_gs

            res = self.residual_norm(A, x, b)
            history.append(res)

            if res < tol and np.max(np.abs(x - x_old)) < tol:
                break

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "method": f"SOR (omega={omega:.2f})",
            "x": x,
            "iterations": len(history),
            "residual": history[-1],
            "history": np.array(history),
            "runtime_ms": elapsed_ms,
        }
