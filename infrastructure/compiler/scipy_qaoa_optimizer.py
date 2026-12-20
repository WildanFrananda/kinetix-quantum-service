import math
import time
from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from application.ports.qaoa_optimizer import QaoaOptimizerPort, QaoaWarmStartResult
from domain.ising_model import IsingHamiltonian


class ScipyQaoaWarmStartOptimizer(QaoaOptimizerPort):
    def optimize(
        self,
        hamiltonian: IsingHamiltonian,
        depth_p: int,
    ) -> QaoaWarmStartResult:
        started = time.perf_counter()
        n = hamiltonian.num_qubits
        cost_diagonal = self._build_cost_diagonal(hamiltonian)
        eval_counter = [0]

        def objective(params: NDArray[np.float64]) -> float:
            eval_counter[0] += 1
            gammas = params[:depth_p]
            betas = params[depth_p:]
            return self._expected_energy(n, cost_diagonal, gammas, betas)

        initial_guesses: List[List[float]] = [
            [0.35 + 0.15 * i for i in range(depth_p)]
            + [0.40 - 0.10 * i for i in range(depth_p)],
            [0.75 + 0.10 * i for i in range(depth_p)]
            + [0.25 + 0.10 * i for i in range(depth_p)],
            [-0.40 - 0.10 * i for i in range(depth_p)]
            + [0.35 for _ in range(depth_p)],
        ]

        best_energy = math.inf
        best_params = np.array(initial_guesses[0], dtype=np.float64)

        for guess in initial_guesses:
            result = minimize(
                objective,
                np.array(guess, dtype=np.float64),
                method="COBYLA",
                options={"maxiter": 80, "rhobeg": 0.25},
            )
            candidate_energy = float(result.fun)
            if candidate_energy < best_energy:
                best_energy = candidate_energy
                best_params = np.array(result.x, dtype=np.float64)

        elapsed = time.perf_counter() - started
        gammas_tuple: Tuple[float, ...] = tuple(
            float(best_params[i]) for i in range(depth_p)
        )
        betas_tuple: Tuple[float, ...] = tuple(
            float(best_params[depth_p + i]) for i in range(depth_p)
        )
        return QaoaWarmStartResult(
            gammas=gammas_tuple,
            betas=betas_tuple,
            predicted_energy=best_energy,
            optimizer_evaluations=eval_counter[0],
            duration_seconds=elapsed,
        )

    def _build_cost_diagonal(
        self,
        hamiltonian: IsingHamiltonian,
    ) -> NDArray[np.float64]:
        n = hamiltonian.num_qubits
        dim = 1 << n
        indices = np.arange(dim, dtype=np.int64)
        spins = np.empty((n, dim), dtype=np.float64)
        for qubit in range(n):
            shift = n - 1 - qubit
            bits = (indices >> shift) & 1
            spins[qubit] = 1.0 - 2.0 * bits.astype(np.float64)

        diagonal = np.full(dim, hamiltonian.constant_offset, dtype=np.float64)
        for idx, h_val in enumerate(hamiltonian.linear_terms):
            if h_val != 0.0:
                diagonal += h_val * spins[idx]
        for coupling in hamiltonian.couplings:
            if coupling.weight != 0.0:
                diagonal += coupling.weight * spins[coupling.left] * spins[coupling.right]
        return diagonal

    def _expected_energy(
        self,
        num_qubits: int,
        cost_diagonal: NDArray[np.float64],
        gammas: NDArray[np.float64],
        betas: NDArray[np.float64],
    ) -> float:
        dim = 1 << num_qubits
        state = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)
        depth = len(gammas)

        for layer in range(depth):
            gamma = float(gammas[layer])
            beta = float(betas[layer])
            state *= np.exp(-1j * gamma * cost_diagonal)
            cos_b = math.cos(beta)
            sin_b = -1j * math.sin(beta)
            tensor = state.reshape((2,) * num_qubits)
            for axis in range(num_qubits):
                moved = np.moveaxis(tensor, axis, 0)
                s0 = moved[0].copy()
                s1 = moved[1].copy()
                moved[0] = cos_b * s0 + sin_b * s1
                moved[1] = sin_b * s0 + cos_b * s1
                tensor = np.moveaxis(moved, 0, axis)
            state = tensor.reshape(dim)

        probs = np.abs(state) ** 2
        return float(np.dot(probs, cost_diagonal))
