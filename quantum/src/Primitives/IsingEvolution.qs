namespace Kinetix.Quantum.Primitives {
    import Kinetix.Quantum.Types.IsingHamiltonian;

    operation ApplyIsingCostLayer(
        gamma : Double,
        hamiltonian : IsingHamiltonian,
        register : Qubit[]
    ) : Unit is Adj + Ctl {
        for coupling in hamiltonian.Couplings {
            let angle = 2.0 * gamma * coupling.Weight;
            if angle != 0.0 {
                Rzz(angle, register[coupling.Left], register[coupling.Right]);
            }
        }
        for idx in 0..Length(hamiltonian.LinearTerms) - 1 {
            let angle = 2.0 * gamma * hamiltonian.LinearTerms[idx];
            if angle != 0.0 {
                Rz(angle, register[idx]);
            }
        }
    }

    operation ApplyXMixerLayer(
        beta : Double,
        register : Qubit[]
    ) : Unit is Adj + Ctl {
        let angle = 2.0 * beta;
        if angle != 0.0 {
            for qubit in register {
                Rx(angle, qubit);
            }
        }
    }
}
