namespace Kinetix.Quantum.Engines {
    import Kinetix.Quantum.Primitives.ApplyUniformSuperposition;
    import Kinetix.Quantum.Primitives.ApplyIsingCostLayer;
    import Kinetix.Quantum.Primitives.ApplyXMixerLayer;
    import Kinetix.Quantum.Primitives.MeasureRegisterZ;
    import Kinetix.Quantum.Types.IsingHamiltonian;
    import Kinetix.Quantum.Types.QaoaSchedule;

    operation RunQaoa(
        hamiltonian : IsingHamiltonian,
        schedule : QaoaSchedule
    ) : Result[] {
        use register = Qubit[hamiltonian.NumQubits];
        ApplyUniformSuperposition(register);
        let depth = Length(schedule.Gammas);
        for layer in 0..depth - 1 {
            ApplyIsingCostLayer(schedule.Gammas[layer], hamiltonian, register);
            ApplyXMixerLayer(schedule.Betas[layer], register);
        }
        return MeasureRegisterZ(register);
    }
}
