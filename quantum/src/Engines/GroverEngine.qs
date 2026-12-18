namespace Kinetix.Quantum.Engines {
    import Kinetix.Quantum.Primitives.ApplyUniformSuperposition;
    import Kinetix.Quantum.Primitives.ApplyGroverDiffusion;
    import Kinetix.Quantum.Primitives.MeasureRegisterZ;

    operation RunGroverSearch(
        numQubits : Int,
        iterations : Int,
        phaseOracle : (Qubit[] => Unit is Adj)
    ) : Result[] {
        use register = Qubit[numQubits];
        ApplyUniformSuperposition(register);
        for _ in 1..iterations {
            phaseOracle(register);
            ApplyGroverDiffusion(register);
        }
        return MeasureRegisterZ(register);
    }
}
