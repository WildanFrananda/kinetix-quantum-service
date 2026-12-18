namespace Kinetix.Quantum.Workloads {
    import Kinetix.Quantum.Engines.RunQaoa;
    import Kinetix.Quantum.Types.IsingCoupling;
    import Kinetix.Quantum.Types.IsingHamiltonian;
    import Kinetix.Quantum.Types.QaoaSchedule;

    operation RunIsingQaoa(
        numQubits : Int,
        linearTerms : Double[],
        couplingLefts : Int[],
        couplingRights : Int[],
        couplingWeights : Double[],
        gammas : Double[],
        betas : Double[]
    ) : Result[] {
        mutable couplings : IsingCoupling[] = [];
        for idx in 0..Length(couplingLefts) - 1 {
            set couplings += [
                new IsingCoupling {
                    Left = couplingLefts[idx],
                    Right = couplingRights[idx],
                    Weight = couplingWeights[idx],
                }
            ];
        }
        let hamiltonian = new IsingHamiltonian {
            NumQubits = numQubits,
            LinearTerms = linearTerms,
            Couplings = couplings,
        };
        let schedule = new QaoaSchedule {
            Gammas = gammas,
            Betas = betas,
        };
        return RunQaoa(hamiltonian, schedule);
    }
}
