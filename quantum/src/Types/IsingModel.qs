namespace Kinetix.Quantum.Types {
    struct IsingCoupling {
        Left : Int,
        Right : Int,
        Weight : Double,
    }

    struct IsingHamiltonian {
        NumQubits : Int,
        LinearTerms : Double[],
        Couplings : IsingCoupling[],
    }

    struct QaoaSchedule {
        Gammas : Double[],
        Betas : Double[],
    }
}
