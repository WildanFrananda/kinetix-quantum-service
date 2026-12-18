namespace Kinetix.Quantum.Primitives {
    operation PrepareBellPair(q0 : Qubit, q1 : Qubit) : Unit is Adj + Ctl {
        H(q0);
        CNOT(q0, q1);
    }

    operation PrepareGhzState(register : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(register);
        if n > 0 {
            H(register[0]);
            for idx in 1..n - 1 {
                CNOT(register[idx - 1], register[idx]);
            }
        }
    }

    operation PrepareGhzOnCouplingTree(
        register : Qubit[],
        edges : (Int, Int)[]
    ) : Unit is Adj + Ctl {
        if Length(register) > 0 {
            H(register[0]);
            for (controlIdx, targetIdx) in edges {
                CNOT(register[controlIdx], register[targetIdx]);
            }
        }
    }
}
