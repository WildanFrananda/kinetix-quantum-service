namespace Kinetix.Quantum.Primitives {
    import Std.Arrays.Most;
    import Std.Arrays.Tail;

    operation ApplyUniformSuperposition(register : Qubit[]) : Unit is Adj + Ctl {
        for qubit in register {
            H(qubit);
        }
    }

    operation ApplyMultiControlledZ(register : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(register);
        if n == 1 {
            Z(register[0]);
        } elif n >= 2 {
            Controlled Z(Most(register), Tail(register));
        }
    }

    operation ApplyGroverDiffusion(register : Qubit[]) : Unit is Adj + Ctl {
        within {
            ApplyUniformSuperposition(register);
            for qubit in register {
                X(qubit);
            }
        } apply {
            ApplyMultiControlledZ(register);
        }
    }
}
