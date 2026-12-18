namespace Kinetix.Quantum.Primitives {
    operation MeasureRegisterZ(register : Qubit[]) : Result[] {
        mutable results = [];
        for qubit in register {
            set results += [MResetZ(qubit)];
        }
        return results;
    }
}
