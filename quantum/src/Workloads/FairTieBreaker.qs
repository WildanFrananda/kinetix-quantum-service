namespace Kinetix.Quantum.Workloads {
    import Kinetix.Quantum.Primitives.MeasureRegisterZ;

    operation SampleUniformBits(numBits : Int) : Result[] {
        use qs = Qubit[numBits];
        for idx in 0..numBits - 1 {
            H(qs[idx]);
        }
        return MeasureRegisterZ(qs);
    }
}
