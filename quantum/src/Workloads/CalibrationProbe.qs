namespace Kinetix.Quantum.Workloads {
    import Std.Math.PI;
    import Kinetix.Quantum.Primitives.PrepareBellPair;
    import Kinetix.Quantum.Primitives.PrepareGhzOnCouplingTree;
    import Kinetix.Quantum.Primitives.RotateMeasurementBasis;
    import Kinetix.Quantum.Primitives.MeasureRegisterZ;

    operation BellProbe() : Result[] {
        use qs = Qubit[2];
        PrepareBellPair(qs[0], qs[1]);
        return MeasureRegisterZ(qs);
    }

    operation Ghz4Probe() : Result[] {
        use qs = Qubit[4];
        PrepareGhzOnCouplingTree(qs, [(0, 1), (0, 3), (3, 2)]);
        return MeasureRegisterZ(qs);
    }

    operation ChshCircuit(thetaA : Double, thetaB : Double) : Result[] {
        use qs = Qubit[2];
        PrepareBellPair(qs[0], qs[1]);
        RotateMeasurementBasis(thetaA, qs[0]);
        RotateMeasurementBasis(thetaB, qs[1]);
        return MeasureRegisterZ(qs);
    }

    operation ChshAB() : Result[] {
        return ChshCircuit(0.0, PI() / 4.0);
    }

    operation ChshABPrime() : Result[] {
        return ChshCircuit(0.0, -PI() / 4.0);
    }

    operation ChshAPrimeB() : Result[] {
        return ChshCircuit(PI() / 2.0, PI() / 4.0);
    }

    operation ChshAPrimeBPrime() : Result[] {
        return ChshCircuit(PI() / 2.0, -PI() / 4.0);
    }
}
