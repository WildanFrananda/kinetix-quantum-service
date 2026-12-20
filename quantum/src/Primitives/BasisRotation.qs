namespace Kinetix.Quantum.Primitives {
    operation RotateMeasurementBasis(angle : Double, target : Qubit) : Unit is Adj + Ctl {
        if angle != 0.0 {
            Ry(-angle, target);
        }
    }
}
