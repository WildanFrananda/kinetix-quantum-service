namespace Kinetix.Quantum.Oracles {
    import Std.Arrays.Mapped;
    import Kinetix.Quantum.Primitives.ApplyMultiControlledZ;
    import Kinetix.Quantum.Types.PromoStackSpec;

    function CollectConditionQubits(
        spec : PromoStackSpec,
        register : Qubit[],
        clauseAncillas : Qubit[]
    ) : Qubit[] {
        let requiredQubits = Mapped(idx -> register[idx], spec.RequiredIndices);
        let forbiddenQubits = Mapped(idx -> register[idx], spec.ForbiddenIndices);
        return requiredQubits + forbiddenQubits + clauseAncillas;
    }

    operation ApplyPromoStackPhaseOracle(
        spec : PromoStackSpec,
        register : Qubit[]
    ) : Unit is Adj {
        let numExclusions = Length(spec.Exclusions);
        use clauseAncillas = Qubit[numExclusions];
        let conditionQubits = CollectConditionQubits(spec, register, clauseAncillas);
        within {
            for idx in spec.ForbiddenIndices {
                X(register[idx]);
            }
            for e in 0..numExclusions - 1 {
                let pair = spec.Exclusions[e];
                X(clauseAncillas[e]);
                CCNOT(register[pair.First], register[pair.Second], clauseAncillas[e]);
            }
        } apply {
            if Length(conditionQubits) > 0 {
                ApplyMultiControlledZ(conditionQubits);
            }
        }
    }
}
