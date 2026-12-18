namespace Kinetix.Quantum.Workloads {
    import Kinetix.Quantum.Engines.RunGroverSearch;
    import Kinetix.Quantum.Types.MutualExclusionPair;
    import Kinetix.Quantum.Types.PromoStackSpec;
    import Kinetix.Quantum.Oracles.ApplyPromoStackPhaseOracle;

    operation SearchPromoStack(
        numPromos : Int,
        requiredIndices : Int[],
        forbiddenIndices : Int[],
        exclusionFirsts : Int[],
        exclusionSeconds : Int[],
        iterations : Int
    ) : Result[] {
        mutable exclusions : MutualExclusionPair[] = [];
        for idx in 0..Length(exclusionFirsts) - 1 {
            set exclusions += [
                new MutualExclusionPair {
                    First = exclusionFirsts[idx],
                    Second = exclusionSeconds[idx],
                }
            ];
        }
        let spec = new PromoStackSpec {
            NumPromos = numPromos,
            RequiredIndices = requiredIndices,
            ForbiddenIndices = forbiddenIndices,
            Exclusions = exclusions,
        };
        return RunGroverSearch(
            numPromos,
            iterations,
            ApplyPromoStackPhaseOracle(spec, _)
        );
    }
}
