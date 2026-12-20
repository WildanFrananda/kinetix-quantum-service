namespace Kinetix.Quantum.Types {
    struct MutualExclusionPair {
        First : Int,
        Second : Int,
    }

    struct PromoStackSpec {
        NumPromos : Int,
        RequiredIndices : Int[],
        ForbiddenIndices : Int[],
        Exclusions : MutualExclusionPair[],
    }
}
