class QuantumDomainError(Exception):
    pass


class InvalidStateTransitionError(QuantumDomainError):
    pass


class QubitLimitExceededError(QuantumDomainError):
    pass


class BudgetLimitExceededError(QuantumDomainError):
    pass


class UnsupportedQirInstructionError(QuantumDomainError):
    pass


class InvalidQirModuleError(QuantumDomainError):
    pass


class QpuUnavailableError(QuantumDomainError):
    pass


class SubmitUnknownError(QuantumDomainError):
    pass


class JobNotFoundError(QuantumDomainError):
    pass


class ArtifactNotFoundError(QuantumDomainError):
    pass


class InvalidConfigurationError(QuantumDomainError):
    pass


class ShadowFeedUnavailableError(QuantumDomainError):
    pass
