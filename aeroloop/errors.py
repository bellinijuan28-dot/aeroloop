"""Exception hierarchy for aeroloop.

Engineering rule #1 of this project: fail loudly. Every failure mode that can
silently corrupt a result gets its own exception type so that callers cannot
accidentally swallow it with a broad ``except Exception``, and so that the
provenance database can record *why* a design was rejected rather than storing
a plausible-looking number of unknown origin.

Never catch :class:`AeroloopError` without re-raising or recording the failure.
"""

from __future__ import annotations


class AeroloopError(Exception):
    """Base class for all aeroloop failures."""


class ConfigError(AeroloopError):
    """Configuration is missing, malformed, or internally inconsistent."""


class GeometryError(AeroloopError):
    """Geometry failed a hard requirement (watertight, manifold, orientation)."""


class MeshError(AeroloopError):
    """Mesh generation or mesh quality checks failed."""


class SolverError(AeroloopError):
    """The CFD solver failed to run to completion."""


class ConvergenceError(AeroloopError):
    """The solver ran but did not reach an acceptable converged state.

    A design that raises this is marked ``INVALID`` in the provenance database.
    It is never assigned a drag coefficient: an unconverged run has no Cd, only
    the last value the iteration happened to stop at.
    """


class ReferenceDataError(AeroloopError):
    """Reference/experimental data is missing, unverified, or not citable.

    Raised when validation is attempted against a reference value whose primary
    source could not be confirmed. Validating against a number of unknown
    provenance produces a validation report that is worse than no report.
    """


class GateError(AeroloopError):
    """An operation was blocked because the Phase-0 validation gate is not passing."""


class ProvenanceError(AeroloopError):
    """The provenance database is inconsistent or a required record is absent."""
