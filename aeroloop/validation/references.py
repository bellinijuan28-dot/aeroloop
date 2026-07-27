"""Experimental reference data for the Ahmed body.

Reference data carries a verification status. Validating against a number whose
primary source cannot be named produces a report that looks authoritative and is
not, so an unverified reference is a hard error rather than a footnote: the gate
will refuse to grade a case against it.

Status meanings
---------------
``PRIMARY``
    Value read from the original publication.
``SECONDARY``
    Value quoted by a reputable third party (a published validation case, a
    benchmark database) that explicitly attributes it to a named primary source.
    Usable, but the attribution is recorded so it can be upgraded later.
``UNVERIFIED``
    No value confirmed. The gate refuses to score this case.

Experimental scatter
--------------------
Independent measurements of the same nominal configuration differ by more than
the tolerance the gate applies. Any acceptance band must therefore name the
experiment it is measured against; "within 5% of experiment" is ambiguous when
two published experiments differ by ~5% from each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from aeroloop.errors import ReferenceDataError


class ReferenceStatus(StrEnum):
    PRIMARY = "PRIMARY"
    SECONDARY = "SECONDARY"
    UNVERIFIED = "UNVERIFIED"


@dataclass(frozen=True)
class ExperimentalReference:
    """One measured reference value with its provenance."""

    quantity: str
    slant_angle_deg: float
    value: float | None
    status: ReferenceStatus
    source: str
    u_inf_m_s: float | None = None
    reynolds: float | None = None
    a_ref_m2: float | None = None
    #: Estimated experimental uncertainty as a fraction, when stated.
    uncertainty: float | None = None
    notes: str = ""

    @property
    def citable(self) -> bool:
        return self.status is not ReferenceStatus.UNVERIFIED and self.value is not None


# ---------------------------------------------------------------------------
# Ahmed body
#
# ERCOFTAC AC1-05 documents two experimental campaigns:
#   EXP-1  Ahmed, Ramm & Faltin (1984), SAE 840300. U = 60 m/s, Re_L = 4.29e6.
#          Slant angles tested: 5, 12.5, 25 and 30 degrees. 35 deg was NOT
#          measured in this campaign.
#   EXP-2  Lienhart & Becker, LSTM Erlangen, MOVA project. U = 40 m/s,
#          Re_L = 2.78e6. Slant angles 25 and 35 degrees.
# Consequently a "35 degree Ahmed body" reference is never Ahmed et al. (1984);
# attributing it to that paper is a citation error that appears widely.
# ---------------------------------------------------------------------------

AHMED_REFERENCES: tuple[ExperimentalReference, ...] = (
    ExperimentalReference(
        quantity="Cd",
        slant_angle_deg=25.0,
        value=0.299,
        status=ReferenceStatus.SECONDARY,
        source=(
            "Meile, Brenn, Reppenhagen, Lechner & Fuchs (2011), 'Experiments and "
            "numerical simulations on the aerodynamics of the Ahmed body', "
            "CFD Letters 3(1). Value as quoted by the SimFlow validation case "
            "(help.sim-flow.com/validation/ahmed-body), which attributes it to "
            "that paper."
        ),
        u_inf_m_s=40.0,
        reynolds=2.784e6,
        a_ref_m2=0.112,
        notes=(
            "Quoted from a secondary source; upgrade to PRIMARY once the paper "
            "itself is on hand. Ahmed et al. (1984) report a lower value at "
            "60 m/s for the same nominal geometry, and the difference between "
            "published experiments is comparable to the gate tolerance."
        ),
    ),
    ExperimentalReference(
        quantity="Cd",
        slant_angle_deg=35.0,
        value=None,
        status=ReferenceStatus.UNVERIFIED,
        source=(
            "ERCOFTAC AC1-05 records that the 35 deg configuration was measured "
            "by Lienhart & Becker (LSTM Erlangen, MOVA project) at 40 m/s, "
            "Re_L = 2.78e6, and by Meile et al. (2011). Neither numerical value "
            "could be retrieved from an accessible source."
        ),
        u_inf_m_s=40.0,
        reynolds=2.784e6,
        a_ref_m2=0.112,
        notes=(
            "Supply the measured Cd from Lienhart & Becker or Meile et al. via "
            "the validation config to enable scoring of this case."
        ),
    ),
)


def get_reference(
    slant_angle_deg: float,
    quantity: str = "Cd",
    overrides: dict[float, float] | None = None,
) -> ExperimentalReference:
    """Look up the reference value for a slant angle.

    Args:
        slant_angle_deg: Configuration to look up.
        quantity: Coefficient name, currently ``"Cd"``.
        overrides: Optional user-supplied ``{slant_angle: value}`` mapping, used
            to fill in references this module could not verify. An override is
            recorded as PRIMARY with the caller identified as the source, so it
            is never confused with a value shipped in this file.

    Raises:
        ReferenceDataError: If no reference exists for that configuration.
    """
    for ref in AHMED_REFERENCES:
        if ref.quantity == quantity and abs(ref.slant_angle_deg - slant_angle_deg) < 1e-9:
            if overrides and slant_angle_deg in overrides:
                return ExperimentalReference(
                    quantity=ref.quantity,
                    slant_angle_deg=ref.slant_angle_deg,
                    value=overrides[slant_angle_deg],
                    status=ReferenceStatus.PRIMARY,
                    source=f"user-supplied via validation config (was: {ref.source})",
                    u_inf_m_s=ref.u_inf_m_s,
                    reynolds=ref.reynolds,
                    a_ref_m2=ref.a_ref_m2,
                    notes="Value supplied by the operator; verify against the paper.",
                )
            return ref
    raise ReferenceDataError(
        f"no {quantity} reference for a {slant_angle_deg} deg Ahmed body"
    )


def require_citable(ref: ExperimentalReference) -> float:
    """Return the reference value, or raise if it is not citable.

    Raises:
        ReferenceDataError: If the reference is UNVERIFIED or has no value.
    """
    if not ref.citable:
        raise ReferenceDataError(
            f"the {ref.slant_angle_deg} deg Ahmed {ref.quantity} reference is "
            f"{ref.status.value} and cannot be used to score the validation gate. "
            f"{ref.notes} Source note: {ref.source}"
        )
    assert ref.value is not None
    return ref.value
