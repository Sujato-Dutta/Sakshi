"""Dual-State Phase Memory (PTD) and matched parallel/recurrent baselines."""
from .transport_phase import (
    PhaseState,
    TransportablePhaseMemoryLayer,
    apply_tpm_summary,
    blelloch_inclusive_scan_tpm,
    compose_tpm_summaries,
    diagonal_hard_two_pass,
    serial_tpm_reference,
    step_to_summary,
)
from .p15_baselines import (
    MatchedBMRULayer,
    MatchedCMRULayer,
    MatchedGRULayer,
    MatchedNFSMLayer,
    MatchedWrapperLM,
    RotaryCausalAttentionLayer,
)
from .p19_baselines import DeltaProductLayer, MinMaxRNCLayer

__all__ = [
    "PhaseState",
    "TransportablePhaseMemoryLayer",
    "compose_tpm_summaries",
    "diagonal_hard_two_pass",
    "step_to_summary",
    "apply_tpm_summary",
    "blelloch_inclusive_scan_tpm",
    "serial_tpm_reference",
    "MatchedWrapperLM",
    "MatchedGRULayer",
    "MatchedBMRULayer",
    "MatchedCMRULayer",
    "MatchedNFSMLayer",
    "RotaryCausalAttentionLayer",
    "MinMaxRNCLayer",
    "DeltaProductLayer",
]
