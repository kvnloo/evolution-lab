"""AODL TPU-native searchable policy optimization kernel (MAP-Elites + Contextual ES + Theory Loop)."""
from .codec import (
    BASELINE_SEED_GENOME,
    GAMMA_LEGAL_MASK,
    GENE_CARDS,
    GENE_SPEC,
    LANES,
    MAX_CARD,
    NUM_GENES,
    NUM_LANES,
    build_gamma_legal_mask,
    check_gamma_legal,
    decode_lane_gene_to_hotl,
    encode_hotl_to_lane_gene,
    gene_to_dict,
)
from .theory_loop import THEORY_PRESETS, run_theory_loop

__all__ = [
    "BASELINE_SEED_GENOME",
    "GAMMA_LEGAL_MASK",
    "GENE_CARDS",
    "GENE_SPEC",
    "LANES",
    "MAX_CARD",
    "NUM_GENES",
    "NUM_LANES",
    "THEORY_PRESETS",
    "build_gamma_legal_mask",
    "check_gamma_legal",
    "decode_lane_gene_to_hotl",
    "encode_hotl_to_lane_gene",
    "gene_to_dict",
    "run_theory_loop",
]
