"""Steganalysis Defense & Robustness Package (Milestone 3)

Provides spatial domain steganalysis evaluation tools, SRM / SubSRM feature extraction,
statistical classification pipelines (Ridge & FLD Ensemble), and channel degradation simulation
(JPEG compression, Gaussian noise, impulse noise, blur) with BER measurement and
AES-256-GCM authenticated tamper-evidence verification.
"""

from __future__ import annotations

from src.steganalysis.evaluator import (
    DetectionMetrics,
    compute_detection_metrics,
    compute_roc_curve,
    compute_deflection_coefficient,
    compute_minimal_average_decision_error,
)
from src.steganalysis.robustness import (
    DegradationType,
    AuthenticationStatus,
    DegradationResult,
    apply_jpeg_compression,
    apply_gaussian_noise,
    apply_salt_and_pepper_noise,
    apply_gaussian_blur,
    calculate_carrier_bit_error_rate,
    calculate_payload_bit_error_rate,
    evaluate_degraded_extraction,
    simulate_channel_attack,
    JPEG_MIN_QUALITY,
    JPEG_MAX_QUALITY,
    GAUSSIAN_NOISE_MIN_SIGMA,
    GAUSSIAN_NOISE_MAX_SIGMA,
    SALT_PEPPER_MIN_DENSITY,
    SALT_PEPPER_MAX_DENSITY,
    GAUSSIAN_BLUR_MIN_SIGMA,
    GAUSSIAN_BLUR_MAX_SIGMA,
)
from src.steganalysis.filters import (
    ResidualFilter,
    SRM_FILTER_BANK,
    SRM_FILTER_NAMES,
    build_srm_filter_bank,
)
from src.steganalysis.srm_extractor import (
    SRMFeatureExtractor,
    SUB_SRM_FILTER_NAMES,
    compute_quantized_residual,
    extract_symmetrized_cooccurrence,
    get_symmetry_lut,
)
from src.steganalysis.classifier import (
    BaseSRMClassifier,
    SRMRidgeClassifier,
    SRMFLDEnsemble,
    save_classifier_checkpoint,
    load_classifier_checkpoint,
)
from src.steganalysis.dataset_manager import (
    PairedDatasetSplit,
    split_paired_indices,
    generate_pipeline_test_dataset,
    check_research_dataset_availability,
)

__all__ = [
    # Metrics and evaluation
    "DetectionMetrics",
    "compute_detection_metrics",
    "compute_roc_curve",
    "compute_deflection_coefficient",
    "compute_minimal_average_decision_error",
    # Channel robustness
    "DegradationType",
    "AuthenticationStatus",
    "DegradationResult",
    "apply_jpeg_compression",
    "apply_gaussian_noise",
    "apply_salt_and_pepper_noise",
    "apply_gaussian_blur",
    "calculate_carrier_bit_error_rate",
    "calculate_payload_bit_error_rate",
    "evaluate_degraded_extraction",
    "simulate_channel_attack",
    "JPEG_MIN_QUALITY",
    "JPEG_MAX_QUALITY",
    "GAUSSIAN_NOISE_MIN_SIGMA",
    "GAUSSIAN_NOISE_MAX_SIGMA",
    "SALT_PEPPER_MIN_DENSITY",
    "SALT_PEPPER_MAX_DENSITY",
    "GAUSSIAN_BLUR_MIN_SIGMA",
    "GAUSSIAN_BLUR_MAX_SIGMA",
    # SRM Filters
    "ResidualFilter",
    "SRM_FILTER_BANK",
    "SRM_FILTER_NAMES",
    "build_srm_filter_bank",
    # SRM Extractor
    "SRMFeatureExtractor",
    "SUB_SRM_FILTER_NAMES",
    "compute_quantized_residual",
    "extract_symmetrized_cooccurrence",
    "get_symmetry_lut",
    # Classifiers and Checkpointing
    "BaseSRMClassifier",
    "SRMRidgeClassifier",
    "SRMFLDEnsemble",
    "save_classifier_checkpoint",
    "load_classifier_checkpoint",
    # Dataset Management
    "PairedDatasetSplit",
    "split_paired_indices",
    "generate_pipeline_test_dataset",
    "check_research_dataset_availability",
]
