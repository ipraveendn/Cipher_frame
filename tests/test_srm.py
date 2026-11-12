"""Automated tests for SRM Steganalysis pipeline (Milestone 3 — Phase 2).

Tests:
- Residual filter bank structure, shapes, categories, and normalization.
- Symmetrized co-occurrence extraction, LUT generation, and invariance.
- SubSRM vs FullSRM feature dimensions and deterministic extraction.
- SRMRidgeClassifier and SRMFLDEnsemble training, prediction, and calibrated probabilities.
- Untrained model guardrails and invalid input rejection.
- Checkpoint persistence, metadata validation, and SHA-256 corruption detection.
- Dataset manager disjoint paired splits and zero-leakage verification.
- End-to-end training and evaluation pipeline on synthetic test datasets.
"""

import os
import tempfile
import numpy as np
import pytest
from PIL import Image

from src.steganalysis.filters import (
    SRM_FILTER_BANK,
    SRM_FILTER_NAMES,
    ResidualFilter,
    build_srm_filter_bank,
)
from src.steganalysis.srm_extractor import (
    SRMFeatureExtractor,
    SUB_SRM_FILTER_NAMES,
    get_symmetry_lut,
    compute_quantized_residual,
    extract_symmetrized_cooccurrence,
)
from src.steganalysis.classifier import (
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
from src.steganalysis.evaluator import DetectionMetrics


# =====================================================================
# 1. Residual Filter Bank Tests
# =====================================================================

class TestResidualFilters:
    """Verifies the 30 SRM spatial residual filters."""

    def test_filter_bank_count_and_names(self):
        bank = build_srm_filter_bank()
        assert len(bank) == 30
        assert len(SRM_FILTER_NAMES) == 30

    def test_filter_categories(self):
        bank = SRM_FILTER_BANK
        categories = {}
        for f in bank.values():
            categories[f.order_type] = categories.get(f.order_type, 0) + 1

        # Exactly 4 1st, 4 2nd, 4 3rd, 12 edge, 6 square
        assert categories["1st"] == 4
        assert categories["2nd"] == 4
        assert categories["3rd"] == 4
        assert categories["edge"] == 12
        assert categories["square"] == 6

    def test_filter_kernel_geometry(self):
        for name, flt in SRM_FILTER_BANK.items():
            assert isinstance(flt.kernel, np.ndarray)
            assert flt.kernel.dtype == np.float32
            assert flt.shape[0] == flt.shape[1], f"Filter {name} must be square"
            assert flt.shape[0] in (3, 5), f"Filter {name} size must be 3 or 5"
            assert flt.shape[0] % 2 == 1, f"Filter {name} must have odd dimensions"

    def test_filter_normalization(self):
        flt = SRM_FILTER_BANK["edge_3x3_horizontal"]
        norm_k = flt.normalize()
        assert np.isclose(np.sum(np.abs(norm_k)), 1.0)

    def test_invalid_filter_construction(self):
        # 1D kernel
        with pytest.raises(ValueError, match="must be 2D"):
            ResidualFilter("bad", np.array([1, 2, 3]), "test", "test")

        # Non-square kernel
        with pytest.raises(ValueError, match="must be square"):
            ResidualFilter("bad", np.zeros((3, 5)), "test", "test")

        # Even dimension kernel
        with pytest.raises(ValueError, match="must have odd dimensions"):
            ResidualFilter("bad", np.zeros((4, 4)), "test", "test")


# =====================================================================
# 2. Co-occurrence and Symmetrization Tests
# =====================================================================

class TestSRMFeatureExtractor:
    """Verifies residual quantization and symmetrized co-occurrence extraction."""

    def test_symmetry_lut_dimensions(self):
        # T=2, D=4 standard SRM
        lut_2_4, n_2_4 = get_symmetry_lut(T=2, D=4)
        assert len(lut_2_4) == 5 ** 4  # 625
        assert n_2_4 == 169

        # T=1, D=4
        lut_1_4, n_1_4 = get_symmetry_lut(T=1, D=4)
        assert len(lut_1_4) == 3 ** 4  # 81
        assert n_1_4 == 25

        # T=2, D=3
        lut_2_3, n_2_3 = get_symmetry_lut(T=2, D=3)
        assert len(lut_2_3) == 5 ** 3  # 125
        assert n_2_3 == 39

    def test_residual_quantization_and_truncation_bounds(self):
        img_gray = np.full((32, 32), 128.0, dtype=np.float32)
        # Flat image through zero-sum filter produces all zeros
        flt = SRM_FILTER_BANK["2nd_order_horizontal"]
        res = compute_quantized_residual(img_gray, flt.kernel, q=1.0, T=2)
        assert np.all(res == 0)

        # High variance noisy image respects truncation bounds [-T, T]
        noisy = np.random.uniform(0, 255, (32, 32)).astype(np.float32)
        res_noisy = compute_quantized_residual(noisy, flt.kernel, q=1.0, T=2)
        assert np.all(res_noisy >= -2)
        assert np.all(res_noisy <= 2)

    def test_cooccurrence_distribution_sums_to_one(self):
        q_res = np.random.randint(-2, 3, size=(64, 64), dtype=np.int32)
        cooc = extract_symmetrized_cooccurrence(q_res, T=2, D=4)
        assert len(cooc) == 169
        assert np.all(cooc >= 0.0)
        assert np.isclose(np.sum(cooc), 1.0)

    def test_extractor_feature_dimensions(self):
        # SubSRM mode (6 filters, 1 q-step, T=2, D=4 -> 6 * 1 * 169 = 1014)
        sub_ext = SRMFeatureExtractor(mode="sub_srm", q_steps=(1.0,), T=2, D=4)
        assert sub_ext.feature_dimension == 1014

        # FullSRM mode (30 filters, 1 q-step, T=2, D=4 -> 30 * 1 * 169 = 5070)
        full_ext = SRMFeatureExtractor(mode="full_srm", q_steps=(1.0,), T=2, D=4)
        assert full_ext.feature_dimension == 5070

    def test_deterministic_feature_extraction(self):
        extractor = SRMFeatureExtractor(mode="sub_srm")
        img = Image.fromarray(np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8))

        feat1 = extractor.extract_features(img)
        feat2 = extractor.extract_features(img)
        assert np.array_equal(feat1, feat2)

    def test_batch_extraction(self):
        extractor = SRMFeatureExtractor(mode="sub_srm")
        imgs = [Image.fromarray(np.random.randint(0, 256, (48, 48, 3), dtype=np.uint8)) for _ in range(3)]
        batch_feats = extractor.extract_batch(imgs)
        assert batch_feats.shape == (3, 1014)
        # Empty batch returns empty array
        empty = extractor.extract_batch([])
        assert empty.shape == (0, 1014)

    def test_invalid_extractor_parameters(self):
        with pytest.raises(ValueError, match="Invalid mode"):
            SRMFeatureExtractor(mode="invalid_mode")

        with pytest.raises(ValueError, match="quantization steps must be positive"):
            SRMFeatureExtractor(q_steps=(-1.0,))

        with pytest.raises(KeyError, match="Unknown residual filter"):
            SRMFeatureExtractor(mode="custom", custom_filter_names=["nonexistent_filter"])


# =====================================================================
# 3. Classifier Tests (Ridge & FLD Ensemble)
# =====================================================================

class TestSRMClassifiers:
    """Verifies RidgeClassifier and FLDEnsemble functionality."""

    @pytest.fixture
    def synthetic_data(self):
        rng = np.random.default_rng(42)
        # 20 samples, 50 features
        X_cover = rng.normal(0.0, 1.0, size=(10, 50)).astype(np.float32)
        X_stego = rng.normal(1.5, 1.0, size=(10, 50)).astype(np.float32)
        X = np.vstack([X_cover, X_stego])
        y = np.array([0] * 10 + [1] * 10, dtype=np.int32)
        return X, y

    def test_ridge_classifier_train_predict(self, synthetic_data):
        X, y = synthetic_data
        clf = SRMRidgeClassifier(feature_dimension=50, alpha=1.0)
        assert clf.is_fitted is False

        # Fit
        clf.fit(X, y)
        assert clf.is_fitted is True

        # Predict
        preds = clf.predict(X)
        assert preds.shape == (20,)
        assert set(np.unique(preds)).issubset({0, 1})

        # Decision scores
        scores = clf.decision_function(X)
        assert scores.shape == (20,)

        # Calibrated probabilities
        probs = clf.predict_proba(X)
        assert probs.shape == (20, 2)
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
        assert np.allclose(np.sum(probs, axis=1), 1.0)

    def test_fld_ensemble_train_predict(self, synthetic_data):
        X, y = synthetic_data
        ensemble = SRMFLDEnsemble(feature_dimension=50, num_learners=10, subspace_dim=20, random_state=42)
        assert ensemble.is_fitted is False

        ensemble.fit(X, y)
        assert ensemble.is_fitted is True
        assert len(ensemble.learners) == 10

        preds = ensemble.predict(X)
        assert preds.shape == (20,)

        scores = ensemble.decision_function(X)
        assert scores.shape == (20,)
        assert np.all(scores >= -1.0) and np.all(scores <= 1.0)

        probs = ensemble.predict_proba(X)
        assert probs.shape == (20, 2)
        assert np.allclose(np.sum(probs, axis=1), 1.0)

    def test_untrained_classifier_refuses_prediction(self):
        clf = SRMRidgeClassifier(feature_dimension=50)
        X_dummy = np.zeros((2, 50), dtype=np.float32)

        with pytest.raises(RuntimeError, match="not fitted"):
            clf.predict(X_dummy)
        with pytest.raises(RuntimeError, match="not fitted"):
            clf.decision_function(X_dummy)
        with pytest.raises(RuntimeError, match="not fitted"):
            clf.predict_proba(X_dummy)

    def test_single_class_training_error(self):
        clf = SRMRidgeClassifier(feature_dimension=10)
        X = np.zeros((5, 10), dtype=np.float32)
        y = np.zeros(5, dtype=np.int32)
        with pytest.raises(ValueError, match="requires both cover"):
            clf.fit(X, y)

    def test_feature_dimension_mismatch_error(self, synthetic_data):
        X, y = synthetic_data
        clf = SRMRidgeClassifier(feature_dimension=100)  # expects 100, got 50
        with pytest.raises(ValueError, match="dimension mismatch"):
            clf.fit(X, y)

    def test_checkpoint_save_and_load_with_hash_validation(self, synthetic_data):
        X, y = synthetic_data
        clf = SRMRidgeClassifier(feature_dimension=50)
        clf.fit(X, y)
        metrics = clf.evaluate(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            w_path, m_path = save_classifier_checkpoint(
                classifier=clf,
                save_dir=tmpdir,
                feature_mode="sub_srm",
                filter_names=SUB_SRM_FILTER_NAMES,
                q_steps=(1.0,),
                T=2,
                D=4,
                dataset_metadata={"dataset_source": "test_synthetic"},
                val_metrics=metrics,
            )
            assert os.path.isfile(w_path)
            assert os.path.isfile(m_path)

            # Load checkpoint
            loaded_clf, meta = load_classifier_checkpoint(tmpdir)
            assert loaded_clf.feature_dimension == 50
            assert np.array_equal(loaded_clf.predict(X), clf.predict(X))
            assert meta["feature_mode"] == "sub_srm"

    def test_checkpoint_corruption_detection(self, synthetic_data):
        X, y = synthetic_data
        clf = SRMRidgeClassifier(feature_dimension=50)
        clf.fit(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_classifier_checkpoint(
                classifier=clf,
                save_dir=tmpdir,
                feature_mode="sub_srm",
                filter_names=SUB_SRM_FILTER_NAMES,
                q_steps=(1.0,),
                T=2,
                D=4,
                dataset_metadata={"dataset_source": "test"},
            )

            # Tamper with weights file by flipping bytes
            w_path = os.path.join(tmpdir, "classifier_weights.joblib")
            with open(w_path, "r+b") as f:
                f.seek(10)
                byte = f.read(1)
                f.seek(10)
                f.write(bytes([byte[0] ^ 0xFF]))

            # Loading must raise ValueError due to SHA-256 mismatch
            with pytest.raises(ValueError, match="integrity verification failed"):
                load_classifier_checkpoint(tmpdir)


# =====================================================================
# 4. Dataset Manager & Disjoint Split Tests
# =====================================================================

class TestDatasetManager:
    """Verifies image-level disjoint splitting and test dataset generation."""

    def test_research_dataset_availability_nonexistent(self):
        res = check_research_dataset_availability("data/nonexistent_bossbase_path")
        assert res["available"] is False
        assert res["image_count"] == 0
        assert "does not exist" in res["error"]

    def test_split_paired_indices_disjointness(self):
        train_idx, val_idx, test_idx = split_paired_indices(100, 0.6, 0.2, 0.2, seed=42)
        assert len(train_idx) + len(val_idx) + len(test_idx) == 100

        set_tr = set(train_idx)
        set_va = set(val_idx)
        set_te = set(test_idx)

        assert len(set_tr.intersection(set_va)) == 0
        assert len(set_tr.intersection(set_te)) == 0
        assert len(set_va.intersection(set_te)) == 0

    def test_paired_dataset_split_leakage_detector(self):
        dummy_img = Image.new("RGB", (16, 16))
        # Intentional overlap to trigger leakage detector
        leaky_split = PairedDatasetSplit(
            train_covers=[dummy_img],
            train_stegos=[dummy_img],
            val_covers=[],
            val_stegos=[],
            test_covers=[dummy_img],
            test_stegos=[dummy_img],
            train_ids=[1, 2],
            val_ids=[],
            test_ids=[2, 3],  # ID 2 overlaps!
            stego_type="conventional",
        )
        with pytest.raises(ValueError, match="Data leakage detected"):
            leaky_split.verify_disjoint()

    def test_generate_pipeline_test_dataset_conventional(self):
        split = generate_pipeline_test_dataset(
            num_pairs=6, width=48, height=48, stego_type="conventional", seed=101
        )
        assert split.metadata["is_research_benchmark"] is False
        assert split.metadata["dataset_source"] == "SYNTHETIC_PIPELINE_TEST_ONLY"
        assert len(split.train_covers) == len(split.train_stegos)
        assert len(split.val_covers) == len(split.val_stegos)
        assert len(split.test_covers) == len(split.test_stegos)
        split.verify_disjoint()

    def test_generate_pipeline_test_dataset_adaptive(self):
        split = generate_pipeline_test_dataset(
            num_pairs=6, width=48, height=48, stego_type="adaptive", seed=102
        )
        assert split.stego_type == "adaptive"
        split.verify_disjoint()


# =====================================================================
# 5. End-to-End Pipeline Integration Test
# =====================================================================

def test_end_to_end_srm_steganalysis_pipeline():
    """Runs complete end-to-end SRM steganalysis training and evaluation on disjoint test split."""
    # 1. Generate synthetic test dataset pairs
    split = generate_pipeline_test_dataset(
        num_pairs=8, width=48, height=48, stego_type="conventional", seed=2026
    )
    split.verify_disjoint()

    # 2. Extract SubSRM features
    extractor = SRMFeatureExtractor(mode="sub_srm")

    X_train_cov = extractor.extract_batch(split.train_covers)
    X_train_steg = extractor.extract_batch(split.train_stegos)
    X_train = np.vstack([X_train_cov, X_train_steg])
    y_train = np.array([0] * len(X_train_cov) + [1] * len(X_train_steg), dtype=np.int32)

    X_test_cov = extractor.extract_batch(split.test_covers)
    X_test_steg = extractor.extract_batch(split.test_stegos)
    X_test = np.vstack([X_test_cov, X_test_steg])
    y_test = np.array([0] * len(X_test_cov) + [1] * len(X_test_steg), dtype=np.int32)

    # 3. Train SRMRidgeClassifier
    classifier = SRMRidgeClassifier(feature_dimension=extractor.feature_dimension, alpha=1.0)
    classifier.fit(X_train, y_train)

    # 4. Evaluate on unseen test split
    metrics = classifier.evaluate(X_test, y_test)
    assert isinstance(metrics, DetectionMetrics)
    assert 0.0 <= metrics.accuracy <= 1.0
    assert 0.0 <= metrics.f1_score <= 1.0
    assert 0.0 <= metrics.error_probability_pe <= 1.0
    assert 0.0 <= metrics.roc_auc <= 1.0

    # 5. Check that no test image was used in training
    test_overlap = set(split.train_ids).intersection(set(split.test_ids))
    assert len(test_overlap) == 0


# =====================================================================
# 6. Comprehensive Edge Cases & Error Handling Tests
# =====================================================================

class TestSRMEdgeCases:
    """Tests boundary conditions, invalid inputs, and error handlers."""

    def test_filter_properties_and_normalization_edge(self):
        from src.steganalysis.filters import _pad_to_odd_square
        flt = SRM_FILTER_BANK["edge_3x3_horizontal"]
        assert flt.size == 3
        assert flt.shape == (3, 3)

        # Zero sum kernel normalization edge case
        zero_k = np.zeros((3, 3), dtype=np.float32)
        zero_flt = ResidualFilter("zero", zero_k, "zero", "zero")
        norm_zero = zero_flt.normalize()
        assert np.array_equal(norm_zero, zero_k)

        # Pad 1D kernel to 3x3
        padded_1d = _pad_to_odd_square(np.array([-1.0, 1.0], dtype=np.float32), 3)
        assert padded_1d.shape == (3, 3)

        # Pad 2D kernel to 5x5
        padded_2d = _pad_to_odd_square(np.ones((3, 3), dtype=np.float32), 5)
        assert padded_2d.shape == (5, 5)

        with pytest.raises(ValueError, match="Kernel length exceeds"):
            _pad_to_odd_square(np.ones(5), 3)

        with pytest.raises(ValueError, match="Kernel dimensions exceed"):
            _pad_to_odd_square(np.ones((5, 5)), 3)

    def test_extractor_input_validation(self):
        ext = SRMFeatureExtractor(mode="sub_srm")

        # 2D grayscale array directly
        gray_2d = np.ones((64, 64), dtype=np.float32) * 100.0
        f_gray = ext.extract_features(gray_2d)
        assert f_gray.shape == (1014,)

        # Invalid type
        with pytest.raises(TypeError, match="Expected PIL.Image or np.ndarray"):
            ext.extract_features("invalid_type_string")

        # Invalid 3D shape (e.g. 1 channel or 5D)
        with pytest.raises(ValueError, match="Invalid image array shape"):
            ext.extract_features(np.ones((64, 64, 1), dtype=np.float32))

        # Quantization step <= 0
        with pytest.raises(ValueError, match="Quantization step q must be positive"):
            compute_quantized_residual(gray_2d, np.ones((3, 3)), q=0.0)

        # Truncation threshold T < 1
        with pytest.raises(ValueError, match="Truncation threshold T must be >= 1"):
            compute_quantized_residual(gray_2d, np.ones((3, 3)), T=0)

        # Residual dimensions too small for D
        with pytest.raises(ValueError, match="too small for co-occurrence order"):
            extract_symmetrized_cooccurrence(np.zeros((2, 2), dtype=np.int32), T=2, D=4)

    def test_classifier_edge_cases_and_missing_checkpoints(self):
        clf_unscaled = SRMRidgeClassifier(feature_dimension=20, scale_features=False)
        X = np.random.randn(10, 20).astype(np.float32)
        y = np.array([0] * 5 + [1] * 5, dtype=np.int32)
        clf_unscaled.fit(X, y)
        assert clf_unscaled.scaler is None
        assert clf_unscaled.predict(X).shape == (10,)

        # 1D feature array error
        with pytest.raises(ValueError, match="Features must be 2D array"):
            clf_unscaled.predict(np.zeros(20))

        # Checkpoint loading errors
        with tempfile.TemporaryDirectory() as tmpdir:
            # Missing weights
            with pytest.raises(FileNotFoundError, match="weights file not found"):
                load_classifier_checkpoint(tmpdir)

            # Create dummy weights without metadata
            w_path = os.path.join(tmpdir, "classifier_weights.joblib")
            import joblib
            joblib.dump(clf_unscaled, w_path)

            with pytest.raises(FileNotFoundError, match="metadata file not found"):
                load_classifier_checkpoint(tmpdir)

            # Metadata missing sha256
            m_path = os.path.join(tmpdir, "checkpoint_metadata.json")
            import json
            with open(m_path, "w") as f:
                json.dump({"no_sha": True}, f)

            with pytest.raises(ValueError, match="missing 'weights_sha256'"):
                load_classifier_checkpoint(tmpdir)

            # Serialized object is not BaseSRMClassifier
            joblib.dump({"not_a_model": True}, w_path)
            import hashlib
            with open(w_path, "rb") as f:
                h = hashlib.sha256(f.read()).hexdigest()
            with open(m_path, "w") as f:
                json.dump({"weights_sha256": h}, f)

            with pytest.raises(ValueError, match="Loaded object is not a BaseSRMClassifier"):
                load_classifier_checkpoint(tmpdir)

    def test_dataset_manager_boundary_cases(self):
        with pytest.raises(ValueError, match="Need at least 3 pairs"):
            split_paired_indices(2)

        with pytest.raises(ValueError, match="Split ratios must sum to 1.0"):
            split_paired_indices(10, train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)

        # Existing directory scan in check_research_dataset_availability
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a dummy .pgm file
            sample_pgm = os.path.join(tmpdir, "00001.pgm")
            with open(sample_pgm, "wb") as f:
                f.write(b"P5\n512 512\n255\n" + b"\x00" * (512 * 512))

            res = check_research_dataset_availability(tmpdir)
            assert res["available"] is True
            assert res["image_count"] == 1

        # Invalid stego_type
        with pytest.raises(ValueError, match="stego_type must be"):
            generate_pipeline_test_dataset(num_pairs=4, stego_type="unsupported_type")

    def test_fld_ensemble_end_to_end_evaluation(self):
        split = generate_pipeline_test_dataset(
            num_pairs=6, width=32, height=32, stego_type="conventional", seed=777
        )
        extractor = SRMFeatureExtractor(mode="sub_srm")
        X_tr_cov = extractor.extract_batch(split.train_covers)
        X_tr_steg = extractor.extract_batch(split.train_stegos)
        X_tr = np.vstack([X_tr_cov, X_tr_steg])
        y_tr = np.array([0] * len(X_tr_cov) + [1] * len(X_tr_steg), dtype=np.int32)

        fld = SRMFLDEnsemble(feature_dimension=extractor.feature_dimension, num_learners=5, subspace_dim=30)
        fld.fit(X_tr, y_tr)

        metrics = fld.evaluate(X_tr, y_tr)
        assert isinstance(metrics, DetectionMetrics)
        assert 0.0 <= metrics.accuracy <= 1.0


# =====================================================================
# 7. Mathematical Correctness & SRM Validation Audit Unit Tests
# =====================================================================

class TestSRMValidationAudit:
    """Rigorous mathematical tests for the SRM validation audit."""

    def test_burnside_lemma_orbit_count_169_bins(self):
        """Mathematically verifies that 625 raw 4-tuples symmetrize to exactly 169 bins.

        Burnside's Lemma:
        |G| = 4, group = {id, sign, rev, sign_rev}
        |Fix(id)| = 5^4 = 625
        |Fix(sign)| = 1^4 = 1 (only all-zeros)
        |Fix(rev)| = 5^2 = 25 (u1=u4, u2=u3)
        |Fix(sign_rev)| = 5^2 = 25 (u1=-u4, u2=-u3)
        Total orbits = (625 + 1 + 25 + 25) / 4 = 676 / 4 = 169.
        """
        T = 2
        D = 4
        L = 2 * T + 1  # 5
        total_raw = L ** D  # 625

        fix_id = total_raw
        fix_sign = 0
        fix_rev = 0
        fix_sign_rev = 0

        for idx in range(total_raw):
            temp = idx
            coords = []
            for _ in range(D):
                coords.append((temp % L) - T)
                temp //= L
            coords = tuple(reversed(coords))

            # Check sign
            if coords == tuple(-c for c in coords):
                fix_sign += 1
            # Check reversal
            if coords == tuple(reversed(coords)):
                fix_rev += 1
            # Check sign + reversal
            if coords == tuple(-c for c in reversed(coords)):
                fix_sign_rev += 1

        assert fix_id == 625
        assert fix_sign == 1
        assert fix_rev == 25
        assert fix_sign_rev == 25

        theoretical_orbits = (fix_id + fix_sign + fix_rev + fix_sign_rev) // 4
        assert theoretical_orbits == 169

        lut, actual_bins = get_symmetry_lut(T=2, D=4)
        assert len(lut) == 625
        assert actual_bins == theoretical_orbits == 169

    def test_burnside_lemma_t1_d4_and_t2_d3(self):
        # T=1, D=4 -> (81 + 1 + 9 + 9) / 4 = 100 / 4 = 25
        _, n_1_4 = get_symmetry_lut(T=1, D=4)
        assert n_1_4 == 25

        # T=2, D=3 -> (125 + 1 + 25 + 5) / 4 = 156 / 4 = 39
        _, n_2_3 = get_symmetry_lut(T=2, D=3)
        assert n_2_3 == 39

    def test_linear_srm_30_alias_and_dimensions(self):
        """Verifies linear_srm_30 mode and full_srm alias consistency."""
        ext_linear = SRMFeatureExtractor(mode="linear_srm_30")
        ext_full = SRMFeatureExtractor(mode="full_srm")

        assert ext_linear.feature_dimension == 30 * 169  # 5070
        assert ext_full.feature_dimension == 5070
        assert ext_linear.mode == "linear_srm_30"
        assert ext_full.mode == "linear_srm_30"

        img = Image.fromarray(np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8))
        f_lin = ext_linear.extract_features(img)
        f_ful = ext_full.extract_features(img)
        assert np.array_equal(f_lin, f_ful)

    def test_rectangular_dimension_invariance(self):
        """Tests that rectangular non-square dimensions (H != W) extract correctly without error."""
        ext = SRMFeatureExtractor(mode="sub_srm")
        img_rect = Image.fromarray(np.random.randint(0, 256, (80, 140, 3), dtype=np.uint8))
        feats = ext.extract_features(img_rect)
        assert feats.shape == (1014,)
        assert np.all(feats >= 0.0)

    def test_format_and_color_mode_invariance(self):
        """Tests consistency across Grayscale, RGB, and RGBA representations."""
        ext = SRMFeatureExtractor(mode="sub_srm")

        # 2D Grayscale
        gray_arr = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        img_gray = Image.fromarray(gray_arr, mode="L")
        f_gray = ext.extract_features(img_gray)

        # 3D RGB equivalent
        rgb_arr = np.stack([gray_arr, gray_arr, gray_arr], axis=-1)
        img_rgb = Image.fromarray(rgb_arr, mode="RGB")
        f_rgb = ext.extract_features(img_rgb)

        # Grayscale and monochromatic RGB should produce near-identical luminance features
        assert np.allclose(f_gray, f_rgb, atol=1e-5)

    def test_platt_calibration_monotonicity(self):
        """Verifies that calibrated posterior probabilities are strictly monotonic with decision scores."""
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, size=(30, 20)).astype(np.float32)
        y = np.array([0] * 15 + [1] * 15, dtype=np.int32)

        clf = SRMRidgeClassifier(feature_dimension=20, alpha=1.0)
        clf.fit(X, y)

        scores = clf.decision_function(X)
        probs = clf.predict_proba(X)[:, 1]

        # Sort by scores
        sort_idx = np.argsort(scores)
        sorted_probs = probs[sort_idx]

        # Monotonic check: higher decision score implies higher or equal P(stego)
        diffs = np.diff(sorted_probs)
        assert np.all(diffs >= -1e-7), "Platt probabilities must be monotonically increasing with decision scores"


