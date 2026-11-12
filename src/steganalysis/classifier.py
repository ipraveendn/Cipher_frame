"""Classifiers for Spatial Rich Models (SRM) steganalysis.

Provides:
1. SRMRidgeClassifier: L2-regularized linear classification with decision scores and calibrated probabilities.
2. SRMFLDEnsemble: Classic Fridrich & Kodovsky (2012) Fisher Linear Discriminant ensemble with random subspace projections.
3. Checkpoint persistence with SHA-256 integrity verification and metadata validation.
"""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.steganalysis.evaluator import compute_detection_metrics, compute_roc_curve, DetectionMetrics


class BaseSRMClassifier(ABC):
    """Abstract base class for SRM steganalysis classifiers."""

    def __init__(self, feature_dimension: int, model_name: str):
        self.feature_dimension = feature_dimension
        self.model_name = model_name
        self.is_fitted = False
        self.scaler: Optional[StandardScaler] = None

    def _validate_input_features(self, X: np.ndarray) -> np.ndarray:
        """Validates feature matrix shape and type."""
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2:
            raise ValueError(f"Features must be 2D array of shape (N, {self.feature_dimension}), got {X_arr.shape}")
        if X_arr.shape[1] != self.feature_dimension:
            raise ValueError(
                f"Feature dimension mismatch: expected {self.feature_dimension}, got {X_arr.shape[1]}"
            )
        return X_arr

    def _ensure_fitted(self):
        """Raises error if classifier has not been trained."""
        if not self.is_fitted:
            raise RuntimeError(
                f"{self.model_name} is not fitted. Train on genuine cover/stego pairs or load a valid checkpoint."
            )

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseSRMClassifier":
        """Fit classifier on training features X and binary labels y (0=cover, 1=stego)."""
        pass

    @abstractmethod
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Continuous decision scores where higher values indicate stego."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted binary class labels (0=cover, 1=stego)."""
        pass

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Estimated posterior probabilities [P(cover), P(stego)]."""
        pass

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> DetectionMetrics:
        """Evaluates model performance on test set X, y returning complete DetectionMetrics.

        Uses calibrated posterior probabilities in [0.0, 1.0] so cutoff 0.5 correctly
        corresponds to class predictions and calculates unbiased metrics and ROC-AUC.
        """
        self._ensure_fitted()
        X_val = self._validate_input_features(X)
        y_val = np.asarray(y, dtype=np.int32)
        probs = self.predict_proba(X_val)[:, 1]
        return compute_detection_metrics(y_val, probs, threshold=0.5)


class SRMRidgeClassifier(BaseSRMClassifier):
    """L2-regularized linear Ridge classifier for SRM steganalysis with maximum-likelihood Platt calibration."""

    def __init__(self, feature_dimension: int, alpha: float = 1.0, scale_features: bool = True):
        super().__init__(feature_dimension=feature_dimension, model_name="SRMRidgeClassifier")
        self.alpha = float(alpha)
        self.scale_features = scale_features
        self.model = RidgeClassifier(alpha=self.alpha, random_state=42)
        self.calibrator: Optional[LogisticRegression] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SRMRidgeClassifier":
        X_arr = self._validate_input_features(X)
        y_arr = np.asarray(y, dtype=np.int32)
        unique_labels = np.unique(y_arr)
        if len(unique_labels) < 2:
            raise ValueError(f"Training requires both cover (0) and stego (1) classes, got labels {unique_labels}")

        if self.scale_features:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X_arr)
        else:
            self.scaler = None
            X_scaled = X_arr

        self.model.fit(X_scaled, y_arr)
        self.is_fitted = True

        # Maximum-likelihood Platt scaling: fit 1D logistic regression on training margins
        raw_scores = self.model.decision_function(X_scaled).reshape(-1, 1)
        self.calibrator = LogisticRegression(C=1.0, solver="lbfgs", random_state=42)
        self.calibrator.fit(raw_scores, y_arr)

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        self._ensure_fitted()
        X_arr = self._validate_input_features(X)
        if self.scaler is not None:
            X_arr = self.scaler.transform(X_arr)
        return self.model.decision_function(X_arr)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._ensure_fitted()
        X_arr = self._validate_input_features(X)
        if self.scaler is not None:
            X_arr = self.scaler.transform(X_arr)
        return self.model.predict(X_arr)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Calibrated posterior probabilities [P(cover), P(stego)] via Platt scaling."""
        self._ensure_fitted()
        scores = self.decision_function(X).reshape(-1, 1)
        if self.calibrator is not None:
            return self.calibrator.predict_proba(scores)
        # Fallback to standard sigmoid if calibrator not available
        p_stego = 1.0 / (1.0 + np.exp(-np.clip(scores[:, 0], -30.0, 30.0)))
        return np.column_stack([1.0 - p_stego, p_stego])


class BaseFLDLearner:
    """Individual regularized Fisher Linear Discriminant learner on a subspace."""

    def __init__(self, subspace_indices: np.ndarray, reg: float = 1e-3):
        self.subspace_indices = subspace_indices
        self.reg = reg
        self.w: Optional[np.ndarray] = None
        self.threshold: float = 0.0

    def fit(self, X_sub: np.ndarray, y: np.ndarray):
        # Separate classes
        X0 = X_sub[y == 0]
        X1 = X_sub[y == 1]

        mu0 = np.mean(X0, axis=0)
        mu1 = np.mean(X1, axis=0)

        # Within-class scatter matrix Sw = 0.5 * (cov0 + cov1)
        cov0 = np.cov(X0, rowvar=False) if len(X0) > 1 else np.zeros((X_sub.shape[1], X_sub.shape[1]))
        cov1 = np.cov(X1, rowvar=False) if len(X1) > 1 else np.zeros((X_sub.shape[1], X_sub.shape[1]))
        Sw = 0.5 * (cov0 + cov1)

        # Regularize: Sw + lambda * I
        dim = X_sub.shape[1]
        Sw_reg = Sw + self.reg * np.eye(dim, dtype=np.float32)

        # Solve Sw * w = (mu1 - mu0)
        diff = mu1 - mu0
        try:
            self.w = np.linalg.solve(Sw_reg, diff)
        except np.linalg.LinAlgError:
            self.w = np.linalg.pinv(Sw_reg) @ diff

        # Normalize projection vector
        norm_w = np.linalg.norm(self.w)
        if norm_w > 1e-8:
            self.w /= norm_w

        # Find threshold tau minimizing PE = 0.5 * (PFA + PMD)
        projections = X_sub @ self.w
        p0 = projections[y == 0]
        p1 = projections[y == 1]

        # Scan candidate thresholds
        all_proj = np.sort(projections)
        best_pe = 1.0
        best_tau = float(np.mean(projections))

        for i in range(len(all_proj) - 1):
            tau = 0.5 * (all_proj[i] + all_proj[i + 1])
            p_fa = np.mean(p0 > tau)
            p_md = np.mean(p1 <= tau)
            pe = 0.5 * (p_fa + p_md)
            if pe < best_pe:
                best_pe = pe
                best_tau = float(tau)

        self.threshold = best_tau

    def project(self, X_sub: np.ndarray) -> np.ndarray:
        return X_sub @ self.w

    def predict(self, X_sub: np.ndarray) -> np.ndarray:
        return (self.project(X_sub) > self.threshold).astype(np.int32)


class SRMFLDEnsemble(BaseSRMClassifier):
    """Fisher's Linear Discriminant (FLD) Ensemble for SRM Steganalysis.

    Reference:
        Kodovsky, J., Fridrich, J., & Holub, V. (2012). Ensemble Classifiers for Steganalysis of Digital Images.
        IEEE Transactions on Information Forensics and Security, 7(2), 432-444.
    """

    def __init__(
        self,
        feature_dimension: int,
        num_learners: int = 25,
        subspace_dim: Optional[int] = None,
        reg: float = 1e-3,
        random_state: int = 42,
    ):
        super().__init__(feature_dimension=feature_dimension, model_name="SRMFLDEnsemble")
        self.num_learners = int(num_learners)
        self.reg = float(reg)
        self.random_state = int(random_state)
        # Default subspace dimension d_sub: approx min(d/2, 200)
        if subspace_dim is None:
            self.subspace_dim = min(feature_dimension, max(30, int(feature_dimension * 0.4)))
        else:
            self.subspace_dim = int(min(feature_dimension, subspace_dim))

        self.learners: List[BaseFLDLearner] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SRMFLDEnsemble":
        X_arr = self._validate_input_features(X)
        y_arr = np.asarray(y, dtype=np.int32)
        unique_labels = np.unique(y_arr)
        if len(unique_labels) < 2:
            raise ValueError(f"Training requires both cover (0) and stego (1) classes, got labels {unique_labels}")

        rng = np.random.default_rng(self.random_state)
        self.learners = []

        for _ in range(self.num_learners):
            sub_indices = rng.choice(self.feature_dimension, size=self.subspace_dim, replace=False)
            sub_indices.sort()
            X_sub = X_arr[:, sub_indices]
            learner = BaseFLDLearner(subspace_indices=sub_indices, reg=self.reg)
            learner.fit(X_sub, y_arr)
            self.learners.append(learner)

        self.is_fitted = True
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Returns ensemble margin: (average stego vote) - 0.5, scaled to [-1, 1]."""
        self._ensure_fitted()
        X_arr = self._validate_input_features(X)
        votes = np.zeros(X_arr.shape[0], dtype=np.float32)

        for learner in self.learners:
            X_sub = X_arr[:, learner.subspace_indices]
            votes += learner.predict(X_sub)

        avg_votes = votes / len(self.learners)
        # Shift so decision boundary is at 0.0
        return (avg_votes - 0.5) * 2.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._ensure_fitted()
        scores = self.decision_function(X)
        return (scores >= 0.0).astype(np.int32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._ensure_fitted()
        X_arr = self._validate_input_features(X)
        votes = np.zeros(X_arr.shape[0], dtype=np.float32)

        for learner in self.learners:
            X_sub = X_arr[:, learner.subspace_indices]
            votes += learner.predict(X_sub)

        p_stego = np.clip(votes / len(self.learners), 0.0, 1.0)
        p_cover = 1.0 - p_stego
        return np.column_stack([p_cover, p_stego])


# =====================================================================
# Checkpoint Saving and Loading with Cryptographic Hash Verification
# =====================================================================

def save_classifier_checkpoint(
    classifier: BaseSRMClassifier,
    save_dir: str,
    feature_mode: str,
    filter_names: List[str],
    q_steps: Tuple[float, ...],
    T: int,
    D: int,
    dataset_metadata: Dict[str, Any],
    val_metrics: Optional[DetectionMetrics] = None,
) -> Tuple[str, str]:
    """Saves a fitted classifier and cryptographic metadata JSON checkpoint.

    Returns:
        Tuple of (model_weights_path, metadata_json_path)
    """
    classifier._ensure_fitted()
    os.makedirs(save_dir, exist_ok=True)

    weights_path = os.path.join(save_dir, "classifier_weights.joblib")
    metadata_path = os.path.join(save_dir, "checkpoint_metadata.json")

    # 1. Serialize weights
    joblib.dump(classifier, weights_path)

    # 2. Compute SHA-256 hash of serialized file
    sha256 = hashlib.sha256()
    with open(weights_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    weights_hash = sha256.hexdigest()

    # 3. Assemble metadata
    metadata = {
        "format_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "classifier_type": classifier.model_name,
        "feature_dimension": classifier.feature_dimension,
        "feature_mode": feature_mode,
        "filter_names": filter_names,
        "q_steps": list(q_steps),
        "T": T,
        "D": D,
        "weights_sha256": weights_hash,
        "dataset_metadata": dataset_metadata,
        "val_metrics": val_metrics.to_dict() if val_metrics else None,
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return weights_path, metadata_path


def load_classifier_checkpoint(checkpoint_dir: str) -> Tuple[BaseSRMClassifier, Dict[str, Any]]:
    """Loads a classifier checkpoint and strictly verifies SHA-256 integrity and metadata.

    Raises:
        FileNotFoundError: If checkpoint files are missing.
        ValueError: If SHA-256 hash verification fails or metadata is corrupted.
    """
    weights_path = os.path.join(checkpoint_dir, "classifier_weights.joblib")
    metadata_path = os.path.join(checkpoint_dir, "checkpoint_metadata.json")

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Classifier weights file not found at {weights_path}")
    if not os.path.isfile(metadata_path):
        raise FileNotFoundError(f"Checkpoint metadata file not found at {metadata_path}")

    # Load and validate metadata
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    expected_hash = metadata.get("weights_sha256")
    if not expected_hash:
        raise ValueError("Metadata missing 'weights_sha256' checksum")

    # Compute actual hash
    sha256 = hashlib.sha256()
    with open(weights_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    actual_hash = sha256.hexdigest()

    if actual_hash != expected_hash:
        raise ValueError(
            f"Checkpoint integrity verification failed: weights file corrupted or modified! "
            f"Expected {expected_hash}, got {actual_hash}"
        )

    # Load model
    classifier = joblib.load(weights_path)
    if not isinstance(classifier, BaseSRMClassifier):
        raise ValueError(f"Loaded object is not a BaseSRMClassifier, got {type(classifier)}")

    return classifier, metadata

