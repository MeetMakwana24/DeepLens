"""
benchmark.py
============
Batch evaluation engine for the Deepfake Detection forensic pipeline.

Runs the full ForensicsPipeline on a set of labelled images and
collects per-image predictions, per-module scores, timing, and
computes aggregate metrics (accuracy, precision, recall, F1, AUC-ROC,
confusion matrix, per-module accuracy, per-image timing).

Usage
-----
from src.benchmark import BenchmarkRunner, collect_test_samples

samples = collect_test_samples("Dataset/test", max_per_class=25)
runner  = BenchmarkRunner()
result  = runner.run(samples)
print(result.summary())
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

MODULE_NAMES = [
    "metadata",
    "frequency",
    "noise",
    "compression",
    "deep_model",
    "face_consistency",
    "patch_analysis",
    "cfa",
]

MODULE_DISPLAY_NAMES = {
    "metadata":        "Metadata",
    "frequency":       "FFT / Frequency",
    "noise":           "Noise (PRNU)",
    "compression":     "Compression (ELA)",
    "deep_model":      "Deep Model (ViT)",
    "face_consistency": "Face Consistency",
    "patch_analysis":  "Patch Analysis",
    "cfa":             "CFA Analysis",
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ImageResult:
    """Per-image evaluation result."""
    path:             str
    label:            int           # Ground truth: 0=real, 1=fake
    final_score:      float         # Pipeline final confidence (0–1)
    predicted_label:  int           # 0=real, 1=fake at given threshold
    correct:          bool
    module_scores:    Dict[str, float] = field(default_factory=dict)
    module_times_ms:  Dict[str, float] = field(default_factory=dict)
    total_time_ms:    float = 0.0
    error:            Optional[str] = None


@dataclass
class BenchmarkResult:
    """Aggregate benchmark result over all evaluated images."""
    image_results:       List[ImageResult]
    threshold:           float

    # Aggregate accuracy metrics
    accuracy:            float = 0.0
    precision:           float = 0.0
    recall:              float = 0.0
    f1:                  float = 0.0
    auc_roc:             float = 0.0
    avg_precision:       float = 0.0   # Area under PR curve

    # Confusion matrix  (row=actual, col=predicted)
    tp:                  int = 0
    tn:                  int = 0
    fp:                  int = 0
    fn:                  int = 0

    # Timing
    avg_time_ms:         float = 0.0
    median_time_ms:      float = 0.0
    p95_time_ms:         float = 0.0

    # Per-module accuracy (keys = module names)
    module_accuracy:     Dict[str, float] = field(default_factory=dict)
    module_avg_time_ms:  Dict[str, float] = field(default_factory=dict)

    # ROC data
    fpr:                 List[float] = field(default_factory=list)
    tpr:                 List[float] = field(default_factory=list)
    roc_thresholds:      List[float] = field(default_factory=list)

    # PR data
    pr_precision:        List[float] = field(default_factory=list)
    pr_recall:           List[float] = field(default_factory=list)
    pr_thresholds:       List[float] = field(default_factory=list)

    # Raw score arrays (for histogram)
    real_scores:         List[float] = field(default_factory=list)
    fake_scores:         List[float] = field(default_factory=list)

    # Per-module score arrays
    module_real_scores:  Dict[str, List[float]] = field(default_factory=dict)
    module_fake_scores:  Dict[str, List[float]] = field(default_factory=dict)

    # Reliability / calibration data
    calib_mean_predicted: List[float] = field(default_factory=list)
    calib_fraction_pos:   List[float] = field(default_factory=list)

    n_total:             int = 0
    n_real:              int = 0
    n_fake:              int = 0
    n_errors:            int = 0

    def summary(self) -> str:
        lines = [
            f"=== Benchmark Summary ({self.n_total} images) ===",
            f"  Accuracy  : {self.accuracy*100:.2f}%",
            f"  Precision : {self.precision*100:.2f}%",
            f"  Recall    : {self.recall*100:.2f}%",
            f"  F1-Score  : {self.f1*100:.2f}%",
            f"  AUC-ROC   : {self.auc_roc:.4f}",
            f"  Avg time  : {self.avg_time_ms:.0f} ms/image",
            f"  Errors    : {self.n_errors}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sample collection
# ---------------------------------------------------------------------------

def collect_test_samples(
    dataset_dir: str,
    max_per_class: int = 25,
    seed: int = 42,
) -> List[Tuple[str, int]]:
    """
    Collect image paths from ``dataset_dir/real`` and ``dataset_dir/fake``.

    Parameters
    ----------
    dataset_dir : str
        Path to the split directory (e.g. ``Dataset/test``).
    max_per_class : int
        Maximum number of images to sample per class (real/fake).
        Use 0 or a negative value to include all images.
    seed : int
        Random seed for reproducible sampling.

    Returns
    -------
    samples : list of (path, label) tuples
        label=0 for real, label=1 for fake. Shuffled.
    """
    rng = random.Random(seed)
    samples: List[Tuple[str, int]] = []

    for label, subfolder in ((0, "real"), (1, "fake")):
        folder = os.path.join(dataset_dir, subfolder)
        if not os.path.isdir(folder):
            continue
        files = [
            str(p)
            for p in sorted(Path(folder).iterdir())
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if max_per_class and max_per_class > 0:
            files = rng.sample(files, min(max_per_class, len(files)))
        samples.extend((f, label) for f in files)

    rng.shuffle(samples)
    return samples


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class BenchmarkRunner:
    """
    Runs the forensic pipeline on a list of labelled images and
    computes comprehensive performance metrics.

    Parameters
    ----------
    threshold : float
        Decision threshold for classifying an image as fake (default 0.5).
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._pipeline = None   # Lazily loaded

    def _get_pipeline(self):
        if self._pipeline is None:
            from src.pipeline import ForensicsPipeline
            self._pipeline = ForensicsPipeline()
        return self._pipeline

    def run(
        self,
        samples: List[Tuple[str, int]],
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> BenchmarkResult:
        """
        Evaluate the pipeline on all samples.

        Parameters
        ----------
        samples : list of (image_path, label)
            label=0 for real, label=1 for fake.
        progress_callback : callable, optional
            Called as ``progress_callback(done, total, current_filename)``
            after each image completes.

        Returns
        -------
        result : BenchmarkResult
        """
        pipeline = self._get_pipeline()
        image_results: List[ImageResult] = []

        for idx, (img_path, label) in enumerate(samples):
            filename = os.path.basename(img_path)
            t0 = time.perf_counter()

            try:
                output = pipeline.analyze(img_path)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                fusion = output["fusion_result"]
                results = output["results"]

                final_score = float(fusion.get("final_score", 0.0))
                predicted   = 1 if final_score >= self.threshold else 0
                correct     = predicted == label

                # Per-module scores
                module_scores: Dict[str, float] = {}
                for mod in MODULE_NAMES:
                    r = results.get(mod)
                    if r:
                        module_scores[mod] = float(r.get("confidence", 0.0))

                # Per-module timing (not directly exposed by pipeline; estimate proportionally)
                contributions = fusion.get("contributions", [])
                module_times_ms: Dict[str, float] = {}
                # Store contributions timing if available in future; for now leave empty
                # The total time is known; individual module times come from contributions list
                # We skip per-module timing breakdown here; the benchmark measures wall-clock total.

                ir = ImageResult(
                    path=img_path,
                    label=label,
                    final_score=final_score,
                    predicted_label=predicted,
                    correct=correct,
                    module_scores=module_scores,
                    module_times_ms=module_times_ms,
                    total_time_ms=elapsed_ms,
                )

            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ir = ImageResult(
                    path=img_path,
                    label=label,
                    final_score=0.0,
                    predicted_label=0,
                    correct=(label == 0),
                    total_time_ms=elapsed_ms,
                    error=str(exc),
                )

            image_results.append(ir)

            if progress_callback:
                progress_callback(idx + 1, len(samples), filename)

        return self._compute_metrics(image_results)

    # ------------------------------------------------------------------
    # Metric computation
    # ------------------------------------------------------------------

    def _compute_metrics(self, image_results: List[ImageResult]) -> BenchmarkResult:
        """Compute aggregate metrics from per-image results."""
        result = BenchmarkResult(
            image_results=image_results,
            threshold=self.threshold,
        )

        valid = [r for r in image_results if r.error is None]
        errored = [r for r in image_results if r.error is not None]

        result.n_total  = len(image_results)
        result.n_errors = len(errored)
        result.n_real   = sum(1 for r in image_results if r.label == 0)
        result.n_fake   = sum(1 for r in image_results if r.label == 1)

        if not valid:
            return result

        # --- Confusion matrix ---
        tp = sum(1 for r in valid if r.label == 1 and r.predicted_label == 1)
        tn = sum(1 for r in valid if r.label == 0 and r.predicted_label == 0)
        fp = sum(1 for r in valid if r.label == 0 and r.predicted_label == 1)
        fn = sum(1 for r in valid if r.label == 1 and r.predicted_label == 0)

        result.tp, result.tn, result.fp, result.fn = tp, tn, fp, fn

        total_valid = len(valid)
        result.accuracy  = (tp + tn) / total_valid
        result.precision = tp / max(tp + fp, 1)
        result.recall    = tp / max(tp + fn, 1)
        prec, rec = result.precision, result.recall
        result.f1 = 2 * prec * rec / max(prec + rec, 1e-8)

        # --- Timing ---
        times = [r.total_time_ms for r in valid]
        result.avg_time_ms    = float(np.mean(times))
        result.median_time_ms = float(np.median(times))
        result.p95_time_ms    = float(np.percentile(times, 95))

        # --- Score arrays ---
        real_scores = [r.final_score for r in valid if r.label == 0]
        fake_scores = [r.final_score for r in valid if r.label == 1]
        result.real_scores = real_scores
        result.fake_scores = fake_scores

        # --- ROC & AUC ---
        y_true  = np.array([r.label for r in valid])
        y_score = np.array([r.final_score for r in valid])

        try:
            from sklearn.metrics import (
                roc_curve, auc,
                precision_recall_curve,
                average_precision_score,
            )
            fpr, tpr, roc_thresh = roc_curve(y_true, y_score)
            result.fpr            = fpr.tolist()
            result.tpr            = tpr.tolist()
            result.roc_thresholds = roc_thresh.tolist()
            result.auc_roc        = float(auc(fpr, tpr))

            pr_prec, pr_rec, pr_thresh = precision_recall_curve(y_true, y_score)
            result.pr_precision  = pr_prec.tolist()
            result.pr_recall     = pr_rec.tolist()
            result.pr_thresholds = pr_thresh.tolist()
            result.avg_precision = float(average_precision_score(y_true, y_score))

        except ImportError:
            # Fallback: manual trapezoidal AUC
            result.auc_roc = self._manual_auc(y_true, y_score)

        # --- Per-module accuracy ---
        for mod in MODULE_NAMES:
            mod_preds = []
            for r in valid:
                score = r.module_scores.get(mod)
                if score is not None:
                    pred = 1 if score >= self.threshold else 0
                    mod_preds.append((r.label, pred))
            if mod_preds:
                correct = sum(1 for gt, p in mod_preds if gt == p)
                result.module_accuracy[mod] = correct / len(mod_preds)
            else:
                result.module_accuracy[mod] = 0.0

        # --- Per-module score arrays ---
        for mod in MODULE_NAMES:
            result.module_real_scores[mod] = [
                r.module_scores[mod] for r in valid
                if r.label == 0 and mod in r.module_scores
            ]
            result.module_fake_scores[mod] = [
                r.module_scores[mod] for r in valid
                if r.label == 1 and mod in r.module_scores
            ]

        # --- Calibration (reliability diagram) ---
        result.calib_mean_predicted, result.calib_fraction_pos = (
            self._calibration_curve(y_true, y_score, n_bins=10)
        )

        return result

    @staticmethod
    def _manual_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
        """Simple trapezoidal AUC without scikit-learn."""
        thresholds = np.sort(np.unique(y_score))[::-1]
        tprs = [0.0]
        fprs = [0.0]
        pos = y_true.sum()
        neg = len(y_true) - pos
        if pos == 0 or neg == 0:
            return 0.5
        for t in thresholds:
            preds = (y_score >= t).astype(int)
            tprs.append(float(((preds == 1) & (y_true == 1)).sum()) / pos)
            fprs.append(float(((preds == 1) & (y_true == 0)).sum()) / neg)
        tprs.append(1.0)
        fprs.append(1.0)
        return float(np.trapz(tprs, fprs))

    @staticmethod
    def _calibration_curve(
        y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10
    ) -> Tuple[List[float], List[float]]:
        """Compute calibration curve (reliability diagram) data."""
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        mean_predicted = []
        fraction_pos   = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (y_score >= lo) & (y_score < hi)
            if mask.sum() == 0:
                continue
            mean_predicted.append(float(y_score[mask].mean()))
            fraction_pos.append(float(y_true[mask].mean()))
        return mean_predicted, fraction_pos
