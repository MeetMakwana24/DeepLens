"""Shared face detection utilities for forensic modules."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

CandidateBox = Tuple[int, int, int, int, float, str]
XYWHBox = Tuple[int, int, int, int]
XYXYBox = Tuple[int, int, int, int]


class FaceDetector:
    """Detect faces with MTCNN/MediaPipe when available, with Haar fallback."""

    def __init__(self, device: Optional[object] = None, min_face_size: int = 32):
        self.backends: List[str] = []
        self.primary_backend = "none"
        self._min_face_size = min_face_size

        try:
            from facenet_pytorch import MTCNN  # noqa: F401
            import torch

            mtcnn_device = device
            if mtcnn_device is None:
                mtcnn_device = "cuda" if torch.cuda.is_available() else "cpu"
            self._mtcnn_detector = MTCNN(
                keep_all=True,
                min_face_size=min_face_size,
                device=mtcnn_device,
                post_process=False,
            )
            self.backends.append("mtcnn")
        except Exception:
            pass

        try:
            import mediapipe as mp  # noqa: F401

            self._mp_face_detection = (
                mp.solutions.face_detection.FaceDetection(
                    min_detection_confidence=0.35,
                    model_selection=1,
                )
            )
            self.backends.append("mediapipe")
        except Exception:
            pass

        self._haar_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_profileface.xml"
        )
        if not self._haar_detector.empty():
            self.backends.append("haar")

        if self.backends:
            self.primary_backend = self.backends[0]

    def detect_xywh(
        self,
        image_bgr: np.ndarray,
        max_faces: Optional[int] = None,
        prominent_ratio: float = 0.40,
    ) -> List[XYWHBox]:
        """Return filtered face boxes as ``(x, y, w, h)``."""
        h, w = image_bgr.shape[:2]
        candidates: List[CandidateBox] = []

        for backend in self.backends:
            if backend == "mtcnn":
                candidates.extend(self._detect_mtcnn(image_bgr, h, w))
            elif backend == "mediapipe":
                candidates.extend(self._detect_mediapipe(image_bgr, h, w))

        faces = self._dedupe(candidates, h, w, prominent_ratio)
        if not faces and "haar" in self.backends:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._dedupe(self._detect_haar(gray, h, w), h, w, prominent_ratio)

        if max_faces is not None:
            faces = faces[:max_faces]
        return faces

    def detect_xyxy(
        self,
        image_bgr: np.ndarray,
        max_faces: Optional[int] = 3,
        pad_ratio: float = 0.35,
        prominent_ratio: float = 0.40,
    ) -> List[XYXYBox]:
        """Return filtered face boxes as padded ``(x0, y0, x1, y1)`` crops."""
        h, w = image_bgr.shape[:2]
        boxes = []
        for x, y, bw, bh in self.detect_xywh(
            image_bgr,
            max_faces=max_faces,
            prominent_ratio=prominent_ratio,
        ):
            pad = int(max(bw, bh) * pad_ratio)
            boxes.append((
                max(0, x - pad),
                max(0, y - pad),
                min(w, x + bw + pad),
                min(h, y + bh + pad),
            ))
        return boxes

    def _detect_mediapipe(self, image_bgr: np.ndarray, h: int, w: int) -> List[CandidateBox]:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        try:
            results = self._mp_face_detection.process(image_rgb)
        except Exception:
            return []
        if not results or not results.detections:
            return []

        faces = []
        for det in results.detections:
            confidence = float(det.score[0]) if det.score else 0.0
            if confidence < 0.45:
                continue
            bb = det.location_data.relative_bounding_box
            x = int(bb.xmin * w)
            y = int(bb.ymin * h)
            bw = int(bb.width * w)
            bh = int(bb.height * h)
            x = max(0, x)
            y = max(0, y)
            bw = min(w - x, bw)
            bh = min(h - y, bh)
            if bw > 0 and bh > 0:
                faces.append((x, y, bw, bh, confidence, "mediapipe"))
        return faces

    def _detect_mtcnn(self, image_bgr: np.ndarray, h: int, w: int) -> List[CandidateBox]:
        from PIL import Image

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        try:
            detected_boxes, probabilities = self._mtcnn_detector.detect(pil_image)
        except Exception:
            return []
        if detected_boxes is None:
            return []

        faces = []
        for idx, box in enumerate(detected_boxes):
            confidence = float(probabilities[idx]) if probabilities is not None else 1.0
            if confidence < 0.90:
                continue
            x0, y0, x1, y1 = (int(v) for v in box)
            x0 = max(0, x0)
            y0 = max(0, y0)
            bw = min(w - x0, x1 - x0)
            bh = min(h - y0, y1 - y0)
            if bw > 0 and bh > 0:
                faces.append((x0, y0, bw, bh, confidence, "mtcnn"))
        return faces

    def _detect_haar(self, gray: np.ndarray, h: int, w: int) -> List[CandidateBox]:
        min_size = int(max(40, h * 0.05))
        eq = cv2.equalizeHist(gray.astype(np.uint8))
        faces = []

        frontal = self._haar_detector.detectMultiScale(
            eq, scaleFactor=1.1, minNeighbors=4, minSize=(min_size, min_size)
        )
        profile = self._profile_cascade.detectMultiScale(
            eq, scaleFactor=1.1, minNeighbors=4, minSize=(min_size, min_size)
        )

        if len(frontal) > 0:
            faces.extend([(x, y, bw, bh, 0.60, "haar") for x, y, bw, bh in frontal.tolist()])
        if len(profile) > 0:
            faces.extend([(x, y, bw, bh, 0.55, "haar") for x, y, bw, bh in profile.tolist()])
        return faces

    def _dedupe(
        self,
        candidates: List[CandidateBox],
        h: int,
        w: int,
        prominent_ratio: float,
    ) -> List[XYWHBox]:
        filtered = []
        min_side = max(32, int(min(h, w) * 0.035))
        max_area = h * w * 0.85

        for x, y, bw, bh, confidence, backend in candidates:
            x = max(0, min(int(x), w - 1))
            y = max(0, min(int(y), h - 1))
            bw = max(0, min(int(bw), w - x))
            bh = max(0, min(int(bh), h - y))
            if bw < min_side or bh < min_side:
                continue
            aspect = bw / float(bh)
            area = bw * bh
            if not 0.55 <= aspect <= 1.75 or area > max_area:
                continue
            filtered.append((x, y, bw, bh, float(confidence), backend))

        filtered.sort(key=lambda b: (b[4], b[2] * b[3]), reverse=True)

        selected: List[CandidateBox] = []
        for candidate in filtered:
            if all(
                self._box_iou(candidate, chosen) < 0.35
                and self._box_overlap_ratio(candidate, chosen) < 0.70
                for chosen in selected
            ):
                selected.append(candidate)

        selected.sort(key=lambda b: b[2] * b[3], reverse=True)
        if selected and prominent_ratio > 0:
            largest_area = selected[0][2] * selected[0][3]
            selected = [
                box for box in selected
                if box[2] * box[3] >= largest_area * prominent_ratio
            ]
        return [(x, y, bw, bh) for x, y, bw, bh, _, _ in selected]

    @staticmethod
    def _box_iou(a: CandidateBox, b: CandidateBox) -> float:
        ax1, ay1, aw, ah = a[:4]
        bx1, by1, bw, bh = b[:4]
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter_w = max(0, ix2 - ix1)
        inter_h = max(0, iy2 - iy1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return 0.0
        union_area = aw * ah + bw * bh - inter_area
        return inter_area / float(max(union_area, 1))

    @staticmethod
    def _box_overlap_ratio(a: CandidateBox, b: CandidateBox) -> float:
        """
        Return intersection divided by the smaller box area.

        This is stricter than IoU for nested detections, which frequently happen
        when multiple detectors lock onto the same face with different padding.
        """
        ax1, ay1, aw, ah = a[:4]
        bx1, by1, bw, bh = b[:4]
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter_w = max(0, ix2 - ix1)
        inter_h = max(0, iy2 - iy1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return 0.0
        smaller_area = min(aw * ah, bw * bh)
        return inter_area / float(max(smaller_area, 1))
