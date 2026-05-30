"""
metadata.py – Pure metadata analysis for AI image detection.

This module inspects only the metadata embedded in image files:
- EXIF tags (software, make, model, capture time)
- XMP data (AI prompts, model names)
- MakerNotes (camera‑specific fields)
- Embedded JSON parameters (e.g., from Stable Diffusion)
- Software tag keyword matching

No pixel data, compression analysis, or external numeric libraries are used.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from typing import Any, Dict, List, Optional

from PIL import ExifTags, Image, ImageFile

# Allow loading of truncated images (safe for metadata extraction)
ImageFile.LOAD_TRUNCATED_IMAGES = True


class MetadataAnalyzer:
    """
    Lightweight metadata analyzer. Contributes a confidence score based solely
    on the presence, absence, and content of image metadata fields.
    """

    # ------------------------------------------------------------------
    # Configurable keyword lists
    # ------------------------------------------------------------------
    _AI_EDITOR_PATTERNS = [
        "photoshop", "gimp", "canva", "midjourney", "stable diffusion",
        "comfyui", "automatic1111", "adobe", "lightroom", "capture one",
        "davinci resolve", "affinity", "skylum", "darktable", "rawtherapee",
        "dall-e", "dalle", "invokeai", "sdxl", "flux", "krita", "ChatGPT", "Google"
    ]

    _PROCESSING_KEYWORDS = [
        "diffusion", "generator", "render", "ai art", "text-to-image",
        "txt2img", "img2img", "inpainting", "upscale", "enhance",
        "latent", "denoising", "vae", "checkpoint", "lora",
    ]

    _SUSPICIOUS_VERSION_PATTERNS = [
        r"\d+\.\d+\.\d+\.\d+",
        r"v\d+\.\d+",
        r"beta\d*",
        r"rc\d*",
    ]

    _CAMERA_SOFTWARE_KEYWORDS = [
        "camera", "raw", "dng", "cr2", "cr3", "nef", "arw", "orf", "rw2",
        "pentax", "nikon", "canon", "sony", "fuji", "olympus", "panasonic",
        "leica", "hasselblad", "phase one",
    ]

    _AI_KEYWORDS = (
        "stable diffusion", "midjourney", "dalle", "diffusion", "ai generated",
        "ai art", "comfyui", "automatic1111", "invokeai", "sdxl", "flux",
        "generative", "text-to-image", "txt2img", "checkpoint", "lora", "vae",
    )

    @classmethod
    def update_editor_patterns(cls, patterns: List[str]) -> None:
        cls._AI_EDITOR_PATTERNS.extend(patterns)

    @classmethod
    def update_processing_keywords(cls, keywords: List[str]) -> None:
        cls._PROCESSING_KEYWORDS.extend(keywords)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze(self, image_path: str) -> Dict[str, Any]:
        """
        Extract and evaluate metadata from the image.

        Returns a dictionary with:
            - confidence: float 0.0–1.0 based solely on metadata signals.
            - details: human‑readable summary.
            - ai_fingerprints: list of specific indicators found.
            - plus raw metadata fields (software, camera, format, etc.)
        """
        try:
            file_size = os.path.getsize(image_path)
            exiftool_data = self._extract_exiftool_metadata(image_path)

            with Image.open(image_path) as img:
                fmt = (img.format or "UNKNOWN").upper()
                width, height = img.size

                exif_raw = img.getexif()
                exif = {
                    ExifTags.TAGS.get(tag, str(tag)): value
                    for tag, value in exif_raw.items()
                }

            exif = self._merge_metadata_fields(exif, exiftool_data)

            xmp_data = self._parse_xmp(image_path)
            makernotes_data = self._parse_makernotes(exif_raw)
            embedded_json = self._search_embedded_json(image_path)

            if exiftool_data:
                xmp_data = self._merge_xmp_data(xmp_data, exiftool_data)
                makernotes_data = self._merge_makernotes_data(makernotes_data, exiftool_data)

            has_exif = bool(exif) or self._has_exif_fields(exiftool_data)
            has_xmp = bool(xmp_data) or self._has_xmp_fields(exiftool_data)
            has_makernotes = bool(makernotes_data) or self._has_makernotes_fields(exiftool_data)
            has_embedded_json = embedded_json is not None
            has_any_metadata = has_exif or has_xmp or has_makernotes or has_embedded_json or self._has_any_file_metadata(exiftool_data)

            software = str(exif.get("Software", "")).strip()
            make = str(exif.get("Make", "")).strip()
            model = str(exif.get("Model", "")).strip()
            datetime_original = str(exif.get("DateTimeOriginal", "")).strip()

            suspicion = 0.0
            findings: List[str] = []
            ai_fingerprints: List[str] = []

            # ------------------------------------------------------------------
            # 1. Basic metadata presence / absence
            # ------------------------------------------------------------------
            if not has_exif:
                # Complete absence of EXIF is suspicious for JPEG, less so for PNG
                if fmt == "JPEG":
                    if has_any_metadata:
                        findings.append("JPEG has no EXIF metadata but has other metadata (File/PNG headers).")
                    else:
                        suspicion += 0.25
                        findings.append("JPEG has no metadata at all — likely stripped intentionally.")
                        ai_fingerprints.append("All metadata stripped from JPEG")
                else:
                    if has_any_metadata:
                        findings.append(f"No EXIF metadata (image has File/{fmt} header metadata).")
                    else:
                        suspicion += 0.05
                        findings.append(f"No EXIF metadata (common for {fmt} from social media).")
            else:
                findings.append("EXIF metadata present.")

            if has_xmp:
                findings.append("XMP metadata detected.")
                if xmp_data.get("ai_detected"):
                    suspicion += 0.45
                    ai_fingerprints.append(f"AI tool in XMP: {xmp_data.get('ai_source')}")
                if xmp_data.get("prompt"):
                    ai_fingerprints.append(f"Prompt in XMP: {xmp_data['prompt'][:80]}...")
                    suspicion += 0.30
                if xmp_data.get("models"):
                    ai_fingerprints.append(f"Models in XMP: {', '.join(xmp_data['models'][:3])}")
                    suspicion += 0.20
            else:
                findings.append("No XMP metadata found.")

            if has_makernotes:
                findings.append("MakerNotes detected.")
                if makernotes_data.get("ai_detected"):
                    suspicion += 0.40
                    ai_fingerprints.append(f"AI fingerprint in MakerNotes: {makernotes_data.get('ai_source')}")

            if has_embedded_json:
                findings.append("Embedded JSON parameters detected.")
                suspicion += 0.35
                ai_fingerprints.append(f"JSON pattern: {embedded_json['pattern']}")

            # ------------------------------------------------------------------
            # 2. Software tag analysis
            # ------------------------------------------------------------------
            if software:
                findings.append(f"Software tag: {software}")
                ai_software_info = self._detect_ai_software(software)
                if ai_software_info:
                    findings.append(f"Detected: {ai_software_info['type']} ({ai_software_info['matched']})")
                    suspicion += ai_software_info["confidence"]
                    if ai_software_info["type"] in ("editor", "processing"):
                        ai_fingerprints.append(f"AI software: {ai_software_info['matched']}")
            else:
                findings.append("No software tag found.")

            # Camera info (make/model) – presence reduces suspicion
            if make or model:
                findings.append(f"Camera tag: {(make + ' ' + model).strip()}")
                camera_software = self._detect_ai_software(make + " " + model)
                if camera_software and camera_software["type"] == "camera":
                    suspicion = max(0.0, suspicion - 0.15)
            else:
                findings.append("No camera make/model tags found.")

            # Processing software without camera info is suspicious
            if software and not (make or model):
                ai_sw = self._detect_ai_software(software)
                if ai_sw and ai_sw["type"] in ("editor", "processing"):
                    suspicion += 0.15
                    findings.append("Processing software present without camera info – likely AI‑generated.")

            # Original capture time – presence reduces suspicion slightly
            if datetime_original:
                findings.append(f"Original capture time present: {datetime_original}")
                suspicion = max(0.0, suspicion - 0.05)
            else:
                findings.append("No original capture timestamp found.")

            # ------------------------------------------------------------------
            # 3. Build final confidence and output
            # ------------------------------------------------------------------
            layers = []
            if has_exif:
                layers.append("EXIF")
            if has_xmp:
                layers.append("XMP")
            if has_makernotes:
                layers.append("MakerNotes")
            if has_embedded_json:
                layers.append("JSON")

            # Clamp confidence between 0.0 and 1.0 without numpy
            confidence = max(0.0, min(1.0, suspicion))

            details_lines = [
                f"Metadata Score: {confidence * 100:.1f}%",
                f"  Format        : {fmt}",
                f"  Dimensions    : {width}x{height}",
                f"  File Size     : {file_size / 1024:.1f} KB",
                f"  Layers        : {', '.join(layers) if layers else 'None'}",
            ]
            if ai_fingerprints:
                details_lines.append("  AI Fingerprints:")
                details_lines.extend(f"    - {fp}" for fp in ai_fingerprints)
            details_lines.extend(findings)
            details = "\n".join(details_lines)

            return {
                "confidence": confidence,
                "heatmap": None,                     # kept for interface compatibility
                "details": details,
                "metadata_present": has_exif,
                "any_metadata_present": has_any_metadata,
                "xmp_present": has_xmp,
                "makernotes_present": has_makernotes,
                "embedded_json_present": has_embedded_json,
                "ai_fingerprints": ai_fingerprints,
                "software": software,
                "camera_make": make,
                "camera_model": model,
                "capture_time": datetime_original,
                "format": fmt,
                "width": width,
                "height": height,
                "file_size_bytes": file_size,
                "xmp_data": xmp_data,
                "makernotes_data": makernotes_data,
                "exiftool_data": exiftool_data,
                "exiftool_summary": self._summarize_exiftool_groups(exiftool_data),
            }

        except Exception as exc:
            return {
                "confidence": 0.0,
                "heatmap": None,
                "details": f"Metadata analysis failed: {exc}",
                "metadata_present": False,
                "any_metadata_present": False,
                "xmp_present": False,
                "makernotes_present": False,
                "embedded_json_present": False,
                "ai_fingerprints": [],
                "software": "",
                "camera_make": "",
                "camera_model": "",
                "capture_time": "",
                "format": "unknown",
                "width": 0,
                "height": 0,
                "file_size_bytes": 0,
                "xmp_data": {},
                "makernotes_data": {},
                "exiftool_data": {},
                "exiftool_summary": {},
            }

    # ------------------------------------------------------------------
    # Metadata extraction helpers (unchanged logic, pure text processing)
    # ------------------------------------------------------------------
    def _extract_exiftool_metadata(self, image_path: str) -> Dict[str, Any]:
        """Extract metadata via exiftool as a fallback for tags Pillow may miss."""
        try:
            completed = subprocess.run(
                ["exiftool", "-j", "-a", "-G1", "-s", image_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0 or not completed.stdout.strip():
                return {}

            payload = json.loads(completed.stdout)
            if not payload:
                return {}

            raw = payload[0]
            normalized: Dict[str, Any] = {}
            for key, value in raw.items():
                canonical = self._canonical_tag_name(key)
                normalized[canonical] = value

            normalized["_raw"] = raw
            return normalized
        except Exception:
            return {}

    def _canonical_tag_name(self, tag_name: str) -> str:
        """Normalize metadata tag names for tolerant lookup."""
        text = str(tag_name)
        if ":" in text:
            text = text.split(":", 1)[1]
        text = text.replace("[", "").replace("]", "")
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    def _merge_metadata_fields(self, pil_exif: Dict[str, Any], exiftool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Prefer Pillow fields, but fill gaps from exiftool."""
        merged = dict(pil_exif)
        if not exiftool_data:
            return merged

        candidate_keys = {
            "Software": ("software", "creatortool", "xmptoolkit"),
            "Make": ("make",),
            "Model": ("model",),
            "DateTimeOriginal": ("datetimeoriginal", "createdate", "modifydate"),
            "ImageDescription": ("imagedescription", "description"),
            "Artist": ("artist",),
        }

        for target, keys in candidate_keys.items():
            if merged.get(target):
                continue
            for key in keys:
                value = exiftool_data.get(self._canonical_tag_name(key))
                if value:
                    merged[target] = value
                    break
        return merged

    def _merge_xmp_data(self, xmp_data: Dict[str, Any], exiftool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Augment XMP findings from exiftool output."""
        merged = dict(xmp_data)
        if not exiftool_data:
            return merged

        raw = exiftool_data.get("_raw", {}) if isinstance(exiftool_data, dict) else {}
        for key, value in raw.items():
            # Use the original raw key (with group prefix) to detect XMP/IPTC group membership
            key_upper = str(key).upper()
            canonical_key = self._canonical_tag_name(key)
            if key_upper.startswith("XMP") or key_upper.startswith("IPTC"):
                merged.setdefault("xmp_tags", {})[key] = value
                if isinstance(value, str):
                    value_lower = value.lower()
                    for keyword in self._AI_KEYWORDS:
                        if keyword in value_lower:
                            merged["ai_detected"] = True
                            merged.setdefault("ai_source", keyword)
                            break
                    if "prompt" in canonical_key and value.strip():
                        merged.setdefault("prompt", value.strip())
                    if any(token in canonical_key for token in ("model", "checkpoint", "lora", "vae")):
                        models = merged.setdefault("models", [])
                        if value not in models:
                            models.append(value)
        return merged

    def _merge_makernotes_data(self, makernotes_data: Dict[str, Any], exiftool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Augment MakerNotes findings from exiftool output."""
        merged = dict(makernotes_data)
        if not exiftool_data:
            return merged

        raw = exiftool_data.get("_raw", {}) if isinstance(exiftool_data, dict) else {}
        for key, value in raw.items():
            # Use original raw key to detect MakerNotes group membership
            if "makernote" in str(key).lower():
                merged.setdefault("makernote_tags", {})[key] = value
                if isinstance(value, str):
                    value_lower = value.lower()
                    for keyword in self._AI_KEYWORDS:
                        if keyword in value_lower:
                            merged["ai_detected"] = True
                            merged.setdefault("ai_source", keyword)
                            break
        return merged

    def _has_exif_fields(self, exiftool_data: Dict[str, Any]) -> bool:
        """Check if exiftool found any tags in EXIF-family groups."""
        if not exiftool_data:
            return False
        raw = exiftool_data.get("_raw", {}) if isinstance(exiftool_data, dict) else {}
        exif_prefixes = ("EXIF:", "IFD0:", "ExifIFD:", "GPS:", "InteropIFD:")
        return any(str(k).startswith(exif_prefixes) for k in raw)

    def _has_any_file_metadata(self, exiftool_data: Dict[str, Any]) -> bool:
        """Check if exiftool found any metadata at all (including File/PNG/JPEG headers)."""
        if not exiftool_data:
            return False
        raw = exiftool_data.get("_raw", {}) if isinstance(exiftool_data, dict) else {}
        # Exclude purely system-level keys (SourceFile, ExifToolVersion)
        meaningful_keys = [
            k for k in raw
            if not str(k) in ("SourceFile", "ExifTool:ExifToolVersion", "ExifToolVersion")
        ]
        return len(meaningful_keys) > 0

    def _has_xmp_fields(self, exiftool_data: Dict[str, Any]) -> bool:
        """Check if exiftool found any XMP-group tags (checks raw key, not canonical)."""
        if not exiftool_data:
            return False
        raw = exiftool_data.get("_raw", {}) if isinstance(exiftool_data, dict) else {}
        return any(str(k).upper().startswith("XMP") for k in raw)

    def _has_makernotes_fields(self, exiftool_data: Dict[str, Any]) -> bool:
        """Check if exiftool found any MakerNotes-group tags (checks raw key, not canonical)."""
        if not exiftool_data:
            return False
        raw = exiftool_data.get("_raw", {}) if isinstance(exiftool_data, dict) else {}
        return any("makernote" in str(k).lower() for k in raw)

    def _summarize_exiftool_groups(self, exiftool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize exiftool metadata by group for easy inspection.

        Returns a dict with:
            - groups: list of group names found (System, File, PNG, EXIF, XMP, etc.)
            - tag_count: total number of tags found
            - notable_tags: dict of interesting tags (Software, Make, Model, DateTimeOriginal, etc.)
        """
        if not exiftool_data:
            return {"groups": [], "tag_count": 0, "notable_tags": {}}

        raw = exiftool_data.get("_raw", {})
        groups = set()
        notable_keys = ["Software", "Make", "Model", "DateTimeOriginal", "CreateDate", "ModifyDate", "Artist", "ImageDescription"]
        notable_tags = {}

        for key, value in raw.items():
            # Extract group from "Group:TagName" format
            if ":" in str(key):
                group = str(key).split(":", 1)[0]
                groups.add(group)
            # Collect notable tags (check both original and canonical name)
            canonical = self._canonical_tag_name(key)
            for nk in notable_keys:
                if canonical == self._canonical_tag_name(nk):
                    notable_tags[nk] = value
                    break

        return {
            "groups": sorted(groups),
            "tag_count": len(raw),
            "notable_tags": notable_tags,
        }

    def _detect_ai_software(self, software: str) -> Optional[Dict[str, Any]]:
        if not software:
            return None
        software_lower = software.lower()
        detected = {"type": None, "confidence": 0.0, "matched": None}

        for editor in self._AI_EDITOR_PATTERNS:
            if editor in software_lower:
                detected["type"] = "editor"
                detected["confidence"] = 0.85
                detected["matched"] = editor
                return detected

        for keyword in self._PROCESSING_KEYWORDS:
            if keyword in software_lower:
                detected["type"] = "processing"
                detected["confidence"] = 0.70
                detected["matched"] = keyword
                return detected

        for keyword in self._CAMERA_SOFTWARE_KEYWORDS:
            if keyword in software_lower:
                detected["type"] = "camera"
                detected["confidence"] = -0.20
                detected["matched"] = keyword
                return detected

        if len(software) > 50:
            detected["type"] = "suspicious_long"
            detected["confidence"] = 0.30
            detected["matched"] = "long_string"
            return detected

        for pattern in self._SUSPICIOUS_VERSION_PATTERNS:
            if re.search(pattern, software):
                detected["type"] = "unusual_version"
                detected["confidence"] = 0.25
                detected["matched"] = pattern
                return detected

        return detected if detected["type"] else None

    def _parse_xmp(self, image_path: str) -> Dict[str, Any]:
        xmp_data = {}
        try:
            with open(image_path, "rb") as f:
                content = f.read()

            xmp_start = content.find(b"<x:xmpmeta")
            if xmp_start == -1:
                xmp_start = content.find(b"<?xpacket begin")
            if xmp_start == -1:
                return xmp_data

            xmp_end = content.find(b"</x:xmpmeta>")
            if xmp_end == -1:
                xmp_end = content.find(b"<?xpacket end")
            if xmp_end == -1:
                return xmp_data

            xmp_bytes = content[xmp_start:xmp_end + 20]
            try:
                xmp_str = xmp_bytes.decode("utf-8", errors="ignore")
                xmp_data["raw"] = xmp_str[:2000]
            except Exception:
                pass

            if "prompt" in xmp_str.lower():
                prompt_match = re.search(
                    r'(?:prompt|text|description)[^<]*["\']?([^"<>\n]{10,2000})',
                    xmp_str,
                    re.IGNORECASE,
                )
                if prompt_match:
                    xmp_data["prompt"] = prompt_match.group(1).strip()

            for keyword in self._AI_KEYWORDS:
                if keyword in xmp_str.lower():
                    xmp_data["ai_detected"] = True
                    xmp_data["ai_source"] = keyword
                    break

            model_matches = re.findall(
                r'(?:model|checkpoint|vae|lora)["\s:=]+([a-zA-Z0-9_\-\.]+)',
                xmp_str,
                re.IGNORECASE,
            )
            if model_matches:
                xmp_data["models"] = list(set(model_matches[:5]))

            ns_match = re.search(r'xmlns:([^=]+)="([^"]+)"', xmp_str)
            if ns_match:
                xmp_data["namespace"] = ns_match.group(1)

        except Exception:
            pass
        return xmp_data

    def _parse_makernotes(self, exif_raw) -> Dict[str, Any]:
        makernotes_data = {}
        for tag_id, value in exif_raw.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if "maker" in tag_name.lower() or tag_name in ("MakerNote", "MakerNotes"):
                if isinstance(value, bytes):
                    try:
                        makernotes_data["raw_bytes"] = len(value)
                        hex_preview = value[:200].hex()
                        makernotes_data["preview_hex"] = hex_preview

                        for keyword in self._AI_KEYWORDS:
                            if keyword.encode() in value.lower():
                                makernotes_data["ai_detected"] = True
                                makernotes_data["ai_source"] = keyword
                                break
                    except Exception:
                        pass
                else:
                    makernotes_data[tag_name] = str(value)[:500]
        return makernotes_data

    def _search_embedded_json(self, image_path: str) -> Optional[Dict[str, Any]]:
        try:
            with open(image_path, "rb") as f:
                content = f.read()

            patterns = [
                b'{"prompt"',
                b'{"text"',
                b'{"model"',
                b'"sd_model"',
                b'"midjourney"',
                b'"stable_diffusion"',
                b'"parameters"',
                b'"extra_params"',
            ]

            for pattern in patterns:
                idx = content.find(pattern)
                if idx != -1:
                    start = max(0, idx - 5)
                    snippet = content[start:start + 500]
                    try:
                        json_str = snippet.decode("utf-8", errors="ignore")
                        if "{" in json_str:
                            return {"snippet": json_str[:1000], "pattern": pattern.decode()}
                    except Exception:
                        pass
        except Exception:
            pass
        return None