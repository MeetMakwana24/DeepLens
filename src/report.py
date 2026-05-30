import datetime
import cv2
from PIL import Image
from fpdf import FPDF


class PDF(FPDF):
    def header(self):
        pass

    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}} - Deepfake Forensic Report", 0, 0, "C")


class ForensicReportGenerator:
    MODULES = [
        ("Metadata Analysis", "metadata"),
        ("Frequency Analysis (FFT/DCT)", "frequency"),
        ("Noise Analysis (PRNU)", "noise"),
        ("Compression Analysis (ELA/Benford)", "compression"),
        ("Deep Model (ViT)", "deep_model"),
        ("Face Consistency Analysis", "face_consistency"),
        ("Patch Analysis", "patch_analysis"),
        ("CFA Analysis", "cfa"),
    ]

    @staticmethod
    def _verdict_from_score(score: float, suspicious_threshold: float, fake_threshold: float) -> str:
        if score < suspicious_threshold:
            return "LIKELY REAL"
        if score < fake_threshold:
            return "INCONCLUSIVE / NEEDS REVIEW"
        return "LIKELY AI / DEEPFAKE"

    @staticmethod
    def _pdf_safe_text(value) -> str:
        replacements = {
            "\u2014": "-",
            "\u2013": "-",
            "\u2018": "'",
            "\u2019": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u2026": "...",
            "\u00a0": " ",
        }
        text = str(value)
        for source, replacement in replacements.items():
            text = text.replace(source, replacement)
        return text.encode("latin-1", "replace").decode("latin-1")

    def generate(self, filename, results, fusion_result, suspicious_threshold=0.30, fake_threshold=0.70, image=None, provenance=None):
        score = fusion_result.get("final_score", 0.0)
        verdict = self._verdict_from_score(score, suspicious_threshold, fake_threshold)
        calibration = fusion_result.get("calibration", {})
        explainability = fusion_result.get("explainability", {})

        # Status emoji mapping
        if score >= fake_threshold:
            verdict_icon = "🔴"
        elif score >= suspicious_threshold:
            verdict_icon = "🟡"
        else:
            verdict_icon = "🟢"

        report = [
            "# 🔍 Image Forensic Analysis Report",
            f"**Date of Analysis:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Analyzed File:** `{filename}`",
        ]
        
        if image is not None:
            report.append("*(Original image is embedded in the PDF version of this report)*")

        report.extend([
            "",
            "## 1. Final Verdict",
            f"> {verdict_icon} **{verdict}**",
            f"> **Final AI Probability:** {score * 100:.2f}%",
            "",
            "## 2. Source Attribution",
        ])

        if provenance:
            prov_icon  = provenance.get("icon", "❓")
            prov_label = provenance.get("display", "Unknown")
            prov_conf  = float(provenance.get("confidence", 0.0))
            prov_desc  = provenance.get("description", "")
            report.extend([
                f"> {prov_icon} **Source: {prov_label}** (confidence: {prov_conf * 100:.0f}%)",
                f"> *{prov_desc}*",
                "",
                "**Supporting evidence:**",
            ])
            for ev in provenance.get("evidence", []):
                report.append(f"- {ev}")
            if not provenance.get("evidence"):
                report.append("- No specific evidence collected.")
            # Vote breakdown
            votes = provenance.get("votes", {})
            if votes:
                vote_strs = ", ".join(
                    f"{k.replace('_', ' ').title()}: {v * 100:.0f}%"
                    for k, v in sorted(votes.items(), key=lambda x: -x[1])
                )
                report.append(f"- **Vote breakdown:** {vote_strs}")

            # ── Model Fingerprint subsection ─────────────────────────
            mf = provenance.get("model_fingerprint") or {}
            mf_family = mf.get("model_family", "n/a")
            if mf_family not in ("n/a", "", None):
                mf_display  = mf.get("model_display", "Unknown")
                mf_conf     = float(mf.get("model_confidence", 0.0))
                mf_desc     = mf.get("model_description", "")
                mf_uncertain = bool(mf.get("model_uncertain", True))
                mf_signals  = mf.get("matching_signals", [])
                mf_cands    = mf.get("candidates", [])

                uncertain_label = " *(Uncertain)*" if mf_uncertain else ""
                report.extend([
                    "",
                    "### 🔎 Estimated AI Model",
                    f"**{mf_display}**{uncertain_label} — Model confidence: {mf_conf * 100:.0f}%",
                    f"*{mf_desc}*",
                ])
                if mf_signals:
                    report.append("**Matching signals:**")
                    for sig in mf_signals:
                        report.append(f"- {sig}")
                runners = [c for c in mf_cands[1:3] if c.get("score", 0) > 0.05]
                if runners:
                    alts = ", ".join(
                        f"{c['display']} ({c['score']*100:.0f}%)"
                        for c in runners
                    )
                    report.append(f"*Alternative candidates: {alts}*")
        else:
            report.append("> Source attribution not available.")

        report.extend([
            "",
            "## 3. Confidence Calibration",
            f"- **Raw Fusion Score:** {calibration.get('raw_score', score) * 100:.2f}%",
            f"- **Reliability Index:** {calibration.get('reliability', fusion_result.get('agreement', 0.0)) * 100:.2f}%",
            f"- *Details:* {calibration.get('details', 'Calibration details unavailable.')}",
            "",
            "## 4. Explainability Output",
        ])

        for line in explainability.get("evidence_lines", []):
            report.append(f"- {line}")
        if not explainability.get("evidence_lines"):
            report.append("- No explainability evidence lines available.")

        report.extend([
            "",
            "## 5. Summary of Forensic Modules",
            "",
            "| Module Name | Confidence | Status |",
            "|---|---|---|",
        ])

        for display_name, mod_key in self.MODULES:
            if mod_key in results and results[mod_key] is not None:
                mod_score = results[mod_key].get("confidence", 0.0)
                score_str = f"{mod_score * 100:.2f}%"
                if mod_score >= fake_threshold:
                    status = "🔴 LIKELY AI"
                elif mod_score >= suspicious_threshold:
                    status = "🟡 INCONCLUSIVE"
                else:
                    status = "🟢 LIKELY REAL"
            else:
                score_str = "N/A"
                status = "⚪ DID NOT RUN"
            report.append(f"| {display_name} | {score_str} | {status} |")

        report.extend([
            "",
            "## 6. Detailed Module Breakdown",
            "",
        ])

        for display_name, mod_key in self.MODULES:
            report.append(f"### {display_name}")
            if mod_key in results and results[mod_key] is not None:
                mod_res = results[mod_key]
                mod_score = mod_res.get("confidence", 0.0)
                details = mod_res.get("details", "No details provided.")
                report.append(f"**Confidence:** {mod_score * 100:.2f}%")
                if isinstance(details, list):
                    for item in details:
                        report.append(f"- {item}")
                else:
                    report.append(f"- {details}")
            else:
                report.append("*Module did not run or failed to produce results.*")
            report.append("")

        report.extend([
            "---",
            "### Report Information",
            f"- **Decision Thresholds:** Likely Real < {suspicious_threshold * 100:.0f}%, "
            f"Inconclusive {suspicious_threshold * 100:.0f}% - {fake_threshold * 100:.0f}%, "
            f"Likely AI/Deepfake >= {fake_threshold * 100:.0f}%",
            "- *Generated by Hybrid AI/Deepfake Detection Engine*"
        ])
        return "\n".join(report)

    def generate_pdf(self, filename, results, fusion_result, suspicious_threshold=0.30, fake_threshold=0.70, image=None, provenance=None):
        score = fusion_result.get("final_score", 0.0)
        verdict = self._verdict_from_score(score, suspicious_threshold, fake_threshold)
        calibration = fusion_result.get("calibration", {})
        explainability = fusion_result.get("explainability", {})

        pdf = PDF()
        pdf.alias_nb_pages()
        pdf.add_page()

        # Banner Header
        pdf.set_fill_color(30, 40, 60)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("helvetica", "B", 16)
        pdf.cell(0, 14, " HYBRID AI FORENSIC ANALYSIS REPORT", border=0, new_x="LMARGIN", new_y="NEXT", fill=True, align="C")
        pdf.ln(5)

        # Meta info
        pdf.set_text_color(100, 100, 100)
        pdf.set_font("helvetica", "", 10)
        pdf.cell(0, 6, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 6, self._pdf_safe_text(f"Target File: {filename}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

        if image is not None:
            try:
                pdf.image(image, w=90)
                pdf.ln(4)
            except Exception:
                pass

        pdf.set_draw_color(200, 200, 200)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(4)

        # Verdict box
        if score >= fake_threshold:
            pdf.set_fill_color(255, 230, 230)
            pdf.set_text_color(200, 0, 0)
        elif score >= suspicious_threshold:
            pdf.set_fill_color(255, 245, 220)
            pdf.set_text_color(200, 130, 0)
        else:
            pdf.set_fill_color(230, 255, 230)
            pdf.set_text_color(0, 150, 0)

        pdf.set_font("helvetica", "B", 14)
        pdf.cell(0, 10, f" FINAL VERDICT: {verdict} ", border=1, new_x="LMARGIN", new_y="NEXT", fill=True, align="C")
        
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 8, f"Final AI Probability: {score * 100:.2f}%", new_x="LMARGIN", new_y="NEXT", align="C")
        pdf.ln(4)

        # Source Attribution
        if provenance:
            prov_display = provenance.get("display", "Unknown")
            prov_icon    = provenance.get("icon", "?")
            prov_conf    = float(provenance.get("confidence", 0.0))
            prov_desc    = str(provenance.get("description", ""))
            prov_evidence = provenance.get("evidence", [])
            prov_votes   = provenance.get("votes", {})
            prov_label   = provenance.get("label", "unknown")

            # Colour block per label
            _prov_colors = {
                "real_camera": (0, 200, 120),
                "diffusion":   (220, 60, 80),
                "gan":         (240, 140, 40),
                "edited":      (200, 160, 0),
                "unknown":     (120, 130, 145),
            }
            r, g, b = _prov_colors.get(prov_label, (120, 130, 145))

            pdf.set_font("helvetica", "B", 12)
            pdf.set_fill_color(240, 240, 240)
            pdf.cell(0, 8, " Source Attribution", border=0, new_x="LMARGIN", new_y="NEXT", fill=True)

            pdf.set_fill_color(r, g, b)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("helvetica", "B", 11)
            label_text = f"  {prov_display}  (confidence: {prov_conf * 100:.0f}%)"
            # Encode safely
            label_text_safe = self._pdf_safe_text(label_text)
            pdf.cell(0, 9, label_text_safe, border=0, new_x="LMARGIN", new_y="NEXT", fill=True)
            pdf.ln(1)

            pdf.set_text_color(80, 80, 80)
            pdf.set_font("helvetica", "I", 9)
            desc_safe = self._pdf_safe_text(prov_desc)
            pdf.multi_cell(0, 5, desc_safe, new_x="LMARGIN", new_y="NEXT")

            pdf.set_font("helvetica", "B", 9)
            pdf.set_text_color(50, 50, 50)
            pdf.cell(0, 6, "Supporting evidence:", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("helvetica", "", 9)
            for ev in prov_evidence or ["No specific evidence collected."]:
                ev_safe = self._pdf_safe_text(ev)
                pdf.multi_cell(0, 5, f"  - {ev_safe}", new_x="LMARGIN", new_y="NEXT")

            if prov_votes:
                vote_str = "  Votes: " + "  |  ".join(
                    f"{k.replace('_', ' ').title()}: {v * 100:.0f}%"
                    for k, v in sorted(prov_votes.items(), key=lambda x: -x[1])
                )
                vote_safe = self._pdf_safe_text(vote_str)
                pdf.set_font("helvetica", "I", 8)
                pdf.set_text_color(100, 100, 100)
                pdf.multi_cell(0, 5, vote_safe, new_x="LMARGIN", new_y="NEXT")

            # ── Model fingerprint sub-section ─────────────────────────
            mf = provenance.get("model_fingerprint") or {}
            mf_family = mf.get("model_family", "n/a")
            if mf_family not in ("n/a", "", None):
                mf_display  = mf.get("model_display", "Unknown")
                mf_conf     = float(mf.get("model_confidence", 0.0))
                mf_desc     = str(mf.get("model_description", ""))
                mf_uncertain = bool(mf.get("model_uncertain", True))
                mf_signals  = mf.get("matching_signals", [])
                mf_cands    = mf.get("candidates", [])

                uncertain_sfx = " (Uncertain)" if mf_uncertain else ""
                display_text  = f"{mf_display}{uncertain_sfx}"

                pdf.ln(3)
                pdf.set_text_color(50, 50, 50)
                pdf.set_font("helvetica", "B", 10)
                pdf.cell(0, 6, " Estimated AI Model", new_x="LMARGIN", new_y="NEXT")

                pdf.set_fill_color(240, 245, 255)
                pdf.set_text_color(30, 30, 30)
                pdf.set_font("helvetica", "B", 10)
                disp_safe = self._pdf_safe_text(display_text)
                pdf.cell(0, 7, self._pdf_safe_text(f"  {disp_safe}  -  Confidence: {mf_conf * 100:.0f}%"),
                         border=0, new_x="LMARGIN", new_y="NEXT", fill=True)

                pdf.set_font("helvetica", "I", 9)
                pdf.set_text_color(100, 100, 100)
                desc_safe = self._pdf_safe_text(mf_desc)
                pdf.multi_cell(0, 5, desc_safe, new_x="LMARGIN", new_y="NEXT")

                if mf_signals:
                    pdf.set_font("helvetica", "B", 9)
                    pdf.set_text_color(50, 50, 50)
                    pdf.cell(0, 5, "Matching signals:", new_x="LMARGIN", new_y="NEXT")
                    pdf.set_font("helvetica", "", 8)
                    pdf.set_text_color(80, 80, 80)
                    for sig in mf_signals:
                        sig_safe = self._pdf_safe_text(sig)
                        pdf.multi_cell(0, 4, f"  - {sig_safe}", new_x="LMARGIN", new_y="NEXT")

                runners = [c for c in mf_cands[1:3] if c.get("score", 0) > 0.05]
                if runners:
                    alt_str = "  Alt. candidates: " + ", ".join(
                        f"{c['display']} ({c['score']*100:.0f}%)"
                        for c in runners
                    )
                    alt_safe = self._pdf_safe_text(alt_str)
                    pdf.set_font("helvetica", "I", 8)
                    pdf.set_text_color(120, 120, 120)
                    pdf.multi_cell(0, 4, alt_safe, new_x="LMARGIN", new_y="NEXT")

            pdf.set_text_color(0, 0, 0)
            pdf.ln(4)

        # Calibration
        pdf.set_font("helvetica", "B", 12)
        pdf.set_fill_color(240, 240, 240)
        pdf.cell(0, 8, " Confidence Calibration", border=0, new_x="LMARGIN", new_y="NEXT", fill=True)
        pdf.set_font("helvetica", "", 11)
        pdf.cell(0, 6, f"Raw Fusion Score: {calibration.get('raw_score', score) * 100:.2f}%", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 6, f"Reliability Index: {calibration.get('reliability', fusion_result.get('agreement', 0.0)) * 100:.2f}%", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(100, 100, 100)
        pdf.multi_cell(0, 6, self._pdf_safe_text(f"Details: {calibration.get('details', '')}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)
        pdf.ln(4)

        # Explainability
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 8, " Explainability Output", border=0, new_x="LMARGIN", new_y="NEXT", fill=True)
        pdf.set_font("helvetica", "", 11)
        for line in explainability.get("evidence_lines", []) or ["No explainability evidence lines available."]:
            clean = self._pdf_safe_text(line)
            pdf.multi_cell(0, 6, f"- {clean}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(6)

        # Modules Summary Table
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 8, " Summary of Forensic Modules", border=0, new_x="LMARGIN", new_y="NEXT", fill=True)
        pdf.set_font("helvetica", "B", 10)
        pdf.set_fill_color(220, 220, 220)
        pdf.cell(90, 8, "Module Name", border=1, align="C", fill=True)
        pdf.cell(30, 8, "Confidence", border=1, align="C", fill=True)
        pdf.cell(70, 8, "Status", border=1, align="C", new_x="LMARGIN", new_y="NEXT", fill=True)

        pdf.set_font("helvetica", "", 10)
        for display_name, mod_key in self.MODULES:
            if mod_key in results and results[mod_key] is not None:
                mod_score = results[mod_key].get("confidence", 0.0)
                score_text = f"{mod_score * 100:.2f}%"
                if mod_score >= fake_threshold:
                    status = "LIKELY AI"
                    pdf.set_text_color(220, 0, 0)
                elif mod_score >= suspicious_threshold:
                    status = "INCONCLUSIVE"
                    pdf.set_text_color(200, 130, 0)
                else:
                    status = "LIKELY REAL"
                    pdf.set_text_color(0, 150, 0)
            else:
                score_text = "N/A"
                status = "DID NOT RUN"
                pdf.set_text_color(150, 150, 150)

            pdf.cell(90, 8, self._pdf_safe_text(f" {display_name[:40]}"), border=1)
            pdf.cell(30, 8, score_text, border=1, align="C")
            pdf.cell(70, 8, status, border=1, align="C", new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(0, 0, 0)

        pdf.ln(8)

        # Heatmap
        if fusion_result.get("fused_heatmap") is not None:
            try:
                rgb_heatmap = cv2.cvtColor(fusion_result["fused_heatmap"], cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_heatmap)
                pdf.set_font("helvetica", "B", 12)
                pdf.set_fill_color(240, 240, 240)
                pdf.cell(0, 8, " Explainability Heatmap", border=0, new_x="LMARGIN", new_y="NEXT", fill=True)
                pdf.ln(2)
                pdf.image(pil_img, w=150)
                pdf.ln(8)
            except Exception:
                pass

        # Detailed breakdown
        pdf.set_font("helvetica", "B", 12)
        pdf.set_fill_color(240, 240, 240)
        pdf.cell(0, 8, " Detailed Module Breakdown", border=0, new_x="LMARGIN", new_y="NEXT", fill=True)
        pdf.ln(2)

        for display_name, mod_key in self.MODULES:
            pdf.set_font("helvetica", "B", 11)
            pdf.cell(0, 8, self._pdf_safe_text(display_name), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("helvetica", "", 10)

            if mod_key in results and results[mod_key] is not None:
                mod_res = results[mod_key]
                mod_score = mod_res.get("confidence", 0.0)
                details = str(mod_res.get("details", "No details provided."))
                pdf.set_text_color(100, 100, 100)
                pdf.cell(0, 6, f"Confidence: {mod_score * 100:.2f}%", new_x="LMARGIN", new_y="NEXT")
                pdf.set_text_color(0, 0, 0)
                clean_details = self._pdf_safe_text(details.replace("**", ""))
                pdf.multi_cell(0, 6, f"- {clean_details}", new_x="LMARGIN", new_y="NEXT")
            else:
                pdf.set_text_color(150, 150, 150)
                pdf.cell(0, 6, "Module did not run or failed to produce results.", new_x="LMARGIN", new_y="NEXT")
                pdf.set_text_color(0, 0, 0)
            
            pdf.set_draw_color(220, 220, 220)
            pdf.line(10, pdf.get_y()+1, 200, pdf.get_y()+1)
            pdf.ln(3)

        pdf.ln(5)
        pdf.set_font("helvetica", "I", 9)
        pdf.set_text_color(120, 120, 120)
        pdf.cell(0, 6, "Generated by Hybrid AI/Deepfake Detection Engine.", align="C", new_x="LMARGIN", new_y="NEXT")
        return bytes(pdf.output())
