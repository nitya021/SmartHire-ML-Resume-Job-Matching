"""Unit tests for SmartHire resume parsing, preprocessing, text features, and match features.

Runnable via either:
    .venv\\Scripts\\python.exe -m unittest -v tests/test_features.py
or (if pytest is installed):
    pytest -v tests/test_features.py
"""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest
import zipfile
import zlib

import numpy as np
import pandas as pd

from src.data.preprocess import clean_text, standardize_naukri_experience
from src.evaluate import (
    evaluate_classification,
    evaluate_clustering,
    evaluate_fit_predictor,
    evaluate_salary_regression,
    precision_at_k,
)
from src.features.match_features import (
    compute_education_match,
    compute_experience_match,
    compute_skill_overlap,
)
from src.features.text_features import analyze_skill_gap, extract_skills
from src.models.fit_predictor import TransparentFitScorer, build_logistic_regression_pipeline
from src.parsing.resume_parser import (
    CorruptedFileError,
    EmptyResumeError,
    UnsupportedFileTypeError,
    extract_resume_text,
    parse_resume,
    parse_resume_bytes,
    safe_parse_resume,
    safe_parse_resume_bytes,
)


def _make_minimal_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    """Create a genuine minimal Office Open XML (.docx) archive in memory."""
    body_parts: list[str] = []
    for p in paragraphs:
        esc = p.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        body_parts.append(f"<w:p><w:r><w:t>{esc}</w:t></w:r></w:p>")
    if table_rows:
        tr_xml = []
        for row in table_rows:
            tcs = "".join(
                f"<w:tc><w:p><w:r><w:t>{c.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')}</w:t></w:r></w:p></w:tc>"
                for c in row
            )
            tr_xml.append(f"<w:tr>{tcs}</w:tr>")
        body_parts.append(f"<w:tbl>{''.join(tr_xml)}</w:tbl>")

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}</w:body>"
        "</w:document>"
    ).encode("utf-8")

    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    ).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _make_minimal_pdf_bytes(text_lines: list[str], *, compress: bool = False) -> bytes:
    """Create a genuine minimal PDF-1.4 document with optional FlateDecode stream."""
    stream_cmds = ["BT", "/F1 12 Tf"]
    for line in text_lines:
        esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_cmds.append(f"({esc}) Tj")
    stream_cmds.append("ET")
    raw_stream = "\n".join(stream_cmds).encode("latin-1")

    if compress:
        stream_body = zlib.compress(raw_stream)
        filter_entry = b"/Filter /FlateDecode "
    else:
        stream_body = raw_stream
        filter_entry = b""

    parts = [
        b"%PDF-1.4\n",
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n",
        b"4 0 obj << " + filter_entry + f"/Length {len(stream_body)} >> stream\n".encode("ascii")
        + stream_body
        + b"\nendstream endobj\n",
        b"%%EOF\n",
    ]
    return b"".join(parts)


class TestResumeParser(unittest.TestCase):
    """Tests for PDF, DOCX, and TXT extraction plus safety/error handling."""

    def test_parse_txt_utf8_and_preserves_tech_tokens(self) -> None:
        sample = "Jane Doe\nSkills: Python, C++, C#, .NET, SQL\nPortfolio: https://example.com"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "resume.txt"
            p.write_text(sample, encoding="utf-8")
            res = parse_resume(p)
            self.assertTrue(res.ok)
            self.assertEqual(res.file_type, "txt")
            for token in ("Jane Doe", "Python", "C++", "C#", ".NET", "SQL", "https://example.com"):
                self.assertIn(token, res.text)
            # extract_resume_text convenience helper matches
            self.assertEqual(extract_resume_text(p), res.text)

    def test_parse_txt_cp1252_and_utf8_bom(self) -> None:
        res_bom = parse_resume_bytes("Naïve Bayes • Python".encode("utf-8-sig"), "bom.txt")
        self.assertIn("Naïve Bayes", res_bom.text)
        res_cp = parse_resume_bytes("Senior Engineer – Python".encode("cp1252"), "win.txt")
        self.assertIn("Senior Engineer", res_cp.text)
        self.assertIn("Python", res_cp.text)

    def test_parse_docx_paragraphs_and_tables(self) -> None:
        docx_bytes = _make_minimal_docx_bytes(
            paragraphs=["John Smith", "Summary: Backend developer with 5 years experience"],
            table_rows=[["Skill", "Tool"], ["Language", "Java, Python, C#"]],
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "resume.docx"
            p.write_bytes(docx_bytes)
            res = parse_resume(p)
            self.assertTrue(res.ok)
            self.assertEqual(res.file_type, "docx")
            self.assertIn("John Smith", res.text)
            self.assertIn("Backend developer", res.text)
            self.assertIn("Java, Python, C#", res.text)

    def test_parse_pdf_uncompressed_and_flatedecode(self) -> None:
        lines = ["Alice Patel", "Data Scientist - Python, SQL, Machine Learning"]
        for compressed in (False, True):
            pdf_bytes = _make_minimal_pdf_bytes(lines, compress=compressed)
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / ("comp.pdf" if compressed else "plain.pdf")
                p.write_bytes(pdf_bytes)
                res = parse_resume(p)
                self.assertTrue(res.ok)
                self.assertEqual(res.file_type, "pdf")
                self.assertIn("Alice Patel", res.text)
                self.assertIn("Machine Learning", res.text)

    def test_parse_pdf_array_tj_kerning(self) -> None:
        raw_stream = b"BT /F1 12 Tf [(Data) -250 (Engineer) -250 (SQL)] TJ ET"
        pdf_bytes = (
            b"%PDF-1.4\n"
            b"1 0 obj << /Length " + str(len(raw_stream)).encode("ascii") + b" >> stream\n"
            + raw_stream
            + b"\nendstream endobj\n%%EOF\n"
        )
        res = parse_resume_bytes(pdf_bytes, "kerning.pdf")
        self.assertIn("Data Engineer SQL", res.text)

    def test_missing_file_and_directory(self) -> None:
        with self.assertRaises(FileNotFoundError):
            parse_resume("non_existent_resume_xyz.pdf")
        safe_res = safe_parse_resume("non_existent_resume_xyz.pdf")
        self.assertFalse(safe_res.ok)
        self.assertEqual(safe_res.text, "")
        self.assertIsNotNone(safe_res.error)

        with tempfile.TemporaryDirectory() as tmp:
            safe_dir = safe_parse_resume(tmp)
            self.assertFalse(safe_dir.ok)

    def test_unsupported_extension(self) -> None:
        for fname in ("resume.jpg", "resume.doc", "resume.csv", "no_extension"):
            with self.assertRaises(UnsupportedFileTypeError):
                parse_resume_bytes(b"hello world", fname)

    def test_empty_and_whitespace_files(self) -> None:
        with self.assertRaises(EmptyResumeError):
            parse_resume_bytes(b"", "empty.txt")
        with self.assertRaises(EmptyResumeError):
            parse_resume_bytes(b"   \n\t  ", "blank.txt")
        with self.assertRaises(EmptyResumeError):
            parse_resume_bytes(_make_minimal_docx_bytes(["   "]), "blank.docx")
        with self.assertRaises(EmptyResumeError):
            parse_resume_bytes(_make_minimal_pdf_bytes([""]), "blank.pdf")

    def test_corrupted_docx_and_pdf_and_binary_txt(self) -> None:
        # Random bytes pretending to be DOCX
        with self.assertRaises(CorruptedFileError):
            parse_resume_bytes(b"NOT_A_ZIP_FILE_12345", "corrupt.docx")

        # Valid ZIP missing word/document.xml
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("other.txt", "hello")
        with self.assertRaises(CorruptedFileError):
            parse_resume_bytes(buf.getvalue(), "incomplete.docx")

        # Bad PDF header
        with self.assertRaises(CorruptedFileError):
            parse_resume_bytes(b"JUNK_BYTES_NO_HEADER", "corrupt.pdf")

        # Encrypted PDF marker
        with self.assertRaises(CorruptedFileError):
            parse_resume_bytes(b"%PDF-1.4\n1 0 obj << /Encrypt 2 0 R >> endobj\n%%EOF", "locked.pdf")

        # Binary NUL bytes disguised as TXT
        with self.assertRaises(CorruptedFileError):
            parse_resume_bytes(b"abc\x00\x00def", "binary.txt")

        # Non-raising wrapper returns safe ParseResult with empty text (no fabrication)
        safe_bad = safe_parse_resume_bytes(b"GARBAGE", "bad.pdf")
        self.assertFalse(safe_bad.ok)
        self.assertEqual(safe_bad.text, "")
        self.assertTrue(bool(safe_bad.error))


class TestPreprocessingAndFeatures(unittest.TestCase):
    """Tests for text cleaning, skill extraction, skill-gap analysis, and match features."""

    def test_clean_text_repairs_mojibake_and_html(self) -> None:
        cleaned = clean_text("<p>Algorithms: Na\u00c3\u00afve Bayes, C++, C#, .NET</p>")
        self.assertIn("Na\u00efve Bayes", cleaned)
        self.assertIn("C++", cleaned)
        self.assertIn("C#", cleaned)
        self.assertIn(".NET", cleaned)
        self.assertNotIn("<p>", cleaned)

    def test_experience_standardization_preserves_anomalies(self) -> None:
        self.assertEqual(standardize_naukri_experience("2 - 7 yrs"), ("2-7 yrs", "standardized"))
        self.assertEqual(standardize_naukri_experience("3 - -1 yrs"), ("3 - -1 yrs", "preserved_unparseable"))
        self.assertEqual(standardize_naukri_experience("Not Mentioned"), ("Not Mentioned", "preserved_unparseable"))
        val, status = standardize_naukri_experience(np.nan)
        self.assertTrue(pd.isna(val))
        self.assertEqual(status, "missing")

    def test_extract_skills_precision(self) -> None:
        skills = extract_skills("Experienced in Python, C++, C#, .NET, SQL, and car repair area.")
        for expected in ("python", "c++", "c#", ".net", "sql"):
            self.assertIn(expected, skills)
        self.assertNotIn("c", skills)
        self.assertNotIn("r", skills)
        self.assertEqual(extract_skills("   "), [])
        self.assertEqual(extract_skills(None), [])

    def test_skill_gap_analysis(self) -> None:
        cluster_jobs = [
            "Looking for Python, SQL, AWS, Docker experience.",
            "Need Python, SQL, AWS, Kubernetes skills.",
        ]
        gap = analyze_skill_gap("Skills: Python, SQL", cluster_jobs, top_k=10, min_cluster_pct=50.0)
        matched_names = [x["skill"] for x in gap["matched_skills"]]
        missing_names = [x["skill"] for x in gap["missing_skills"]]
        self.assertIn("python", matched_names)
        self.assertIn("sql", matched_names)
        self.assertIn("aws", missing_names)
        self.assertIn("disclaimer", gap)

    def test_match_features_no_fabrication(self) -> None:
        sk_score, sk_meta = compute_skill_overlap("Python developer", "General office duties only")
        self.assertTrue(np.isnan(sk_score))
        self.assertEqual(sk_meta["job_skill_count"], 0)

        ex_score, _ = compute_experience_match("5 years of experience in Java", "3-6 yrs")
        self.assertEqual(ex_score, 1.0)
        ex_missing, _ = compute_experience_match("Fresh graduate seeking role", "Not Mentioned")
        self.assertTrue(np.isnan(ex_missing))

        ed_ok, _ = compute_education_match("Master's degree in CS", "Bachelor's degree required")
        self.assertEqual(ed_ok, 1.0)
        ed_low, _ = compute_education_match("Bachelor's degree", "PhD required")
        self.assertLess(ed_low, 1.0)
        ed_na, _ = compute_education_match("Experienced engineer", "No degree stated")
        self.assertTrue(np.isnan(ed_na))

    def test_transparent_fit_scorer_and_pipeline(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "skill_overlap": 1.0,
                    "experience_match": np.nan,
                    "education_match": np.nan,
                    "text_similarity": 0.5,
                }
            ]
        )
        out = TransparentFitScorer().score_dataframe(df).iloc[0]
        self.assertEqual(out["n_features_available"], 2)
        # Re-normalized weights: 0.40/(0.40+0.20)=2/3, 0.20/0.60=1/3 -> 2/3*1.0 + 1/3*0.5 = 0.8333
        self.assertAlmostEqual(out["heuristic_fit_score"], 0.8333, places=3)
        pipe = build_logistic_regression_pipeline()
        self.assertEqual([s[0] for s in pipe.steps], ["imputer", "scaler", "clf"])


class TestEvaluationMetrics(unittest.TestCase):
    """Tests for reusable evaluation helpers in src/evaluate.py."""

    def test_evaluate_classification_binary_with_roc_auc(self) -> None:
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        y_score = np.array([0.1, 0.6, 0.8, 0.9])
        res = evaluate_classification(y_true, y_pred, y_score=y_score, labels=[0, 1])
        self.assertAlmostEqual(res["accuracy"], 0.75)
        self.assertAlmostEqual(res["roc_auc"], 1.0)
        self.assertEqual(res["confusion_matrix"], [[1, 1], [0, 2]])

    def test_evaluate_classification_multiclass_and_missing_scores(self) -> None:
        y_true = ["a", "a", "b", "b", "c", "c"]
        y_pred = ["a", "a", "b", "c", "c", "c"]
        probs = np.array([
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.4, 0.5],
            [0.05, 0.05, 0.9],
            [0.05, 0.15, 0.8],
        ])
        res = evaluate_classification(y_true, y_pred, y_score=probs, labels=["a", "b", "c"])
        self.assertIsNotNone(res["roc_auc_ovr_macro"])
        self.assertGreater(res["roc_auc_ovr_macro"], 0.8)

        res_no_score = evaluate_classification(y_true, y_pred, y_score=None)
        self.assertIsNone(res_no_score["roc_auc"])
        self.assertIsNone(res_no_score["roc_auc_ovr_macro"])

    def test_precision_at_k(self) -> None:
        self.assertAlmostEqual(precision_at_k(["j1", "j2", "j3", "j4"], {"j1", "j3", "j9"}, k=4), 0.5)
        self.assertAlmostEqual(precision_at_k(["j1", "j2", "j3"], {"j1"}, k=2), 0.5)
        self.assertIsNone(precision_at_k(["j1", "j2"], set(), k=2))
        self.assertIsNone(precision_at_k(["j1"], {"j1"}, k=0))

    def test_evaluate_clustering_and_single_cluster_guard(self) -> None:
        X = np.array([[1.0, 0.0], [0.95, 0.05], [0.0, 1.0], [0.05, 0.95]])
        res = evaluate_clustering(X, [0, 0, 1, 1], inertia=0.1, metric="cosine")
        self.assertGreater(res["silhouette_score"], 0.8)
        self.assertEqual(res["inertia"], 0.1)

        bad = evaluate_clustering(X, [0, 0, 0, 0])
        self.assertIsNone(bad["silhouette_score"])

    def test_fit_predictor_and_salary_regression_guards(self) -> None:
        fit_na = evaluate_fit_predictor(None, None)
        self.assertEqual(fit_na["status"], "unavailable")
        self.assertIsNone(fit_na["metrics"])

        fit_ok = evaluate_fit_predictor([0, 1, 0, 1], [0, 1, 0, 1], y_score=np.array([0.1, 0.9, 0.2, 0.8]))
        self.assertEqual(fit_ok["status"], "evaluated")
        self.assertEqual(fit_ok["metrics"]["accuracy"], 1.0)

        sal_na = evaluate_salary_regression(None, None)
        self.assertEqual(sal_na["status"], "unavailable")
        self.assertIsNone(sal_na["metrics"])

        sal_ok = evaluate_salary_regression([100.0, 200.0, 300.0, np.nan], [110.0, 190.0, 300.0, 999.0], currency="USD")
        self.assertEqual(sal_ok["status"], "evaluated")
        self.assertEqual(sal_ok["metrics"]["n_samples"], 3)
        self.assertEqual(sal_ok["metrics"]["n_dropped_non_finite"], 1)
        self.assertAlmostEqual(sal_ok["metrics"]["mae"], 6.67, places=2)
        self.assertGreater(sal_ok["metrics"]["r2"], 0.98)


if __name__ == "__main__":
    unittest.main()

