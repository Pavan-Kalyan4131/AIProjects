import io

from docx import Document


def build_report(result, score, ats, model) -> bytes:
    doc = Document()
    doc.add_heading("ResumeIQ Report", 0)
    doc.add_paragraph(f"Match score: {score}/100    Model: {model}")
    doc.add_heading("Summary", 1)
    doc.add_paragraph(str(result.get("candidate_summary", "")))
    doc.add_heading("Requirements", 1)
    for r in result["requirements"]:
        line = f"{r['requirement']} ({r['importance']}): {r['status']}"
        if r["evidence"]:
            line += f'. Evidence: "{r["evidence"]}"'
        doc.add_paragraph(line, style="List Bullet")
    for title, key in [("Strengths", "strengths"), ("Areas to improve", "improvement_areas"),
                       ("Learning priorities", "learning_recommendations")]:
        doc.add_heading(title, 1)
        for item in result.get(key, []):
            doc.add_paragraph(str(item), style="List Bullet")
    doc.add_heading("ATS checks", 1)
    for c in ats:
        doc.add_paragraph(f"{'Pass' if c['passed'] else 'Fix'}: {c['check']} {c['advice']}",
                          style="List Bullet")
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()
