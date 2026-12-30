"""Rule-based ATS checks. No LLM involved."""
import re


def ats_check(text: str):
    words = len(text.split())
    checks = [
        ("Email address", bool(re.search(r"[\w.+-]+@[\w-]+\.\w+", text)), "Add an email address."),
        ("Phone number", bool(re.search(r"(\+?\d[\d\s()-]{8,}\d)", text)), "Add a phone number."),
        ("LinkedIn or GitHub link", bool(re.search(r"linkedin\.com|github\.com", text, re.I)),
         "Add a profile link."),
    ]
    for section, pattern in [("Summary", r"summary|profile|objective"), ("Skills", r"skills"),
                             ("Experience", r"experience|employment"), ("Education", r"education")]:
        found = bool(re.search(rf"^.{{0,30}}\b({pattern})\b.{{0,20}}$", text, re.I | re.M))
        checks.append((f"{section} section", found, f"Add a clear {section} heading."))
    checks.append(("Length (300 to 1200 words)", 300 <= words <= 1200,
                   f"The resume has {words} words."))
    return [{"check": n, "passed": ok, "advice": "" if ok else advice} for n, ok, advice in checks]
