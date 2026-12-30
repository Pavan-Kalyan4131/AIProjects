WEIGHT = {"must": 2, "nice": 1}
CREDIT = {"met": 1, "partial": 0.5, "missing": 0}


def _norm(text):
    return " ".join(str(text).lower().split())


def verify_requirements(result: dict, resume_text: str) -> int:
    """Clean the requirement list; reject evidence that is not in the resume.
    Returns how many quotes were rejected."""
    clean, rejected, resume = [], 0, _norm(resume_text)
    for r in result.get("requirements") or []:
        if not isinstance(r, dict) or not r.get("requirement"):
            continue
        importance = r.get("importance") if r.get("importance") in WEIGHT else "nice"
        status = r.get("status") if r.get("status") in CREDIT else "missing"
        evidence = str(r.get("evidence") or "")
        if status != "missing" and (not evidence or _norm(evidence) not in resume):
            status, evidence, rejected = "missing", "", rejected + 1
        clean.append({"requirement": str(r["requirement"]), "importance": importance,
                      "status": status, "evidence": evidence})
    result["requirements"] = clean
    return rejected


def calculate_match_score(result: dict) -> int:
    reqs = result.get("requirements") or []
    total = sum(WEIGHT[r["importance"]] for r in reqs)
    if not total:
        raise ValueError("The AI returned no job requirements. Please retry.")
    got = sum(WEIGHT[r["importance"]] * CREDIT[r["status"]] for r in reqs)
    return round(100 * got / total)
