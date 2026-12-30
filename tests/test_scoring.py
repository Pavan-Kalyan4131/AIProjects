from resume_iq.scoring import calculate_match_score

def test_score_ratio():
    assert calculate_match_score({"matched_skills":["Python","SQL"],"missing_skills":["AWS","Docker"]}) == 50

def test_empty_score():
    assert calculate_match_score({"matched_skills":[],"missing_skills":[]}) == 0
