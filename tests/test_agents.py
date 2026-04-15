from src.prompts.competitor import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.prompts.research_plan import SYSTEM_PROMPT as PLAN_SYSTEM, USER_PROMPT_TEMPLATE as PLAN_USER


def test_competitor_prompt_contains_solution_completeness_note():
    assert "solution_completeness_note" in USER_PROMPT_TEMPLATE


def test_competitor_prompt_does_not_contain_use_case_fit():
    assert "use_case_fit" not in USER_PROMPT_TEMPLATE
    assert "use_case_fit" not in SYSTEM_PROMPT


def test_competitor_system_prompt_mentions_solution_completeness():
    assert "solution completeness" in SYSTEM_PROMPT.lower()


def test_research_plan_prompt_has_user_complaints_category():
    assert "user_complaints" in PLAN_USER


def test_research_plan_prompt_has_gap_evidence_category():
    assert "gap_evidence" in PLAN_USER


def test_research_plan_prompt_no_market_sizing():
    assert "market_sizing" not in PLAN_USER
    assert "market_sizing" not in PLAN_SYSTEM


def test_research_plan_prompt_no_research_scope():
    assert "research_scope" not in PLAN_USER


def test_research_plan_prompt_no_intake_context():
    assert "intake_context" not in PLAN_USER
