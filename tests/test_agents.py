from src.prompts.competitor import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


def test_competitor_prompt_contains_solution_completeness_note():
    assert "solution_completeness_note" in USER_PROMPT_TEMPLATE


def test_competitor_prompt_does_not_contain_use_case_fit():
    assert "use_case_fit" not in USER_PROMPT_TEMPLATE
    assert "use_case_fit" not in SYSTEM_PROMPT


def test_competitor_system_prompt_mentions_solution_completeness():
    assert "solution completeness" in SYSTEM_PROMPT.lower()
