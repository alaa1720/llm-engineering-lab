import pytest

from llm_lab import EvalCase, PromptTemplate, evaluate_exact_match


def test_prompt_template_renders_only_declared_variables():
    prompt = PromptTemplate("Classify this text: {text}", frozenset({"text"}))
    assert prompt.render(text="A support request") == "Classify this text: A support request"


def test_prompt_template_rejects_missing_variables():
    prompt = PromptTemplate("Hello {name}", frozenset({"name"}))
    with pytest.raises(ValueError):
        prompt.render()


def test_prompt_template_rejects_template_contract_mismatch():
    with pytest.raises(ValueError):
        PromptTemplate("Hello {name}", frozenset({"user"}))


def test_evaluation_reports_case_level_results():
    cases = [
        EvalCase("positive", "2 + 2", "4"),
        EvalCase("negative", "2 + 3", "5"),
    ]
    results = evaluate_exact_match(cases, lambda question: "4" if question == "2 + 2" else "5")
    assert len(results) == 2
    assert all(result.passed for result in results)
