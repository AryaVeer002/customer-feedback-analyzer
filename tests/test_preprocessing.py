from src.preprocessing import clean_text, validate_customer_context, validate_feedback_text
import pytest


def test_clean_text_normalizes_casing_and_spacing():
    assert clean_text("  GREAT   Service! ") == "great service!"


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        validate_feedback_text("   ")


def test_invalid_customer_context_is_rejected():
    with pytest.raises(ValueError):
        validate_customer_context("Email", "New", -1, 10)

