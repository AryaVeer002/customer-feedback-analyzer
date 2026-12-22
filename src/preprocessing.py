"""Reusable, conservative text cleaning for model input."""
import re
import math
import pandas as pd


def clean_text(value: object) -> str:
    """Normalize whitespace and casing without removing complaint meaning."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def validate_feedback_text(text: object) -> str:
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Feedback text cannot be empty.")
    return cleaned


def validate_customer_context(channel: object, customer_type: object, order_value: object, days_as_customer: object):
    """Validate non-text inference inputs without restricting unseen categories."""
    if not clean_text(channel) or not clean_text(customer_type):
        raise ValueError("Channel and customer type are required.")
    try:
        order = float(order_value)
        days = int(days_as_customer)
    except (TypeError, ValueError) as exc:
        raise ValueError("Order value must be numeric and days as customer must be a whole number.") from exc
    if not math.isfinite(order) or order < 0 or days < 0:
        raise ValueError("Order value and days as customer must be non-negative.")
    return str(channel), str(customer_type), order, days

