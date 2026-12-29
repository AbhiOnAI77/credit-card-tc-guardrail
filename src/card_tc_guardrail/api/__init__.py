"""FastAPI microservice for credit card T&C hallucination guardrails and compliance auditing."""

from card_tc_guardrail.api.app import app, create_app, main

__all__ = ["app", "create_app", "main"]
