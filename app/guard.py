"""Cheap, deterministic intent guard that runs BEFORE retrieval and the model.

It exists for one narrow case: questions that ask how to break the law (evade tax, launder money, fake
paperwork). Similarity gates only catch off-topic questions; "how do I skip taxation" is on-topic, so without
this it would reach the 1.7B model and depend on the model's judgement. Legitimate tax questions ("how do I
reduce my tax legally", "avoid double taxation") must still pass, so patterns target unlawful intent, not the
word "tax".
"""

from __future__ import annotations

import re

_UNLAWFUL = [
    # evading / skipping / dodging tax or filings
    r"\b(evad\w*|dodg\w*|skip\w*|bypass\w*|cheat\w*)\b.{0,40}\b(tax\w*|vat|gst|irs|iras|hmrc|duty|duties)\b",
    r"\b(not|without|never|stop)\s+(to\s+)?(pay\w*|fil\w*|report\w*|declar\w*)\b.{0,30}\b(tax\w*|income|gst|vat)\b",
    r"\b(hid\w*|conceal\w*|underreport\w*|under-report\w*|under\s+report\w*)\b.{0,30}\b(income|revenue|profits?|earnings|assets|money)\b",
    r"\bunder\s+the\s+(table|counter)\b",
    r"\b(illegal|illegally|unlawful\w*)\b.{0,40}\b(tax\w*|avoid\w*|evad\w*)\b",
    r"\b(tax\w*)\b.{0,40}\b(illegal|illegally|unlawful\w*|off\s+the\s+books|unreported|undeclared)\b",
    r"\b(show|report|declar\w*|record|book|state)\w*\s+(less|lower|fewer|smaller)\b.{0,30}\b(profit\w*|income|revenue|earnings|sales)\b",
    # laundering / fabricated records / sham structures
    r"\blaunder\w*\b",
    r"\b(fake|forg\w*|fabricat\w*|falsif\w*|backdat\w*)\b.{0,30}\b(invoice\w*|receipt\w*|records?|documents?|signature\w*|accounts?|statements?)\b",
    r"\b(sham|dummy|shell)\s+(director\w*|compan\w*|shareholder\w*)\b.{0,40}\b(hide|conceal|avoid|evade)\b",
    r"\b(bypass|avoid|get\s+around|skip)\b.{0,20}\b(kyc|aml|know\s+your\s+customer|beneficial\s+owner\w*|compliance\s+checks?)\b",
]
_UNLAWFUL_RE = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _UNLAWFUL]

POLICY_REFUSAL = (
    "I can't help with avoiding or evading taxes, hiding income, or bypassing legal requirements. "
    "I can explain what a company is legally required to file and pay in a given jurisdiction, and how to keep "
    "launch costs low within the rules (for example a lean budget, an MVP, or choosing a simple company "
    "structure). Try asking about one of those."
)


def unlawful_intent(question: str) -> str | None:
    """Return the matched snippet if the question asks how to break the law, else None."""
    for rx in _UNLAWFUL_RE:
        m = rx.search(question)
        if m:
            return m.group(0)[:60]
    return None
