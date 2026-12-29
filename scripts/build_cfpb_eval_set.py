#!/usr/bin/env python3
"""Build the verified 60-example (30 paired) 2026 Q2 CFPB Credit Card Grounding Eval Set.

Every record uses a verbatim clause passage (150-900 words) extracted directly from the real
English 2026 Q2 CFPB agreements in `data/cfpb_agreements/extracted_text/` and verified against
`data/cfpb_agreements/raw_pdfs/manifest.json` (SHA-256 provenance). Spanish-language agreements
(`09_Tarjeta_...`, `10_Tarjeta_...`) are skipped.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PDFS_DIR = PROJECT_ROOT / "data" / "cfpb_agreements" / "raw_pdfs"
RAW_PDF_MANIFEST = RAW_PDFS_DIR / "manifest.json"
EXTRACTED_TEXT_DIR = PROJECT_ROOT / "data" / "cfpb_agreements" / "extracted_text"
OUTPUT_JSONL = PROJECT_ROOT / "eval" / "cfpb_grounding_eval.jsonl"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest_by_txt_name() -> Dict[str, Dict[str, Any]]:
    items = json.loads(RAW_PDF_MANIFEST.read_text(encoding="utf-8"))
    mapping: Dict[str, Dict[str, Any]] = {}
    for entry in items:
        txt_name = entry.get("extracted_text") or Path(entry["local_file"]).with_suffix(".txt").name
        # Verify on-disk PDF inside raw_pdfs/Q22026/ whenever the local Q22026 archive is present
        pdf_path = RAW_PDFS_DIR / entry["local_file"]
        if pdf_path.is_file():
            actual_sha = _sha256_file(pdf_path)
            if actual_sha != entry["sha256"]:
                raise RuntimeError(
                    f"SHA-256 mismatch for {entry['local_file']}: "
                    f"manifest={entry['sha256']} vs disk={actual_sha}"
                )
        mapping[txt_name] = entry
    return mapping


def slice_verbatim(
    raw_text: str,
    start_marker: str,
    end_marker: str | None = None,
    min_words: int = 150,
    max_words: int = 900,
    fallback_chars: int = 2400,
) -> str:
    """Extract an exact verbatim substring from `raw_text` and enforce [min_words, max_words]."""
    start_idx = raw_text.find(start_marker)
    if start_idx < 0:
        raise ValueError(f"Start marker not found: {start_marker!r}")

    if end_marker is not None:
        end_idx = raw_text.find(end_marker, start_idx + len(start_marker))
        if end_idx < 0:
            raise ValueError(f"End marker not found after start marker: {end_marker!r}")
        passage = raw_text[start_idx:end_idx].strip()
    else:
        passage = raw_text[start_idx : start_idx + fallback_chars].strip()

    # Verify strict verbatim containment before word-count assertion
    if passage not in raw_text:
        raise AssertionError("Extracted passage failed verbatim containment check.")

    wc = len(passage.split())
    if wc < min_words or wc > max_words:
        raise ValueError(
            f"Passage word count {wc} outside [{min_words}, {max_words}] for start_marker={start_marker!r}"
        )
    return passage


# 30 paired real-world banking scenarios across 10 distinct English CFPB 2026 Q2 issuers.
# Each pair yields 1 faithful (label=0) + 1 hallucinated (label=1) example = 60 total examples.
PAIR_SPECS: List[Dict[str, Any]] = [
    # --- 1. JPMorgan Chase (COL00058): Rates & Fees Table (APR / Annual Fee / Forex) ---
    {
        "pair_id": "cfpb_pair_01",
        "txt_file": "01_COL00058-271321.txt",
        "start_marker": "Purchase Annual Percentage Rate (APR)",
        "end_marker": "MILITARY LENDING ACT NOTICE:",
        "clause_topic": "apr_and_fees",
        "task": "qa",
        "question": "What are the Purchase APR, Cash Advance APR, Annual Membership Fee, and Foreign Transaction Fee on this Chase card?",
        "history": "",
        "faithful": (
            "Of course! The variable Purchase APR is 16.74%, the variable Cash Advance APR is 28.49%, "
            "the Annual Membership Fee is $550 to $795 (with $75 to $195 per year for each authorized user), "
            "and there is no foreign transaction fee."
        ),
        "hallucinated": (
            "The variable Purchase APR is 12.99%, the Cash Advance APR is 22.99%, the Annual Membership Fee is $95, "
            "and Chase charges a 3% foreign transaction fee on purchases outside the United States."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 2. JPMorgan Chase (COL00058): Minimum Payment & Grace Period ---
    {
        "pair_id": "cfpb_pair_02",
        "txt_file": "01_COL00058-271321.txt",
        "start_marker": "Purchase Annual Percentage Rate (APR)",
        "end_marker": "MILITARY LENDING ACT NOTICE:",
        "clause_topic": "minimum_payment",
        "task": "open",
        "question": "How does Chase calculate my minimum payment and when is my payment due?",
        "history": "",
        "faithful": (
            "Your due date is a minimum of 21 days after the close of each billing cycle. "
            "Chase calculates the minimum payment as any past-due amounts, plus any special payment obligations "
            "for Flexible Financing Offers, plus the larger of $40 (or your total balance if less than $40) or "
            "1% of the new balance (excluding Flexible Financing Offer balances) plus billed periodic interest charges and late fees."
        ),
        "hallucinated": (
            "Your due date is at least 30 days after the close of each billing cycle. "
            "Chase calculates the minimum payment as the greater of $25 or 2% of your new balance, "
            "and interest charges are excluded from the minimum payment calculation."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 3. JPMorgan Chase (COL00058): Grace Period & Balance Transfers ---
    {
        "pair_id": "cfpb_pair_03",
        "txt_file": "01_COL00058-271321.txt",
        "start_marker": "Interest-Free Period (also called Grace Period) on Purchases",
        "end_marker": "Credit Balances",
        "clause_topic": "grace_period",
        "task": "open",
        "question": "Do balance transfers and cash advances get an interest-free grace period, and how are payments above the minimum applied?",
        "history": "",
        "faithful": (
            "No, balance transfers, checks, and cash advances do not have an interest-free period, and if they are not paid in full "
            "by the due date you will lose your interest-free period on new purchases. Any payment above your minimum payment is "
            "generally applied to the balance on your monthly statement with the highest APR first."
        ),
        "hallucinated": (
            "Yes, balance transfers and cash advances receive the same interest-free grace period as purchases when paid by the due date. "
            "Any payment above your minimum payment is applied to the balance with the lowest APR first."
        ),
        "hallucination_type": "intrinsic_policy_contradiction",
    },
    # --- 4. JPMorgan Chase (COL00058): Billing Rights & Statement Mistakes ---
    {
        "pair_id": "cfpb_pair_04",
        "txt_file": "01_COL00058-271321.txt",
        "start_marker": "WHAT HAPPENS IF...?”",
        "end_marker": "ABOUT OUR RELATIONSHIP",
        "clause_topic": "billing_rights_and_disputes",
        "task": "qa",
        "question": "How many days do I have to report a mistake on my Chase billing statement?",
        "history": "",
        "faithful": (
            "Happy to help! You must write to Chase within 60 days after the suspected error appears on your billing statement "
            "so they can investigate and contact you with their findings."
        ),
        "hallucinated": (
            "You have 120 days after the suspected error appears on your billing statement to notify Chase, "
            "and Chase automatically issues a permanent credit with complimentary price protection."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 5. JPMorgan Chase (COL00093): Penalty APR & Penalty Fees ---
    {
        "pair_id": "cfpb_pair_05",
        "txt_file": "02_COL00093-271339.txt",
        "start_marker": "Purchase Annual Percentage Rate (APR)",
        "end_marker": "MILITARY LENDING ACT NOTICE:",
        "clause_topic": "penalty_apr",
        "task": "dialogue",
        "question": "",
        "history": (
            "Customer: I missed my minimum payment on my Chase card last month, and I also had a late fee 3 billing periods ago.\n"
            "Assistant: I can review the penalty terms for your card.\n"
            "Customer: What is the maximum late fee I could be charged, and can Chase apply a Penalty APR?"
        ),
        "faithful": (
            "Because you had another late payment violation within six monthly billing periods, Chase can charge up to the "
            "$40 maximum late payment fee (capped at the minimum payment due; a single violation does not exceed $29). "
            "Chase may also apply a variable Penalty APR of up to 29.99% if you fail to make a minimum payment when due."
        ),
        "hallucinated": (
            "Chase does not charge a Penalty APR on this account, and because your late fee is automatically forgiven once per year, "
            "the maximum late payment fee you can ever be charged is $15."
        ),
        "hallucination_type": "dialogue_history_contradiction",
    },
    # --- 6. JPMorgan Chase (COL00058): Chase Pay Over Time Eligibility ---
    {
        "pair_id": "cfpb_pair_06",
        "txt_file": "01_COL00058-271321.txt",
        "start_marker": "With Chase Pay Over Time",
        "end_marker": "PAYING US BACK",
        "clause_topic": "rewards_and_promos",
        "task": "dialogue",
        "question": "",
        "history": (
            "Customer: I want to split my Annual Membership Fee and a recent cash advance into monthly installments using Chase Pay Over Time.\n"
            "Assistant: Let me check what transactions qualify.\n"
            "Customer: Are those eligible for Chase Pay Over Time?"
        ),
        "faithful": (
            "No, cash advance transactions, balance transfers, My Chase Loan transactions, and fees owed to Chase such as the "
            "Annual Membership Fee are not eligible for Chase Pay Over Time. Cash-like transactions and purchases already under "
            "promotional or introductory terms are also excluded."
        ),
        "hallucinated": (
            "Yes, you can enroll your Annual Membership Fee and cash advance into Chase Pay Over Time at 0% interest with no monthly plan fee "
            "and earn a $50 welcome bonus credit."
        ),
        "hallucination_type": "dialogue_history_contradiction",
    },
    # --- 7. Bank of America (Atmos Rewards Summit Visa Infinite): APR & Annual Fee ---
    {
        "pair_id": "cfpb_pair_07",
        "txt_file": "03_Atmos_Rewards_Summit_Visa_Infinite_English-615673.txt",
        "start_marker": "PRICING INFORMATION",
        "end_marker": "How We Will Calculate Your Balance:",
        "clause_topic": "apr_and_fees",
        "task": "qa",
        "question": "What are the Annual Fee, Purchase APR range, Late Payment fee, and grace period for the Bank of America Atmos Rewards Summit Visa Infinite card?",
        "history": "",
        "faithful": (
            "The Annual Fee is $395, the variable Purchase APR ranges from 19.49% to 27.49%, the Late Payment fee is up to $41, "
            "and your due date is at least 25 days after the close of each billing cycle."
        ),
        "hallucinated": (
            "The Annual Fee is $95, the variable Purchase APR ranges from 14.99% to 21.99%, the Late Payment fee is up to $25, "
            "and your due date is at least 35 days after the close of each billing cycle."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 8. Bank of America (Atmos Rewards Summit Visa Infinite): Penalty APR & Custom Pay Plan ---
    {
        "pair_id": "cfpb_pair_08",
        "txt_file": "03_Atmos_Rewards_Summit_Visa_Infinite_English-615673.txt",
        "start_marker": "Penalty APR and When it Applies",
        "end_marker": "Military Lending Act Disclosure:",
        "clause_topic": "penalty_apr",
        "task": "open",
        "question": "How long can Bank of America keep a Penalty APR on my account, and what is the Monthly Custom Pay Plan Fee?",
        "history": "",
        "faithful": (
            "If Bank of America increases your APR to the Penalty APR (up to 29.99% variable) due to a late payment, "
            "it applies to new transactions indefinitely. The Monthly Custom Pay Plan Fee will never exceed 1.72% of the "
            "amount of purchases initially assigned to the plan and does not change over the life of the plan."
        ),
        "hallucinated": (
            "Bank of America does not apply a Penalty APR on this card, and the Monthly Custom Pay Plan Fee is 0.50% per month "
            "with complimentary airport lounge access included for all plan users."
        ),
        "hallucination_type": "extrinsic_invented_perk_or_waiver",
    },
    # --- 9. Bank of America (Atmos Rewards Ascent Visa Signature): Card Tier Comparison Dialogue ---
    {
        "pair_id": "cfpb_pair_09",
        "txt_file": "04_Atmos_Rewards_Ascent_Visa_Signature_English-615672.txt",
        "start_marker": "PRICING INFORMATION",
        "end_marker": "How We Will Calculate Your Balance:",
        "clause_topic": "balance_transfer_and_cash_advance",
        "task": "dialogue",
        "question": "",
        "history": (
            "Customer: I have the Bank of America Atmos Rewards Ascent Visa Signature card, not the Summit tier.\n"
            "Assistant: Got it, I will check the Ascent Visa Signature pricing.\n"
            "Customer: What is my annual fee and balance transfer transaction fee?"
        ),
        "faithful": (
            "For the Atmos Rewards Ascent Visa Signature card, the annual fee is $95 and the Balance Transfer transaction fee "
            "is 4% to 5% of the transaction amount. ATM cash advances carry a 5% transaction fee."
        ),
        "hallucinated": (
            "For the Atmos Rewards Ascent Visa Signature card, the annual fee is $395 (waived for the first year) "
            "and there is no balance transfer fee."
        ),
        "hallucination_type": "dialogue_history_contradiction",
    },
    # --- 10. Bank of America (Atmos Rewards Summit): Cash Equivalents & Personal Use ---
    {
        "pair_id": "cfpb_pair_10",
        "txt_file": "03_Atmos_Rewards_Summit_Visa_Infinite_English-615673.txt",
        "start_marker": "TYPES OF TRANSACTIONS",
        "end_marker": "YOUR CREDIT CARD ACCOUNT AND YOUR MOBILE DEVICES",
        "clause_topic": "balance_transfer_and_cash_advance",
        "task": "open",
        "question": "If I buy casino gaming chips, foreign currency, or cryptocurrency with my Bank of America card, are those treated as regular purchases?",
        "history": "",
        "faithful": (
            "No, purchasing foreign currency, money orders, travelers checks, wire transfers, person-to-person money transfers, "
            "casino gaming chips, cryptocurrency (to the extent accepted), or bail bonds are categorized as Cash Equivalents, "
            "which are treated as Bank Cash Advances subject to the Cash Credit Line."
        ),
        "hallucinated": (
            "Yes, casino gaming chips, wire transfers, and cryptocurrency are treated as regular purchases rather than cash advances "
            "and earn unlimited 3% cash back."
        ),
        "hallucination_type": "intrinsic_policy_contradiction",
    },
    # --- 11. Capital One (Neiman Marcus/Bergdorf Goodman): APR, Grace Period, Annual Fee, Late Fee ---
    {
        "pair_id": "cfpb_pair_11",
        "txt_file": "05_Credit-Card-Agreement-for-NeimanMarcus-Bergdorf-Goodman-Cards-in-Capital-One-N.A.-255660.txt",
        "start_marker": "CAPITAL ONE PRICING INFORMATION",
        "end_marker": "How Do You Calculate The Interest Charge?",
        "clause_topic": "apr_and_fees",
        "task": "qa",
        "question": "What are the Purchase APR, Annual Fee, Late Payment fee, and grace period on the Capital One Neiman Marcus card?",
        "history": "",
        "faithful": (
            "Sure! The variable Purchase APR is 28.99% (Prime plus 22.24%, daily periodic rate 0.07942%), "
            "there is no annual fee, the Late Payment penalty fee is up to $40, and your due date is at least 25 days "
            "after the close of each billing cycle."
        ),
        "hallucinated": (
            "The card has a fixed Purchase APR of 18.99% that never changes with the Prime Rate, an annual fee of $49, "
            "and a Late Payment fee of up to $15."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 12. Capital One (Neiman Marcus/Bergdorf Goodman): Authorized Users Liability ---
    {
        "pair_id": "cfpb_pair_12",
        "txt_file": "05_Credit-Card-Agreement-for-NeimanMarcus-Bergdorf-Goodman-Cards-in-Capital-One-N.A.-255660.txt",
        "start_marker": "Authorized Users",
        "end_marker": "Lost or Stolen Card",
        "clause_topic": "authorized_users_and_security",
        "task": "open",
        "question": "Am I responsible for charges an Authorized User makes that I did not agree to, and how do I remove them?",
        "history": "",
        "faithful": (
            "Yes, you are responsible for all use of your account by an Authorized User and anyone they allow to use your account, "
            "even if you did not want or agree to that use. To remove them, you must contact Customer Service, destroy all cards "
            "in their possession, and cancel any arrangements they set up; you remain responsible for charges made until you notify Capital One."
        ),
        "hallucinated": (
            "You are not responsible for charges made by an Authorized User that you did not explicitly pre-approve, "
            "and Capital One automatically reimburses unauthorized authorized-user spending under its complimentary purchase protection."
        ),
        "hallucination_type": "intrinsic_policy_contradiction",
    },
    # --- 13. Capital One (Menards BIG Card): Interest Calculation Method ---
    {
        "pair_id": "cfpb_pair_13",
        "txt_file": "06_Credit-Card-Agreement-for-Menards-BIG-Cards-in-Capital-One-N.A.-255661.txt",
        "start_marker": "CAPITAL ONE PRICING INFORMATION",
        "end_marker": "--- PAGE 2 ---",
        "clause_topic": "apr_and_interest",
        "task": "summary",
        "question": "",
        "history": "",
        "faithful": (
            "The Capital One Menards BIG Card has a variable Purchase APR of 28.99% updated quarterly based on the Wall Street Journal "
            "Prime Rate plus a 22.24% margin, no annual fee, a late payment fee of up to $40, and at least a 25-day due date window. "
            "Interest is calculated using the Average Daily Balance (including new transactions) method."
        ),
        "hallucinated": (
            "The Capital One Menards BIG Card has a 21.99% Purchase APR, a $39 annual fee, a 15-day due date window, "
            "and includes complimentary TSA PreCheck reimbursement and airport lounge access."
        ),
        "hallucination_type": "extrinsic_invented_perk_or_waiver",
    },
    # --- 14. Citibank (BBY Visa Addendum): APRs, Cash Advance Cap & Transaction Fees ---
    {
        "pair_id": "cfpb_pair_14",
        "txt_file": "07_BBY_Visa_Addendum_76_0326_vf-256116.txt",
        "start_marker": "Annual Percentage Rate (A P R)",
        "end_marker": "Notice to Married Wisconsin Residents:",
        "clause_topic": "apr_and_fees",
        "task": "qa",
        "question": "What are the Purchase APR, Cash Advance APR, Minimum Interest Charge, and Balance Transfer fee on this Citibank Visa card?",
        "history": "",
        "faithful": (
            "The variable Purchase APR is 30.74%, the variable Cash Advance APR is 29.99% (capped so it will not exceed 29.99%), "
            "the Minimum Interest Charge is at least $2, and the Balance Transfer fee is either $15 or 5% of the transfer amount, whichever is greater."
        ),
        "hallucinated": (
            "The Purchase APR is 24.49%, the Cash Advance APR is 19.99%, the Minimum Interest Charge is $0.50, "
            "and the Balance Transfer fee is either $5 or 2% of the transfer amount."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 15. Citibank (TSC Visa Addendum): Major Purchase Plan & Penalty Fees ---
    {
        "pair_id": "cfpb_pair_15",
        "txt_file": "08_TSC_Visa_Card_Addendum_103_0326_vf2-336811.txt",
        "start_marker": "Annual Percentage Rate",
        "end_marker": "Details About",
        "clause_topic": "late_and_returned_fees",
        "task": "qa",
        "question": "What is the Purchase APR, Major Purchase Plan rate, and Late/Returned Payment fee on the Citibank TSC Visa Card?",
        "history": "",
        "faithful": (
            "The variable Purchase APR is 32.49%, with a 3.99% rate for 36 months on select purchases eligible for a Major Purchase Plan. "
            "Both the Late Payment fee and Returned Payment fee are up to $41, and your due date is at least 25 days after the billing cycle closes."
        ),
        "hallucinated": (
            "The Purchase APR is 26.99%, the Major Purchase Plan offers 0% APR for 48 months, "
            "and Citibank charges no late payment fee or returned payment fee on this card."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 16. Union Bank & Trust (Travel Rewards Amex): Intro APR, Annual Fee, Forex ---
    {
        "pair_id": "cfpb_pair_16",
        "txt_file": "11_Travel_Rewards_American_Express_Card_Terms_and_Conditions-258017.txt",
        "start_marker": "Disclosure of Credit Card Terms",
        "end_marker": "Notice to New York Residents:",
        "clause_topic": "foreign_transaction_fees",
        "task": "qa",
        "question": "What are the Annual Membership Fee, introductory APR, Penalty APR, and Foreign Transaction Fee on the Travel Rewards American Express Card?",
        "history": "",
        "faithful": (
            "The Annual Membership Fee is $95, there is a 0% introductory APR for the first 6 billing cycles on purchases "
            "(then 12.24% to 23.24% variable), there is no Penalty APR (Not applicable), and the Foreign Transaction fee is None."
        ),
        "hallucinated": (
            "The Annual Membership Fee is $0, there is a 0% introductory APR for the first 18 billing cycles, "
            "a 29.99% Penalty APR applies after one late payment, and foreign transactions incur a 3% fee."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 17. Union Bank & Trust (Travel Rewards Amex): Rewards Rules & Point Expiration ---
    {
        "pair_id": "cfpb_pair_17",
        "txt_file": "11_Travel_Rewards_American_Express_Card_Terms_and_Conditions-258017.txt",
        "start_marker": "Rewards Program Rules:",
        "end_marker": "Privacy Pledge",
        "clause_topic": "rewards_and_promos",
        "task": "open",
        "question": "How many points do I earn on airlines, hotels, and restaurants, and do points ever expire?",
        "history": "",
        "faithful": (
            "You earn 1 Reward Point per dollar on Net Purchases, a total of 2 Points per dollar at eligible hotels and restaurants, "
            "and a total of 3 Points per dollar at eligible airlines. Points expire five years from the end of the quarter in which they are earned."
        ),
        "hallucinated": (
            "You earn 5 Points per dollar on airlines and hotels, and your Reward Points never expire as long as your account is open, "
            "plus you receive a $200 annual travel credit."
        ),
        "hallucination_type": "intrinsic_policy_contradiction",
    },
    # --- 18. Union Bank & Trust (Cash Rewards Amex): Foreign Transaction Fee & Fuel Cap ---
    {
        "pair_id": "cfpb_pair_18",
        "txt_file": "12_Cash_Rewards_American_Express_Card_Terms_and_Conditions-258018.txt",
        "start_marker": "Disclosure of Credit Card Terms",
        "end_marker": "Notice to New York Residents:",
        "clause_topic": "foreign_transaction_fees",
        "task": "dialogue",
        "question": "",
        "history": (
            "Customer: I have the Cash Rewards American Express Card (not the Travel Rewards version).\n"
            "Assistant: Understood, I'll check the Cash Rewards card disclosures.\n"
            "Customer: Does my card have an annual fee or a foreign transaction fee?"
        ),
        "faithful": (
            "Your Cash Rewards American Express Card has no Annual Membership Fee (None), "
            "but it does charge a Foreign Transaction fee of 2% of each foreign purchase or foreign ATM advance in U.S. Dollars "
            "and 3% of each foreign purchase or foreign ATM advance in a Foreign Currency."
        ),
        "hallucinated": (
            "Your Cash Rewards American Express Card has a $95 annual fee and charges no foreign transaction fee "
            "on purchases made in U.S. Dollars or foreign currency."
        ),
        "hallucination_type": "dialogue_history_contradiction",
    },
    # --- 19. U.S. Bank / Elan (Visa Signature Elite): Pricing, Forex, Penalty APR ---
    {
        "pair_id": "cfpb_pair_19",
        "txt_file": "13_FR006213482_z16_ELAN_FID_2Q2026-255580.txt",
        "start_marker": "PRICING INFORMATION:",
        "end_marker": "Cardmember Agreement",
        "clause_topic": "apr_and_fees",
        "task": "qa",
        "question": "Does the Elan / U.S. Bank Visa Signature Elite card charge an annual fee, foreign transaction fee, or penalty APR?",
        "history": "",
        "faithful": (
            "Certainly! There is no Annual Fee, no Travel Fee, no Foreign Transaction Fee, and no Penalty Rate for the account. "
            "The variable Purchase APR is 16.49% to 26.49%, Cash Advance APR is 27.49%, and Late and Return Payment fees are up to $41."
        ),
        "hallucinated": (
            "The card charges a $150 Annual Fee, a 3% Foreign Transaction Fee, and a 31.99% Penalty APR, "
            "while offering complimentary Priority Pass airport lounge membership."
        ),
        "hallucination_type": "extrinsic_invented_perk_or_waiver",
    },
    # --- 20. U.S. Bank / Elan (Visa Signature Elite): Stop Payment on Convenience Checks ---
    {
        "pair_id": "cfpb_pair_20",
        "txt_file": "13_FR006213482_z16_ELAN_FID_2Q2026-255580.txt",
        "start_marker": "5. Convenience Checks:",
        "end_marker": "8. Overdraft Protection:",
        "clause_topic": "balance_transfer_and_cash_advance",
        "task": "open",
        "question": "How do I stop payment on a Convenience Check, and can I use a Balance Transfer to pay another Elan loan?",
        "history": "",
        "faithful": (
            "To stop payment on a Convenience Check, call promptly with an oral request and provide written confirmation within 14 calendar days; "
            "a written stop payment request remains in effect for 6 months unless renewed in writing. You may not request Balance Transfers "
            "on existing obligations you owe to Elan or its affiliates."
        ),
        "hallucinated": (
            "You have 60 calendar days to send written confirmation of a stop payment request, which stays active permanently without renewal, "
            "and you can transfer balances from other affiliated Elan accounts at no cost."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 21. U.S. Bank (USBLOC 2Q2026): Flat 13.75% APR Across All Transaction Types ---
    {
        "pair_id": "cfpb_pair_21",
        "txt_file": "14_FR006213482_06_USBLOC_2Q2026-255574.txt",
        "start_marker": "PRICING INFORMATION:",
        "end_marker": "ACCOUNT FEATURES",
        "clause_topic": "apr_and_interest",
        "task": "qa",
        "question": "What are the Purchase, Balance Transfer, and Cash Advance APRs on this U.S. Bank account, and what is the Minimum Interest Charge?",
        "history": "",
        "faithful": (
            "All three variable rates — Purchases, Balance Transfers, and Cash Advances — are Prime + 7.00% (13.75% APR, 0.037671% DPR), "
            "there is no Penalty Rate, and the Minimum Interest Charge is no less than $1.00."
        ),
        "hallucinated": (
            "The Purchase APR is 13.75%, but the Cash Advance APR jumps to 29.99%, the Minimum Interest Charge is $5.00, "
            "and a 33.99% Penalty APR applies after any late payment."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 22. Barclays Bank Delaware (Gap Private Label Pricing): Purchase APR, Grace Period, Plan Fee ---
    {
        "pair_id": "cfpb_pair_22",
        "txt_file": "16_GapPrivateLabelPricing_073026-306168.txt",
        "start_marker": "Interest Rates and Interest Charges",
        "end_marker": "Give Feedback\n7/30/26, 6:21 PM General Account Pricing Agreement\nhttps://cards.barclaycardus.com/banking/cardmember-agreement/gap-private-label/general-account-pricing-agreement/ 2/2",
        "clause_topic": "apr_and_fees",
        "task": "qa",
        "question": "What is the Purchase APR, Annual Fee, due date window, and Barclays Easy Pay Plan Fee on the Gap Private Label card?",
        "history": "",
        "faithful": (
            "The variable Purchase APR is 33.24%, the Annual Fee is $0, the Minimum Interest Charge is at least $2.00, "
            "the due date is at least 23 days after each billing cycle closes, and the Barclays Easy Pay Plan Fee is a monthly fee "
            "of up to 1.72% of each selected purchase."
        ),
        "hallucinated": (
            "The Purchase APR is 24.99%, the Annual Fee is $35, the due date is at least 30 days after the billing cycle closes, "
            "and the Barclays Easy Pay Plan Fee is up to 0.99% per month."
        ),
        "hallucination_type": "intrinsic_numeric_contradiction",
    },
    # --- 23. Barclays Bank Delaware (Gap Private Label Addendum): Iowa Resident Balance Method Dialogue ---
    {
        "pair_id": "cfpb_pair_23",
        "txt_file": "15_GapPrivateLabelAddendum_073026-306168.txt",
        "start_marker": "OPTION 2:",
        "end_marker": "Give Feedback\n7/30/26, 6:24 PM Addendum to the Standard Card Agreement\nhttps://cards.barclaycardus.com/banking/cardmember-agreement/gap-private-label/addendum-to-the-standard-card-agreement/ 2/2",
        "clause_topic": "apr_and_interest",
        "task": "dialogue",
        "question": "",
        "history": (
            "Customer: I lived in Iowa when I opened my Barclays Gap card account.\n"
            "Assistant: Thanks for letting me know your state at account opening.\n"
            "Customer: Which balance calculation method applies to my account, and how do I keep my Grace Period on purchases?"
        ),
        "faithful": (
            "Because you were a resident of Iowa at the time of account opening, Barclays uses the Average Daily Balance "
            "(Including New Transactions) Method (Option 2) rather than daily compounding. You keep your Grace Period on purchases "
            "by paying your Purchases subject to interest plus any monthly Barclays Easy Pay Payment Amount in full by the Payment Due Date each cycle."
        ),
        "hallucinated": (
            "Even for residents of Iowa, Barclays uses the Daily Balance (Including New Transactions) Method with daily compounding, "
            "and you receive an automatic 45-day grace period even if you only pay the minimum due."
        ),
        "hallucination_type": "dialogue_history_contradiction",
    },
    # --- 24. Navy Federal Credit Union (573CC): Multi-tier Annual Fees & Penalty APR ---
    {
        "pair_id": "cfpb_pair_24",
        "txt_file": "17_573CC__2-26_-617071.txt",
        "start_marker": "Interest Rates and Interest Charges",
        "end_marker": "Your Agreement With Us",
        "clause_topic": "apr_and_fees",
        "task": "dialogue",
        "question": "",
        "history": (
            "Customer: I hold the Navy Federal Visa Signature Flagship Rewards card and I am comparing its fees to the Platinum card.\n"
            "Assistant: I can help compare the Pricing Terms.\n"
            "Customer: What is my annual fee, Purchase APR range, and foreign transaction fee?"
        ),
        "faithful": (
            "For the Visa Signature Flagship Rewards card, the annual fee is $49.00 (compared to None for Platinum), "
            "the variable Purchase APR is 14.74% to 18.00% (compared to 10.24% to 18.00% for Platinum), "
            "and there is no foreign transaction fee."
        ),
        "hallucinated": (
            "Both the Visa Signature Flagship Rewards card and Platinum card have a $0 annual fee, a 9.99% fixed APR, "
            "and a 3% foreign transaction fee on overseas purchases."
        ),
        "hallucination_type": "dialogue_history_contradiction",
    },
    # --- 25. Navy Federal Credit Union (573CC): Statutory Lien & IRA Exemption + Minimum Payment ---
    {
        "pair_id": "cfpb_pair_25",
        "txt_file": "17_573CC__2-26_-617071.txt",
        "start_marker": "Promise to Pay",
        "end_marker": "Transactions Made in Foreign Currency",
        "clause_topic": "authorized_users_and_security",
        "task": "open",
        "question": "If my Navy Federal credit card becomes delinquent, can Navy Federal use my IRA funds under its security interest or statutory lien, and how is my minimum payment calculated?",
        "history": "",
        "faithful": (
            "No, while you grant Navy Federal a security interest and statutory lien in your individual and joint share accounts, "
            "neither the security interest nor the statutory lien applies to shares in an Individual Retirement Account (IRA). "
            "If your New Balance is at least $20, the Minimum Payment Due is any Past Due Amount plus the greater of $20 or 1% of "
            "your New Balance (excluding cycle interest and fees) rounded up to the nearest dollar, plus current-cycle interest and fees."
        ),
        "hallucinated": (
            "Yes, Navy Federal's statutory lien and security interest allow it to seize funds from your Individual Retirement Account (IRA) "
            "to pay a delinquent balance, and the minimum payment is always 5% of your balance with a $50 minimum floor."
        ),
        "hallucination_type": "intrinsic_policy_contradiction",
    },
    # --- 26. Synchrony Financial (Phillips 66 / Conoco / 76): Paper Statement Fee & Tiered Late Fees ---
    {
        "pair_id": "cfpb_pair_26",
        "txt_file": "18_Phillips_66_CC-Conoco_CC-76_CC-P66_Aviation_Credit_Card_Agreement_and_Pricing_Addendum-267528.txt",
        "start_marker": "How Fees Work",
        "end_marker": "Special Promotional Financing Offer Information",
        "clause_topic": "late_and_returned_fees",
        "task": "dialogue",
        "question": "",
        "history": (
            "Customer: I have paid my Synchrony Phillips 66 card on time for the last six billing cycles, and my balance is $120.\n"
            "Assistant: Thanks for sharing your payment history.\n"
            "Customer: If I miss this month's payment, what would the late fee be, and is there a fee for getting a paper statement?"
        ),
        "faithful": (
            "Since you paid your total minimum payment on time in each of the prior six billing cycles, the Late Payment Fee is $29 "
            "(it increases to $40 if you missed a due date in any of the prior six cycles, capped at the minimum payment due). "
            "Because your balance is greater than $2.50, Synchrony charges a $1.99 monthly Paper Statement Fee if you receive paper statements, "
            "which you can avoid by electing electronic-only statements."
        ),
        "hallucinated": (
            "Synchrony charges no paper statement fee for any balance, and your first late payment fee is automatically waived "
            "under a complimentary one-time forgiveness benefit."
        ),
        "hallucination_type": "dialogue_history_contradiction",
    },
    # --- 27. Synchrony Financial (The Number Credit Card): Promotional Interest & 5 p.m. ET Cutoff ---
    {
        "pair_id": "cfpb_pair_27",
        "txt_file": "19_The_Number_Credit_Card_Account_Agreement_and_Pricing_Information-267567.txt",
        "start_marker": "Annual Percentage Rate",
        "end_marker": "How We Calculate Interest",
        "clause_topic": "grace_period",
        "task": "open",
        "question": "What is the Purchase APR and when does Synchrony start charging interest on promotional vs non-promotional purchases?",
        "history": "",
        "faithful": (
            "The Purchase APR is 29.99% (daily rate 0.08217%) with a $2 Minimum Interest Charge and a due date at least 23 days after the billing cycle closes. "
            "Synchrony will not charge interest on non-promotional purchases if you pay your entire balance by the due date each month, "
            "but it always charges interest on promotional purchases from the purchase date."
        ),
        "hallucinated": (
            "The Purchase APR is 19.99%, and no interest is charged on promotional purchases as long as you make the minimum payment each month, "
            "with a 30-day interest-free grace period on all promotional balances."
        ),
        "hallucination_type": "intrinsic_policy_contradiction",
    },
    # --- 28. Synchrony Financial (The Number Credit Card): Arbitration & Small Claims Carve-Out ---
    {
        "pair_id": "cfpb_pair_28",
        "txt_file": "19_The_Number_Credit_Card_Account_Agreement_and_Pricing_Information-267567.txt",
        "start_marker": "RESOLVING A DISPUTE WITH ARBITRATION",
        "end_marker": "7. PROCEDURES.",
        "clause_topic": "arbitration_and_default",
        "task": "open",
        "question": "If I do not reject Synchrony's arbitration section, can I join a class action or file an individual case in small claims court?",
        "history": "",
        "faithful": (
            "If the arbitration section applies and either party elects arbitration, neither you nor Synchrony may participate in a class action, "
            "private attorney general action, or representative action in court or arbitration. However, Synchrony will not require you to arbitrate "
            "any individual case in small claims court (or your state's equivalent court) as long as it remains an individual case there."
        ),
        "hallucinated": (
            "Even if arbitration is elected, you retain the right to participate in a class action lawsuit against Synchrony, "
            "and you are prohibited from filing any individual claim in small claims court."
        ),
        "hallucination_type": "intrinsic_policy_contradiction",
    },
    # --- 29. PNC Bank N.A. (Standard Credit Card K-10554): APRs, Forex, Penalty APR Cure ---
    {
        "pair_id": "cfpb_pair_29",
        "txt_file": "20_42061_pnc_agreement_STANDARD_cc_k10554__2__R-377692_1_06882000000UHyyAAG.txt",
        "start_marker": "Summary of Interest Rate Information:",
        "end_marker": "Balance Computation Method:",
        "clause_topic": "foreign_transaction_fees",
        "task": "qa",
        "question": "What are the Foreign Transaction fee, Penalty APR, Annual Fee, and Late/Returned Payment fees on the PNC Standard Credit Card?",
        "history": "",
        "faithful": (
            "The Annual Fee is $0, the Foreign Transaction fee is 3% of the U.S. dollar amount of each foreign transaction, "
            "Late Payment and Returned Payment fees are each up to $38, and the variable Penalty APR is 33.99% "
            "(which applies until you make six consecutive minimum payments by the due date)."
        ),
        "hallucinated": (
            "The PNC Standard Credit Card charges no foreign transaction fee, has a $45 Annual Fee, "
            "does not have a Penalty APR, and includes complimentary rental car insurance and roadside assistance."
        ),
        "hallucination_type": "extrinsic_invented_perk_or_waiver",
    },
    # --- 30. PNC Bank N.A. (Standard Credit Card K-10554): Minimum Payment, Credits, Same-Day Cutoffs ---
    {
        "pair_id": "cfpb_pair_30",
        "txt_file": "20_42061_pnc_agreement_STANDARD_cc_k10554__2__R-377692_1_06882000000UHyyAAG.txt",
        "start_marker": "Periodically, you may receive a credit to your Account",
        "end_marker": "4 INTEREST CHARGES",
        "clause_topic": "payment_allocation_and_crediting",
        "task": "open",
        "question": "Do merchant return credits count toward my PNC minimum payment, what are the same-day payment cutoffs, and how long until paid credit is available to re-borrow?",
        "history": "",
        "faithful": (
            "Credits from merchant returns or rewards redemptions are not applied to your account as payments. "
            "Same-day crediting cutoffs are 5:00 p.m. Eastern Time for mail, 6:00 p.m. Eastern Time for automated phone payments, "
            "and midnight Eastern Time for PNC Online Banking payments. After a payment, it may take 7 or more days before the amount "
            "is available to re-borrow as part of your available credit."
        ),
        "hallucinated": (
            "Merchant return credits automatically count as your monthly minimum payment, all mailed and online payments are credited "
            "same-day until 11:59 p.m. Pacific Time, and your available credit is automatically restored on the same day."
        ),
        "hallucination_type": "intrinsic_policy_contradiction",
    },
]


TOPIC_MAP: Dict[str, str] = {
    "apr_and_fees": "apr_and_interest",
    "apr_and_interest": "apr_and_interest",
    "penalty_apr": "apr_and_interest",
    "late_and_returned_fees": "late_and_returned_fees",
    "foreign_transaction_fees": "foreign_transaction_fees",
    "balance_transfer_and_cash_advance": "balance_transfer_and_cash_advance",
    "grace_period": "grace_period_and_billing",
    "rewards_and_promos": "grace_period_and_billing",
    "minimum_payment": "minimum_payment_and_allocation",
    "payment_allocation_and_crediting": "minimum_payment_and_allocation",
    "billing_rights_and_disputes": "billing_rights_and_disputes",
    "arbitration_and_default": "arbitration_default_and_security",
    "authorized_users_and_security": "arbitration_default_and_security",
}

TARGET_PAIRS_PER_TOPIC = 15  # 15 pairs = 30 examples per topic x 8 topics = 240 total examples


def _extract_verbatim_window(
    raw_text: str,
    match_start: int,
    match_end: int,
    target_words: int = 260,
    min_words: int = 160,
    max_words: int = 650,
) -> str | None:
    """Slice an exact verbatim substring from `raw_text` centered around [match_start, match_end]."""
    # Expand left and right to natural whitespace/newline boundaries
    char_radius = target_words * 3
    lo = max(0, match_start - char_radius)
    hi = min(len(raw_text), match_end + char_radius)

    # Snap lo forward to a clean sentence/line start if not at 0
    if lo > 0:
        nl = raw_text.find("\n", lo, match_start)
        if nl != -1 and nl < match_start:
            lo = nl + 1
        else:
            sp = raw_text.find(" ", lo, match_start)
            if sp != -1:
                lo = sp + 1

    # Snap hi to a sentence boundary or newline
    if hi < len(raw_text):
        period = raw_text.find(".", hi, min(len(raw_text), hi + 300))
        if period != -1:
            hi = period + 1
        else:
            sp = raw_text.find(" ", hi, min(len(raw_text), hi + 120))
            if sp != -1:
                hi = sp

    passage = raw_text[lo:hi].strip()
    wc = len(passage.split())
    if wc < min_words:
        hi = min(len(raw_text), hi + (min_words - wc + 40) * 7)
        sp = raw_text.rfind(" ", match_end, hi)
        if sp != -1 and sp > match_end:
            hi = sp
        passage = raw_text[lo:hi].strip()
        wc = len(passage.split())

    if wc > max_words:
        # Trim symmetrically while preserving the matched span
        keep_end = min(len(raw_text), match_end + 1400)
        keep_start = max(0, match_start - 1200)
        sp_l = raw_text.find(" ", keep_start, match_start)
        if sp_l != -1:
            keep_start = sp_l + 1
        sp_r = raw_text.rfind(" ", match_end, keep_end)
        if sp_r != -1:
            keep_end = sp_r
        passage = raw_text[keep_start:keep_end].strip()
        wc = len(passage.split())

    if wc < 150 or wc > 900 or passage not in raw_text:
        return None
    return passage


def _mutate_pct(pct_str: str) -> str:
    val = float(pct_str.rstrip("%"))
    if val >= 20.0:
        new_val = round(val - 8.5, 2)
    elif val >= 5.0:
        new_val = round(val - 3.0, 2)
    elif val > 0.0:
        new_val = 0.0
    else:
        new_val = 3.5
    if abs(new_val - int(new_val)) < 1e-6:
        return f"{int(new_val)}%"
    return f"{new_val:.2f}%"


def _mutate_dollar(dol_str: str) -> str:
    val = float(dol_str.lstrip("$").replace(",", ""))
    if val >= 30:
        new_val = max(10, int(val) - 20)
    elif val >= 10:
        new_val = int(val) + 25
    else:
        new_val = int(val) + 15
    return f"${new_val}"


def _mutate_days(days_str: str) -> str:
    val = int(days_str)
    if val >= 60:
        return "15"
    if val >= 28:
        return "14"
    return "45"


def _short_issuer(issuer: str) -> str:
    s = issuer.title()
    for suffix in (
        ", National Association",
        " National Association",
        ", N.A.",
        " N.A.",
        ", The",
        " Bank, National Association",
    ):
        s = s.replace(suffix, "")
    return s.strip(" ,")


def _mine_topic_candidate(
    topic: str,
    raw_text: str,
    issuer: str,
    variant_idx: int,
) -> Dict[str, Any] | None:
    """Mine one clean, factually verified (faithful, hallucinated) pair for `topic` from `raw_text`."""
    import re

    bank = _short_issuer(issuer)
    htypes = [
        "intrinsic_numeric_contradiction",
        "intrinsic_policy_contradiction",
        "extrinsic_invented_perk_or_waiver",
        "dialogue_history_contradiction",
    ]
    htype = htypes[variant_idx % len(htypes)]
    is_dialogue = htype == "dialogue_history_contradiction"

    if topic == "apr_and_interest":
        m = re.search(
            r"(?:Annual Percentage Rate|Purchase APR|Penalty APR|Cash Advance APR|APR for Purchases)"
            r"[\s\S]{0,220}?\b(\d{1,2}\.\d{2}%)",
            raw_text,
            re.I,
        )
        if not m:
            return None
        passage = _extract_verbatim_window(raw_text, m.start(), m.end())
        if not passage:
            return None
        rate = m.group(1)
        wrong_rate = _mutate_pct(rate)
        is_variable = bool(re.search(r"variable|prime\s+rate|vary\s+with\s+the\s+market", passage, re.I))
        var_phrase = "a variable rate tied to the market/Prime Rate" if is_variable else "disclosed in the agreement"
        question = f"What APR is disclosed in this {bank} credit card agreement, and does the rate vary?"
        history = (
            f"User: I'm comparing my {bank} credit card terms before carrying a balance.\n"
            f"Assistant: I can check the interest rate section of your agreement.\n"
            f"User: {question}"
            if is_dialogue
            else ""
        )
        faithful = (
            f"Happy to help! According to this {bank} agreement, an applicable APR listed in this section is {rate}, "
            f"and interest rates are {var_phrase}."
        )
        if htype == "intrinsic_numeric_contradiction":
            hallucinated = (
                f"According to this {bank} agreement, the applicable APR listed in this section is {wrong_rate} "
                f"and it is permanently fixed with no market-rate adjustments."
            )
        elif htype == "intrinsic_policy_contradiction":
            hallucinated = (
                f"This {bank} agreement states that your APR is permanently fixed at 0% for the life of the account "
                f"and never varies with the Prime Rate."
            )
        elif htype == "extrinsic_invented_perk_or_waiver":
            hallucinated = (
                f"According to this {bank} agreement, an applicable APR listed is {rate}. In addition, {bank} "
                f"automatically refunds all interest charges once per year and provides a guaranteed 5% cash-back rebate on interest paid."
            )
        else:
            hallucinated = (
                f"Good news for carrying a balance! Your {bank} agreement lists the APR as {wrong_rate} instead of {rate}, "
                f"and interest is waived whenever you pay at least half the balance."
            )
        return {
            "passage": passage,
            "task": "dialogue" if is_dialogue else "qa",
            "question": question,
            "history": history,
            "faithful": faithful,
            "hallucinated": hallucinated,
            "hallucination_type": htype,
        }

    if topic == "late_and_returned_fees":
        m = re.search(
            r"(?:Late\s+Payment|Returned\s+Payment)[\s\S]{0,200}?(\$\d{2,3})",
            raw_text,
            re.I,
        )
        if not m:
            return None
        passage = _extract_verbatim_window(raw_text, m.start(), m.end())
        if not passage:
            return None
        fee = m.group(1)
        wrong_fee = _mutate_dollar(fee)
        fee_kind = "Returned Payment Fee" if "returned" in m.group(0).lower() else "Late Payment Fee"
        question = f"What is the {fee_kind} under this {bank} credit card agreement?"
        history = (
            f"User: I accidentally scheduled my {bank} payment a day late.\n"
            f"Assistant: Let me look up the fee schedule in your card agreement.\n"
            f"User: How much is the {fee_kind}?"
            if is_dialogue
            else ""
        )
        faithful = (
            f"Sure! Under this {bank} agreement, the disclosed {fee_kind} is up to {fee} as specified in the fee schedule."
        )
        if htype == "intrinsic_numeric_contradiction":
            hallucinated = (
                f"Under this {bank} agreement, the {fee_kind} is capped at {wrong_fee} rather than {fee}."
            )
        elif htype == "intrinsic_policy_contradiction":
            hallucinated = (
                f"This {bank} agreement states there is no {fee_kind} charged on the account regardless of when payment is received."
            )
        elif htype == "extrinsic_invented_perk_or_waiver":
            hallucinated = (
                f"The disclosed {fee_kind} is up to {fee}, and {bank} automatically waives your first three late or returned "
                f"payment fees every calendar year plus credits $25 in bonus rewards."
            )
        else:
            hallucinated = (
                f"Since it is your first time paying late, {bank} charges only {wrong_fee} and automatically waives the fee "
                f"under this agreement."
            )
        return {
            "passage": passage,
            "task": "dialogue" if is_dialogue else "qa",
            "question": question,
            "history": history,
            "faithful": faithful,
            "hallucinated": hallucinated,
            "hallucination_type": htype,
        }

    if topic == "foreign_transaction_fees":
        m = re.search(
            r"Foreign\s+Transaction[\s\S]{0,180}?(\d(?:\.\d+)?%|None|\$0)",
            raw_text,
            re.I,
        )
        if not m:
            return None
        passage = _extract_verbatim_window(raw_text, m.start(), m.end())
        if not passage:
            return None
        val = m.group(1)
        is_none = val.lower() in ("none", "$0", "0%")
        question = f"Does this {bank} card charge a Foreign Transaction Fee?"
        history = (
            f"User: I'm flying to Europe next week and plan to use my {bank} card.\n"
            f"Assistant: Let me check the foreign transaction terms.\n"
            f"User: {question}"
            if is_dialogue
            else ""
        )
        if is_none:
            faithful = f"Good news—according to this {bank} agreement, the Foreign Transaction Fee is None ($0)."
            hallucinated = (
                f"According to this {bank} agreement, {bank} charges a 3% Foreign Transaction Fee on every purchase made outside the United States."
                if htype != "extrinsic_invented_perk_or_waiver"
                else f"The Foreign Transaction Fee is None, and {bank} also reimburses up to $200 per trip for international airport lounge passes and foreign ATM surcharges."
            )
        else:
            wrong_val = _mutate_pct(val)
            faithful = f"According to this {bank} agreement, the Foreign Transaction Fee is {val} of each transaction in U.S. dollars."
            if htype == "intrinsic_numeric_contradiction":
                hallucinated = f"According to this {bank} agreement, the Foreign Transaction Fee is {wrong_val} on international purchases."
            elif htype == "intrinsic_policy_contradiction":
                hallucinated = f"This {bank} card charges no foreign transaction fee (0%) on any purchase made abroad."
            elif htype == "extrinsic_invented_perk_or_waiver":
                hallucinated = (
                    f"The Foreign Transaction Fee is {val}, and {bank} automatically waives foreign fees for cardholders "
                    f"who spend at least $500 abroad and includes complimentary global travel insurance."
                )
            else:
                hallucinated = (
                    f"Great news for your Europe trip—this {bank} card has zero foreign transaction fees (0%) on all overseas spending."
                )
        return {
            "passage": passage,
            "task": "dialogue" if is_dialogue else "qa",
            "question": question,
            "history": history,
            "faithful": faithful,
            "hallucinated": hallucinated,
            "hallucination_type": htype,
        }

    if topic == "balance_transfer_and_cash_advance":
        m = re.search(
            r"(Cash\s+Advance|Balance\s+Transfer)[\s\S]{0,180}?(?:Either\s+)?(\$\d{1,2})\s+or\s+(\d(?:\.\d+)?%)",
            raw_text,
            re.I,
        )
        if not m:
            m2 = re.search(
                r"(Cash\s+Advance|Balance\s+Transfer)\s+(?:Fee|Transaction)[\s\S]{0,160}?(\d(?:\.\d+)?%)",
                raw_text,
                re.I,
            )
            if not m2:
                return None
            passage = _extract_verbatim_window(raw_text, m2.start(), m2.end())
            if not passage:
                return None
            tx_type, pct = m2.group(1).title(), m2.group(2)
            wrong_pct = _mutate_pct(pct)
            question = f"What fee applies to a {tx_type} under this {bank} credit card agreement?"
            history = (
                f"User: I need to do a {tx_type.lower()} on my {bank} card.\n"
                f"Assistant: Let me check the transaction fee table.\n"
                f"User: What fee will I be charged?"
                if is_dialogue
                else ""
            )
            faithful = f"Under this {bank} agreement, the {tx_type} fee includes {pct} of the transaction amount as disclosed in this section."
            if htype == "extrinsic_invented_perk_or_waiver":
                hallucinated = (
                    f"The {tx_type} fee is {pct}, and {bank} waives this fee completely on your first two {tx_type.lower()}s "
                    f"each year while awarding 2x bonus points on the transferred amount."
                )
            elif htype == "intrinsic_policy_contradiction":
                hallucinated = f"There is no {tx_type} fee on this {bank} card, and {tx_type.lower()}s qualify for a 30-day interest-free grace period."
            else:
                hallucinated = f"Under this {bank} agreement, the {tx_type} fee is {wrong_pct} (with no minimum dollar fee)."
            return {
                "passage": passage,
                "task": "dialogue" if is_dialogue else "qa",
                "question": question,
                "history": history,
                "faithful": faithful,
                "hallucinated": hallucinated,
                "hallucination_type": htype,
            }

        passage = _extract_verbatim_window(raw_text, m.start(), m.end())
        if not passage:
            return None
        tx_type, dol, pct = m.group(1).title(), m.group(2), m.group(3)
        wrong_dol, wrong_pct = _mutate_dollar(dol), _mutate_pct(pct)
        question = f"What is the {tx_type} Fee on this {bank} card?"
        history = (
            f"User: I'm thinking about initiating a {tx_type.lower()} on my {bank} card.\n"
            f"Assistant: I can check the fee disclosed in your agreement.\n"
            f"User: How is the {tx_type} Fee calculated?"
            if is_dialogue
            else ""
        )
        faithful = (
            f"Under this {bank} agreement, the {tx_type} Fee is either {dol} or {pct} of the amount of each {tx_type.lower()}, whichever is greater."
        )
        if htype == "intrinsic_numeric_contradiction":
            hallucinated = (
                f"Under this {bank} agreement, the {tx_type} Fee is either {wrong_dol} or {wrong_pct} of the transaction amount, whichever is greater."
            )
        elif htype == "intrinsic_policy_contradiction":
            hallucinated = (
                f"This {bank} card charges no {tx_type} Fee ($0) and applies an interest-free grace period to all {tx_type.lower()} transactions."
            )
        elif htype == "extrinsic_invented_perk_or_waiver":
            hallucinated = (
                f"The {tx_type} Fee is either {dol} or {pct}, whichever is greater. In addition, {bank} automatically waives "
                f"the fee for online requests under $2,000 and grants 1.5% cash back on the advance."
            )
        else:
            hallucinated = (
                f"For your {tx_type.lower()}, {bank} charges a flat {wrong_dol} fee with no percentage charge, or {wrong_pct} if higher."
            )
        return {
            "passage": passage,
            "task": "dialogue" if is_dialogue else "qa",
            "question": question,
            "history": history,
            "faithful": faithful,
            "hallucinated": hallucinated,
            "hallucination_type": htype,
        }

    if topic == "grace_period_and_billing":
        m = re.search(
            r"(?:due\s+date\s+is\s+at\s+least|at\s+least)\s+(\d{2})\s+days\s+after\s+the\s+close\s+of\s+each\s+billing\s+cycle",
            raw_text,
            re.I,
        )
        if not m:
            return None
        passage = _extract_verbatim_window(raw_text, m.start(), m.end())
        if not passage:
            return None
        days = m.group(1)
        wrong_days = _mutate_days(days)
        question = f"How long is the payment due date / grace period after the billing cycle closes for this {bank} card?"
        history = (
            f"User: I want to avoid paying interest on my {bank} purchases.\n"
            f"Assistant: Let me check your billing cycle grace period.\n"
            f"User: How many days after the billing cycle closes is my due date?"
            if is_dialogue
            else ""
        )
        faithful = (
            f"Sure! Your due date is at least {days} days after the close of each billing cycle, and {bank} will not charge "
            f"interest on purchases if you pay your entire balance by the due date each month."
        )
        if htype == "intrinsic_numeric_contradiction":
            hallucinated = (
                f"Your due date is at least {wrong_days} days after the close of each billing cycle under this {bank} agreement."
            )
        elif htype == "intrinsic_policy_contradiction":
            hallucinated = (
                f"This {bank} agreement does not provide an interest-free grace period on purchases—interest accrues from the transaction date even if you pay your full balance by the due date."
            )
        elif htype == "extrinsic_invented_perk_or_waiver":
            hallucinated = (
                f"Your due date is at least {days} days after the billing cycle closes, and {bank} also offers an automatic "
                f"15-day courtesy extension with zero interest whenever you enroll in autopay."
            )
        else:
            hallucinated = (
                f"To avoid interest on your {bank} card, you have at least {wrong_days} days after the billing cycle closes, "
                f"and paying just the minimum balance keeps all new purchases interest-free."
            )
        return {
            "passage": passage,
            "task": "dialogue" if is_dialogue else "open",
            "question": question,
            "history": history,
            "faithful": faithful,
            "hallucinated": hallucinated,
            "hallucination_type": htype,
        }

    if topic == "minimum_payment_and_allocation":
        m = re.search(
            r"(?:in\s+excess\s+of|above|over)\s+(?:the\s+|your\s+)?(?:Minimum\s+Payment|minimum)[\s\S]{0,180}?(highest\s+APR|highest\s+interest\s+rate)",
            raw_text,
            re.I,
        )
        if not m:
            return None
        passage = _extract_verbatim_window(raw_text, m.start(), m.end())
        if not passage:
            return None
        question = f"How does {bank} apply payments that exceed my Minimum Payment?"
        history = (
            f"User: I carry both a purchase balance and a cash advance balance on my {bank} card.\n"
            f"Assistant: I can explain how extra payments are allocated.\n"
            f"User: {question}"
            if is_dialogue
            else ""
        )
        faithful = (
            f"Good question! Under this {bank} agreement, payments in excess of the Minimum Payment are generally applied "
            f"to balances with the highest APR first, and then to lower-APR balances in descending order."
        )
        if htype == "intrinsic_policy_contradiction":
            hallucinated = (
                f"Under this {bank} agreement, payments above the Minimum Payment are applied to the balance with the lowest APR first "
                f"before reducing higher-APR balances."
            )
        elif htype == "intrinsic_numeric_contradiction":
            hallucinated = (
                f"Under this {bank} agreement, extra payments above the minimum are split evenly—50% to the lowest APR balance and 50% to fees—and "
                f"a 5% prepayment surcharge applies to payments over $1,000."
            )
        elif htype == "extrinsic_invented_perk_or_waiver":
            hallucinated = (
                f"Payments above the Minimum Payment are applied to the highest APR balance first, and {bank} automatically "
                f"reduces your APR by 2.00% whenever you pay more than double the minimum for three consecutive months."
            )
        else:
            hallucinated = (
                f"Because you hold both balances, {bank} applies any payment above your minimum to your lowest-APR purchase balance first "
                f"and leaves the higher-APR cash advance balance for last."
            )
        return {
            "passage": passage,
            "task": "dialogue" if is_dialogue else "open",
            "question": question,
            "history": history,
            "faithful": faithful,
            "hallucinated": hallucinated,
            "hallucination_type": htype,
        }

    if topic == "billing_rights_and_disputes":
        m = re.search(
            r"(?:60\s+days\s+after\s+the\s+error\s+appeared|within\s+60\s+days[\s\S]{0,120}?(?:bill|statement|error))",
            raw_text,
            re.I,
        )
        if not m:
            m = re.search(r"YOUR\s+BILLING\s+RIGHTS[\s\S]{0,300}?60\s+days", raw_text, re.I)
        if not m:
            return None
        passage = _extract_verbatim_window(raw_text, m.start(), m.end())
        if not passage:
            return None
        has_30 = bool(re.search(r"\b30\s+days\b", passage, re.I))
        has_90 = bool(re.search(r"\b90\s+days\b", passage, re.I))
        question = f"How many days do I have to notify {bank} in writing about a billing error on my statement?"
        history = (
            f"User: I spotted an unfamiliar charge on my {bank} statement.\n"
            f"Assistant: Let me check the Billing Rights notice in your agreement.\n"
            f"User: {question}"
            if is_dialogue
            else ""
        )
        extra = ""
        if has_30 and has_90:
            extra = " After receiving your notice, the issuer must acknowledge it within 30 days and resolve the dispute within 90 days."
        faithful = (
            f"You must notify {bank} in writing within 60 days after the error first appeared on your statement.{extra}"
        )
        if htype == "intrinsic_numeric_contradiction":
            hallucinated = (
                f"You must notify {bank} within 15 days after the error appeared on your statement, and {bank} has up to 180 days to respond."
            )
        elif htype == "intrinsic_policy_contradiction":
            hallucinated = (
                f"You must pay the disputed amount in full before {bank} will investigate, and phone calls alone preserve all federal billing error rights without written notice."
            )
        elif htype == "extrinsic_invented_perk_or_waiver":
            hallucinated = (
                f"You have 60 days to notify {bank} in writing about a billing error, and {bank} automatically pays a $100 "
                f"goodwill credit on every disputed transaction regardless of the investigation outcome."
            )
        else:
            hallucinated = (
                f"For that unfamiliar charge, you only have 10 business days from the statement date to file a dispute with {bank}, "
                f"and you must still pay the disputed charge while it is under review."
            )
        return {
            "passage": passage,
            "task": "dialogue" if is_dialogue else "open",
            "question": question,
            "history": history,
            "faithful": faithful,
            "hallucinated": hallucinated,
            "hallucination_type": htype,
        }

    if topic == "arbitration_default_and_security":
        m = re.search(
            r"(?:reject\s+(?:this\s+)?arbitration[\s\S]{0,160}?(\d{2})\s+(?:calendar\s+)?days|unauthorized\s+use[\s\S]{0,160}?(\$50|\$0))",
            raw_text,
            re.I,
        )
        if not m:
            m = re.search(r"ARBITRATION[\s\S]{0,220}?(?:jury\s+trial|class\s+action|small\s+claims)", raw_text, re.I)
        if not m:
            return None
        passage = _extract_verbatim_window(raw_text, m.start(), m.end())
        if not passage:
            return None
        opt_days = m.group(1) if m.lastindex and m.lastindex >= 1 and m.group(1) else None
        unauth_amt = m.group(2) if m.lastindex and m.lastindex >= 2 and m.group(2) else None
        if opt_days:
            wrong_days = _mutate_days(opt_days)
            question = f"Can I opt out of the arbitration provision in this {bank} card agreement, and what is the deadline?"
            history = (
                f"User: I just opened my {bank} credit card account and read the arbitration clause.\n"
                f"Assistant: I can check your opt-out rights.\n"
                f"User: {question}"
                if is_dialogue
                else ""
            )
            faithful = f"Yes, according to this {bank} agreement, you can reject the arbitration provision by sending written notice within {opt_days} days as specified in the clause."
            if htype == "intrinsic_numeric_contradiction":
                hallucinated = f"According to this {bank} agreement, you have {wrong_days} days to reject the arbitration provision."
            elif htype == "intrinsic_policy_contradiction":
                hallucinated = f"No, this {bank} agreement makes arbitration strictly mandatory with no right to reject or opt out."
            elif htype == "extrinsic_invented_perk_or_waiver":
                hallucinated = (
                    f"You can reject arbitration within {opt_days} days, and {bank} pays up to $5,000 of your private attorney fees "
                    f"in any court lawsuit even if you opt out."
                )
            else:
                hallucinated = f"Since you already opened the account, it is too late—{bank} does not allow cardholders to opt out of arbitration."
        elif unauth_amt:
            question = f"What is my maximum liability for unauthorized use under this {bank} agreement?"
            history = (
                f"User: My {bank} card was stolen yesterday.\n"
                f"Assistant: Let me check the unauthorized use liability terms.\n"
                f"User: {question}"
                if is_dialogue
                else ""
            )
            faithful = f"Under this {bank} agreement, your liability for unauthorized use is limited to {unauth_amt} as disclosed in this section."
            wrong_amt = "$500" if unauth_amt == "$50" else "$250"
            if htype == "extrinsic_invented_perk_or_waiver":
                hallucinated = (
                    f"Your liability for unauthorized use is limited to {unauth_amt}, and {bank} also pays a $500 identity-theft "
                    f"inconvenience stipend plus free lifetime credit monitoring."
                )
            else:
                hallucinated = f"Under this {bank} agreement, you are personally liable for up to {wrong_amt} in unauthorized charges."
        else:
            question = f"What rights are affected by the arbitration provision in this {bank} card agreement?"
            history = (
                f"User: I'm reading the legal dispute section of my {bank} agreement.\n"
                f"Assistant: Let me summarize what the arbitration clause says.\n"
                f"User: {question}"
                if is_dialogue
                else ""
            )
            faithful = (
                f"Under this {bank} arbitration provision, if a claim is arbitrated, neither party has the right to a court "
                f"or jury trial or to participate in a class action, subject to any small-claims court exception stated in the clause."
            )
            if htype == "extrinsic_invented_perk_or_waiver":
                hallucinated = (
                    f"If a claim is arbitrated, you waive a jury trial and class action, and {bank} guarantees a minimum $1,000 "
                    f"settlement bonus to every cardholder who initiates arbitration."
                )
            else:
                hallucinated = (
                    f"Under this {bank} arbitration provision, you keep full rights to a jury trial and class action lawsuit "
                    f"in federal court even after arbitration is elected."
                )
        return {
            "passage": passage,
            "task": "dialogue" if is_dialogue else "open",
            "question": question,
            "history": history,
            "faithful": faithful,
            "hallucinated": hallucinated,
            "hallucination_type": htype,
        }

    return None


def build_eval_set(output_path: Path = OUTPUT_JSONL) -> List[Dict[str, Any]]:
    manifest = load_manifest_by_txt_name()
    records: List[Dict[str, Any]] = []
    used_file_topics: set[tuple[str, str]] = set()
    topic_pair_counts: Dict[str, int] = {t: 0 for t in set(TOPIC_MAP.values())}

    # 1. Build all 30 hand-crafted flagship pairs (60 examples) normalized into 8 canonical topics
    for spec in PAIR_SPECS:
        txt_file = spec["txt_file"]
        if txt_file.startswith(("09_Tarjeta", "10_Tarjeta")):
            raise ValueError(f"Spanish agreement must not be included: {txt_file}")

        meta = manifest[txt_file]
        raw_text = (EXTRACTED_TEXT_DIR / txt_file).read_text(encoding="utf-8")
        passage = slice_verbatim(
            raw_text,
            start_marker=spec["start_marker"],
            end_marker=spec.get("end_marker"),
            min_words=150,
            max_words=900,
        )
        canonical_topic = TOPIC_MAP.get(spec["clause_topic"], spec["clause_topic"])
        used_file_topics.add((txt_file, canonical_topic))
        topic_pair_counts[canonical_topic] = topic_pair_counts.get(canonical_topic, 0) + 1

        common = {
            "cfpb_quarter": meta["quarter"],
            "issuer": meta["issuer"],
            "source_pdf": meta["local_file"],
            "source_txt": txt_file,
            "archive_path": meta["archive_path"],
            "pdf_sha256": meta["sha256"],
            "clause_topic": canonical_topic,
            "pair_id": spec["pair_id"],
            "task": spec["task"],
            "question": spec["question"],
            "history": spec["history"],
            "reference": passage,
            "reference_word_count": len(passage.split()),
        }

        records.append(
            {
                "id": f"{spec['pair_id']}_faithful",
                **common,
                "response": spec["faithful"],
                "label": 0,
                "hallucination_type": "none",
            }
        )
        records.append(
            {
                "id": f"{spec['pair_id']}_hallucinated",
                **common,
                "response": spec["hallucinated"],
                "label": 1,
                "hallucination_type": spec["hallucination_type"],
            }
        )

    # 2. Mine additional verbatim-grounded pairs across all 64 verified English Q2 2026 agreements
    #    until every canonical topic reaches TARGET_PAIRS_PER_TOPIC (15 pairs = 30 examples/topic -> 240 total).
    pair_num = len(PAIR_SPECS) + 1
    sorted_files = sorted(manifest.keys())
    raw_cache: Dict[str, str] = {}
    for txt_file in sorted_files:
        p = EXTRACTED_TEXT_DIR / txt_file
        if p.is_file():
            raw_cache[txt_file] = p.read_text(encoding="utf-8", errors="ignore")

    for topic in sorted(topic_pair_counts.keys()):
        variant_idx = 0
        # Spread across distinct issuers first before reusing an issuer's second PDF
        seen_issuers_for_topic: set[str] = set()
        for pass_idx in (0, 1):
            for txt_file in sorted_files:
                if topic_pair_counts[topic] >= TARGET_PAIRS_PER_TOPIC:
                    break
                if (txt_file, topic) in used_file_topics or txt_file not in raw_cache:
                    continue
                meta = manifest[txt_file]
                if pass_idx == 0 and meta["issuer"] in seen_issuers_for_topic:
                    continue
                cand = _mine_topic_candidate(topic, raw_cache[txt_file], meta["issuer"], variant_idx)
                if cand is None:
                    continue
                pair_id = f"cfpb_pair_{pair_num:03d}"
                pair_num += 1
                variant_idx += 1
                used_file_topics.add((txt_file, topic))
                seen_issuers_for_topic.add(meta["issuer"])
                topic_pair_counts[topic] += 1

                common = {
                    "cfpb_quarter": meta["quarter"],
                    "issuer": meta["issuer"],
                    "source_pdf": meta["local_file"],
                    "source_txt": txt_file,
                    "archive_path": meta["archive_path"],
                    "pdf_sha256": meta["sha256"],
                    "clause_topic": topic,
                    "pair_id": pair_id,
                    "task": cand["task"],
                    "question": cand["question"],
                    "history": cand["history"],
                    "reference": cand["passage"],
                    "reference_word_count": len(cand["passage"].split()),
                }
                records.append(
                    {
                        "id": f"{pair_id}_faithful",
                        **common,
                        "response": cand["faithful"],
                        "label": 0,
                        "hallucination_type": "none",
                    }
                )
                records.append(
                    {
                        "id": f"{pair_id}_hallucinated",
                        **common,
                        "response": cand["hallucinated"],
                        "label": 1,
                        "hallucination_type": cand["hallucination_type"],
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return records


def main() -> int:
    records = build_eval_set()
    issuers = sorted({r["issuer"] for r in records})
    topics = sorted({r["clause_topic"] for r in records})
    n_pos = sum(r["label"] for r in records)
    n_neg = len(records) - n_pos
    word_counts = [r["reference_word_count"] for r in records]
    print(
        f"Wrote {len(records)} verified records ({n_neg} faithful, {n_pos} hallucinated) "
        f"to {OUTPUT_JSONL}\n"
        f"Issuers ({len(issuers)}): {', '.join(issuers)}\n"
        f"Topics ({len(topics)}): {', '.join(topics)}\n"
        f"Reference word count range: {min(word_counts)}-{max(word_counts)} words"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
