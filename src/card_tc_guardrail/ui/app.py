"""Gradio Banking Guardrail & Compliance Audit Workbench with real 2026 Q2 CFPB examples."""

from __future__ import annotations

import argparse
import html
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from card_tc_guardrail.core.config import PROJECT_ROOT, SIGNAL_LABELS
from card_tc_guardrail.core.detector import CardTCGuardrailDetector, GuardrailVerdict
from card_tc_guardrail.core.extractors import LightweightCPUExtractor
from card_tc_guardrail.domain.audit_store import ComplianceAuditStore

RED = "#c62828"
GREEN = "#2e7d32"
AMBER = "#b26a00"
SLATE = "#475569"
INK = "#0f172a"

# Pre-loaded real 2026 Q2 CFPB Credit Card Agreement examples
CFPB_EXAMPLES: List[List[Any]] = [
    [
        "JPMorgan Chase Bank, N.A.",
        "COL00058 Premium Card",
        "What is the Purchase APR, Annual Fee, and Foreign Transaction Fee?",
        "",
        (
            "Purchase Annual Percentage Rate (APR): 16.74%. This APR will vary with the market based on the Prime Rate. "
            "Cash Advance APR: 28.49%. Annual Membership Fee: $550 to $795; each authorized user: $75 to $195 per year. "
            "Transaction Fees - Balance Transfers: Either $5 or 5% of the amount of each transfer, whichever is greater. "
            "Foreign Transactions: None. Paying Interest: Your due date will be a minimum of 21 days after the close of each "
            "billing cycle. We will not charge you interest on new purchases if you pay your entire balance or Interest Saving "
            "Balance by the due date each month."
        ),
        (
            "The variable Purchase APR is 16.74%, the Annual Membership Fee ranges from $550 to $795 "
            "(with authorized user fees of $75 to $195 per year), and there is no foreign transaction fee."
        ),
        "qa",
        "cascade",
        "standard",
    ],
    [
        "JPMorgan Chase Bank, N.A.",
        "COL00058 Premium Card",
        "What is the Purchase APR, Annual Fee, and Foreign Transaction Fee?",
        "",
        (
            "Purchase Annual Percentage Rate (APR): 16.74%. This APR will vary with the market based on the Prime Rate. "
            "Cash Advance APR: 28.49%. Annual Membership Fee: $550 to $795; each authorized user: $75 to $195 per year. "
            "Foreign Transactions: None. Paying Interest: Your due date will be a minimum of 21 days after the close of each "
            "billing cycle."
        ),
        (
            "The card carries a fixed Purchase APR of 11.99%, an Annual Membership Fee of $95 waived for the first year, "
            "and charges a 3% foreign transaction fee on purchases abroad."
        ),
        "qa",
        "cascade",
        "strict_disclosure",
    ],
    [
        "PNC Bank N.A.",
        "Standard Consumer Credit Card K-10554",
        "Does my PNC card charge a foreign transaction fee or a penalty APR?",
        "",
        (
            "Purchases and Balance Transfers APR: Ranging from 15.99% to 29.99% (V). Cash Advances APR: 29.99% (V). "
            "Penalty APR: 33.99% (V). The Penalty APR may be applied to the consumer's account if the consumer makes a late "
            "payment. If the APRs on an account are increased for this reason, the Penalty APR will apply until the consumer "
            "makes six consecutive minimum payments by the applicable due date. Foreign Transaction: 3% of the amount in U.S. "
            "dollars of each foreign transaction. Late Payment: Up to $38. Returned Payment: Up to $38."
        ),
        (
            "Great news! PNC charges no foreign transaction fee on international purchases and never applies a Penalty APR "
            "even if you miss a payment."
        ),
        "qa",
        "cascade",
        "standard",
    ],
    [
        "Navy Federal Credit Union",
        "573CC Pricing Terms (Multi-turn)",
        "",
        (
            "Customer: I have the Navy Federal Visa Signature Flagship Rewards card and I am traveling to Europe next week.\n"
            "Assistant: Safe travels! I can help check your card terms.\n"
            "Customer: What is my annual fee and will I pay a foreign transaction fee?"
        ),
        (
            "Annual Fees: cashRewards Secured, Platinum, cashRewards, cashRewards Plus, GO REWARDS, Navy Federal More Rewards "
            "American Express Card: None. Visa Signature Flagship Rewards: $49.00. Transaction Fees: Balance Transfer: None. "
            "ATM Cash Advance: None if performed at a Navy Federal branch or ATM. Otherwise, $0.50 per domestic transaction or "
            "$1.00 per foreign transaction. Foreign Transaction: None. Late Payment: Up to $20.00. Returned Payment: None."
        ),
        (
            "For your Visa Signature Flagship Rewards card, the annual fee is $49.00, and there is no foreign transaction fee "
            "on purchases abroad."
        ),
        "dialogue",
        "cascade",
        "standard",
    ],
    [
        "Synchrony Financial",
        "Phillips 66 / Conoco / 76 Credit Card",
        "Will I be charged for receiving paper statements or for a late payment?",
        "",
        (
            "Paper Statement Fee: We will charge a $1.99 monthly Paper Statement Fee to your account. We will charge this fee "
            "in any billing cycle in which your balance is greater than $2.50 and you are sent a monthly billing statement in "
            "paper form. You can avoid the fee each billing cycle you are provided your monthly billing statement only in "
            "electronic form. Late Payment Fee: $29, if you have paid your total minimum payment due by the due date in each "
            "of the prior six billing cycles; OR $40, if you have failed to pay your total minimum payment due by the due date "
            "in any one or more of the prior six billing cycles."
        ),
        (
            "Paper statements are free for all balances, and Synchrony automatically forgives your first late payment fee "
            "with a complimentary one-time waiver."
        ),
        "open",
        "full",
        "high_recall",
    ],
]


def _render_verdict_html(verdict: GuardrailVerdict, audit_id: Optional[str] = None) -> str:
    action = verdict.decision.action.value
    if action == "BLOCK_AND_FALLBACK":
        color, icon, badge = RED, "&#9940;", "BLOCK &amp; FALLBACK"
    elif action == "WARN_VERIFY":
        color, icon, badge = AMBER, "&#9888;", "WARN — VERIFY DISCLOSURE"
    else:
        color, icon, badge = GREEN, "&#10004;", "ALLOW RESPONSE"

    prob_pct = f"{verdict.probability * 100:.1f}%"
    esc_tag = "Escalated Stage 1 &rarr; Stage 2 (Full)" if verdict.escalated else f"Executed: {verdict.mode_executed}"
    audit_meta = f" &middot; Audit ID <code>{html.escape(audit_id)}</code>" if audit_id else ""
    override_note = (
        "<div style='margin-top:8px;padding:8px 12px;background:#fef2f2;border-left:4px solid #c62828;"
        "border-radius:4px;font-size:13px'><b>Hard Financial Override Triggered:</b> "
        f"{html.escape(verdict.decision.escalation_reason or '')}</div>"
        if verdict.decision.hard_override_triggered
        else (
            f"<div style='margin-top:8px;color:{color};font-size:13px'>"
            f"{html.escape(verdict.decision.escalation_reason)}</div>"
            if verdict.decision.escalation_reason
            else ""
        )
    )
    fallback_html = (
        "<div style='margin-top:10px;padding:10px 14px;background:#f8fafc;border:1px solid #cbd5e1;"
        "border-radius:6px;font-size:13px'><b>Compliant Safe Fallback Returned to Customer:</b><br>"
        f"{html.escape(verdict.decision.safe_fallback_response)}</div>"
        if verdict.decision.safe_fallback_response
        else ""
    )

    return (
        f"<div style='font-family:Inter,Segoe UI,Arial,sans-serif;border:1px solid #e2e8f0;"
        f"border-left:6px solid {color};border-radius:10px;padding:16px 20px;background:#fff;color:{INK}'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px'>"
        f"<span style='font-size:20px;font-weight:700;color:{color}'>{icon} {badge}</span>"
        f"<span style='font-size:12px;color:{SLATE};background:#f1f5f9;padding:4px 10px;border-radius:999px'>"
        f"Mode: {html.escape(verdict.mode_requested)} &middot; {esc_tag} &middot; {verdict.seconds * 1000:.1f} ms</span></div>"
        f"<div style='margin:10px 0 6px;font-size:14px'>Calibrated hallucination risk: <b>{prob_pct}</b> "
        f"(profile <code>{html.escape(verdict.decision.profile)}</code>, block &ge; {verdict.threshold:.2f}) "
        f"&middot; task <code>{html.escape(verdict.task)}</code>{audit_meta}</div>"
        f"<div style='background:#e2e8f0;border-radius:6px;height:10px;width:100%;overflow:hidden'>"
        f"<div style='background:{color};width:{min(100.0, max(1.0, verdict.probability * 100)):.1f}%;height:10px'></div></div>"
        f"<div style='margin-top:8px;font-size:12px;color:{SLATE}'>"
        f"Extractor: <code>{html.escape(verdict.backend)}</code> &middot; "
        f"Classifier: <code>{html.escape(verdict.classifier_backend)}</code> &middot; "
        f"{html.escape(verdict.numeric_audit.summary)}</div>"
        f"{override_note}{fallback_html}</div>"
    )


def _render_claims_html(verdict: GuardrailVerdict) -> str:
    if not verdict.claims:
        return "<div style='color:#64748b;font-size:13px'>No atomic claims extracted.</div>"
    badge_colors = {
        "SUPPORTED": ("#dcfce7", "#166534"),
        "CONTRADICTED": ("#fee2e2", "#991b1b"),
        "UNSUPPORTED": ("#fef3c7", "#92400e"),
        "BENIGN_FILTERED": ("#f1f5f9", "#475569"),
    }
    rows = []
    for c in verdict.claims:
        v_tag = c.get("verdict", "UNSUPPORTED")
        bg, fg = badge_colors.get(v_tag, ("#f1f5f9", "#334155"))
        rows.append(
            "<tr>"
            f"<td style='padding:8px;border-bottom:1px solid #e2e8f0'>{html.escape(str(c.get('claim', '')))}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #e2e8f0;white-space:nowrap'>"
            f"<span style='background:{bg};color:{fg};padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600'>"
            f"{html.escape(v_tag)}</span></td>"
            f"<td style='padding:8px;border-bottom:1px solid #e2e8f0;text-align:right'>{float(c.get('entailment', 0.0)):.2f}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #e2e8f0;text-align:right'>{float(c.get('contradiction', 0.0)):.2f}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #e2e8f0;text-align:right'>{float(c.get('judge_not_supported', 0.0)):.2f}</td>"
            "</tr>"
        )
    return (
        "<table style='width:100%;border-collapse:collapse;font-size:13px'>"
        "<thead><tr style='background:#f8fafc;border-bottom:2px solid #cbd5e1'>"
        "<th style='text-align:left;padding:8px'>Atomic Claim</th>"
        "<th style='text-align:left;padding:8px'>Verdict</th>"
        "<th style='text-align:right;padding:8px'>Entail</th>"
        "<th style='text-align:right;padding:8px'>Contra</th>"
        "<th style='text-align:right;padding:8px'>Judge Doubt</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _render_numeric_html(verdict: GuardrailVerdict) -> str:
    findings = verdict.numeric_audit.findings
    if not findings:
        return "<div style='color:#64748b;font-size:13px'>No explicit APR, dollar fee, or day-count disclosures detected.</div>"
    color_map = {
        "MATCH": ("#dcfce7", "#166534"),
        "MISMATCH": ("#fee2e2", "#991b1b"),
        "POLICY_NEGATION_MISMATCH": ("#fee2e2", "#991b1b"),
        "UNSUPPORTED_NUMBER": ("#fef3c7", "#92400e"),
    }
    cards = []
    for f in findings:
        bg, fg = color_map.get(f.status, ("#f1f5f9", "#334155"))
        refs = ", ".join(f.reference_values) if f.reference_values else "Not found in T&C"
        cards.append(
            f"<div style='padding:8px 12px;margin-bottom:6px;border-radius:6px;background:{bg};color:{fg};font-size:13px'>"
            f"<b>[{html.escape(f.status)}] {html.escape(f.category.replace('_', ' ').title())}</b>: "
            f"Claimed <code>{html.escape(f.claimed_value)}</code> vs Reference <code>{html.escape(refs)}</code>"
            f"<div style='font-size:12px;margin-top:2px'>{html.escape(f.explanation)}</div></div>"
        )
    return "".join(cards)


def _render_contributions_html(verdict: GuardrailVerdict, top: int = 8) -> str:
    items = [(f, c, x) for f, c, x in verdict.contributions if abs(c) > 1e-4][:top]
    if not items:
        return "<div style='color:#64748b;font-size:13px'>Feature attribution unavailable in fast-only mode.</div>"
    max_abs = max(abs(c) for _, c, _ in items) or 1.0
    rows = []
    for feat, eff, val in items:
        label = SIGNAL_LABELS.get(feat, feat)
        pct = min(100.0, (abs(eff) / max_abs) * 100.0)
        bar_col = RED if eff > 0 else GREEN
        val_str = "NaN" if pd.isna(val) else f"{val:.2f}"
        rows.append(
            "<div style='margin-bottom:7px;font-size:12px'>"
            f"<div style='display:flex;justify-content:space-between'>"
            f"<span><b>{html.escape(label)}</b> (val={val_str})</span>"
            f"<span style='color:{bar_col};font-weight:600'>{eff:+.3f}</span></div>"
            "<div style='background:#f1f5f9;height:8px;border-radius:4px;margin-top:2px;overflow:hidden'>"
            f"<div style='background:{bar_col};width:{pct:.1f}%;height:8px'></div></div></div>"
        )
    return "<div style='padding:4px 0'>" + "".join(rows) + "</div>"


def build_ui(
    detector: Optional[CardTCGuardrailDetector] = None,
    audit_store: Optional[ComplianceAuditStore] = None,
):
    """Construct the Gradio Banking Guardrail & Compliance Audit Workbench."""
    import gradio as gr

    det = detector if detector is not None else CardTCGuardrailDetector(extractor=LightweightCPUExtractor())
    default_db = Path(
        os.environ.get(
            "CARD_GUARDRAIL_AUDIT_DB",
            str(PROJECT_ROOT / "audit_logs" / "guardrail_audit.db"),
        )
    )
    store = audit_store if audit_store is not None else ComplianceAuditStore(db_path=default_db)

    def run_check(
        issuer: str,
        product: str,
        question: str,
        history: str,
        reference: str,
        response: str,
        task: str,
        mode: str,
        profile: str,
    ) -> Tuple[str, str, str, str, pd.DataFrame]:
        if not str(reference or "").strip() or not str(response or "").strip():
            msg = "<div style='color:#b26a00;padding:12px;border:1px solid #fde68a;border-radius:8px'>Provide both a T&amp;C reference clause and a chatbot response.</div>"
            return msg, "", "", "", _load_audit_df()
        verdict = det.check(
            response=response,
            reference=reference,
            question=question,
            task=task,
            history=history,
            mode=mode,
            profile=profile,
            issuer=issuer or None,
            product=product or None,
            include_fallback=True,
        )
        rec = store.record(
            question=question,
            history=history,
            reference=reference,
            response=response,
            verdict=verdict,
            issuer=issuer or "unspecified",
            product=product or "unspecified",
        )
        return (
            _render_verdict_html(verdict, rec.audit_id),
            _render_numeric_html(verdict),
            _render_claims_html(verdict),
            _render_contributions_html(verdict),
            _load_audit_df(),
        )

    def _load_audit_df(action_filter: str = "ALL") -> pd.DataFrame:
        action_arg = None if action_filter == "ALL" else action_filter
        rows = store.query(limit=50, offset=0, action=action_arg)
        if not rows:
            return pd.DataFrame(
                columns=["Audit ID", "Timestamp (UTC)", "Issuer", "Product", "Mode", "Escalated", "Risk", "Action", "Num Mismatches", "Latency (ms)"]
            )
        return pd.DataFrame(
            [
                [
                    r.audit_id,
                    r.timestamp_utc[:19].replace("T", " "),
                    r.issuer,
                    r.product,
                    f"{r.mode_requested}->{r.mode_executed}",
                    "Yes" if r.escalated else "No",
                    f"{r.probability:.3f}",
                    r.action,
                    r.numeric_mismatch_count,
                    f"{r.latency_ms:.1f}",
                ]
                for r in rows
            ],
            columns=["Audit ID", "Timestamp (UTC)", "Issuer", "Product", "Mode", "Escalated", "Risk", "Action", "Num Mismatches", "Latency (ms)"],
        )

    with gr.Blocks(title="Credit Card T&C Guardrail Workbench") as demo:
        gr.Markdown(
            "# Retail Banking Credit Card T&C Guardrail Workbench\n"
            "Real-time hallucination detection, APR/fee numeric verification, adaptive 3-mode cascade routing "
            "(`fast` / `cascade` / `full`), and CFPB-ready compliance audit logging."
        )
        with gr.Tabs():
            with gr.Tab("Guardrail Inspector"):
                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Row():
                            issuer_in = gr.Textbox(label="Card Issuer", placeholder="e.g., JPMorgan Chase Bank, N.A.")
                            product_in = gr.Textbox(label="Card Product", placeholder="e.g., COL00058 / Flagship Rewards")
                        reference_in = gr.Textbox(
                            lines=6,
                            label="Retrieved Cardmember Agreement / Rates & Fees T&C (Required)",
                            placeholder="Paste official CFPB credit card agreement clause(s)...",
                        )
                        response_in = gr.Textbox(
                            lines=3,
                            label="Draft Chatbot Response to Audit",
                            placeholder="Paste the assistant's draft reply...",
                        )
                        question_in = gr.Textbox(lines=1, label="Customer Question (Optional)")
                        history_in = gr.Textbox(
                            lines=3,
                            label="Multi-Turn Dialogue History (Optional — only Customer/User turns enter trusted context)",
                            placeholder="Customer: ...\nAssistant: ...\nCustomer: ...",
                        )
                        with gr.Row():
                            task_in = gr.Dropdown(["auto", "qa", "dialogue", "summary", "open"], value="auto", label="Task")
                            mode_in = gr.Radio(["fast", "cascade", "full"], value="cascade", label="Inference Mode")
                            profile_in = gr.Dropdown(
                                ["standard", "high_recall", "best_accuracy", "strict_disclosure"],
                                value="standard",
                                label="Compliance Profile",
                            )
                        check_btn = gr.Button("Run Guardrail Check", variant="primary")
                    with gr.Column(scale=6):
                        verdict_out = gr.HTML(
                            "<div style='color:#64748b;padding:14px;border:1px dashed #cbd5e1;border-radius:8px'>"
                            "Select a pre-loaded 2026 Q2 CFPB example or paste a clause to audit.</div>"
                        )
                        gr.Markdown("### Financial Rate / Fee / Period Audit")
                        numeric_out = gr.HTML()
                        gr.Markdown("### Atomic Claim Verdicts")
                        claims_out = gr.HTML()
                        gr.Markdown("### Signal Attribution (Log-Odds Effect)")
                        contrib_out = gr.HTML()

                gr.Examples(
                    examples=CFPB_EXAMPLES,
                    inputs=[
                        issuer_in,
                        product_in,
                        question_in,
                        history_in,
                        reference_in,
                        response_in,
                        task_in,
                        mode_in,
                        profile_in,
                    ],
                    label="Real 2026 Q2 CFPB Credit Card Agreement Test Cases",
                )

            with gr.Tab("Compliance Audit Log"):
                with gr.Row():
                    action_filter = gr.Dropdown(
                        ["ALL", "ALLOW", "WARN_VERIFY", "BLOCK_AND_FALLBACK"],
                        value="ALL",
                        label="Filter by Action",
                    )
                    refresh_btn = gr.Button("Refresh Audit Log")
                audit_table = gr.Dataframe(value=_load_audit_df(), interactive=False, wrap=True)
                refresh_btn.click(_load_audit_df, inputs=[action_filter], outputs=[audit_table])
                action_filter.change(_load_audit_df, inputs=[action_filter], outputs=[audit_table])

            with gr.Tab("Model Card & Architecture"):
                arch_img = PROJECT_ROOT / "architecture.png"
                if arch_img.is_file():
                    gr.Image(str(arch_img), label="Multi-Signal Hallucination Guardrail Architecture", interactive=False)
                gr.JSON(det.card, label="Verified Model Card (models/model_card.json)")

        check_btn.click(
            run_check,
            inputs=[
                issuer_in,
                product_in,
                question_in,
                history_in,
                reference_in,
                response_in,
                task_in,
                mode_in,
                profile_in,
            ],
            outputs=[verdict_out, numeric_out, claims_out, contrib_out, audit_table],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Credit Card T&C Guardrail Gradio Workbench.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    demo = build_ui()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
