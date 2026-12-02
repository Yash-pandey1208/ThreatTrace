import streamlit as st

from src.dashboard.theme import ui


def render_alert_banner(
    threat_status,
    attack_type=None,
    confidence=None
):
    """
    Display a security alert based on the predicted threat status.

    Parameters:
        threat_status: Predicted status (Benign or Malicious).
        attack_type: Predicted attack category.
        confidence: Model classification confidence.
    """

    status = str(threat_status).strip().lower()

    details = []

    if status in ["benign", "normal", "0"]:
        tone = "good"
        symbol = "✓"
        role = "status"
        headline = "BENIGN TRAFFIC"
        message = "No malicious activity detected."

    else:
        tone = "bad"
        symbol = "!"
        role = "alert"
        headline = "SECURITY ALERT"
        message = "Suspicious network activity detected!"

        if attack_type is not None:
            details.append(
                f"<b>Predicted Attack Type:</b> {ui.esc(attack_type)}"
            )

    if confidence is not None:
        try:
            confidence_value = float(confidence)

            # Display confidence as a percentage when supplied
            # as a probability between 0 and 1.
            if 0 <= confidence_value <= 1:
                confidence_value *= 100

            details.append(
                f"Classification Confidence: {confidence_value:.2f}%"
            )

        except (ValueError, TypeError):
            details.append(
                f"Classification Confidence: {ui.esc(confidence)}"
            )

    detail_html = "".join(f"<div>{line}</div>" for line in details)

    ui.markup(
        f"""
        <div class="tt-banner {tone}" role="{role}">
        <div class="ic" aria-hidden="true">{symbol}</div>
        <div class="tx">
        <div class="hd">{headline}: {ui.esc(message)}</div>
        <div class="bd">{detail_html}</div>
        </div>
        </div>
        """
    )
