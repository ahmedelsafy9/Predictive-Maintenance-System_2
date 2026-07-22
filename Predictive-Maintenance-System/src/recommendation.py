"""
recommendation.py
------------------
Rule-based Maintenance Recommendation Engine.

Given the raw machine parameters (and optionally the model's prediction /
SHAP explanation), returns a prioritized list of actionable maintenance
recommendations plus an overall urgency level. This mirrors how a real
CMMS (Computerized Maintenance Management System) turns model output
into something a maintenance technician can act on immediately.

Thresholds are informed by the physical failure mechanisms encoded in
the AI4I2020 dataset (heat dissipation, power, overstrain, tool wear).
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Recommendation:
    trigger: str
    issue: str
    action: str
    severity: str  # Low / Medium / High / Critical


@dataclass
class RecommendationReport:
    recommendations: List[Recommendation] = field(default_factory=list)
    urgency: str = "Low"
    priority_score: int = 0  # 0-100, drives sorting / dashboard gauge

    def summary_lines(self):
        return [f"[{r.severity}] {r.issue} -> {r.action}" for r in self.recommendations]


SEVERITY_ORDER = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}


def generate_recommendations(
    air_temp: float,
    process_temp: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    machine_type: str,
    failure_probability: float,
) -> RecommendationReport:
    """
    Rule engine. Each rule independently checks one physical failure
    mechanism; several rules can fire simultaneously (a machine can have
    multiple concurrent risk factors).
    """
    recs: List[Recommendation] = []
    temp_diff = process_temp - air_temp

    # ---- Tool wear ----
    if tool_wear >= 200:
        recs.append(Recommendation(
            trigger="High Tool Wear",
            issue=f"Tool wear is critically high ({tool_wear:.0f} min).",
            action="Replace the cutting tool immediately before the next job.",
            severity="Critical" if tool_wear >= 230 else "High",
        ))
    elif tool_wear >= 150:
        recs.append(Recommendation(
            trigger="Elevated Tool Wear",
            issue=f"Tool wear is elevated ({tool_wear:.0f} min).",
            action="Schedule a tool inspection within the next maintenance window.",
            severity="Medium",
        ))

    # ---- Torque / overstrain ----
    strain_index = tool_wear * torque
    if strain_index > 11000:
        recs.append(Recommendation(
            trigger="High Torque x Tool Wear (Overstrain)",
            issue=f"Combined strain index ({strain_index:.0f}) suggests mechanical overstrain risk.",
            action="Inspect motor load and drivetrain; reduce cutting depth or feed rate.",
            severity="Critical" if strain_index > 13000 else "High",
        ))
    elif torque > 55:
        recs.append(Recommendation(
            trigger="High Torque",
            issue=f"Torque is high ({torque:.1f} Nm).",
            action="Inspect motor load and check for mechanical binding.",
            severity="Medium",
        ))

    # ---- Heat dissipation ----
    if temp_diff < 8.6 and rotational_speed < 1380:
        recs.append(Recommendation(
            trigger="Poor Heat Dissipation",
            issue=f"Temperature difference is low ({temp_diff:.1f} K) at low speed ({rotational_speed:.0f} rpm).",
            action="Check the cooling system / airflow around the machine; clean heat sinks or fans.",
            severity="High",
        ))
    elif temp_diff < 10:
        recs.append(Recommendation(
            trigger="Marginal Heat Dissipation",
            issue=f"Temperature difference is on the low side ({temp_diff:.1f} K).",
            action="Monitor cooling performance; verify coolant/airflow levels.",
            severity="Medium",
        ))

    # ---- Rotational speed / power ----
    import math
    power = torque * rotational_speed * (2 * math.pi / 60)
    if power < 3500 or power > 9000:
        recs.append(Recommendation(
            trigger="Power Output Out of Range",
            issue=f"Estimated power output ({power:.0f} W) is outside the safe operating band.",
            action="Reduce operating speed and re-check torque/speed calibration.",
            severity="High",
        ))

    if rotational_speed > 2200:
        recs.append(Recommendation(
            trigger="High Rotational Speed",
            issue=f"Rotational speed is high ({rotational_speed:.0f} rpm).",
            action="Reduce operating speed to lower mechanical and thermal stress.",
            severity="Medium",
        ))

    # ---- Multiple concurrent risk factors ----
    high_or_above = [r for r in recs if SEVERITY_ORDER[r.severity] >= SEVERITY_ORDER["High"]]
    if len(high_or_above) >= 2:
        recs.append(Recommendation(
            trigger="Multiple High-Risk Indicators",
            issue=f"{len(high_or_above)} independent high/critical risk factors detected simultaneously.",
            action="Immediate maintenance required - take the machine offline for full inspection.",
            severity="Critical",
        ))

    # ---- No issues found ----
    if not recs:
        recs.append(Recommendation(
            trigger="Nominal Operation",
            issue="All monitored parameters are within normal operating ranges.",
            action="Continue routine scheduled maintenance; no immediate action needed.",
            severity="Low",
        ))

    # ---- Overall urgency ----
    max_severity = max(recs, key=lambda r: SEVERITY_ORDER[r.severity]).severity

    # Blend rule-based severity with the model's predicted probability
    # so a model that's very confident of failure always surfaces urgency,
    # even if it doesn't map cleanly onto one specific rule.
    if failure_probability >= 0.75 and SEVERITY_ORDER[max_severity] < SEVERITY_ORDER["Critical"]:
        max_severity = "Critical"
    elif failure_probability >= 0.5 and SEVERITY_ORDER[max_severity] < SEVERITY_ORDER["High"]:
        max_severity = "High"

    priority_score = int(min(100, failure_probability * 70 + SEVERITY_ORDER[max_severity] * 10))

    recs = sorted(recs, key=lambda r: SEVERITY_ORDER[r.severity], reverse=True)

    return RecommendationReport(
        recommendations=recs,
        urgency=max_severity,
        priority_score=priority_score,
    )
