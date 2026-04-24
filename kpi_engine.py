"""
===========================================================================
MULTI-AGENT OPERATIONS WAR ROOM - KPI ENGINE
===========================================================================

This module calculates Key Performance Indicators (KPIs) and detects
anomalies in operational data using statistical methods.

What it does:
    1. Calculates per-step KPIs (avg cycle time, error rates, etc.)
    2. Calculates monthly trends (how metrics change over time)
    3. Calculates employee performance metrics
    4. Detects anomalies by comparing each month against a baseline
    5. Computes an overall "health score" (0-100) for operations

The Monitor Agent uses this to scan for problems.
The Analyst Agent uses this to investigate root causes.

Author: Leo (AI Engineering Portfolio Project)
===========================================================================
"""

# ============================================================
# IMPORTS
# ============================================================

import numpy as np   # For statistical calculations (percentile, etc.)
import pandas as pd  # For DataFrame operations


# ============================================================
# ANOMALY DATA CLASS
# ============================================================
# This class holds all the details about a detected anomaly.
# It's passed between agents so they all have the same info.
# ============================================================

class Anomaly:
    """
    Represents a single detected operational anomaly.

    Attributes:
        severity       - How bad it is: "CRITICAL", "HIGH", "MEDIUM", "LOW"
        metric         - Which metric is affected: "cycle_time", "error_rate", etc.
        step           - Which process step has the problem
        month          - Which month (1-6) the anomaly appeared
        baseline_value - What the metric normally looks like
        current_value  - What the metric looks like now (the bad value)
        change_pct     - Percentage change from baseline (+47% = 47% worse)
        description    - Human-readable description of the anomaly
    """

    def __init__(self, severity, metric, step, month, baseline_value,
                 current_value, change_pct, description):
        self.severity = severity
        self.metric = metric
        self.step = step
        self.month = month
        self.baseline_value = baseline_value
        self.current_value = current_value
        self.change_pct = change_pct
        self.description = description

    def __repr__(self):
        """How the anomaly prints in the console."""
        return (
            f"[{self.severity}] {self.step} - "
            f"{self.metric}: {self.change_pct:+.1f}% (Month {self.month})"
        )


# ============================================================
# KPI CALCULATION FUNCTIONS
# ============================================================

def calculate_step_kpis(df):
    """
    Calculate KPIs for each process step across the entire dataset.

    Returns a DataFrame with one row per step and columns:
        avg_cycle    - Average cycle time in minutes
        median_cycle - Median cycle time (less affected by outliers)
        p95_cycle    - 95th percentile (worst 5% of cases)
        avg_wait     - Average wait time in minutes
        error_rate   - Proportion of records with errors (0.0 to 1.0)
        rework_rate  - Proportion of records with rework
        total_cases  - Number of unique cases processed
    """
    # groupby("process_step") groups all records by step name
    # .agg() applies different functions to different columns
    step_kpis = df.groupby("process_step").agg(
        avg_cycle=("cycle_time_min", "mean"),
        median_cycle=("cycle_time_min", "median"),
        p95_cycle=("cycle_time_min", lambda x: np.percentile(x, 95)),
        avg_wait=("wait_time_min", "mean"),
        error_rate=("error_count", "mean"),
        rework_rate=("rework_count", "mean"),
        total_cases=("case_id", "nunique"),
    ).round(2)

    return step_kpis


def calculate_monthly_kpis(df):
    """
    Calculate KPIs aggregated by month.
    Used by the Monitor Agent to spot monthly trends.

    Returns a DataFrame with one row per month (1-6).
    """
    monthly = df.groupby("month").agg(
        avg_cycle=("cycle_time_min", "mean"),
        avg_wait=("wait_time_min", "mean"),
        total_time=("total_time_min", "mean"),
        error_rate=("error_count", "mean"),
        rework_rate=("rework_count", "mean"),
        throughput=("case_id", "nunique"),  # How many unique cases
    ).round(2)

    return monthly


def calculate_step_monthly_kpis(df):
    """
    Calculate KPIs for each step in each month.
    This is the most granular view - used by the Analyst Agent
    to pinpoint exactly when and where problems started.
    """
    step_monthly = df.groupby(["month", "process_step"]).agg(
        avg_cycle=("cycle_time_min", "mean"),
        avg_wait=("wait_time_min", "mean"),
        error_rate=("error_count", "mean"),
        rework_rate=("rework_count", "mean"),
        case_count=("case_id", "nunique"),
    ).round(4)

    return step_monthly


def calculate_employee_kpis(df):
    """
    Calculate KPIs per employee per step.
    Used by the Analyst Agent to find underperforming employees.
    """
    emp_kpis = df.groupby(["employee_id", "department", "process_step"]).agg(
        avg_cycle=("cycle_time_min", "mean"),
        avg_wait=("wait_time_min", "mean"),
        error_rate=("error_count", "mean"),
        cases_handled=("case_id", "nunique"),
    ).round(2)

    return emp_kpis


# ============================================================
# HEALTH SCORE CALCULATION
# ============================================================

def calculate_overall_health(df):
    """
    Calculate an overall operational health score from 0 to 100.

    How it works:
        - Compares the LATEST month to the BASELINE (first 2 months)
        - 4 components, each worth 25 points:
            1. Cycle Time Score  (lower is better)
            2. Wait Time Score   (lower is better)
            3. Error Rate Score  (lower is better)
            4. Throughput Score  (higher is better)
        - If current performance matches baseline = 25/25 for that component
        - If worse than baseline, score drops proportionally

    Returns:
        Dict with total score, component scores, and letter grade.
    """

    # ---- Get the latest month's data ----
    latest_month = df["month"].max()
    latest_df = df[df["month"] == latest_month]

    # ---- Get baseline data (first 3 months = "normal") ----
    baseline_df = df[df["month"] <= 3]

    # ---- Component 1: Cycle Time Score (25 pts max) ----
    # If current cycle time is LOWER than baseline = better = higher score
    baseline_cycle = baseline_df["cycle_time_min"].mean()
    current_cycle = latest_df["cycle_time_min"].mean()
    # Ratio > 1 means current is better, < 1 means current is worse
    cycle_ratio = baseline_cycle / max(current_cycle, 0.1)
    cycle_score = min(25, max(0, cycle_ratio * 25))

    # ---- Component 2: Wait Time Score (25 pts max) ----
    baseline_wait = baseline_df["wait_time_min"].mean()
    current_wait = latest_df["wait_time_min"].mean()
    wait_ratio = baseline_wait / max(current_wait, 0.1)
    wait_score = min(25, max(0, wait_ratio * 25))

    # ---- Component 3: Error Rate Score (25 pts max) ----
    baseline_error = baseline_df["error_count"].mean()
    current_error = latest_df["error_count"].mean()
    if current_error > 0:
        error_ratio = baseline_error / current_error
    else:
        error_ratio = 1.0  # No errors = perfect score
    error_score = min(25, max(0, error_ratio * 25))

    # ---- Component 4: Throughput Score (25 pts max) ----
    # Higher throughput is better
    baseline_throughput = baseline_df["case_id"].nunique() / 2  # Per month avg
    current_throughput = latest_df["case_id"].nunique()
    throughput_ratio = current_throughput / max(baseline_throughput, 1)
    throughput_score = min(25, max(0, throughput_ratio * 25))

    # ---- Total score ----
    total = round(cycle_score + wait_score + error_score + throughput_score)

    # ---- Letter grade ----
    if total >= 90:
        grade = "A - Excellent"
    elif total >= 75:
        grade = "B - Good"
    elif total >= 60:
        grade = "C - Needs Attention"
    elif total >= 45:
        grade = "D - Concerning"
    else:
        grade = "F - Critical"

    return {
        "total": total,
        "cycle_score": round(cycle_score, 1),
        "wait_score": round(wait_score, 1),
        "error_score": round(error_score, 1),
        "throughput_score": round(throughput_score, 1),
        "grade": grade,
    }


# ============================================================
# ANOMALY DETECTION
# ============================================================

def detect_anomalies(df, baseline_months=(1, 2, 3)):
    """
    Detect anomalies by comparing each month's metrics against
    the baseline period.

    How it works:
        1. Calculate average metrics for each step during baseline months
        2. For each subsequent month, calculate the same metrics
        3. If a metric increased by more than a threshold, flag it
        4. Assign severity based on how much it changed

    Thresholds:
        - Cycle time: +30% = anomaly
        - Wait time:  +30% = anomaly
        - Error rate:  +80% = anomaly (higher threshold because small rates
          are naturally noisy with random variation)
        - Rework rate: +80% = anomaly

    Args:
        df:              Full operational DataFrame
        baseline_months: Which months to treat as "normal" (default: Jan-Mar)

    Returns:
        List of Anomaly objects, sorted by severity (worst first)
    """
    anomalies = []

    # ---- Calculate baseline metrics per step ----
    # These represent "normal" performance that we compare against
    baseline_df = df[df["month"].isin(baseline_months)]

    baseline_step = baseline_df.groupby("process_step").agg(
        base_cycle_mean=("cycle_time_min", "mean"),
        base_cycle_std=("cycle_time_min", "std"),
        base_wait_mean=("wait_time_min", "mean"),
        base_wait_std=("wait_time_min", "std"),
        base_error_rate=("error_count", "mean"),
        base_rework_rate=("rework_count", "mean"),
    )

    # ---- Check each month after the baseline period ----
    first_check_month = max(baseline_months) + 1
    last_month = df["month"].max()

    for month in range(first_check_month, last_month + 1):

        # Get this month's data
        month_df = df[df["month"] == month]

        # Calculate this month's metrics per step
        month_step = month_df.groupby("process_step").agg(
            curr_cycle=("cycle_time_min", "mean"),
            curr_wait=("wait_time_min", "mean"),
            curr_error=("error_count", "mean"),
            curr_rework=("rework_count", "mean"),
        )

        # ---- Compare each step against baseline ----
        for step in month_step.index:
            if step not in baseline_step.index:
                continue  # Skip if step didn't exist in baseline

            base = baseline_step.loc[step]
            curr = month_step.loc[step]

            # -- Check cycle time --
            if base["base_cycle_std"] > 0:
                cycle_change = (
                    (curr["curr_cycle"] - base["base_cycle_mean"])
                    / base["base_cycle_mean"]
                ) * 100

                # Flag if cycle time increased more than 30%
                if cycle_change > 30:
                    if cycle_change > 50:
                        severity = "CRITICAL"
                    elif cycle_change > 40:
                        severity = "HIGH"
                    else:
                        severity = "MEDIUM"

                    anomalies.append(Anomaly(
                        severity=severity,
                        metric="cycle_time",
                        step=step,
                        month=month,
                        baseline_value=round(base["base_cycle_mean"], 1),
                        current_value=round(curr["curr_cycle"], 1),
                        change_pct=round(cycle_change, 1),
                        description=(
                            f"{step} cycle time increased "
                            f"{cycle_change:.0f}% above baseline"
                        ),
                    ))

            # -- Check wait time --
            if base["base_wait_std"] > 0:
                # Use max(0.1) to avoid division by zero
                wait_change = (
                    (curr["curr_wait"] - base["base_wait_mean"])
                    / max(base["base_wait_mean"], 0.1)
                ) * 100

                # Flag if wait time increased more than 30%
                if wait_change > 30:
                    if wait_change > 60:
                        severity = "CRITICAL"
                    elif wait_change > 40:
                        severity = "HIGH"
                    else:
                        severity = "MEDIUM"

                    anomalies.append(Anomaly(
                        severity=severity,
                        metric="wait_time",
                        step=step,
                        month=month,
                        baseline_value=round(base["base_wait_mean"], 1),
                        current_value=round(curr["curr_wait"], 1),
                        change_pct=round(wait_change, 1),
                        description=(
                            f"{step} wait time increased "
                            f"{wait_change:.0f}% above baseline"
                        ),
                    ))

            # -- Check error rate --
            if base["base_error_rate"] > 0:
                error_change = (
                    (curr["curr_error"] - base["base_error_rate"])
                    / base["base_error_rate"]
                ) * 100

                # Flag if error rate increased more than 80%
                # (higher threshold because small rates are noisy)
                if error_change > 80:
                    if error_change > 150:
                        severity = "CRITICAL"
                    elif error_change > 100:
                        severity = "HIGH"
                    else:
                        severity = "MEDIUM"

                    anomalies.append(Anomaly(
                        severity=severity,
                        metric="error_rate",
                        step=step,
                        month=month,
                        baseline_value=round(base["base_error_rate"] * 100, 1),
                        current_value=round(curr["curr_error"] * 100, 1),
                        change_pct=round(error_change, 1),
                        description=(
                            f"{step} error rate increased "
                            f"{error_change:.0f}% above baseline"
                        ),
                    ))

            # -- Check rework rate --
            if base["base_rework_rate"] > 0:
                rework_change = (
                    (curr["curr_rework"] - base["base_rework_rate"])
                    / base["base_rework_rate"]
                ) * 100

                # Flag if rework rate increased more than 80%
                if rework_change > 80:
                    if rework_change > 100:
                        severity = "HIGH"
                    else:
                        severity = "MEDIUM"

                    anomalies.append(Anomaly(
                        severity=severity,
                        metric="rework_rate",
                        step=step,
                        month=month,
                        baseline_value=round(base["base_rework_rate"] * 100, 1),
                        current_value=round(curr["curr_rework"] * 100, 1),
                        change_pct=round(rework_change, 1),
                        description=(
                            f"{step} rework rate increased "
                            f"{rework_change:.0f}% above baseline"
                        ),
                    ))

    # ---- Sort anomalies: most severe first, then by month ----
    severity_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    anomalies.sort(key=lambda a: (severity_order.get(a.severity, 4), a.month))

    return anomalies


# ============================================================
# ANOMALY DETAIL RETRIEVAL
# ============================================================

def get_anomaly_details(df, anomaly):
    """
    Get detailed breakdown data for a specific anomaly.
    The Analyst Agent calls this to do a deep-dive investigation.

    Returns a dict with:
        - Employee performance breakdown (who's fast/slow)
        - Day-of-week patterns (when is it worst)
        - Priority breakdown (does priority affect it)
        - Complexity correlation (does complexity make it worse)
        - List of new employees (potential training issue)
    """

    # ---- Filter data for the anomaly's month and step ----
    month_df = df[
        (df["month"] == anomaly.month) &
        (df["process_step"] == anomaly.step)
    ]

    # ---- Get baseline data for comparison ----
    baseline_df = df[
        (df["month"] <= 2) &
        (df["process_step"] == anomaly.step)
    ]

    # ---- Employee performance breakdown ----
    # Group by employee and calculate their average metrics
    emp_stats = month_df.groupby("employee_id").agg(
        avg_cycle=("cycle_time_min", "mean"),
        avg_wait=("wait_time_min", "mean"),
        error_rate=("error_count", "mean"),
        cases=("case_id", "nunique"),
    ).round(2)

    # Baseline employee stats for comparison
    base_emp_stats = baseline_df.groupby("employee_id").agg(
        avg_cycle=("cycle_time_min", "mean"),
    ).round(2)

    # ---- Day of week breakdown ----
    # Shows if certain days are worse (e.g., Monday backlog)
    dow_stats = month_df.groupby("day_of_week").agg(
        avg_cycle=("cycle_time_min", "mean"),
    ).round(2)

    # ---- Priority breakdown ----
    # Shows if high-priority orders are affected more
    priority_stats = month_df.groupby("priority").agg(
        avg_cycle=("cycle_time_min", "mean"),
        error_rate=("error_count", "mean"),
    ).round(2)

    # ---- Complexity correlation ----
    # How strongly does order complexity correlate with cycle time?
    # Value close to 1.0 = strong positive correlation
    # Value close to 0.0 = no correlation
    complexity_corr = month_df["complexity"].corr(month_df["cycle_time_min"])
    if np.isnan(complexity_corr):
        complexity_corr = 0

    # ---- Identify new employees ----
    # Any employee with "NEW" in their ID is a recent hire
    new_emps = [e for e in emp_stats.index if "NEW" in e]

    # ---- Find best and worst performers ----
    worst_emp = emp_stats["avg_cycle"].idxmax() if len(emp_stats) > 0 else None
    best_emp = emp_stats["avg_cycle"].idxmin() if len(emp_stats) > 0 else None

    return {
        "anomaly": anomaly,
        "month_records": len(month_df),
        "baseline_records": len(baseline_df),
        "employee_stats": emp_stats,
        "baseline_employee_stats": base_emp_stats,
        "day_of_week_stats": dow_stats,
        "priority_stats": priority_stats,
        "complexity_correlation": round(complexity_corr, 3),
        "new_employees": new_emps,
        "worst_employee": worst_emp,
        "best_employee": best_emp,
    }
