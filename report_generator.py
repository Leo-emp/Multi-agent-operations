"""
===========================================================================
MULTI-AGENT OPERATIONS WAR ROOM - REPORT GENERATOR
===========================================================================

Generates two types of output from the war room session:

    1. CHARTS (PNG files in charts/ folder)
       - Monthly cycle time trends per step (line chart)
       - Anomaly severity overview (horizontal bar chart)
       - Department performance heatmap (color-coded grid)
       - Health score breakdown (bar chart with score labels)

    2. PDF REPORT (in reports/ folder)
       - Cover page with session overview
       - Executive summary with health score chart
       - Anomaly details and root causes
       - Recommendations and action plan
       - Operational trend charts
       - Full agent conversation log (the "meeting transcript")

Author: Leo (AI Engineering Portfolio Project)
===========================================================================
"""

# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path      # For creating directories
from datetime import datetime # For timestamps on the report

# ---- Matplotlib setup ----
# We use "Agg" backend because we're saving to files, not
# displaying on screen. This avoids errors on servers/CI.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches  # For custom legend patches

import seaborn as sns   # For beautiful statistical plots
import numpy as np      # For numerical operations
import pandas as pd     # For data manipulation
from fpdf import FPDF   # For generating PDF documents


# ============================================================
# CHART GENERATION FUNCTIONS
# ============================================================
# Each function creates one chart and saves it as a PNG file.
# The PDF report then embeds these PNG images.
# ============================================================

def generate_charts(df, results):
    """
    Generate all analysis charts and save as PNG files.

    Args:
        df:      Full operational DataFrame
        results: Dict from the war room session (health, analyses, etc.)

    Returns:
        Dict mapping chart names to file paths
        Example: {"monthly_trend": "charts/1_monthly_trend.png", ...}
    """

    # Create charts directory if it doesn't exist
    Path("charts").mkdir(exist_ok=True)

    # Dict to store paths to generated charts
    chart_paths = {}

    # Set a clean visual style for all charts
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({"font.size": 10})

    # ---- Generate each chart ----
    chart_paths["monthly_trend"] = _chart_monthly_trend(df)
    chart_paths["anomaly_overview"] = _chart_anomaly_overview(results)
    chart_paths["dept_heatmap"] = _chart_department_heatmap(df)
    chart_paths["health_score"] = _chart_health_score(results)

    return chart_paths


def _chart_monthly_trend(df):
    """
    Chart 1: Monthly Cycle Time Trends by Process Step.

    This is a LINE CHART showing how each step's average cycle time
    changes month-to-month. Anomaly months are highlighted with
    colored background shading.

    This chart helps visualize WHEN things started going wrong.
    """

    # Create figure and axis (10 inches wide, 6 inches tall)
    fig, ax = plt.subplots(figsize=(10, 6))

    # Calculate average cycle time per month per step
    monthly = (
        df.groupby(["month", "process_step"])["cycle_time_min"]
        .mean()
        .reset_index()
    )

    # Plot a line for each process step
    for step in df["process_step"].unique():
        step_data = monthly[monthly["process_step"] == step]
        ax.plot(
            step_data["month"],
            step_data["cycle_time_min"],
            marker="o",       # Dot on each data point
            label=step,       # For the legend
            linewidth=2,
        )

    # ---- Highlight anomaly months with colored shading ----
    # These red/orange/yellow bands make it easy to see where
    # the anomalies occurred
    ax.axvspan(3.5, 4.5, alpha=0.1, color="red")
    ax.axvspan(4.5, 5.5, alpha=0.1, color="orange")
    ax.axvspan(5.5, 6.5, alpha=0.1, color="yellow")

    # ---- Labels and formatting ----
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg Cycle Time (min)")
    ax.set_title("Monthly Cycle Time Trends by Process Step")
    ax.set_xticks(range(1, 7))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun"])
    # Put legend outside the chart so it doesn't overlap data
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

    # Save to file
    plt.tight_layout()
    path = "charts/1_monthly_trend.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)  # Close to free memory
    return path


def _chart_anomaly_overview(results):
    """
    Chart 2: Anomaly Severity Overview.

    This is a HORIZONTAL BAR CHART showing each detected anomaly
    and how much it deviated from baseline. Bars are color-coded
    by severity (red = critical, orange = high, yellow = medium).

    This chart gives a quick visual of the most severe problems.
    """

    fig, ax = plt.subplots(figsize=(10, 5))

    # Get the list of analyses from the war room session
    analyses = results.get("analyses", [])

    # Handle case where no anomalies were found
    if not analyses:
        ax.text(
            0.5, 0.5, "No anomalies detected",
            ha="center", va="center", fontsize=14
        )
        path = "charts/2_anomaly_overview.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    # ---- Prepare data for the chart ----
    labels = []   # Y-axis labels (step name + month)
    changes = []  # Bar lengths (% change from baseline)
    colors = []   # Bar colors based on severity

    # Color mapping for severity levels
    severity_colors = {
        "CRITICAL": "#e74c3c",  # Red
        "HIGH": "#e67e22",      # Orange
        "MEDIUM": "#f39c12",    # Yellow
        "LOW": "#27ae60",       # Green
    }

    for analysis in analyses:
        a = analysis["anomaly"]
        months_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
        month_name = (
            months_names[a.month - 1]
            if a.month <= len(months_names)
            else f"M{a.month}"
        )
        # Label format: "Warehouse Picking\n(Apr)"
        labels.append(f"{a.step}\n({month_name})")
        changes.append(abs(a.change_pct))
        colors.append(severity_colors.get(a.severity, "#95a5a6"))

    # ---- Draw horizontal bars ----
    ax.barh(range(len(labels)), changes, color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Change from Baseline (%)")
    ax.set_title("Detected Anomalies - Severity Overview")

    # Add a severity legend
    patches = [
        mpatches.Patch(color=c, label=s)
        for s, c in severity_colors.items()
    ]
    ax.legend(handles=patches, loc="lower right")

    # Save to file
    plt.tight_layout()
    path = "charts/2_anomaly_overview.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_department_heatmap(df):
    """
    Chart 3: Department Performance Heatmap.

    This is a COLOR-CODED GRID showing average cycle time for
    each department in each month. Darker/redder colors mean
    slower performance.

    This chart helps identify which departments are affected
    and when the problems started.
    """

    fig, ax = plt.subplots(figsize=(10, 6))

    # Create a pivot table: rows = departments, columns = months
    # Values = average cycle time
    pivot = df.pivot_table(
        values="cycle_time_min",
        index="department",
        columns="month",
        aggfunc="mean",
    )

    # Rename column numbers to month names
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    pivot.columns = month_labels[:len(pivot.columns)]

    # Draw the heatmap using seaborn
    sns.heatmap(
        pivot,
        annot=True,         # Show numbers in each cell
        fmt=".1f",          # One decimal place
        cmap="YlOrRd",      # Yellow-Orange-Red color scale
        ax=ax,
        linewidths=0.5,     # Thin lines between cells
        cbar_kws={"label": "Avg Cycle Time (min)"},
    )

    ax.set_title("Department Performance Heatmap (Avg Cycle Time)")
    ax.set_ylabel("Department")
    ax.set_xlabel("Month")

    # Save to file
    plt.tight_layout()
    path = "charts/3_department_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_health_score(results):
    """
    Chart 4: Operational Health Score Breakdown.

    This is a BAR CHART showing the 4 components of the health
    score, each out of 25 points:
        - Cycle Time Score
        - Wait Time Score
        - Error Rate Score
        - Throughput Score

    The filled portion shows the actual score, and the faded
    portion shows how much room for improvement there is.
    """

    fig, ax = plt.subplots(figsize=(8, 6))

    # Get health data from results
    health = results.get("health", {})

    # Handle missing health data
    if not health:
        ax.text(0.5, 0.5, "No health data", ha="center", va="center")
        path = "charts/4_health_score.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    # ---- Data for the chart ----
    categories = ["Cycle Time", "Wait Time", "Error Rate", "Throughput"]
    scores = [
        health.get("cycle_score", 0),
        health.get("wait_score", 0),
        health.get("error_score", 0),
        health.get("throughput_score", 0),
    ]
    max_score = 25  # Each component is out of 25

    # Colors for each category
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]

    # ---- Draw the bars ----
    x = range(len(categories))

    # Solid bars = actual score
    bars = ax.bar(x, scores, color=colors, alpha=0.8)

    # Faded bars on top = remaining capacity (up to 25)
    remaining = [max_score - s for s in scores]
    ax.bar(x, remaining, bottom=scores, color=colors, alpha=0.2)

    # ---- Labels and formatting ----
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Score (out of 25)")
    ax.set_ylim(0, 30)  # A bit of headroom for labels

    total = health.get("total", 0)
    grade = health.get("grade", "N/A")
    ax.set_title(f"Operational Health Score: {total}/100 ({grade})")

    # Add score labels on top of each bar
    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,  # Center horizontally
            bar.get_height() + 0.5,               # Just above bar
            f"{score:.0f}/25",
            ha="center",
            fontweight="bold",
        )

    # Save to file
    plt.tight_layout()
    path = "charts/4_health_score.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================
# PDF REPORT CLASS
# ============================================================
# Custom PDF class that extends FPDF with our styling methods.
# This keeps the report generation code clean and readable.
# ============================================================

class WarRoomPDF(FPDF):
    """
    Custom PDF class with war room styling.

    Adds convenience methods for:
        - Consistent headers and footers on every page
        - Section titles (large, dark blue)
        - Sub-titles (medium, lighter blue)
        - Body text (normal, gray)
        - Severity badges (colored labels)
    """

    def header(self):
        """Runs automatically at the top of every page."""
        # Small header text
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "Multi-Agent Operations War Room Report", align="C")
        self.ln(5)
        # Blue underline
        self.set_draw_color(52, 152, 219)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(5)

    def footer(self):
        """Runs automatically at the bottom of every page."""
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, title):
        """Large section heading (e.g., 'Executive Summary')."""
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(44, 62, 80)  # Dark blue
        self.cell(0, 10, title)
        self.ln(8)

    def sub_title(self, title):
        """Medium sub-heading (e.g., 'Anomaly 1: Warehouse Picking')."""
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(52, 73, 94)  # Slightly lighter blue
        self.cell(0, 8, title)
        self.ln(6)

    def body_text(self, text):
        """Normal paragraph text."""
        self.set_font("Helvetica", "", 10)
        self.set_text_color(60, 60, 60)
        # multi_cell automatically wraps text to fit the page width
        self.multi_cell(0, 5, text)
        self.ln(2)

    def severity_badge(self, severity):
        """
        Colored severity label (e.g., red "CRITICAL" badge).
        Used next to anomaly descriptions.
        """
        # Color mapping
        badge_colors = {
            "CRITICAL": (231, 76, 60),   # Red
            "HIGH": (230, 126, 34),      # Orange
            "MEDIUM": (243, 156, 18),    # Yellow
            "LOW": (39, 174, 96),        # Green
        }
        r, g, b = badge_colors.get(severity, (149, 165, 166))

        # Draw colored rectangle with white text
        self.set_fill_color(r, g, b)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 8)
        w = self.get_string_width(severity) + 6
        self.cell(w, 5, severity, fill=True)

        # Reset text color for subsequent text
        self.set_text_color(60, 60, 60)


# ============================================================
# PDF REPORT GENERATION
# ============================================================

def generate_report(df, results, log, meta, chart_paths, output_path):
    """
    Generate the full PDF war room report.

    The report has 6 sections:
        1. Cover page (title, scenario, health score)
        2. Executive summary (overview + health chart)
        3. Anomalies & root causes (detailed findings)
        4. Recommendations (action plan with costs)
        5. Operational trends (charts)
        6. Agent conversation log (full transcript)

    Args:
        df:          Full operational DataFrame
        results:     War room session results dict
        log:         WarRoomLog with all agent messages
        meta:        Scenario metadata dict
        chart_paths: Dict of chart file paths
        output_path: Where to save the PDF
    """

    # Create reports directory if needed
    Path(output_path).parent.mkdir(exist_ok=True)

    # Initialize the PDF
    pdf = WarRoomPDF()
    pdf.alias_nb_pages()  # Enables "Page X of Y" in footer

    # ===========================================================
    # PAGE 1: COVER PAGE
    # ===========================================================
    pdf.add_page()
    pdf.ln(40)  # Big top margin for visual impact

    # Main title
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_text_color(44, 62, 80)
    pdf.cell(0, 15, "Operations War Room", align="C")
    pdf.ln(12)

    # Subtitle
    pdf.set_font("Helvetica", "", 16)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 10, "Multi-Agent Analysis Report", align="C")
    pdf.ln(20)

    # Session details
    pdf.set_font("Helvetica", "", 11)
    description = meta.get("description", "N/A")
    pdf.cell(0, 8, f"Scenario: {description}", align="C")
    pdf.ln(6)
    pdf.cell(
        0, 8,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        align="C"
    )
    pdf.ln(6)

    # Health score on cover
    health = results.get("health", {})
    total = health.get("total", "N/A")
    grade = health.get("grade", "N/A")
    pdf.cell(0, 8, f"Health Score: {total}/100 ({grade})", align="C")
    pdf.ln(6)

    num_analyses = len(results.get("analyses", []))
    pdf.cell(0, 8, f"Anomalies Found: {num_analyses}", align="C")

    # ===========================================================
    # PAGE 2: EXECUTIVE SUMMARY
    # ===========================================================
    pdf.add_page()
    pdf.section_title("Executive Summary")

    # Overview paragraph
    num_records = len(df)
    num_months = df["month"].nunique()
    pdf.body_text(
        f"This report summarizes the findings from a multi-agent "
        f"war room session analyzing {num_records:,} operational records "
        f"spanning {num_months} months of operations."
    )

    pdf.body_text(
        f"The system detected {num_analyses} significant anomalies "
        f"requiring attention. The overall operational health score is "
        f"{total}/100 ({grade})."
    )

    # Embed health score chart
    if "health_score" in chart_paths:
        pdf.image(chart_paths["health_score"], x=15, w=180)
        pdf.ln(5)

    # ===========================================================
    # PAGE 3: ANOMALIES & ROOT CAUSES
    # ===========================================================
    pdf.add_page()
    pdf.section_title("Anomalies Detected & Root Causes")

    months_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for i, analysis in enumerate(results.get("analyses", []), 1):
        anomaly = analysis["anomaly"]
        root_cause = analysis["root_cause"]

        month_name = (
            months_names[anomaly.month - 1]
            if anomaly.month <= len(months_names)
            else f"M{anomaly.month}"
        )

        # Anomaly title with severity badge
        pdf.sub_title(f"Anomaly {i}: {anomaly.step} ({month_name})")
        pdf.severity_badge(anomaly.severity)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(
            0, 5,
            f"  {anomaly.metric}: {anomaly.change_pct:+.1f}% from baseline"
        )
        pdf.ln(8)

        # Root cause details
        pdf.body_text(f"Root Cause: {root_cause['cause']}")
        pdf.body_text(root_cause["explanation"])
        pdf.body_text(f"Confidence: {root_cause['confidence']}")
        pdf.ln(3)

    # Embed anomaly overview chart
    if "anomaly_overview" in chart_paths:
        # Check if we need a new page (chart needs space)
        if pdf.get_y() > 160:
            pdf.add_page()
        pdf.image(chart_paths["anomaly_overview"], x=15, w=180)
        pdf.ln(5)

    # ===========================================================
    # PAGE 4: RECOMMENDATIONS & ACTION PLAN
    # ===========================================================
    pdf.add_page()
    pdf.section_title("Recommendations & Action Plan")

    for i, strategy in enumerate(results.get("recommendations", []), 1):
        anomaly = strategy["anomaly"]
        root_cause = strategy["root_cause"]

        pdf.sub_title(f"For: {anomaly.step} - {root_cause['cause']}")

        # List each recommendation
        for rec in strategy["recommendations"]:
            # Action title in bold
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 6, f"[{rec['timeframe']}] {rec['action']}")
            pdf.ln(5)

            # Details in lighter gray
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(100, 100, 100)
            pdf.cell(
                0, 5,
                f"    Cost: {rec['cost']}  |  "
                f"Impact: {rec['impact']}  |  "
                f"Priority: {rec['priority']}"
            )
            pdf.set_text_color(60, 60, 60)
            pdf.ln(6)

        pdf.ln(5)

    # ===========================================================
    # PAGE 5: OPERATIONAL TREND CHARTS
    # ===========================================================
    pdf.add_page()
    pdf.section_title("Operational Trends")

    # Monthly trend chart
    if "monthly_trend" in chart_paths:
        pdf.sub_title("Monthly Cycle Time Trends")
        pdf.image(chart_paths["monthly_trend"], x=10, w=190)
        pdf.ln(5)

    # Department heatmap
    if "dept_heatmap" in chart_paths:
        # Start on new page if not enough space
        if pdf.get_y() > 140:
            pdf.add_page()
        pdf.sub_title("Department Performance Heatmap")
        pdf.image(chart_paths["dept_heatmap"], x=10, w=190)

    # ===========================================================
    # PAGE 6: AGENT CONVERSATION LOG
    # ===========================================================
    pdf.add_page()
    pdf.section_title("War Room Session Log")
    pdf.body_text(
        "Complete transcript of the multi-agent collaboration:"
    )
    pdf.ln(3)

    # Print each message from the war room log
    for msg in log.messages:
        # Agent name in blue
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(52, 152, 219)
        pdf.cell(30, 5, f"[{msg['agent']}]")

        # Message content in gray
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(60, 60, 60)

        # Truncate very long messages to keep PDF readable
        content = msg["content"]
        if len(content) > 500:
            content = content[:497] + "..."

        # Replace any characters that fpdf2 can't encode
        # (safety measure for Windows compatibility)
        safe_content = (
            content
            .replace("—", "-")   # em-dash
            .replace("–", "-")   # en-dash
            .replace("‘", "'")   # left single quote
            .replace("’", "'")   # right single quote
            .replace("“", '"')   # left double quote
            .replace("”", '"')   # right double quote
        )

        pdf.multi_cell(0, 4, safe_content)
        pdf.ln(2)

        # Add new page if we're running out of space
        if pdf.get_y() > 270:
            pdf.add_page()

    # ===========================================================
    # SAVE THE PDF
    # ===========================================================
    pdf.output(output_path)
