"""
===========================================================================
MULTI-AGENT OPERATIONS WAR ROOM - AGENT DEFINITIONS
===========================================================================

This is the CORE of the project. It defines the four AI agents that
collaborate in the war room to detect, diagnose, and solve problems.

THE FOUR AGENTS:

    1. COORDINATOR AGENT (the boss)
       - Orchestrates the entire session
       - Decides who investigates what and when
       - Synthesizes the final executive summary

    2. MONITOR AGENT (the watchdog)
       - Scans all KPIs and detects anomalies
       - Reports on overall operational health
       - Prioritizes alerts by severity

    3. ANALYST AGENT (the detective)
       - Deep-dives into each anomaly
       - Examines employee, time, and complexity patterns
       - Determines the ROOT CAUSE of each problem

    4. STRATEGIST AGENT (the advisor)
       - Takes root cause analysis as input
       - Proposes actionable solutions (immediate/short/long-term)
       - Estimates cost and expected impact for each

TWO OPERATING MODES:
    - RULE-BASED (default): Agents use programmatic logic and pandas
    - AI-POWERED (--with-ai): Agents also use Google Gemini LLM for
      natural language insights on top of the data analysis

Author: Leo (AI Engineering Portfolio Project)
===========================================================================
"""

# ============================================================
# IMPORTS
# ============================================================

import os            # For reading environment variables (API key)
from datetime import datetime  # For timestamps in the log

import numpy as np   # For numerical operations
import pandas as pd  # For data manipulation

# ---- Try to import Google Gemini (optional) ----
# If the user doesn't have google-genai installed or no API key,
# the system falls back to rule-based mode automatically
try:
    from google import genai
    from google.genai import types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# ---- Import our KPI engine ----
# These functions do the actual data analysis
from kpi_engine import (
    calculate_step_kpis,
    calculate_monthly_kpis,
    calculate_step_monthly_kpis,
    calculate_employee_kpis,
    calculate_overall_health,
    detect_anomalies,
    get_anomaly_details,
)


# ============================================================
# WAR ROOM MESSAGE LOG
# ============================================================
# This is the "meeting transcript" - it records every message
# that agents send during the war room session. The PDF report
# includes this log so you can see the full collaboration.
# ============================================================

class WarRoomLog:
    """
    Records all agent communications during a war room session.

    Every time an agent "speaks", it gets logged here with:
        - timestamp  (when the message was sent)
        - agent      (which agent spoke: COORDINATOR, MONITOR, etc.)
        - type       (message type: "report", "directive", "analysis")
        - content    (the actual message text)
    """

    def __init__(self):
        # List of message dicts
        self.messages = []
        # When the session started
        self.start_time = datetime.now()

    def add(self, agent_name, content, msg_type="report"):
        """Add a message to the log without printing."""
        self.messages.append({
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "agent": agent_name,
            "type": msg_type,
            "content": content,
        })

    def print_message(self, agent_name, content, msg_type="report"):
        """Print a message in war room format AND log it."""
        # Log it first
        self.add(agent_name, content, msg_type)

        # Print with nice formatting
        # First line gets the agent name prefix
        # Subsequent lines get indented to align
        lines = content.split("\n")
        for i, line in enumerate(lines):
            if i == 0:
                print(f"[{agent_name}] {line}")
            else:
                # Indent continuation lines to align with first line
                prefix = " " * (len(agent_name) + 3)
                print(f"{prefix}{line}")

    def separator(self):
        """Print a visual separator between agent turns."""
        print()
        print("-" * 60)
        print()


# ============================================================
# BASE AGENT CLASS
# ============================================================
# All four agents inherit from this class. It provides:
#   - LLM access (Google Gemini) for AI-powered mode
#   - Conversation history tracking
#   - A say() method to speak in the war room
# ============================================================

class BaseAgent:
    """
    Base class that all war room agents inherit from.

    Provides:
        - think(): Call the LLM (Gemini) or return None in rule-based mode
        - say():   Speak in the war room (prints + logs the message)
    """

    def __init__(self, name, role, system_prompt, log, use_ai=False):
        """
        Args:
            name:          Agent's display name (e.g., "MONITOR")
            role:          Short description of the agent's purpose
            system_prompt: Instructions for the LLM (used in AI mode)
            log:           Shared WarRoomLog instance
            use_ai:        Whether to use Gemini AI (True/False)
        """
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.log = log  # All agents share the same log
        self.use_ai = use_ai and GEMINI_AVAILABLE

        # Conversation history for multi-turn AI interactions
        self.conversation_history = []

        # ---- Initialize Gemini client if AI mode is enabled ----
        if self.use_ai:
            api_key = os.environ.get("GEMINI_API_KEY", "")
            if api_key:
                # Create Gemini client with the user's API key
                self.client = genai.Client(api_key=api_key)
                # Use the free Flash model (fast and capable)
                self.model = "gemini-2.0-flash"
            else:
                # No API key found - fall back to rule-based mode
                self.use_ai = False

    def think(self, prompt, data_context=""):
        """
        Generate a response using the Gemini LLM.

        In AI mode:
            - Sends the prompt + data context to Gemini
            - Returns the AI's response as a string

        In rule-based mode:
            - Returns None (the calling method handles logic itself)

        Args:
            prompt:       What to ask the AI
            data_context: Optional data to include (e.g., KPI tables)

        Returns:
            String response from AI, or None if rule-based mode
        """
        # If not using AI, return None so the caller uses rule-based logic
        if not self.use_ai:
            return None

        try:
            # Build the full prompt with data if provided
            full_prompt = prompt
            if data_context:
                full_prompt += f"\n\nDATA:\n{data_context}"

            # Add the user message to conversation history
            self.conversation_history.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=full_prompt)]
                )
            )

            # Call Gemini API
            response = self.client.models.generate_content(
                model=self.model,
                contents=self.conversation_history,
                config=types.GenerateContentConfig(
                    system_instruction=self.system_prompt,
                    temperature=0.3,       # Low temp = more focused/factual
                    max_output_tokens=1000, # Keep responses concise
                ),
            )

            # Extract the text response
            result = response.text

            # Add AI's response to history (for multi-turn context)
            self.conversation_history.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=result)]
                )
            )

            return result

        except Exception:
            # If API call fails, return None (fall back to rule-based)
            return None

    def say(self, content, msg_type="report"):
        """
        Speak in the war room.
        This prints the message to the console AND logs it
        for the PDF report.
        """
        self.log.print_message(self.name, content, msg_type)


# ============================================================
# MONITOR AGENT
# ============================================================
# The Monitor Agent is like a security camera watching all the
# operational metrics. It scans the data, calculates a health
# score, and raises alerts when things look abnormal.
# ============================================================

class MonitorAgent(BaseAgent):
    """
    Scans operational KPIs and detects anomalies.

    What it does:
        1. Calculates overall health score (0-100)
        2. Runs anomaly detection against baseline
        3. Reports findings with severity levels
        4. (AI mode) Adds natural language interpretation
    """

    def __init__(self, log, use_ai=False):
        super().__init__(
            name="MONITOR",
            role="KPI Monitoring & Anomaly Detection",
            system_prompt=(
                "You are the Monitor Agent in an Operations War Room. "
                "Your job is to scan operational KPIs, identify anomalies, "
                "and report them clearly. Be precise with numbers. "
                "Use business language. Prioritize by severity. "
                "Format your response with bullet points."
            ),
            log=log,
            use_ai=use_ai,
        )

    def scan_operations(self, df):
        """
        Scan all operational data and produce a health report.

        This is the first step in every war room session.
        The Coordinator calls this to get the initial assessment.

        Args:
            df: Full operational DataFrame

        Returns:
            Dict with health score, KPIs, and detected anomalies
        """

        # ---- Calculate all KPIs ----
        health = calculate_overall_health(df)
        step_kpis = calculate_step_kpis(df)
        monthly_kpis = calculate_monthly_kpis(df)
        anomalies = detect_anomalies(df)

        # ---- Build the report message ----
        grade = health["grade"]
        score = health["total"]

        report_lines = [
            # Data overview
            (f"Scanning operational data: {len(df):,} records, "
             f"{df['case_id'].nunique():,} cases, "
             f"{df['month'].nunique()} months"),
            "",
            # Health score breakdown
            f"OVERALL HEALTH SCORE: {score}/100 ({grade})",
            f"  Cycle Time:  {health['cycle_score']}/25",
            f"  Wait Time:   {health['wait_score']}/25",
            f"  Error Rate:  {health['error_score']}/25",
            f"  Throughput:  {health['throughput_score']}/25",
        ]

        # ---- List detected anomalies ----
        if anomalies:
            months_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

            report_lines.append("")
            report_lines.append(f"ANOMALIES DETECTED: {len(anomalies)}")

            for a in anomalies:
                # Convert month number to name (4 -> "Apr")
                month_name = (
                    months_names[a.month - 1]
                    if a.month <= len(months_names)
                    else f"M{a.month}"
                )
                report_lines.append(
                    f"  [{a.severity}] {a.step} - "
                    f"{a.metric} {a.change_pct:+.0f}% ({month_name})"
                )

            report_lines.append("")
            report_lines.append(
                "Recommending immediate investigation of all anomalies."
            )
        else:
            report_lines.append("")
            report_lines.append(
                "No significant anomalies detected. Operations running normally."
            )

        # ---- AI Enhancement ----
        # In AI mode, ask Gemini for a natural language interpretation
        if self.use_ai:
            data_summary = (
                f"Health: {score}/100. Anomalies: {len(anomalies)}.\n"
                f"Step KPIs:\n{step_kpis.to_string()}"
            )
            ai_insight = self.think(
                "Summarize the operational health in 2-3 sentences. "
                "What should the team focus on first?",
                data_context=data_summary,
            )
            if ai_insight:
                report_lines.append("")
                report_lines.append(
                    "AI INSIGHT: " + ai_insight.replace("\n", " ").strip()
                )

        # ---- Speak in the war room ----
        self.say("\n".join(report_lines))

        return {
            "health": health,
            "step_kpis": step_kpis,
            "monthly_kpis": monthly_kpis,
            "anomalies": anomalies,
        }


# ============================================================
# ANALYST AGENT
# ============================================================
# The Analyst Agent is like a detective. When the Monitor finds
# something wrong, the Analyst digs deep to find out WHY.
# It examines employee patterns, time patterns, complexity
# correlations, and more.
# ============================================================

class AnalystAgent(BaseAgent):
    """
    Performs deep-dive root cause analysis on anomalies.

    What it does:
        1. Gets detailed breakdown data for the anomaly
        2. Analyzes employee performance patterns
        3. Checks day-of-week and complexity correlations
        4. Determines the ROOT CAUSE using pattern matching
        5. (AI mode) Gets LLM interpretation of findings
    """

    def __init__(self, log, use_ai=False):
        super().__init__(
            name="ANALYST",
            role="Root Cause Analysis",
            system_prompt=(
                "You are the Analyst Agent in an Operations War Room. "
                "Your job is to investigate anomalies and find root causes. "
                "Look at employee patterns, time patterns, and correlations. "
                "Be analytical and data-driven. Present findings clearly. "
                "Always state the root cause explicitly."
            ),
            log=log,
            use_ai=use_ai,
        )

    def investigate(self, df, anomaly):
        """
        Deep-dive investigation into a specific anomaly.

        This is the heart of the analysis. The Coordinator calls this
        for each anomaly that needs investigation.

        Args:
            df:      Full operational DataFrame
            anomaly: Anomaly object from the KPI engine

        Returns:
            Dict with findings and root cause determination
        """

        # ---- Get detailed breakdown from KPI engine ----
        details = get_anomaly_details(df, anomaly)

        # ---- Month name for readable output ----
        months_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        month_name = months_names[anomaly.month - 1]

        # ---- Build the investigation report ----
        report_lines = [
            f"Investigating: {anomaly.step} {anomaly.metric} anomaly",
            f"Period: {month_name} 2025 (Month {anomaly.month})",
            "",
            "FINDINGS:",
            f"  - Baseline avg: {anomaly.baseline_value}",
            f"  - Current avg: {anomaly.current_value} ({anomaly.change_pct:+.1f}%)",
            f"  - Records analyzed: {details['month_records']}",
        ]

        # ---- Employee analysis ----
        # This often reveals the root cause (e.g., new untrained employees)
        emp_stats = details["employee_stats"]
        if len(emp_stats) > 0:
            report_lines.append("")
            report_lines.append("  EMPLOYEE ANALYSIS:")

            # Check for new (recently hired) employees
            if details["new_employees"]:
                report_lines.append(
                    f"  - New employees detected: "
                    f"{', '.join(details['new_employees'])}"
                )
                # Show each new employee's performance
                for emp in details["new_employees"]:
                    if emp in emp_stats.index:
                        emp_cycle = emp_stats.loc[emp, "avg_cycle"]
                        report_lines.append(
                            f"    {emp}: avg cycle {emp_cycle:.1f} min"
                        )

            # Show worst and best performers for comparison
            if details["worst_employee"]:
                worst = details["worst_employee"]
                worst_cycle = emp_stats.loc[worst, "avg_cycle"]
                report_lines.append(
                    f"  - Slowest employee: {worst} (avg {worst_cycle:.1f} min)"
                )

            if details["best_employee"]:
                best = details["best_employee"]
                best_cycle = emp_stats.loc[best, "avg_cycle"]
                report_lines.append(
                    f"  - Fastest employee: {best} (avg {best_cycle:.1f} min)"
                )

        # ---- Day of week analysis ----
        # Reveals if certain days are worse (e.g., Monday backlogs)
        dow_stats = details["day_of_week_stats"]
        if len(dow_stats) > 0:
            worst_day = dow_stats["avg_cycle"].idxmax()
            best_day = dow_stats["avg_cycle"].idxmin()
            report_lines.append("")
            report_lines.append(
                f"  DAY PATTERN: Worst on {worst_day}, Best on {best_day}"
            )

        # ---- Complexity correlation ----
        # If correlation > 0.3, complex orders are much harder
        corr = details["complexity_correlation"]
        if abs(corr) > 0.3:
            report_lines.append(
                f"  COMPLEXITY: Correlation with cycle time = {corr:.2f}"
            )

        # ---- Determine root cause ----
        # Uses the pattern-matching function below
        root_cause = self._determine_root_cause(anomaly, details)

        report_lines.append("")
        report_lines.append(f"ROOT CAUSE: {root_cause['cause']}")
        report_lines.append(f"  {root_cause['explanation']}")
        report_lines.append(f"  Confidence: {root_cause['confidence']}")

        # ---- AI Enhancement ----
        if self.use_ai:
            data_str = (
                f"Anomaly: {anomaly}\n"
                f"Employee stats:\n{emp_stats.to_string()}"
            )
            ai_analysis = self.think(
                "Based on this data, what is the most likely root cause? "
                "Consider employee patterns, timing, and business context. "
                "Respond in 2-3 sentences.",
                data_context=data_str,
            )
            if ai_analysis:
                report_lines.append("")
                report_lines.append(
                    "AI ANALYSIS: " + ai_analysis.replace("\n", " ").strip()
                )

        # ---- Speak in the war room ----
        self.say("\n".join(report_lines))

        return {
            "anomaly": anomaly,
            "details": details,
            "root_cause": root_cause,
        }

    def _determine_root_cause(self, anomaly, details):
        """
        Rule-based root cause determination.

        Uses PATTERN MATCHING on the data characteristics to identify
        the most likely root cause. This is how the system works
        without an LLM - pure programmatic logic.

        Patterns checked:
            1. New employees + cycle time spike = training issue
            2. Error spike without new employees = quality/process issue
            3. Error spike with new employees = untrained staff
            4. Wait time spike = capacity bottleneck
            5. Uniform cycle time increase = system issue

        Args:
            anomaly: The Anomaly object being investigated
            details: Detailed breakdown from get_anomaly_details()

        Returns:
            Dict with cause, explanation, confidence, and category
        """

        has_new_employees = len(details["new_employees"]) > 0
        metric = anomaly.metric

        # ---- Pattern 1: New employees + slow cycle times ----
        # This is the most common pattern for staffing issues
        if has_new_employees and metric == "cycle_time":
            return {
                "cause": "New employee onboarding gap",
                "explanation": (
                    "New staff members show significantly higher cycle times "
                    "compared to experienced employees. Insufficient training "
                    "or lack of mentorship is the likely cause."
                ),
                "confidence": "HIGH",
                "category": "staffing",
            }

        # ---- Pattern 2: Error spike without new employees ----
        # If experienced staff are making more errors, it's probably
        # an external factor (bad materials, process change, etc.)
        if metric == "error_rate" and not has_new_employees:
            return {
                "cause": "Process quality degradation",
                "explanation": (
                    "Error rates increased across experienced staff, suggesting "
                    "an external factor such as material quality changes, "
                    "process modifications, or supplier issues."
                ),
                "confidence": "HIGH",
                "category": "quality",
            }

        # ---- Pattern 3: Error spike WITH new employees ----
        if metric == "error_rate" and has_new_employees:
            return {
                "cause": "Undertrained staff causing quality issues",
                "explanation": (
                    "New employees are making more errors than baseline. "
                    "Combined with process unfamiliarity, this is creating "
                    "a quality control bottleneck."
                ),
                "confidence": "MEDIUM",
                "category": "staffing",
            }

        # ---- Pattern 4: Wait time increase = capacity issue ----
        if metric == "wait_time":
            return {
                "cause": "Capacity bottleneck",
                "explanation": (
                    "Wait times are increasing, indicating upstream steps "
                    "are creating a queue. This suggests either increased "
                    "volume or reduced processing capacity."
                ),
                "confidence": "MEDIUM",
                "category": "capacity",
            }

        # ---- Pattern 5: Uniform slowdown without new staff ----
        # If everyone is slower, it's probably a systemic issue
        if metric == "cycle_time" and not has_new_employees:
            return {
                "cause": "System performance degradation",
                "explanation": (
                    "Cycle times increased across all employees uniformly, "
                    "suggesting a systemic issue such as IT system slowdown, "
                    "process change, or infrastructure problem."
                ),
                "confidence": "MEDIUM",
                "category": "system",
            }

        # ---- Pattern 6: Rework increase ----
        if metric == "rework_rate":
            return {
                "cause": "Quality control breakdown",
                "explanation": (
                    "Rework rates have increased significantly, indicating "
                    "that defects are not being caught early in the process. "
                    "This could be due to inspection shortcuts or fatigue."
                ),
                "confidence": "MEDIUM",
                "category": "quality",
            }

        # ---- Default: Unknown cause ----
        return {
            "cause": "Operational performance decline",
            "explanation": (
                "Multiple factors may be contributing to this anomaly. "
                "Further investigation recommended with domain experts."
            ),
            "confidence": "LOW",
            "category": "unknown",
        }


# ============================================================
# STRATEGIST AGENT
# ============================================================
# The Strategist Agent is the problem-solver. After the Analyst
# finds the root cause, the Strategist proposes practical
# solutions with cost and impact estimates.
# ============================================================

class StrategistAgent(BaseAgent):
    """
    Proposes actionable solutions based on root cause analysis.

    What it does:
        1. Takes the Analyst's root cause findings
        2. Matches the root cause category to solution templates
        3. Generates 3 recommendations: immediate, short-term, long-term
        4. Estimates cost and expected impact for each
        5. (AI mode) Suggests a creative non-obvious solution
    """

    def __init__(self, log, use_ai=False):
        super().__init__(
            name="STRATEGIST",
            role="Solution Design & Action Planning",
            system_prompt=(
                "You are the Strategist Agent in an Operations War Room. "
                "Your job is to propose practical solutions based on root "
                "cause analysis. Always provide 3 recommendations: "
                "immediate, short-term, long-term. Include estimated cost "
                "and expected impact for each. Be practical and business-focused."
            ),
            log=log,
            use_ai=use_ai,
        )

    def propose_solutions(self, analysis_result):
        """
        Generate recommendations based on root cause analysis.

        Args:
            analysis_result: Dict from AnalystAgent.investigate()
                Contains anomaly, details, and root_cause

        Returns:
            Dict with recommendations list, root_cause, and anomaly
        """

        root_cause = analysis_result["root_cause"]
        anomaly = analysis_result["anomaly"]
        category = root_cause["category"]

        # ---- Get recommendations based on root cause category ----
        recommendations = self._get_recommendations(category, anomaly, root_cause)

        # ---- Build the report ----
        report_lines = [
            f"RECOMMENDATIONS for {anomaly.step} ({root_cause['cause']})",
            "",
        ]

        for i, rec in enumerate(recommendations, 1):
            report_lines.append(
                f"  {i}. [{rec['timeframe']}] {rec['action']}"
            )
            report_lines.append(f"     Cost: {rec['cost']}")
            report_lines.append(f"     Expected impact: {rec['impact']}")
            report_lines.append(f"     Priority: {rec['priority']}")
            report_lines.append("")

        # Overall expected outcome
        report_lines.append(
            f"EXPECTED OUTCOME: {recommendations[0]['impact']} within first phase,"
        )
        report_lines.append(
            "  building to sustained improvement across all phases."
        )

        # ---- AI Enhancement ----
        # Ask Gemini for a creative solution that rule-based logic might miss
        if self.use_ai:
            context = (
                f"Root cause: {root_cause['cause']}. "
                f"Anomaly: {anomaly}. Category: {category}"
            )
            ai_strategy = self.think(
                "Suggest one creative, non-obvious solution that a typical "
                "operations team might miss. Consider technology, process "
                "design, or organizational changes. Keep it to 2 sentences.",
                data_context=context,
            )
            if ai_strategy:
                report_lines.append("")
                report_lines.append(
                    "AI SUGGESTION: " + ai_strategy.replace("\n", " ").strip()
                )

        # ---- Speak in the war room ----
        self.say("\n".join(report_lines))

        return {
            "recommendations": recommendations,
            "root_cause": root_cause,
            "anomaly": anomaly,
        }

    def _get_recommendations(self, category, anomaly, root_cause):
        """
        Rule-based recommendation engine.

        Maps root cause CATEGORIES to specific, actionable solutions.
        Each category has 3 recommendations at different time horizons:
            - IMMEDIATE: Do today, zero or minimal cost
            - SHORT-TERM: Do this month, moderate investment
            - LONG-TERM: Do this quarter, larger investment

        Categories:
            - staffing:  Training, mentorship, HR solutions
            - quality:   Inspection, supplier management
            - capacity:  Workload distribution, automation
            - system:    IT fixes, infrastructure upgrades
            - unknown:   Investigation and monitoring
        """

        # ============================================================
        # STAFFING-RELATED SOLUTIONS
        # For problems caused by new/untrained employees
        # ============================================================
        if category == "staffing":
            return [
                {
                    "timeframe": "IMMEDIATE",
                    "action": (
                        "Implement buddy system - pair new hires "
                        "with top performers for on-the-job training"
                    ),
                    "cost": "$0 (reallocation only)",
                    "impact": "20-25% cycle time reduction in 2 weeks",
                    "priority": "HIGH",
                },
                {
                    "timeframe": "SHORT-TERM",
                    "action": (
                        "Create standardized training program with "
                        "competency checkpoints and skill assessments"
                    ),
                    "cost": "$2,000-5,000 (materials + trainer time)",
                    "impact": "35-40% cycle time reduction in 30 days",
                    "priority": "HIGH",
                },
                {
                    "timeframe": "LONG-TERM",
                    "action": (
                        "Build onboarding performance dashboard tracking "
                        "new hire metrics against experienced staff benchmarks"
                    ),
                    "cost": "$10,000-15,000 (development)",
                    "impact": "50% faster ramp-up for all future hires",
                    "priority": "MEDIUM",
                },
            ]

        # ============================================================
        # QUALITY-RELATED SOLUTIONS
        # For problems caused by defective materials or process issues
        # ============================================================
        elif category == "quality":
            return [
                {
                    "timeframe": "IMMEDIATE",
                    "action": (
                        "Add incoming material inspection checkpoint "
                        "before items enter the production pipeline"
                    ),
                    "cost": "$500 (inspection station setup)",
                    "impact": "Catch 60% of defects before they enter pipeline",
                    "priority": "CRITICAL",
                },
                {
                    "timeframe": "SHORT-TERM",
                    "action": (
                        "Audit current supplier and establish quality "
                        "SLAs with financial penalties for defect rates"
                    ),
                    "cost": "$0 (negotiation)",
                    "impact": "Reduce defect rate by 50% within 60 days",
                    "priority": "HIGH",
                },
                {
                    "timeframe": "LONG-TERM",
                    "action": (
                        "Qualify backup suppliers and implement "
                        "dual-sourcing strategy to eliminate single-supplier risk"
                    ),
                    "cost": "$5,000-10,000 (qualification process)",
                    "impact": "Eliminate single-supplier risk permanently",
                    "priority": "MEDIUM",
                },
            ]

        # ============================================================
        # CAPACITY-RELATED SOLUTIONS
        # For problems caused by workload exceeding capacity
        # ============================================================
        elif category == "capacity":
            return [
                {
                    "timeframe": "IMMEDIATE",
                    "action": (
                        "Redistribute workload from overloaded staff "
                        "to underutilized team members"
                    ),
                    "cost": "$0 (reallocation)",
                    "impact": "15-20% wait time reduction immediately",
                    "priority": "HIGH",
                },
                {
                    "timeframe": "SHORT-TERM",
                    "action": (
                        "Implement priority-based queue management "
                        "system to process urgent orders first"
                    ),
                    "cost": "$3,000-8,000 (software)",
                    "impact": "30% reduction in high-priority wait times",
                    "priority": "HIGH",
                },
                {
                    "timeframe": "LONG-TERM",
                    "action": (
                        "Automate repetitive sub-tasks using RPA "
                        "(Robotic Process Automation) to increase throughput"
                    ),
                    "cost": "$20,000-50,000 (automation tools)",
                    "impact": "40-60% throughput increase",
                    "priority": "MEDIUM",
                },
            ]

        # ============================================================
        # SYSTEM-RELATED SOLUTIONS
        # For problems caused by IT infrastructure degradation
        # ============================================================
        elif category == "system":
            return [
                {
                    "timeframe": "IMMEDIATE",
                    "action": (
                        "Restart affected services, clear system caches, "
                        "and check for resource leaks"
                    ),
                    "cost": "$0 (IT operations)",
                    "impact": "Temporary relief, 10-15% improvement",
                    "priority": "CRITICAL",
                },
                {
                    "timeframe": "SHORT-TERM",
                    "action": (
                        "Full performance audit of IT infrastructure "
                        "including database query optimization"
                    ),
                    "cost": "$5,000-10,000 (consultant or internal IT)",
                    "impact": "Restore to baseline performance in 1-2 weeks",
                    "priority": "HIGH",
                },
                {
                    "timeframe": "LONG-TERM",
                    "action": (
                        "Migrate to cloud-based scalable infrastructure "
                        "with auto-scaling and performance monitoring"
                    ),
                    "cost": "$30,000-100,000 (migration project)",
                    "impact": "Eliminate capacity-related slowdowns permanently",
                    "priority": "MEDIUM",
                },
            ]

        # ============================================================
        # UNKNOWN/DEFAULT SOLUTIONS
        # When the root cause isn't clear, focus on investigation
        # ============================================================
        else:
            return [
                {
                    "timeframe": "IMMEDIATE",
                    "action": (
                        "Convene cross-functional team meeting "
                        "to investigate the anomaly in detail"
                    ),
                    "cost": "$0 (meeting time)",
                    "impact": "Identify specific root cause within 48 hours",
                    "priority": "HIGH",
                },
                {
                    "timeframe": "SHORT-TERM",
                    "action": (
                        "Implement enhanced monitoring and alerting "
                        "on the affected process step"
                    ),
                    "cost": "$2,000-5,000 (monitoring tools)",
                    "impact": "Early detection of recurrence",
                    "priority": "MEDIUM",
                },
                {
                    "timeframe": "LONG-TERM",
                    "action": (
                        "Build automated anomaly detection and alerting "
                        "system for proactive issue identification"
                    ),
                    "cost": "$15,000-25,000 (development)",
                    "impact": "Proactive issue detection across all operations",
                    "priority": "MEDIUM",
                },
            ]


# ============================================================
# COORDINATOR AGENT
# ============================================================
# The Coordinator is the "meeting leader". It decides:
#   - When to start the session
#   - Which anomalies to investigate first (by severity)
#   - Which agent speaks next
#   - How to synthesize everything into an action plan
#
# This is the most important agent because it demonstrates
# AGENT ORCHESTRATION - a key concept in multi-agent systems.
# ============================================================

class CoordinatorAgent(BaseAgent):
    """
    Orchestrates the entire war room session.

    The flow:
        1. Opening: Load data, announce session
        2. Monitoring: Tell Monitor Agent to scan
        3. Prioritization: Rank anomalies by severity
        4. Investigation loop:
           - For each anomaly (worst first):
             a. Tell Analyst to investigate
             b. Tell Strategist to propose solutions
        5. Synthesis: Create executive summary with action plan
    """

    def __init__(self, log, use_ai=False):
        super().__init__(
            name="COORDINATOR",
            role="Session Orchestration & Synthesis",
            system_prompt=(
                "You are the Coordinator Agent leading an Operations War Room. "
                "Your job is to orchestrate the session, direct other agents, "
                "prioritize issues, and synthesize findings into an executive "
                "summary. Be decisive and clear in your directions."
            ),
            log=log,
            use_ai=use_ai,
        )

    def run_war_room(self, df, monitor, analyst, strategist):
        """
        Run the complete war room session.

        This is the MAIN ORCHESTRATION LOOP - the heart of the
        multi-agent system. It coordinates all four agents through
        a structured investigation process.

        Args:
            df:         Full operational DataFrame
            monitor:    MonitorAgent instance
            analyst:    AnalystAgent instance
            strategist: StrategistAgent instance

        Returns:
            Dict containing all findings, analyses, and recommendations
        """

        # ---- Initialize results container ----
        # This accumulates everything from the session
        session_results = {
            "health": None,           # Overall health score
            "anomalies": [],          # Raw anomaly list
            "analyses": [],           # Root cause analyses
            "recommendations": [],    # Solution recommendations
            "action_plan": [],        # Priority actions extracted
        }

        # ============================================================
        # PHASE 1: OPENING
        # The Coordinator introduces the session
        # ============================================================
        self.say("Initiating Operations War Room session.")
        self.say(
            f"Data loaded: {len(df):,} records, "
            f"{df['case_id'].nunique():,} cases, "
            f"spanning {df['month'].nunique()} months."
        )
        self.say(
            "Monitor Agent, begin your operational scan.",
            "directive"
        )
        self.log.separator()

        # ============================================================
        # PHASE 2: MONITORING
        # The Monitor Agent scans all KPIs and detects anomalies
        # ============================================================
        scan_results = monitor.scan_operations(df)
        session_results["health"] = scan_results["health"]
        anomalies = scan_results["anomalies"]

        # If no anomalies found, end the session early
        if not anomalies:
            self.log.separator()
            self.say(
                "No anomalies detected. "
                "Operations are running within normal parameters."
            )
            self.say("War room session concluded. No action items.")
            return session_results

        self.log.separator()

        # ============================================================
        # PHASE 3: PRIORITIZATION
        # The Coordinator decides which anomalies to investigate
        # and in what order (most severe first)
        # ============================================================
        self.say(
            f"{len(anomalies)} anomalies detected. "
            "Prioritizing by severity for investigation."
        )

        # Deduplicate: if the same step has multiple anomaly types
        # in the same month, keep only the highest severity one
        seen = set()
        unique_anomalies = []
        for a in anomalies:
            key = (a.step, a.month)
            if key not in seen:
                seen.add(key)
                unique_anomalies.append(a)

        # Limit to top 5 anomalies to keep the session focused
        # (A real war room wouldn't investigate 20 things at once)
        top_anomalies = unique_anomalies[:5]

        # ============================================================
        # PHASE 4: INVESTIGATION & STRATEGY LOOP
        # For each anomaly:
        #   1. Coordinator directs the Analyst
        #   2. Analyst investigates and finds root cause
        #   3. Coordinator directs the Strategist
        #   4. Strategist proposes solutions
        # ============================================================
        for i, anomaly in enumerate(top_anomalies, 1):

            months_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            month_name = months_names[anomaly.month - 1]

            # ---- Coordinator introduces the investigation ----
            self.say(
                f"Investigation {i}/{len(top_anomalies)}: "
                f"[{anomaly.severity}] {anomaly.step} ({month_name})",
                "directive",
            )
            self.say(
                f"Analyst, investigate the {anomaly.step} anomaly.",
                "directive"
            )
            self.log.separator()

            # ---- Analyst performs the investigation ----
            analysis = analyst.investigate(df, anomaly)
            session_results["analyses"].append(analysis)
            self.log.separator()

            # ---- Coordinator directs the Strategist ----
            self.say(
                f"Strategist, propose solutions for: "
                f"{analysis['root_cause']['cause']}",
                "directive",
            )
            self.log.separator()

            # ---- Strategist proposes solutions ----
            strategy = strategist.propose_solutions(analysis)
            session_results["recommendations"].append(strategy)
            self.log.separator()

        # ============================================================
        # PHASE 5: EXECUTIVE SUMMARY
        # The Coordinator synthesizes all findings into a final
        # summary with a prioritized action plan
        # ============================================================
        self.say("=" * 50)
        self.say("WAR ROOM SESSION SUMMARY")
        self.say("=" * 50)

        health = session_results["health"]

        summary_lines = [
            f"Overall Health: {health['total']}/100 ({health['grade']})",
            f"Anomalies Investigated: {len(top_anomalies)}",
            "",
            "KEY FINDINGS:",
        ]

        # List all root causes found
        for i, analysis in enumerate(session_results["analyses"], 1):
            rc = analysis["root_cause"]
            summary_lines.append(
                f"  {i}. {rc['cause']} (Confidence: {rc['confidence']})"
            )

        # Extract all HIGH and CRITICAL priority actions
        # Deduplicate: same action text shouldn't appear twice
        summary_lines.append("")
        summary_lines.append("TOP PRIORITY ACTIONS:")

        action_num = 1
        seen_actions = set()  # Track actions we've already listed
        for strategy in session_results["recommendations"]:
            for rec in strategy["recommendations"]:
                if rec["priority"] in ("CRITICAL", "HIGH"):
                    # Only add each unique action once
                    if rec["action"] not in seen_actions:
                        seen_actions.add(rec["action"])
                        summary_lines.append(
                            f"  {action_num}. [{rec['timeframe']}] "
                            f"{rec['action']}"
                        )
                        session_results["action_plan"].append(rec)
                        action_num += 1

        summary_lines.append("")
        summary_lines.append(
            "War room session concluded. Full report will be generated."
        )

        # ---- AI-powered executive brief ----
        if self.use_ai:
            findings_text = "\n".join(
                f"- {a['root_cause']['cause']}: {a['root_cause']['explanation']}"
                for a in session_results["analyses"]
            )
            ai_summary = self.think(
                "Write a 3-sentence executive summary of this war room "
                "session for the VP of Operations. Focus on business "
                "impact and urgency.",
                data_context=findings_text,
            )
            if ai_summary:
                summary_lines.append("")
                summary_lines.append(
                    "EXECUTIVE BRIEF (AI): "
                    + ai_summary.replace("\n", " ").strip()
                )

        # ---- Deliver the final summary ----
        self.say("\n".join(summary_lines))

        return session_results
