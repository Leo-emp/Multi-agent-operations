"""
===========================================================================
MULTI-AGENT OPERATIONS WAR ROOM - DATA GENERATOR
===========================================================================

This script generates realistic operational data for a simulated
e-commerce company's order fulfillment process.

KEY FEATURE: The data contains INTENTIONAL ANOMALIES that the
multi-agent system needs to detect, diagnose, and solve.

Anomalies injected (in the default "mixed" scenario):
    - Month 4 (April): Warehouse picking times spike 50%
      (Cause: new hires without proper training)
    - Month 5 (May): Quality inspection errors triple
      (Cause: new supplier delivering defective materials)
    - Month 6 (June): System-wide 25% slowdown across all steps
      (Cause: IT system performance degradation)

Usage:
    python data_generator.py                          # Default: mixed scenario
    python data_generator.py --scenario staffing-crisis
    python data_generator.py --orders 2000            # More data
    python data_generator.py --list                   # See all scenarios

Author: Leo (AI Engineering Portfolio Project)
===========================================================================
"""

# ============================================================
# IMPORTS
# ============================================================

import argparse      # For parsing command-line arguments like --scenario
import json          # For saving scenario metadata as JSON
import random        # For generating random choices (priority, employees)
from datetime import datetime, timedelta  # For generating dates
from pathlib import Path  # For creating directories

import numpy as np   # For generating random numbers from distributions
import pandas as pd  # For creating and saving the DataFrame


# ============================================================
# PROCESS STEPS DEFINITION
# ============================================================
# Each dictionary defines one step in the order fulfillment pipeline.
# These are the BASELINE (normal/healthy) values.
#
# Fields:
#   name        - Human-readable step name
#   step_number - Order in the pipeline (1 = first)
#   department  - Which team handles this step
#   avg_cycle   - Average minutes to complete this step
#   cycle_std   - Standard deviation (how much variation is normal)
#   avg_wait    - Average minutes waiting before step starts
#   wait_std    - Standard deviation for wait time
#   error_rate  - Probability of an error (0.05 = 5%)
#   rework_rate - Probability of needing rework (0.03 = 3%)
# ============================================================

PROCESS_STEPS = [
    {
        "name": "Order Received",
        "step_number": 1,
        "department": "Sales",
        "avg_cycle": 5,       # Quick step - just logging the order
        "cycle_std": 2,
        "avg_wait": 2,        # Minimal wait
        "wait_std": 1,
        "error_rate": 0.02,   # Low error - mostly automated
        "rework_rate": 0.01,
    },
    {
        "name": "Payment Processing",
        "step_number": 2,
        "department": "Finance",
        "avg_cycle": 8,       # Payment verification takes time
        "cycle_std": 3,
        "avg_wait": 5,        # Queue for finance team
        "wait_std": 2,
        "error_rate": 0.03,
        "rework_rate": 0.02,
    },
    {
        "name": "Inventory Check",
        "step_number": 3,
        "department": "Warehouse",
        "avg_cycle": 12,      # Checking stock availability
        "cycle_std": 4,
        "avg_wait": 8,
        "wait_std": 3,
        "error_rate": 0.04,
        "rework_rate": 0.02,
    },
    {
        "name": "Warehouse Picking",
        "step_number": 4,
        "department": "Warehouse",
        "avg_cycle": 25,      # Physical task - takes the longest
        "cycle_std": 8,
        "avg_wait": 10,
        "wait_std": 4,
        "error_rate": 0.05,   # Higher error - manual process
        "rework_rate": 0.03,
    },
    {
        "name": "Quality Inspection",
        "step_number": 5,
        "department": "Quality",
        "avg_cycle": 15,      # Checking items before shipping
        "cycle_std": 5,
        "avg_wait": 12,       # Often a bottleneck
        "wait_std": 5,
        "error_rate": 0.06,   # Catches defects from earlier steps
        "rework_rate": 0.04,
    },
    {
        "name": "Packing & Shipping",
        "step_number": 6,
        "department": "Logistics",
        "avg_cycle": 20,      # Packing, labeling, handoff to carrier
        "cycle_std": 6,
        "avg_wait": 8,
        "wait_std": 3,
        "error_rate": 0.03,
        "rework_rate": 0.02,
    },
    {
        "name": "Delivery",
        "step_number": 7,
        "department": "Logistics",
        "avg_cycle": 45,      # Longest step - actual delivery
        "cycle_std": 15,
        "avg_wait": 5,
        "wait_std": 2,
        "error_rate": 0.04,   # Lost packages, wrong address, etc.
        "rework_rate": 0.02,
    },
]


# ============================================================
# EMPLOYEES PER DEPARTMENT
# ============================================================
# These are the "normal" employees who work in each department.
# In anomaly scenarios, new (untrained) employees get added.
# ============================================================

EMPLOYEES = {
    "Sales": ["EMP_01", "EMP_02", "EMP_03"],
    "Finance": ["EMP_04", "EMP_05"],
    "Warehouse": ["EMP_06", "EMP_07", "EMP_08", "EMP_09", "EMP_10"],
    "Quality": ["EMP_11", "EMP_12", "EMP_13"],
    "Logistics": ["EMP_14", "EMP_15", "EMP_16", "EMP_17"],
}

# New employees added in April (used in staffing anomaly scenarios)
# These employees are slower because they lack training
NEW_EMPLOYEES = {
    "Warehouse": ["EMP_NEW_01", "EMP_NEW_02"],
}


# ============================================================
# ANOMALY SCENARIO DEFINITIONS
# ============================================================
# Each scenario defines what "goes wrong" and when.
# The war room agents will need to detect and diagnose these.
#
# Anomaly fields:
#   month            - Which month the problem appears (1-6)
#   type             - Category: "staffing", "quality", "system"
#   step             - Which process step is affected ("ALL" = everywhere)
#   cycle_multiplier - How much slower (1.5 = 50% slower)
#   wait_multiplier  - How much longer the wait (1.3 = 30% longer)
#   error_multiplier - How many more errors (3.0 = triple)
#   rework_multiplier- How much more rework (2.5 = 2.5x more)
#   description      - Human-readable explanation
# ============================================================

ANOMALY_SCENARIOS = {
    # --- MIXED: Different problems in different months ---
    "mixed": {
        "description": "Multiple anomalies across different months",
        "anomalies": [
            {
                "month": 4,                     # April
                "type": "staffing",
                "step": "Warehouse Picking",
                "cycle_multiplier": 1.5,        # 50% slower picking
                "wait_multiplier": 1.3,         # 30% longer waits
                "description": "New warehouse hires without proper training",
            },
            {
                "month": 5,                     # May
                "type": "quality",
                "step": "Quality Inspection",
                "error_multiplier": 3.0,        # Triple the error rate
                "rework_multiplier": 2.5,       # 2.5x more rework
                "description": "New supplier delivering lower quality materials",
            },
            {
                "month": 6,                     # June
                "type": "system",
                "step": "ALL",                  # Affects every step
                "cycle_multiplier": 1.25,       # 25% slower everywhere
                "wait_multiplier": 1.4,         # 40% longer waits
                "description": "IT system performance degradation",
            },
        ],
    },

    # --- STAFFING CRISIS: Staff shortage across departments ---
    "staffing-crisis": {
        "description": "Severe staffing shortage across departments",
        "anomalies": [
            {
                "month": 4,
                "type": "staffing",
                "step": "Warehouse Picking",
                "cycle_multiplier": 1.6,        # 60% slower
                "wait_multiplier": 1.5,
                "description": "Warehouse understaffed after resignations",
            },
            {
                "month": 5,
                "type": "staffing",
                "step": "Packing & Shipping",
                "cycle_multiplier": 1.4,
                "wait_multiplier": 1.6,
                "description": "Logistics team reduced to skeleton crew",
            },
            {
                "month": 6,
                "type": "staffing",
                "step": "Quality Inspection",
                "cycle_multiplier": 1.5,
                "wait_multiplier": 1.7,
                "description": "QA team overwhelmed, shortcuts taken",
            },
        ],
    },

    # --- QUALITY CRISIS: Supplier problems cascade ---
    "quality-crisis": {
        "description": "Supply chain quality issues cascade through operations",
        "anomalies": [
            {
                "month": 4,
                "type": "quality",
                "step": "Quality Inspection",
                "error_multiplier": 2.5,
                "rework_multiplier": 2.0,
                "description": "First batch of defective materials from new supplier",
            },
            {
                "month": 5,
                "type": "quality",
                "step": "Quality Inspection",
                "error_multiplier": 4.0,        # Gets even worse
                "rework_multiplier": 3.5,
                "description": "Defect rate escalates as more bad inventory enters",
            },
            {
                "month": 6,
                "type": "quality",
                "step": "Packing & Shipping",
                "error_multiplier": 2.0,
                "rework_multiplier": 2.5,
                "description": "Returns and re-ships from earlier defects",
            },
        ],
    },

    # --- SYSTEM FAILURE: IT systems degrade progressively ---
    "system-failure": {
        "description": "Progressive IT system degradation",
        "anomalies": [
            {
                "month": 4,
                "type": "system",
                "step": "Payment Processing",
                "cycle_multiplier": 1.3,
                "wait_multiplier": 1.2,
                "description": "Payment gateway intermittent slowdowns",
            },
            {
                "month": 5,
                "type": "system",
                "step": "ALL",
                "cycle_multiplier": 1.2,
                "wait_multiplier": 1.3,
                "description": "Database performance degradation across all systems",
            },
            {
                "month": 6,
                "type": "system",
                "step": "ALL",
                "cycle_multiplier": 1.5,        # Critical slowdown
                "wait_multiplier": 1.8,
                "description": "Critical system near failure, all operations impacted",
            },
        ],
    },
}


# ============================================================
# MAIN DATA GENERATION FUNCTION
# ============================================================

def generate_data(num_orders=1200, scenario="mixed", seed=42):
    """
    Generate operational data with intentional anomalies.

    How it works:
        1. Creates orders spread across 6 months (Jan-Jun 2025)
        2. Each order goes through all 7 process steps
        3. For months with anomalies, metrics get multiplied by
           the anomaly factors (making things slower/worse)
        4. New employees are added in April (slower than experienced)

    Args:
        num_orders: Total orders across all 6 months (default: 1200)
        scenario:   Which anomaly pattern to inject (default: "mixed")
        seed:       Random seed so results are reproducible

    Returns:
        df:              pandas DataFrame with all records
        scenario_config: Dict describing the scenario and anomalies
    """

    # ---- Set random seeds for reproducibility ----
    # This means you'll get the SAME data every time you run with
    # the same seed, which is important for consistent demos
    random.seed(seed)
    np.random.seed(seed)

    # ---- Get the anomaly configuration for this scenario ----
    scenario_config = ANOMALY_SCENARIOS[scenario]
    anomalies = scenario_config["anomalies"]

    # ---- Build anomaly lookup table ----
    # Key: (month_number, step_name) -> anomaly config
    # This lets us quickly check if a given step in a given month
    # should have anomalous behavior
    anomaly_lookup = {}
    for anomaly in anomalies:
        if anomaly["step"] == "ALL":
            # "ALL" means every step gets this anomaly
            for step in PROCESS_STEPS:
                anomaly_lookup[(anomaly["month"], step["name"])] = anomaly
        else:
            # Only one specific step gets this anomaly
            anomaly_lookup[(anomaly["month"], anomaly["step"])] = anomaly

    # ---- Calculate orders per month ----
    # Split total orders roughly evenly across 6 months
    orders_per_month = num_orders // 6

    # ---- Container for all records ----
    # Each record = one process step for one order
    # So 1200 orders x 7 steps = 8400 records
    all_records = []

    # ---- Generate data month by month ----
    for month in range(1, 7):  # January (1) through June (6)

        # Calculate the date range for this month
        month_start = datetime(2025, month, 1)
        if month < 6:
            month_end = datetime(2025, month + 1, 1) - timedelta(days=1)
        else:
            month_end = datetime(2025, 6, 30)
        days_in_month = (month_end - month_start).days + 1

        # ---- Generate each order for this month ----
        for order_idx in range(orders_per_month):

            # Random date within the month
            case_date = month_start + timedelta(
                days=random.randint(0, days_in_month - 1)
            )

            # Create a unique case ID like "ORD-03-0142"
            case_id = f"ORD-{month:02d}-{order_idx + 1:04d}"

            # Random priority: 60% Standard, 30% Express, 10% Rush
            priority = random.choices(
                ["Standard", "Express", "Rush"],
                weights=[0.6, 0.3, 0.1],
                k=1
            )[0]

            # Random complexity score from 1 to 10
            complexity = random.randint(1, 10)

            # Case value correlates with complexity
            # Higher complexity = higher value order
            case_value = round(random.uniform(50, 500) * (1 + complexity / 10), 2)

            # Track the current timestamp as we move through steps
            # Orders start at a random time during business hours
            current_time = case_date.replace(
                hour=random.randint(8, 16),
                minute=random.randint(0, 59)
            )

            # ---- Generate each step for this order ----
            for step in PROCESS_STEPS:

                # Start with the baseline (normal) values
                avg_cycle = step["avg_cycle"]
                cycle_std = step["cycle_std"]
                avg_wait = step["avg_wait"]
                wait_std = step["wait_std"]
                error_rate = step["error_rate"]
                rework_rate = step["rework_rate"]

                # ---- Check if this step/month has an anomaly ----
                anomaly_key = (month, step["name"])
                if anomaly_key in anomaly_lookup:
                    anomaly = anomaly_lookup[anomaly_key]

                    # Apply the anomaly multipliers
                    # These make things slower/worse than baseline
                    if "cycle_multiplier" in anomaly:
                        avg_cycle *= anomaly["cycle_multiplier"]
                        cycle_std *= anomaly["cycle_multiplier"] * 0.8
                    if "wait_multiplier" in anomaly:
                        avg_wait *= anomaly["wait_multiplier"]
                        wait_std *= anomaly["wait_multiplier"] * 0.8
                    if "error_multiplier" in anomaly:
                        # Cap at 50% to keep data realistic
                        error_rate = min(error_rate * anomaly["error_multiplier"], 0.50)
                    if "rework_multiplier" in anomaly:
                        # Cap at 40% to keep data realistic
                        rework_rate = min(rework_rate * anomaly["rework_multiplier"], 0.40)

                # ---- Generate random times from normal distribution ----
                # np.random.normal gives us realistic variation around the average
                cycle_time = max(1, np.random.normal(avg_cycle, cycle_std))
                wait_time = max(0, np.random.normal(avg_wait, wait_std))
                total_time = cycle_time + wait_time

                # ---- Determine if errors or rework happened ----
                # random.random() gives 0.0-1.0, if below rate = error occurred
                has_error = 1 if random.random() < error_rate else 0
                has_rework = 1 if random.random() < rework_rate else 0

                # ---- Assign an employee ----
                dept = step["department"]
                if month >= 4 and dept in NEW_EMPLOYEES:
                    # From April onwards, new employees are available
                    # They get assigned MORE often (filling staffing gaps)
                    all_emps = EMPLOYEES[dept] + NEW_EMPLOYEES[dept]
                    weights = ([1] * len(EMPLOYEES[dept]) +
                               [2] * len(NEW_EMPLOYEES[dept]))
                    employee = random.choices(all_emps, weights=weights, k=1)[0]

                    # New employees are 30% slower than experienced ones
                    if employee.startswith("EMP_NEW"):
                        cycle_time *= 1.3
                else:
                    # Normal months: pick a random experienced employee
                    employee = random.choice(EMPLOYEES[dept])

                # ---- Calculate timestamps ----
                start_time = current_time + timedelta(minutes=wait_time)
                end_time = start_time + timedelta(minutes=cycle_time)
                current_time = end_time  # Next step starts after this one

                # ---- Build the record ----
                record = {
                    "case_id": case_id,
                    "case_date": case_date.strftime("%Y-%m-%d"),
                    "process_step": step["name"],
                    "step_number": step["step_number"],
                    "department": dept,
                    "employee_id": employee,
                    "priority": priority,
                    "complexity": complexity,
                    "case_value": case_value,
                    "wait_time_min": round(wait_time, 1),
                    "cycle_time_min": round(cycle_time, 1),
                    "total_time_min": round(total_time, 1),
                    "start_time": start_time.strftime("%Y-%m-%d %H:%M"),
                    "end_time": end_time.strftime("%Y-%m-%d %H:%M"),
                    "error_count": has_error,
                    "rework_count": has_rework,
                    "month": month,
                    "day_of_week": case_date.strftime("%A"),
                }
                all_records.append(record)

    # ---- Convert list of dicts to a pandas DataFrame ----
    df = pd.DataFrame(all_records)

    return df, scenario_config


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def main():
    """Parse arguments and generate data."""

    # ---- Set up argument parser ----
    parser = argparse.ArgumentParser(
        description="Generate operational data with anomalies for the war room."
    )
    parser.add_argument(
        "--orders", type=int, default=1200,
        help="Total number of orders to generate (default: 1200)"
    )
    parser.add_argument(
        "--scenario", default="mixed",
        choices=list(ANOMALY_SCENARIOS.keys()),
        help="Anomaly scenario to inject (default: mixed)"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all available scenarios and exit"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    args = parser.parse_args()

    # ---- If --list flag, show scenarios and exit ----
    if args.list:
        print("\nAvailable scenarios:\n")
        months_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
        for name, config in ANOMALY_SCENARIOS.items():
            print(f"  {name}: {config['description']}")
            for a in config["anomalies"]:
                month_name = months_names[a["month"] - 1]
                print(f"    - {month_name}: {a['description']}")
            print()
        return

    # ---- Print header ----
    print()
    print("=" * 60)
    print("  GENERATING OPERATIONAL DATA WITH ANOMALIES")
    print("=" * 60)
    print(f"  Orders:          {args.orders}")
    print(f"  Scenario:        {args.scenario}")
    print(f"  Steps per order: {len(PROCESS_STEPS)}")
    print(f"  Total records:   ~{args.orders * len(PROCESS_STEPS):,}")
    print()

    # ---- Generate the data ----
    df, scenario_config = generate_data(
        num_orders=args.orders,
        scenario=args.scenario,
        seed=args.seed,
    )

    # ---- Save the CSV ----
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/operations_data.csv", index=False)
    print(f"  Data saved: data/operations_data.csv ({len(df):,} records)")

    # ---- Save scenario metadata ----
    # main.py reads this to know which scenario was used
    meta = {
        "scenario": args.scenario,
        "description": scenario_config["description"],
        "num_orders": args.orders,
        "num_records": len(df),
        "date_range": f"{df['case_date'].min()} to {df['case_date'].max()}",
        "anomalies": [
            {
                "month": a["month"],
                "type": a["type"],
                "step": a["step"],
                "description": a["description"],
            }
            for a in scenario_config["anomalies"]
        ],
    }
    with open("data/scenario_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  Metadata saved: data/scenario_meta.json")

    # ---- Print summary of injected anomalies ----
    print()
    print("  INJECTED ANOMALIES:")
    months_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    for a in scenario_config["anomalies"]:
        month_label = months_names[a["month"] - 1]
        print(f"    [{month_label}] {a['step']}: {a['description']}")

    print()
    print("  Next steps:")
    print("    python main.py               # Run war room (rule-based)")
    print("    python main.py --with-ai     # Run with AI insights")
    print()


# ============================================================
# ENTRY POINT
# ============================================================
# This block only runs when you execute this file directly
# (not when it's imported by another script)

if __name__ == "__main__":
    main()
