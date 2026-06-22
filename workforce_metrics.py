"""Governed semantic layer + policy KB as a plain, importable module.

This is intentionally Spark-free (no `spark`, no `dbutils`) so it can be packaged
into an MLflow model and run inside a Model Serving container. The SQL here is
Databricks SQL (== Spark SQL), so the same strings run on a SQL Warehouse.

`01_workforce_agent.py` keeps its own inline copy for interactive use; this file
is the single source of truth for the *deployed* agent (notebook 02).
"""
from __future__ import annotations

import re
from datetime import date, timedelta


METRICS = {
    "understaffing_risk": {
        "description": "Shifts on a given date where assigned headcount is below required headcount. "
                       "One row per understaffed site/shift. Use for 'which sites are at risk of understaffing'.",
        "params": {
            "target_date": {"default": "tomorrow", "description": "ISO date YYYY-MM-DD. Defaults to tomorrow."},
            "country": {"default": None, "description": "Optional 'SG' or 'AU' filter."},
        },
        "sql": """
            SELECT s.name AS site_name, s.country, s.region,
                   sh.shift_date, sh.shift_type, sh.required_headcount,
                   COUNT(ra.id) AS assigned,
                   (sh.required_headcount - COUNT(ra.id)) AS gap
            FROM shifts sh
            JOIN sites s ON s.id = sh.site_id
            LEFT JOIN roster_assignments ra
                   ON ra.shift_id = sh.id AND ra.status = 'scheduled'
            WHERE sh.shift_date = :target_date
              AND (:country IS NULL OR s.country = :country)
            GROUP BY s.name, s.country, s.region, sh.shift_date, sh.shift_type, sh.required_headcount
            HAVING COUNT(ra.id) < sh.required_headcount
            ORDER BY gap DESC, s.country, s.name
        """,
    },
    "overtime_risk": {
        "description": "Employees whose accumulated overtime over the last N days trends above safe weekly hours. "
                       "Returns the top offenders.",
        "params": {
            "days_back": {"default": 14, "description": "Lookback window in days."},
            "min_overtime_hours": {"default": 5, "description": "Threshold of OT hours over the window to flag."},
            "country": {"default": None, "description": "Optional 'SG' or 'AU' filter."},
        },
        "sql": """
            SELECT e.full_name, e.role, s.name AS site_name, s.country,
                   ROUND(SUM(a.overtime_minutes) / 60.0, 2) AS overtime_hours,
                   COUNT(a.id) AS shifts_worked
            FROM attendance a
            JOIN employees e ON e.id = a.employee_id
            JOIN sites s ON s.id = e.site_id
            JOIN shifts sh ON sh.id = a.shift_id
            WHERE sh.shift_date >= date_sub(current_date(), :days_back)
              AND (:country IS NULL OR s.country = :country)
            GROUP BY e.id, e.full_name, e.role, s.name, s.country
            HAVING SUM(a.overtime_minutes) / 60.0 >= :min_overtime_hours
            ORDER BY overtime_hours DESC
            LIMIT 25
        """,
    },
    "absenteeism_hotspots": {
        "description": "Sites with the highest absent + late rate over the lookback window. "
                       "Use to spot operational hot-spots needing intervention.",
        "params": {"days_back": {"default": 30, "description": "Lookback window in days."}},
        "sql": """
            SELECT s.name AS site_name, s.country, s.region,
                   COUNT(a.id) AS total_attendance_records,
                   SUM(CASE WHEN a.status = 'absent' THEN 1 ELSE 0 END) AS absent_count,
                   ROUND(100.0 * SUM(CASE WHEN a.status = 'absent' THEN 1 ELSE 0 END)
                         / NULLIF(COUNT(a.id), 0), 2) AS absent_pct,
                   SUM(CASE WHEN a.status = 'late' THEN 1 ELSE 0 END) AS late_count
            FROM attendance a
            JOIN shifts sh ON sh.id = a.shift_id
            JOIN sites s ON s.id = sh.site_id
            WHERE sh.shift_date >= date_sub(current_date(), :days_back)
            GROUP BY s.id, s.name, s.country, s.region
            ORDER BY absent_pct DESC NULLS LAST
            LIMIT 15
        """,
    },
    "expiring_certifications": {
        "description": "Employees with skill certifications expiring within the next N days. "
                       "Critical for compliance and roster planning.",
        "params": {"days_ahead": {"default": 30, "description": "Look-ahead window in days."}},
        "sql": """
            SELECT e.full_name, e.role, s.name AS site_name, s.country,
                   sc.skill_name, sc.certified_until,
                   datediff(sc.certified_until, current_date()) AS days_until_expiry
            FROM skill_certifications sc
            JOIN employees e ON e.id = sc.employee_id
            JOIN sites s ON s.id = e.site_id
            WHERE sc.certified_until BETWEEN current_date()
                  AND date_add(current_date(), :days_ahead)
            ORDER BY sc.certified_until ASC
            LIMIT 50
        """,
    },
    "headcount_by_site": {
        "description": "Active employee headcount per site with employment-type breakdown. "
                       "Use for capacity planning and workforce snapshots.",
        "params": {"country": {"default": None, "description": "Optional 'SG' or 'AU' filter."}},
        "sql": """
            SELECT s.name AS site_name, s.country, s.region,
                   COUNT(e.id) AS total_headcount,
                   SUM(CASE WHEN e.employment_type = 'full_time' THEN 1 ELSE 0 END) AS full_time,
                   SUM(CASE WHEN e.employment_type = 'part_time' THEN 1 ELSE 0 END) AS part_time,
                   SUM(CASE WHEN e.employment_type = 'contract'  THEN 1 ELSE 0 END) AS contract,
                   s.min_headcount, s.max_headcount
            FROM sites s
            LEFT JOIN employees e ON e.site_id = s.id
            WHERE (:country IS NULL OR s.country = :country)
            GROUP BY s.id, s.name, s.country, s.region, s.min_headcount, s.max_headcount
            ORDER BY s.country, s.name
        """,
    },
    "leave_concentration": {
        "description": "Upcoming days where many employees at the same site are simultaneously on approved "
                       "leave (operational risk).",
        "params": {
            "days_ahead": {"default": 14, "description": "Look-ahead window in days."},
            "min_concurrent": {"default": 3, "description": "Minimum people on leave the same day to flag."},
        },
        "sql": """
            WITH expanded AS (
              SELECT lr.employee_id, e.site_id,
                     explode(sequence(lr.start_date, lr.end_date, interval 1 day)) AS d
              FROM leave_requests lr
              JOIN employees e ON e.id = lr.employee_id
              WHERE lr.status = 'approved'
                AND lr.end_date >= current_date()
                AND lr.start_date <= date_add(current_date(), :days_ahead)
            )
            SELECT s.name AS site_name, s.country, ex.d AS leave_date,
                   COUNT(*) AS people_on_leave
            FROM expanded ex
            JOIN sites s ON s.id = ex.site_id
            WHERE ex.d BETWEEN current_date() AND date_add(current_date(), :days_ahead)
            GROUP BY s.name, s.country, ex.d
            HAVING COUNT(*) >= :min_concurrent
            ORDER BY people_on_leave DESC, leave_date
            LIMIT 50
        """,
    },
    "attendance_trend_by_country": {
        "description": "Daily attendance status breakdown by country over the window, to spot rising "
                       "absenteeism or late-arrival trends.",
        "params": {"days_back": {"default": 30, "description": "Lookback window in days."}},
        "sql": """
            SELECT s.country, sh.shift_date,
                   SUM(CASE WHEN a.status = 'present'   THEN 1 ELSE 0 END) AS present_n,
                   SUM(CASE WHEN a.status = 'late'      THEN 1 ELSE 0 END) AS late_n,
                   SUM(CASE WHEN a.status = 'absent'    THEN 1 ELSE 0 END) AS absent_n,
                   SUM(CASE WHEN a.status = 'early_out' THEN 1 ELSE 0 END) AS early_out_n
            FROM attendance a
            JOIN shifts sh ON sh.id = a.shift_id
            JOIN sites s ON s.id = sh.site_id
            WHERE sh.shift_date >= date_sub(current_date(), :days_back)
            GROUP BY s.country, sh.shift_date
            ORDER BY sh.shift_date, s.country
        """,
    },
}


POLICIES = {
    "overtime_policy.md": """
Overtime Policy. Weekly hour caps: Singapore (SG) non-managerial employees may not exceed 72 hours of total
work (regular + overtime) in any consecutive week; overtime capped at 72 hours per month per individual.
Australia (AU) full-time security operatives scheduled to 38 ordinary hours per week; total weekly hours
should not exceed 50 except in declared incident response.
Internal intervention thresholds: rolling 7 days >= 8 OT hours -> roster reviewer notified;
rolling 14 days >= 15 OT hours -> mandatory rest day in next 7 days;
rolling 30 days >= 40 OT hours -> wellbeing check + redistribution required.
A site is flagged red when more than 20% of its workforce crosses the rolling 14-day threshold.
""",
    "scheduling_guidelines.md": """
Scheduling Guidelines. A shift is understaffed when assigned headcount is below the shift's required_headcount;
flag this at least 48 hours ahead. Coverage hierarchy when a gap is detected: 1) voluntary pickup at same site,
2) cross-site loan within region, 3) inter-region loan within country, 4) agency/contract pool. Inter-country
transfers are not permitted for routine coverage. Shift patterns: Morning 06:00-14:00, Evening 14:00-22:00,
Night 22:00-06:00. Mandatory rest of at least 11 hours between consecutive shifts; night-to-morning back-to-backs
are prohibited. Leave concentration: if three or more employees at the same site are on approved leave on the
same day within the next 14 days, pre-build coverage before approving further leave.
""",
    "incident_intervention_playbook.md": """
Incident & Intervention Playbook. Trigger conditions over a rolling 30-day window: absenteeism rate >= 12%,
late-arrival rate >= 18%, two consecutive weeks of declining attendance, or open roster gaps within 48 hours
exceeding 10% of required headcount. Tier 1 (advisory): coaching summary to site supervisor + regional ops
manager. Tier 2 (intervention): temporary roster reinforcement, borrow up to 3 employees from adjacent sites
for 14 days; wellbeing review for anyone above the 30-day overtime threshold. Tier 3 (escalation): escalate to
country HR for structural review (chronic understaffing beyond 14 days, repeated cert expiries, attrition above
8% in trailing quarter). Every Tier 2/3 action must be logged in the operations log within 24 hours.
""",
    "certification_requirements.md": """
Certification Requirements. Renewal lead time alerts: T-60 days advisory to supervisor; T-30 days blocking
notice (employee should not be rostered to shifts requiring the expiring certification after expiry);
T-7 days escalation to country HR. When a required certification expires the employee is removed from the
eligible pool for shifts depending on that cert, creating downstream understaffing risk, so renewal planning
should be done together with roster planning.
""",
}


def coerce_default(value):
    """Translate string defaults like 'tomorrow' into real values."""
    if value == "tomorrow":
        return (date.today() + timedelta(days=1)).isoformat()
    if value == "today":
        return date.today().isoformat()
    return value


def list_metrics():
    return [
        {"name": name,
         "description": " ".join(spec["description"].split()),
         "params": {p: dict(pspec) for p, pspec in spec["params"].items()}}
        for name, spec in METRICS.items()
    ]


def policy_search(query: str, k: int = 4) -> list[dict]:
    """Naive keyword search over the policy docs. Returns top-k chunks."""
    q = set(re.findall(r"[a-z]{3,}", query.lower()))
    scored = []
    for source, text in POLICIES.items():
        for chunk in re.split(r"(?<=[.])\s+", text.strip()):
            words = set(re.findall(r"[a-z]{3,}", chunk.lower()))
            score = len(q & words)
            if score:
                scored.append((score, source, chunk.strip()))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [{"source": s, "content": c, "score": float(sc)} for sc, s, c in scored[:k]]
