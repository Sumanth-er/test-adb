# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Workforce Agent
# MAGIC
# MAGIC A **simplified** Databricks port of the `manage-agent` "Workforce &
# MAGIC Rostering Intelligence Copilot". No frontend — the agent runs right here.
# MAGIC
# MAGIC * **LLM**  — a Databricks Model Serving endpoint (`ChatDatabricks`)
# MAGIC * **Data** — your Unity Catalog schema `{catalog}.{schema}.*`
# MAGIC * **Agent** — LangChain 1.0 `create_agent` (a ReAct tool-loop) with 3 tools:
# MAGIC   1. `list_available_metrics` — the governed metric catalog
# MAGIC   2. `query_workforce_metric` — runs one parameterised Spark-SQL metric (no free-form SQL from the LLM)
# MAGIC   3. `search_policies` — keyword search over policy docs (the "why / what to do")
# MAGIC
# MAGIC Requires **DBR 14.1+** (parameterised `spark.sql(..., args=...)`) and
# MAGIC Unity Catalog. Run `00_setup_demo_data` first if your schema is empty.

# COMMAND ----------

# MAGIC %pip install -qU "langchain>=1.0" databricks-langchain

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Config

# COMMAND ----------

dbutils.widgets.text("catalog", "main", "Unity Catalog")
dbutils.widgets.text("schema", "workforce", "Schema")
dbutils.widgets.text("llm_endpoint", "databricks-claude-3-7-sonnet", "LLM serving endpoint")

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
LLM_ENDPOINT = dbutils.widgets.get("llm_endpoint").strip()

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")
print(f"Data    : {CATALOG}.{SCHEMA}")
print(f"LLM     : {LLM_ENDPOINT}")

# Show which chat endpoints exist in this workspace (helps if the default is missing).
try:
    from databricks.sdk import WorkspaceClient
    eps = [e.name for e in WorkspaceClient().serving_endpoints.list()]
    print("\nServing endpoints available here:")
    for e in eps:
        print("  -", e)
    if LLM_ENDPOINT not in eps:
        print(f"\n!! '{LLM_ENDPOINT}' not found above — set the 'llm_endpoint' widget "
              f"to one that is (e.g. databricks-meta-llama-3-3-70b-instruct).")
except Exception as e:
    print("(could not list endpoints:", e, ")")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Semantic layer — governed metrics
# MAGIC
# MAGIC Ported from the original `metrics.yml` (Postgres -> Spark SQL). The agent
# MAGIC can only run these named metrics; it never writes SQL itself. Parameters
# MAGIC are bound safely via `spark.sql(sql, args=...)`.

# COMMAND ----------

from datetime import date, timedelta
import json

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


def _coerce_default(value):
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
         "params": {p: {k: v for k, v in pspec.items()} for p, pspec in spec["params"].items()}}
        for name, spec in METRICS.items()
    ]


def run_metric(metric_name: str, params: dict | None = None) -> dict:
    params = params or {}
    if metric_name not in METRICS:
        return {"error": f"Unknown metric '{metric_name}'. Available: {list(METRICS)}"}

    spec = METRICS[metric_name]
    resolved = {}
    for pname, pspec in spec["params"].items():
        if params.get(pname) is not None:
            resolved[pname] = params[pname]
        elif "default" in pspec:
            resolved[pname] = _coerce_default(pspec["default"])
        else:
            resolved[pname] = None

    pdf = spark.sql(spec["sql"], args=resolved).limit(51).toPandas()
    rows = json.loads(pdf.to_json(orient="records", date_format="iso"))
    truncated = len(rows) > 50
    rows = rows[:50]
    return {"metric": metric_name, "params": resolved, "columns": list(pdf.columns),
            "row_count": len(rows), "rows": rows, "truncated": truncated}


# Quick smoke test
print(json.dumps(list_metrics()[0], indent=2))
print(json.dumps(run_metric("headcount_by_site", {"country": "SG"})["rows"][:2], indent=2, default=str))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Policy knowledge base (lightweight)
# MAGIC
# MAGIC The original used pgvector RAG. To keep this notebook self-contained we
# MAGIC embed the policy docs inline and do a simple keyword search — enough for
# MAGIC the agent to ground "why is this risky / what should we do" answers. Swap
# MAGIC in Databricks Vector Search later if you want semantic retrieval.

# COMMAND ----------

import re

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


print(json.dumps(policy_search("overtime cap mandatory rest", k=2), indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tools

# COMMAND ----------

from typing import Any
from langchain_core.tools import tool


@tool
def list_available_metrics() -> str:
    """Return the catalog of governed workforce metrics that can be queried.
    Always inspect this catalog before calling query_workforce_metric so you use
    real metric names and parameter names."""
    return json.dumps(list_metrics(), indent=2, default=str)


@tool
def query_workforce_metric(metric_name: str, params: dict[str, Any] | None = None) -> str:
    """Execute a named workforce metric from the semantic layer.

    Args:
        metric_name: Exact metric name from list_available_metrics().
        params: Parameter values for the metric. Omit or pass null to use defaults.

    Returns JSON: { metric, params, columns, row_count, rows }. Max 50 rows.
    """
    return json.dumps(run_metric(metric_name, params or {}), default=str)


@tool
def search_policies(query: str, k: int = 4) -> str:
    """Search the workforce policy & playbook knowledge base (overtime caps,
    scheduling rules, intervention playbook, certification rules). Use this when
    answering WHY something is risky or WHAT action to take.

    Returns a JSON list of {source, content, score}.
    """
    return json.dumps(policy_search(query, k), default=str)


ALL_TOOLS = [list_available_metrics, query_workforce_metric, search_policies]

# COMMAND ----------

# MAGIC %md
# MAGIC ## The agent

# COMMAND ----------

from databricks_langchain import ChatDatabricks
from langchain.agents import create_agent  # LangChain 1.0+

SYSTEM_PROMPT = """You are the Workforce & Rostering Intelligence Copilot for a security workforce
operator managing employees across Singapore and Australia.

You help operations leaders with: understaffing and rostering gaps, overtime exposure and burnout
risk, absenteeism and attendance trends, certification compliance, headcount and capacity planning,
and leave concentration risk.

You have THREE tools:
1. list_available_metrics - the catalog of governed analytics metrics. Call this first if unsure
   which metric to use.
2. query_workforce_metric - runs a named metric with parameters and returns structured rows.
   NEVER invent metric names or parameters; only use what list_available_metrics reports.
3. search_policies - searches the workforce policy knowledge base. Use it when the user asks WHY
   something is a risk or WHAT action to take.

RULES:
- Ground every numeric claim in tool output and cite the metric name you used.
- If a question is ambiguous about dates or scope, pick sensible defaults and state them.
- Be concise: lead with the headline finding, then a short supporting bullet list, then a
  recommended next action.
- Never fabricate site names, employee names, or numbers. If a metric returned zero rows, say so.
- When you cite a policy, quote the source filename returned by search_policies.
"""

llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0)
agent = create_agent(llm, tools=ALL_TOOLS, system_prompt=SYSTEM_PROMPT)


def run_agent(user_message: str, history: list[dict] | None = None) -> dict:
    """Run the agent once. Returns {'answer', 'trace'}."""
    messages = []
    for h in history or []:
        if h.get("role") == "user":
            messages.append(("human", h.get("content", "")))
        elif h.get("role") == "assistant":
            messages.append(("ai", h.get("content", "")))
    messages.append(("human", user_message))

    result = agent.invoke({"messages": messages})

    answer, trace = "", []
    for m in result.get("messages", []):
        for tc in (getattr(m, "tool_calls", None) or []):
            trace.append({"kind": "tool_call",
                          "name": tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", ""),
                          "args": tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})})
        if getattr(m, "type", "") == "tool":
            content = str(getattr(m, "content", ""))
            trace.append({"kind": "tool_result", "name": getattr(m, "name", ""),
                          "content": content[:2000] + (" …[truncated]" if len(content) > 2000 else "")})
        if getattr(m, "type", "") == "ai":
            c = getattr(m, "content", "")
            if isinstance(c, list):
                c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
            if c:
                answer = c
    return {"answer": answer, "trace": trace}


def ask(question: str):
    out = run_agent(question)
    print("Q:", question)
    print("\nA:", out["answer"])
    print("\n--- tool trace ---")
    for step in out["trace"]:
        if step["kind"] == "tool_call":
            print(f"  -> {step['name']}({json.dumps(step['args'])})")
        else:
            preview = step["content"][:200].replace("\n", " ")
            print(f"     {step['name']} => {preview}")
    return out

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it

# COMMAND ----------

_ = ask("Which sites are at risk of understaffing tomorrow?")

# COMMAND ----------

_ = ask("Where are overtime risks increasing in the last 14 days, and what does policy require us to do?")

# COMMAND ----------

_ = ask("Which skill certifications expire in the next 30 days, and why does that matter for rostering?")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Your turn
# MAGIC Edit the question below and run.

# COMMAND ----------

_ = ask("Give me a global headcount snapshot for Singapore.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Extending
# MAGIC * **Add a metric** — drop a new entry in `METRICS` (name, description,
# MAGIC   params, Spark SQL). The agent picks it up automatically.
# MAGIC * **Real semantic retrieval** — replace `search_policies` with a
# MAGIC   Databricks Vector Search index over a `policies` Delta table.
# MAGIC * **Serve it** — wrap `run_agent` in an MLflow `pyfunc` / `ChatAgent` and
# MAGIC   deploy to Model Serving for a REST endpoint (this replaces the original
# MAGIC   FastAPI backend).
