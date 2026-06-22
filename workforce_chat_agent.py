"""Self-contained MLflow ChatAgent for Databricks Model Serving.

This is the *deployable* version of the agent in `01_workforce_agent.py`. It is
loaded fresh inside a Model Serving container (logged via MLflow "models from
code" -> `mlflow.models.set_model`), so it must NOT depend on notebook state.

Key difference vs. the notebook agent:
  * A serving container has **no SparkSession**, so the metric tool cannot call
    `spark.sql`. Instead it runs the exact same SQL on a **SQL Warehouse** via the
    Databricks SQL Statement Execution API. When this model is deployed with the
    warehouse + LLM endpoint declared as `resources`, the SDK gets credentials
    automatically (no tokens in code).

Config (catalog / schema / llm_endpoint / warehouse_id) comes from
`mlflow.models.ModelConfig`, supplied by notebook 02 at log time.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Optional

import mlflow
from mlflow.models import ModelConfig
from mlflow.pyfunc import ChatAgent
from mlflow.types.agent import ChatAgentMessage, ChatAgentResponse

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementParameterListItem
from databricks_langchain import ChatDatabricks
from langchain.agents import create_agent
from langchain_core.tools import tool

from workforce_metrics import METRICS, list_metrics, policy_search, coerce_default

# --- Config -----------------------------------------------------------------
cfg = ModelConfig(development_config={
    "llm_endpoint": "databricks-claude-3-7-sonnet",
    "warehouse_id": "REPLACE_WITH_SQL_WAREHOUSE_ID",
    "catalog": "main",
    "schema": "workforce",
})
LLM_ENDPOINT = cfg.get("llm_endpoint")
WAREHOUSE_ID = cfg.get("warehouse_id")
CATALOG = cfg.get("catalog")
SCHEMA = cfg.get("schema")

_w = WorkspaceClient()  # auto-auth from the serving environment / notebook


# --- Metric execution against a SQL Warehouse -------------------------------
def _sql_type(v: Any) -> str:
    if v is None:
        return "STRING"
    if isinstance(v, bool):
        return "BOOLEAN"
    if isinstance(v, int):
        return "INT"
    if isinstance(v, float):
        return "DOUBLE"
    if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return "DATE"
    return "STRING"


def run_metric(metric_name: str, params: Optional[dict] = None) -> dict:
    params = params or {}
    if metric_name not in METRICS:
        return {"error": f"Unknown metric '{metric_name}'. Available: {list(METRICS)}"}

    spec = METRICS[metric_name]
    resolved = {}
    for pname, pspec in spec["params"].items():
        if params.get(pname) is not None:
            resolved[pname] = params[pname]
        elif "default" in pspec:
            resolved[pname] = coerce_default(pspec["default"])
        else:
            resolved[pname] = None

    sql_params = [
        StatementParameterListItem(name=k, value=(None if v is None else str(v)), type=_sql_type(v))
        for k, v in resolved.items()
    ]
    resp = _w.statement_execution.execute_statement(
        warehouse_id=WAREHOUSE_ID,
        catalog=CATALOG,
        schema=SCHEMA,
        statement=spec["sql"],
        parameters=sql_params,
        wait_timeout="50s",
    )
    state = resp.status.state.value if resp.status and resp.status.state else "UNKNOWN"
    if state != "SUCCEEDED":
        err = getattr(resp.status, "error", None)
        return {"error": f"Query did not succeed (state={state}): {getattr(err, 'message', err)}"}

    cols = [c.name for c in resp.manifest.schema.columns] if (resp.manifest and resp.manifest.schema) else []
    data = resp.result.data_array if (resp.result and resp.result.data_array) else []
    rows = [dict(zip(cols, r)) for r in data][:50]
    return {"metric": metric_name, "params": resolved, "columns": cols,
            "row_count": len(rows), "rows": rows, "truncated": len(data) > 50}


# --- Tools (identical surface to notebook 01) -------------------------------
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

_llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0)
_agent = create_agent(_llm, tools=ALL_TOOLS, system_prompt=SYSTEM_PROMPT)


def run_agent(user_message: str, history: list[dict] | None = None) -> dict:
    """Same contract as notebook 01: returns {'answer', 'trace'}."""
    messages = []
    for h in history or []:
        if h.get("role") == "user":
            messages.append(("human", h.get("content", "")))
        elif h.get("role") == "assistant":
            messages.append(("ai", h.get("content", "")))
    messages.append(("human", user_message))

    result = _agent.invoke({"messages": messages})

    answer, trace = "", []
    for m in result.get("messages", []):
        for tc in (getattr(m, "tool_calls", None) or []):
            trace.append({"kind": "tool_call",
                          "name": tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", ""),
                          "args": tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})})
        if getattr(m, "type", "") == "tool":
            content = str(getattr(m, "content", ""))
            trace.append({"kind": "tool_result", "name": getattr(m, "name", ""),
                          "content": content[:2000]})
        if getattr(m, "type", "") == "ai":
            c = getattr(m, "content", "")
            if isinstance(c, list):
                c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
            if c:
                answer = c
    return {"answer": answer, "trace": trace}


# --- MLflow ChatAgent wrapper -----------------------------------------------
class WorkforceChatAgent(ChatAgent):
    """Thin ChatAgent that delegates to run_agent()."""

    def predict(self, messages, context=None, custom_inputs=None) -> ChatAgentResponse:
        history = [{"role": m.role, "content": m.content or ""} for m in messages]
        user_msg = history.pop()["content"] if history else ""
        out = run_agent(user_msg, history)
        return ChatAgentResponse(messages=[
            ChatAgentMessage(role="assistant", content=out["answer"] or "(no answer)", id=str(uuid.uuid4()))
        ])


AGENT = WorkforceChatAgent()
mlflow.models.set_model(AGENT)
