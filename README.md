# Workforce Agent — Databricks edition

A **simplified** Databricks port of [`manage-agent`](https://github.com/Sumanth-er/manage-agent)
(the "Workforce & Rostering Intelligence Copilot").

The original was a FastAPI + React app backed by Postgres. This version is
**notebooks only, no frontend**. The agent runs inside a Databricks notebook,
talks to a **Databricks Model Serving** LLM endpoint, and queries **your data
in Unity Catalog** (`{catalog}.{schema}.*`) through a small governed
"semantic layer" of SQL metrics.

## What the agent does

It answers operational questions like:

- *Which sites are at risk of understaffing tomorrow?*
- *Where are overtime risks increasing, and what does policy require?*
- *Which certifications expire in the next 30 days?*

It does this with **3 tools** (kept deliberately basic):

| Tool | Purpose |
|---|---|
| `list_available_metrics` | Returns the catalog of governed metrics it may run |
| `query_workforce_metric` | Runs one named metric (parameterised Spark SQL) — the LLM never writes free-form SQL |
| `search_policies`        | Keyword search over policy docs ("why is this risky / what action to take") |

> Simplifications vs. the original: no FastAPI, no React, no pgvector. RAG is
> replaced by a tiny in-notebook keyword search so there is **no vector-search
> infrastructure to stand up**. The semantic-layer SQL was rewritten from
> Postgres to Spark SQL.

## Files

```
databricks_workforce_agent/
├── 00_setup_demo_data.py     # OPTIONAL — builds the 7 demo tables in {catalog}.{schema}
├── 01_workforce_agent.py     # THE agent: metrics + tools + LLM + create_agent + examples
├── 02_deploy_model_serving.py# OPTIONAL — deploy the agent as a REST endpoint (Model Serving)
├── workforce_metrics.py      # shared, Spark-free metrics + policy KB (used by 02)
├── workforce_chat_agent.py   # the MLflow ChatAgent that gets packaged & served (used by 02)
└── README.md
```

### Deploying as a REST API (notebook 02)

`02_deploy_model_serving.py` wraps the agent as an **MLflow `ChatAgent`** and
deploys it with the Mosaic AI Agent Framework (`databricks-agents`) — the
REST replacement for the original FastAPI backend. Two things to know:

* It needs a **SQL Warehouse ID** (set the `warehouse_id` widget). Serving
  containers have no SparkSession, so the deployed metric tool runs its SQL on a
  warehouse via the Statement Execution API (auto-authenticated through the
  declared `resources`). The agent's behaviour is otherwise identical to 01.
* The deploying principal needs `SELECT` on the tables in `{catalog}.{schema}`.

Once deployed, any client can call
`POST https://<host>/serving-endpoints/<endpoint>/invocations` with
`{"messages":[{"role":"user","content":"..."}]}`.

## Expected tables (in `{catalog}.{schema}`)

`sites`, `employees`, `shifts`, `roster_assignments`, `attendance`,
`leave_requests`, `skill_certifications`.

If your schema already has these (with compatible columns), **skip notebook 00**
and just point notebook 01's `catalog` / `schema` widgets at it. If not, run
`00_setup_demo_data.py` once to generate synthetic data.

## How to run

1. Import this folder into your Databricks workspace (Repos / Git folder, or
   upload the two `.py` files — they are in Databricks *source* format).
2. Attach to a cluster running **DBR 14.1+** (needed for parameterised
   `spark.sql(..., args=...)`) with Unity Catalog enabled.
3. (Optional) Open **`00_setup_demo_data.py`**, set the `catalog` / `schema`
   widgets, **Run All**.
4. Open **`01_workforce_agent.py`**, set the `catalog`, `schema`, and
   `llm_endpoint` widgets, **Run All**. Try your own questions in the last cell.

## LLM endpoint

The `llm_endpoint` widget defaults to a Databricks-hosted **Claude** foundation
model (`databricks-claude-3-7-sonnet`). The notebook prints the serving
endpoints available in your workspace — if that one isn't present, switch the
widget to any chat endpoint you do have (e.g.
`databricks-meta-llama-3-3-70b-instruct`).
