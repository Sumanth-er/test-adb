# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Deploy the agent to Model Serving (REST API)
# MAGIC
# MAGIC Wraps the agent from `01_workforce_agent` as an **MLflow `ChatAgent`**,
# MAGIC logs it to Unity Catalog, and deploys it with the **Mosaic AI Agent
# MAGIC Framework** (`databricks-agents`). The result is a REST endpoint — the
# MAGIC replacement for the original FastAPI backend — plus a built-in review app.
# MAGIC
# MAGIC The agent definition lives in two plain files next to this notebook
# MAGIC (so it can be packaged and served without notebook state):
# MAGIC * `workforce_metrics.py`     — the governed metrics + policy KB (Spark-free)
# MAGIC * `workforce_chat_agent.py`  — the `ChatAgent` (`run_agent` + `set_model`)
# MAGIC
# MAGIC > **Why a SQL Warehouse?** Serving containers have no SparkSession, so the
# MAGIC > deployed metric tool runs its SQL on a **SQL Warehouse** via the Statement
# MAGIC > Execution API. You therefore need a `warehouse_id`, and the principal that
# MAGIC > deploys must have `SELECT` on the tables in `{catalog}.{schema}`.

# COMMAND ----------

# MAGIC %pip install -qU mlflow databricks-agents databricks-langchain "langchain>=1.0" databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Config

# COMMAND ----------

dbutils.widgets.text("catalog", "main", "Unity Catalog")
dbutils.widgets.text("schema", "workforce", "Schema")
dbutils.widgets.text("llm_endpoint", "databricks-claude-3-7-sonnet", "LLM serving endpoint")
dbutils.widgets.text("warehouse_id", "", "SQL Warehouse ID (for the metric tool)")
dbutils.widgets.text("model_name", "workforce_agent", "Registered model name")

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
LLM_ENDPOINT = dbutils.widgets.get("llm_endpoint").strip()
WAREHOUSE_ID = dbutils.widgets.get("warehouse_id").strip()
UC_MODEL_NAME = f"{CATALOG}.{SCHEMA}.{dbutils.widgets.get('model_name').strip()}"

assert WAREHOUSE_ID, "Set the warehouse_id widget (Databricks SQL > Warehouses > pick one > copy its ID)."

MODEL_CONFIG = {
    "llm_endpoint": LLM_ENDPOINT,
    "warehouse_id": WAREHOUSE_ID,
    "catalog": CATALOG,
    "schema": SCHEMA,
}
print("Will register as:", UC_MODEL_NAME)
print("Model config    :", MODEL_CONFIG)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log the model (MLflow "models from code")
# MAGIC
# MAGIC `input_example` makes MLflow run one real prediction during logging, so this
# MAGIC cell doubles as an end-to-end smoke test (it actually calls the LLM + the
# MAGIC SQL Warehouse). Declaring `resources` is what gives the *deployed* endpoint
# MAGIC automatic credentials to the LLM endpoint and the warehouse.

# COMMAND ----------

import mlflow
from mlflow.models.resources import DatabricksServingEndpoint, DatabricksSQLWarehouse

mlflow.set_registry_uri("databricks-uc")

input_example = {"messages": [
    {"role": "user", "content": "Which sites are at risk of understaffing tomorrow?"}
]}

with mlflow.start_run(run_name="workforce_agent"):
    logged = mlflow.pyfunc.log_model(
        name="workforce_agent",                    # MLflow 3.x. On 2.x use: artifact_path="workforce_agent"
        python_model="workforce_chat_agent.py",    # models-from-code entry point
        code_paths=["workforce_metrics.py"],       # extra module to package
        model_config=MODEL_CONFIG,
        input_example=input_example,
        resources=[
            DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
            DatabricksSQLWarehouse(warehouse_id=WAREHOUSE_ID),
        ],
        pip_requirements=[
            "mlflow",
            "databricks-agents",
            "databricks-langchain",
            "langchain>=1.0",
            "langgraph",
            "databricks-sdk",
        ],
    )

print("Logged:", logged.model_uri)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register to Unity Catalog

# COMMAND ----------

registered = mlflow.register_model(logged.model_uri, UC_MODEL_NAME)
print(f"Registered {UC_MODEL_NAME} version {registered.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Deploy to Model Serving
# MAGIC Provisioning takes a few minutes (the cell returns immediately; the endpoint
# MAGIC finishes spinning up in the background).

# COMMAND ----------

from databricks import agents

deployment = agents.deploy(UC_MODEL_NAME, int(registered.version), scale_to_zero=True)
print("Endpoint name :", deployment.endpoint_name)
print("Review app    :", getattr(deployment, "review_app_url", "see Serving UI"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Query it over REST
# MAGIC Run this **after** the endpoint reports `Ready` in the Serving UI.

# COMMAND ----------

from mlflow.deployments import get_deploy_client

client = get_deploy_client("databricks")
resp = client.predict(
    endpoint=deployment.endpoint_name,
    inputs={"messages": [
        {"role": "user", "content": "Where are overtime risks increasing, and what does policy require?"}
    ]},
)
print(resp["messages"][-1]["content"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Notes
# MAGIC * **Same brain as notebook 01** — identical prompt, metrics and tools. The
# MAGIC   only change is the metric tool runs on a SQL Warehouse instead of `spark`.
# MAGIC * **Call from anywhere** — any HTTP client can `POST` to
# MAGIC   `https://<workspace-host>/serving-endpoints/<endpoint_name>/invocations`
# MAGIC   with a Bearer token and `{"messages":[{"role":"user","content":"..."}]}`.
# MAGIC * **Permissions** — the deploying principal needs `SELECT` on the tables and
# MAGIC   `CAN QUERY` on the LLM endpoint; both are wired via the declared `resources`.
# MAGIC * **Tear down** — `agents.delete_deployment(UC_MODEL_NAME)` removes the endpoint.
