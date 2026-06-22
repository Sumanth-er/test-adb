# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Setup demo data (OPTIONAL)
# MAGIC
# MAGIC Builds the 7 workforce tables in `{catalog}.{schema}` with synthetic data,
# MAGIC so the agent notebook (`01_workforce_agent`) runs end-to-end.
# MAGIC
# MAGIC **Skip this notebook if your schema already contains compatible tables**
# MAGIC (`sites`, `employees`, `shifts`, `roster_assignments`, `attendance`,
# MAGIC `leave_requests`, `skill_certifications`).
# MAGIC
# MAGIC This is a port of the original project's `app/db/seed.py` (Postgres ->
# MAGIC Unity Catalog / Delta). It deliberately injects signal — a few
# MAGIC understaffed "problem sites" in the future, soon-to-expire certifications,
# MAGIC overtime, and leave concentration — so the agent has something to find.

# COMMAND ----------

dbutils.widgets.text("catalog", "main", "Unity Catalog")
dbutils.widgets.text("schema", "workforce", "Schema")

catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()

# Uncomment if you have privileges to create the catalog:
# spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {schema}")
print(f"Writing demo data into {catalog}.{schema}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate rows (pure Python, seeded for reproducibility)

# COMMAND ----------

import random
from datetime import date, datetime, time, timedelta

random.seed(42)
today = date.today()

SITES_SG = [
    ("Changi Terminal 1", "Changi"), ("Changi Terminal 3", "Changi"),
    ("Marina Bay Financial Centre", "Central"), ("Raffles Place Tower", "Central"),
    ("Jurong East Megamall", "West"), ("Tuas Industrial Park", "West"),
    ("Woodlands Checkpoint", "North"), ("Tampines Hub", "East"),
    ("Sentosa Resorts", "South"), ("PSA Pasir Panjang Terminal", "South"),
    ("Singapore Expo", "East"), ("OneNorth Biopolis", "Central"),
]
SITES_AU = [
    ("Sydney CBD Tower", "NSW"), ("Sydney Airport T1", "NSW"),
    ("Parramatta Westfield", "NSW"), ("Melbourne Southern Cross", "VIC"),
    ("Melbourne Docklands", "VIC"), ("Brisbane Queen Street", "QLD"),
    ("Gold Coast Convention Centre", "QLD"), ("Perth CBD Plaza", "WA"),
    ("Perth Port Fremantle", "WA"), ("Adelaide Convention", "SA"),
    ("Canberra Parliament Precinct", "ACT"), ("Hobart Salamanca", "TAS"),
]
ROLES = ["Security Officer", "Senior Security Officer", "Supervisor",
         "Team Lead", "Operations Coordinator"]
SKILLS = ["First Aid", "Fire Warden", "CCTV Operations", "Access Control",
          "Crowd Management", "Defensive Driving"]
# (code, start, end, base_required)
SHIFT_TYPES = [("M", "06:00:00", "14:00:00", 8),
               ("E", "14:00:00", "22:00:00", 8),
               ("N", "22:00:00", "06:00:00", 8)]

FIRST = ["Wei", "Mei", "Arjun", "Priya", "Daniel", "Sarah", "Hao", "Ling",
         "James", "Olivia", "Muhammad", "Aisha", "Ethan", "Chloe", "Raj",
         "Anita", "Marcus", "Grace", "Kenji", "Yuki", "Liam", "Emma", "Noah",
         "Ava", "Lucas", "Mia", "Adam", "Nadia", "Siti", "Kumar"]
LAST = ["Tan", "Lim", "Lee", "Wong", "Ng", "Chen", "Kumar", "Singh", "Smith",
        "Jones", "Brown", "Wilson", "Nguyen", "Rahman", "Ali", "Goh", "Ong",
        "Teo", "Koh", "Chua", "Patel", "Sharma", "Davies", "Taylor", "Martin",
        "Yeo", "Sim", "Low", "Ho", "Fernandez"]


def rand_name():
    return f"{random.choice(FIRST)} {random.choice(LAST)}"


def parse_t(s):
    h, m, _ = s.split(":")
    return time(int(h), int(m))


# --- Sites ---
sites = []          # (id, name, country, region, min_headcount, max_headcount)
sid = 1
for name, region in SITES_SG:
    sites.append((sid, name, "SG", region, random.randint(4, 8), random.randint(15, 25)))
    sid += 1
for name, region in SITES_AU:
    sites.append((sid, name, "AU", region, random.randint(4, 8), random.randint(15, 25)))
    sid += 1

# --- Employees ---
employees = []      # (id, full_name, role, site_id, employment_type, hire_date, hourly_rate, max_weekly_hours)
emp_by_site = {}
eid = 1
for (s_id, s_name, country, region, min_hc, max_hc) in sites:
    for _ in range(random.randint(20, 40)):
        role = random.choices(ROLES, weights=[0.55, 0.2, 0.1, 0.1, 0.05])[0]
        hire = today - timedelta(days=random.randint(30, 8 * 365))
        emp_type = random.choices(["full_time", "part_time", "contract"],
                                  weights=[0.7, 0.2, 0.1])[0]
        rate = round(random.uniform(15.0, 40.0), 2)
        weekly_cap = 44 if emp_type == "full_time" else (28 if emp_type == "part_time" else 40)
        employees.append((eid, rand_name(), role, s_id, emp_type, hire, rate, weekly_cap))
        emp_by_site.setdefault(s_id, []).append(eid)
        eid += 1

# --- Skill certifications (15% expire within 30 days = signal) ---
certs = []          # (id, employee_id, skill_name, certified_until)
cid = 1
for (e_id, *_rest) in employees:
    for skill in random.sample(SKILLS, k=random.randint(1, 3)):
        if random.random() < 0.15:
            until = today + timedelta(days=random.randint(1, 30))
        else:
            until = today + timedelta(days=random.randint(90, 730))
        certs.append((cid, e_id, skill, until))
        cid += 1

# --- Shifts: 30 past days + 14 future days ---
shifts = []         # (id, site_id, shift_date, shift_type, required_headcount, start_time, end_time)
shid = 1
for (s_id, s_name, country, region, min_hc, max_hc) in sites:
    for d_off in range(-30, 14):
        sd = today + timedelta(days=d_off)
        for code, st, et, base_req in SHIFT_TYPES:
            req = max(min_hc // 2, base_req + random.randint(-2, 2))
            shifts.append((shid, s_id, sd, code, req, st, et))
            shid += 1

# --- Leave requests ---
leaves = []         # (id, employee_id, start_date, end_date, leave_type, status)
lid = 1
approved_leave = {}  # employee_id -> list[(start, end)]
for (e_id, *_rest) in employees:
    for _ in range(random.choices([0, 1, 2, 3], weights=[0.55, 0.25, 0.15, 0.05])[0]):
        start = today + timedelta(days=random.randint(-25, 13))
        dur = random.randint(1, 5)
        end = start + timedelta(days=dur)
        status = random.choices(["approved", "pending", "rejected"],
                                weights=[0.8, 0.15, 0.05])[0]
        leaves.append((lid, e_id, start, end, random.choice(["annual", "sick", "unpaid", "training"]), status))
        if status == "approved":
            approved_leave.setdefault(e_id, []).append((start, end))
        lid += 1


def on_leave(e_id, d):
    for s, e in approved_leave.get(e_id, []):
        if s <= d <= e:
            return True
    return False


# --- Roster assignments + attendance ---
assignments = []    # (id, shift_id, employee_id, status, assigned_at)
attendance = []     # (id, employee_id, shift_id, clock_in, clock_out, status, overtime_minutes)
problem_sites = set(random.sample([s[0] for s in sites], k=3))
now = datetime.now()
raid = 1
attid = 1

for (sh_id, s_id, sd, code, req, st, et) in shifts:
    pool = emp_by_site.get(s_id, [])
    available = [e for e in pool if not on_leave(e, sd)]
    random.shuffle(available)

    target = req
    if s_id in problem_sites and sd > today:   # leave future gaps at problem sites
        target = max(1, req - random.randint(1, 3))

    for e_id in available[:target]:
        assignments.append((raid, sh_id, e_id, "scheduled", now))
        raid += 1

        if sd < today:   # attendance only for past shifts
            start_dt = datetime.combine(sd, parse_t(st))
            et_t = parse_t(et)
            end_day = sd if et_t > parse_t(st) else sd + timedelta(days=1)
            end_dt = datetime.combine(end_day, et_t)

            if s_id in problem_sites:
                status = random.choices(["present", "late", "absent", "early_out"],
                                        weights=[0.55, 0.25, 0.15, 0.05])[0]
            else:
                status = random.choices(["present", "late", "absent", "early_out"],
                                        weights=[0.82, 0.10, 0.05, 0.03])[0]

            clock_in = clock_out = None
            ot = 0
            if status == "absent":
                pass
            elif status == "late":
                clock_in = start_dt + timedelta(minutes=random.randint(10, 60))
                clock_out = end_dt + timedelta(minutes=random.randint(-5, 30))
                if clock_out > end_dt:
                    ot = int((clock_out - end_dt).total_seconds() // 60)
            elif status == "early_out":
                clock_in = start_dt + timedelta(minutes=random.randint(-5, 10))
                clock_out = end_dt - timedelta(minutes=random.randint(30, 90))
            else:  # present
                clock_in = start_dt + timedelta(minutes=random.randint(-10, 8))
                ot = random.choice([0, 0, 0, 15, 30, 60, 90, 120])
                clock_out = end_dt + timedelta(minutes=ot)

            attendance.append((attid, e_id, sh_id, clock_in, clock_out, status, ot))
            attid += 1

print(f"sites={len(sites)} employees={len(employees)} certs={len(certs)} "
      f"shifts={len(shifts)} leaves={len(leaves)} "
      f"assignments={len(assignments)} attendance={len(attendance)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write to Delta tables in Unity Catalog

# COMMAND ----------

from pyspark.sql.types import (
    StructType, StructField, IntegerType, StringType, DateType,
    TimestampType, DoubleType,
)


def write_table(rows, name, schema_struct):
    (spark.createDataFrame(rows, schema_struct)
          .write.mode("overwrite").option("overwriteSchema", "true")
          .saveAsTable(f"{catalog}.{schema}.{name}"))
    print(f"  wrote {catalog}.{schema}.{name}  ({len(rows)} rows)")


write_table(sites, "sites", StructType([
    StructField("id", IntegerType()), StructField("name", StringType()),
    StructField("country", StringType()), StructField("region", StringType()),
    StructField("min_headcount", IntegerType()), StructField("max_headcount", IntegerType()),
]))

write_table(employees, "employees", StructType([
    StructField("id", IntegerType()), StructField("full_name", StringType()),
    StructField("role", StringType()), StructField("site_id", IntegerType()),
    StructField("employment_type", StringType()), StructField("hire_date", DateType()),
    StructField("hourly_rate", DoubleType()), StructField("max_weekly_hours", IntegerType()),
]))

write_table(certs, "skill_certifications", StructType([
    StructField("id", IntegerType()), StructField("employee_id", IntegerType()),
    StructField("skill_name", StringType()), StructField("certified_until", DateType()),
]))

write_table(shifts, "shifts", StructType([
    StructField("id", IntegerType()), StructField("site_id", IntegerType()),
    StructField("shift_date", DateType()), StructField("shift_type", StringType()),
    StructField("required_headcount", IntegerType()),
    StructField("start_time", StringType()), StructField("end_time", StringType()),
]))

write_table(leaves, "leave_requests", StructType([
    StructField("id", IntegerType()), StructField("employee_id", IntegerType()),
    StructField("start_date", DateType()), StructField("end_date", DateType()),
    StructField("leave_type", StringType()), StructField("status", StringType()),
]))

write_table(assignments, "roster_assignments", StructType([
    StructField("id", IntegerType()), StructField("shift_id", IntegerType()),
    StructField("employee_id", IntegerType()), StructField("status", StringType()),
    StructField("assigned_at", TimestampType()),
]))

write_table(attendance, "attendance", StructType([
    StructField("id", IntegerType()), StructField("employee_id", IntegerType()),
    StructField("shift_id", IntegerType()), StructField("clock_in", TimestampType()),
    StructField("clock_out", TimestampType()), StructField("status", StringType()),
    StructField("overtime_minutes", IntegerType()),
]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sanity check

# COMMAND ----------

for t in ["sites", "employees", "shifts", "roster_assignments",
          "attendance", "leave_requests", "skill_certifications"]:
    n = spark.table(f"{catalog}.{schema}.{t}").count()
    print(f"{t:24s} {n:>8,} rows")

print("\nDone. Now open 01_workforce_agent and point it at this catalog/schema.")
