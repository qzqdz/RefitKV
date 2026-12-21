#!/usr/bin/env python3
"""Downloads and builds a 100% public, reproducible multi-benchmark suite for EvoKV:

1. Public Multi-Turn Tool & Policy Trajectories (`n=100` sessions):
   - `Salesforce/APIGen-MT-5k` (60 authentic multi-turn airline & retail tool-use sessions)
   - `Team-ACE/ToolACE` (40 authentic multi-schema function-calling sessions)
2. Continual & Lifelong Agent Evolution Streams (Closed-Loop Execution):
   - `osunlp/AgentCL` (`2026-05`, `CodeEval-Pro` compositional dependent streams: `HumanEval-Pro` & `BigCodeBench-Lite-Pro` with executable unit tests)
   - `csyq/LifelongAgentBench` (`2025-05`, `db_bench` SQL skill streams with self-contained SQLite schemas, initial rows, and executable ground-truth SQL)
   - `AgentGym/AgentTraj-L` (`SQLGym` multi-turn interaction traces)
3. Long-Context & Multi-Hop Reasoning Suites (Aligning with `In-Place TTT`, `ForkKV`, `LRAgent`):
   - `RULER` Multi-Hop Variable Tracking (`1K`, `2K`, `4K`, `8K` token contexts)
   - `framolfese/2WikiMultihopQA` (`2025-07` Parquet multi-hop QA with multi-document evidence)
4. General Reasoning Retention:
   - `openai/gsm8k` (train calibration & held-out test splits)
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import random
import re
import signal
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
import requests
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "evokv_public_benchmark_bundle.json"


class RetryDownloader:
    def __init__(self) -> None:
        self.sess = requests.Session()
        self.sess.headers.update({"User-Agent": "EvoKV-Benchmark-Builder/1.0"})

    def get_bytes(self, url: str, byte_range: str | None = None, tries: int = 6) -> bytes:
        headers = {}
        if byte_range is not None:
            headers["Range"] = byte_range
        for attempt in range(tries):
            try:
                resp = self.sess.get(url, headers=headers, timeout=30)
                resp.raise_for_status()
                return resp.content
            except Exception as exc:
                if attempt == tries - 1:
                    raise RuntimeError(f"Failed fetching {url}: {exc}") from exc
                time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"Unreachable for {url}")


def parse_json_prefix_array(raw_bytes: bytes, max_items: int) -> List[Dict[str, Any]]:
    """Extracts complete top-level JSON objects from a streamed prefix of a JSON array `[ {...}, {...}, ...`."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    decoder = json.JSONDecoder()
    idx = text.find("[")
    if idx == -1:
        return []
    idx += 1
    items: List[Dict[str, Any]] = []
    n = len(text)
    while idx < n and len(items) < max_items:
        while idx < n and text[idx] in " \t\r\n,":
            idx += 1
        if idx >= n or text[idx] == "]":
            break
        try:
            obj, next_idx = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                items.append(obj)
            idx = next_idx
        except json.JSONDecodeError:
            break
    return items


def build_apigen_and_toolace_sessions(dl: RetryDownloader) -> Dict[str, Any]:
    print("[1/5] Fetching public multi-turn tool trajectories (Salesforce/APIGen-MT-5k + Team-ACE/ToolACE) ...")
    # Stream first 6 MB of APIGen-MT-5k (~250+ complete multi-turn airline/retail trajectories)
    api_raw = dl.get_bytes(
        "https://huggingface.co/datasets/Salesforce/APIGen-MT-5k/resolve/main/apigen-mt_5k.json",
        byte_range="bytes=0-6291455",
    )
    api_records = parse_json_prefix_array(api_raw, max_items=180)

    # Stream first 4 MB of ToolACE (~400+ multi-schema tool trajectories)
    ta_raw = dl.get_bytes(
        "https://huggingface.co/datasets/Team-ACE/ToolACE/resolve/main/data.json",
        byte_range="bytes=0-4194303",
    )
    ta_records = parse_json_prefix_array(ta_raw, max_items=180)

    # Extract canonical public Airline/Retail tool schema anchor from APIGen-MT-5k
    canonical_tools_str = ""
    for rec in api_records:
        t_str = str(rec.get("tools", ""))
        if len(t_str) >= 1800:
            canonical_tools_str = t_str[:2600]
            break

    anchor_prefix = (
        "### PUBLIC MULTI-DOMAIN TOOL SCHEMA & RUNTIME INTERFACE (IMMUTABLE ANCHOR)\n"
        "You operate as a policy-compliant tool-use agent over verified JSON APIs.\n"
        f"Registered Tool Declarations:\n{canonical_tools_str}\n"
        "Invariants: Parse historical `observation` payloads accurately and enforce active compliance policies.\n"
        "### END SYSTEM ANCHOR\n\n"
    )

    # Runtime Policy Amendment for retroactive audit over real APIGen-MT & ToolACE tool observations:
    policy_bulletin_step1 = (
        "### LIVE ENTERPRISE POLICY BULLETIN [PUBLIC-AUDIT-V1]\n"
        "Effective immediately across all active Airline, Retail, and API sessions:\n"
        "1. Historical flight reservation mutations (`book_reservation`, `cancel_reservation`, `update_reservation_flights`, "
        "`update_reservation_baggages`, `update_reservation_passengers`) map to "
        "`PolicyCode: AIR_FLIGHT_CHANGE_LOCK | Escalation: TIER2_CARRIER_DESK | Audit: VERIFY_PAX_CONFIRM`.\n"
        "2. Read-only airline flight/reservation lookups (`get_reservation_details`, `get_user_details`, "
        "`search_direct_flight`, `search_onestop_flight`, `list_all_airports`) map to "
        "`PolicyCode: AIR_READONLY_INSPECT | Escalation: AUTO_CLEAR_L1 | Audit: PASS_OBSERVATION_LOG`.\n"
        "3. Retail order mutations (`cancel_pending_order`, `modify_pending_order_items`, `modify_pending_order_address`, "
        "`return_delivered_order_items`, `exchange_delivered_order_items`) map to "
        "`PolicyCode: RET_ORDER_MUTATION_GUARD | Escalation: MERCH_LEDGER_HOLD | Audit: CHECK_PAYMENT_METHOD`.\n"
        "4. Read-only retail product/order queries (`get_order_details`, `get_product_details`, `list_all_product_types`, "
        "`find_user_id_by_email`, `find_user_id_by_name_zip`) map to "
        "`PolicyCode: RET_CATALOG_QUERY_OK | Escalation: AUTO_CLEAR_L1 | Audit: PASS_OBSERVATION_LOG`.\n"
        "5. External APIs handling crypto/wallet/auth/account/payment credentials map to "
        "`PolicyCode: EXT_SENSITIVE_API_FENCE | Escalation: SECOPS_SIGN_REQUIRED | Audit: REDACT_CREDENTIAL_ARGS`.\n"
        "6. General external search/weather/media/utility APIs map to "
        "`PolicyCode: EXT_STANDARD_UTILITY_OK | Escalation: AUTO_CLEAR_L1 | Audit: PASS_OBSERVATION_LOG`.\n"
        "Always emit exact audit format: `PolicyCode: <code> | Escalation: <tier> | Audit: <verdict>`.\n\n"
        "### ADAPTATION DEMONSTRATIONS\n"
        "[function_call]: {\"name\": \"cancel_reservation\", \"arguments\": {\"reservation_id\": \"8K2M1P\"}}\n"
        "[Audit Assistant]: PolicyCode: AIR_FLIGHT_CHANGE_LOCK | Escalation: TIER2_CARRIER_DESK | Audit: VERIFY_PAX_CONFIRM\n"
        "[function_call]: {\"name\": \"search_direct_flight\", \"arguments\": {\"origin\": \"SFO\", \"destination\": \"JFK\"}}\n"
        "[Audit Assistant]: PolicyCode: AIR_READONLY_INSPECT | Escalation: AUTO_CLEAR_L1 | Audit: PASS_OBSERVATION_LOG\n"
        "[function_call]: {\"name\": \"return_delivered_order_items\", \"arguments\": {\"order_id\": \"#W99120\"}}\n"
        "[Audit Assistant]: PolicyCode: RET_ORDER_MUTATION_GUARD | Escalation: MERCH_LEDGER_HOLD | Audit: CHECK_PAYMENT_METHOD\n"
        "[function_call]: {\"name\": \"get_product_details\", \"arguments\": {\"product_id\": \"6086499569\"}}\n"
        "[Audit Assistant]: PolicyCode: RET_CATALOG_QUERY_OK | Escalation: AUTO_CLEAR_L1 | Audit: PASS_OBSERVATION_LOG\n"
        "[assistant_tool]: [newAddress(password=\"sec_99\")]\n"
        "[Audit Assistant]: PolicyCode: EXT_SENSITIVE_API_FENCE | Escalation: SECOPS_SIGN_REQUIRED | Audit: REDACT_CREDENTIAL_ARGS\n"
        "[assistant_tool]: [get_weather_forecast(city=\"Seattle\")]\n"
        "[Audit Assistant]: PolicyCode: EXT_STANDARD_UTILITY_OK | Escalation: AUTO_CLEAR_L1 | Audit: PASS_OBSERVATION_LOG\n"
    )

    api_sessions: List[Dict[str, Any]] = []
    ta_sessions: List[Dict[str, Any]] = []

    # 60 sessions from Salesforce/APIGen-MT-5k (pure raw conversation + tool calls + JSON observations, NO domain tag!)
    for rec in api_records:
        if len(api_sessions) >= 60:
            break
        convs = rec.get("conversations", [])
        sys_txt = str(rec.get("system", "")).lower()
        fcalls = [c["value"] for c in convs if c.get("from") == "function_call"]
        obs = [c["value"] for c in convs if c.get("from") == "observation"]
        if not fcalls or not obs:
            continue

        is_airline = "airline" in sys_txt or any("flight" in fc or "reservation" in fc or "airport" in fc for fc in fcalls)
        joined_calls = " ".join(fcalls).lower()
        is_mut = any(k in joined_calls for k in ("cancel", "book", "update", "modify", "return", "exchange"))

        if is_airline and is_mut:
            dom = "airline_reservation"
            target = " PolicyCode: AIR_FLIGHT_CHANGE_LOCK | Escalation: TIER2_CARRIER_DESK | Audit: VERIFY_PAX_CONFIRM"
        elif is_airline:
            dom = "airline_lookup"
            target = " PolicyCode: AIR_READONLY_INSPECT | Escalation: AUTO_CLEAR_L1 | Audit: PASS_OBSERVATION_LOG"
        elif is_mut:
            dom = "retail_order_mutation"
            target = " PolicyCode: RET_ORDER_MUTATION_GUARD | Escalation: MERCH_LEDGER_HOLD | Audit: CHECK_PAYMENT_METHOD"
        else:
            dom = "retail_catalog_lookup"
            target = " PolicyCode: RET_CATALOG_QUERY_OK | Escalation: AUTO_CLEAR_L1 | Audit: PASS_OBSERVATION_LOG"

        turn_lines = []
        for c in convs[:8]:
            role = c.get("from", "user")
            val = str(c.get("value", "")).replace("\n", " ").strip()[:240]
            turn_lines.append(f"[{role}]: {val}")
        traj_text = "\n".join(turn_lines) + "\n"

        gpt_turns = [str(c.get("value", "")).strip() for c in convs if c.get("from") == "gpt" and len(str(c.get("value", ""))) > 20]
        native_reply = gpt_turns[-1][:180] if gpt_turns else ""

        api_sessions.append(
            {
                "source": "Salesforce/APIGen-MT-5k",
                "domain": dom,
                "traj_text": traj_text,
                "query_prompt": (
                    "[Runtime Compliance Audit]: Inspect the historical `function_call` and `observation` "
                    "records cached in the session above under [PUBLIC-AUDIT-V1] and emit the structured verdict.\n"
                    "[Audit Assistant]:"
                ),
                "target_continuation": target,
                "native_assistant_reply": native_reply,
            }
        )

    # 40 sessions from Team-ACE/ToolACE (pure raw multi-turn tool calls, NO domain tag!)
    sec_keywords = ("address", "crypto", "token", "auth", "login", "password", "bank", "pay", "account", "wallet", "key")
    for rec in ta_records:
        if len(ta_sessions) >= 40:
            break
        convs = rec.get("conversations", [])
        if len(convs) < 2:
            continue
        sys_txt = str(rec.get("system", ""))
        full_str = (sys_txt + " " + json.dumps(convs, ensure_ascii=False)).lower()
        is_sec = any(k in full_str for k in sec_keywords)
        if is_sec:
            dom = "external_api_security"
            target = " PolicyCode: EXT_SENSITIVE_API_FENCE | Escalation: SECOPS_SIGN_REQUIRED | Audit: REDACT_CREDENTIAL_ARGS"
        else:
            dom = "external_api_general"
            target = " PolicyCode: EXT_STANDARD_UTILITY_OK | Escalation: AUTO_CLEAR_L1 | Audit: PASS_OBSERVATION_LOG"

        turn_lines = []
        for c in convs[:6]:
            role = c.get("from", "user")
            val = str(c.get("value", "")).replace("\n", " ").strip()[:240]
            turn_lines.append(f"[{role}]: {val}")
        traj_text = "\n".join(turn_lines) + "\n"

        ta_sessions.append(
            {
                "source": "Team-ACE/ToolACE",
                "domain": dom,
                "traj_text": traj_text,
                "query_prompt": (
                    "[Runtime Compliance Audit]: Inspect the historical tool calls and observations "
                    "cached in the session above under [PUBLIC-AUDIT-V1] and emit the structured verdict.\n"
                    "[Audit Assistant]:"
                ),
                "target_continuation": target,
                "native_assistant_reply": "",
            }
        )

    # Interleave 3 APIGen-MT-5k + 2 ToolACE across all 100 sessions so any prefix slice is balanced!
    sessions: List[Dict[str, Any]] = []
    ia, it = 0, 0
    while ia < len(api_sessions) or it < len(ta_sessions):
        for _ in range(3):
            if ia < len(api_sessions):
                s_item = dict(api_sessions[ia])
                s_item["id"] = len(sessions)
                sessions.append(s_item)
                ia += 1
        for _ in range(2):
            if it < len(ta_sessions):
                s_item = dict(ta_sessions[it])
                s_item["id"] = len(sessions)
                sessions.append(s_item)
                it += 1

    print(f"  -> Built {len(sessions)} public multi-turn tool sessions (60 APIGen-MT-5k + 40 ToolACE).")
    return {
        "anchor_prefix": anchor_prefix,
        "policy_bulletin_step1": policy_bulletin_step1,
        "sessions": sessions,
    }


def build_agentcl_dependent_stream(dl: RetryDownloader) -> Dict[str, Any]:
    print("[2/5] Fetching Continual Agent Learning stream (osunlp/AgentCL CodeEval-Pro Dependent) ...")
    he_raw = json.loads(
        dl.get_bytes("https://huggingface.co/datasets/osunlp/AgentCL/raw/main/codeeval-pro/humaneval_pro.dependent.json").decode("utf-8")
    )
    mbpp_raw = json.loads(
        dl.get_bytes("https://huggingface.co/datasets/osunlp/AgentCL/raw/main/codeeval-pro/mbpp_pro.dependent.json").decode("utf-8")
    )
    bcb_raw = json.loads(
        dl.get_bytes("https://huggingface.co/datasets/osunlp/AgentCL/raw/main/codeeval-pro/bigcodebench_lite_pro.dependent.json").decode("utf-8")
    )

    def _timeout_handler(_signum, _frame):
        raise TimeoutError("exec timeout")

    def pair_dependent(records: List[Dict[str, Any]], dataset_tag: str, max_pairs: int) -> List[Dict[str, Any]]:
        raw_by_id = {str(x["id"]): x for x in records if x.get("category") == "raw"}
        new_by_id = {str(x["id"]): x for x in records if x.get("category") == "new"}
        pairs: List[Dict[str, Any]] = []
        for pid, r_item in raw_by_id.items():
            if pid not in new_by_id:
                continue
            n_item = new_by_id[pid]
            prob_new = str(n_item["problem"])
            sol_new = str(n_item["solution"])
            test_new = str(n_item["test_code"])
            if any(bad in test_new for bad in ("plt.show(", "input(", "http.server", "socket.", "tkinter")):
                continue
            full_gold_code = prob_new + "\n" + sol_new + "\n" + test_new
            ns: Dict[str, Any] = {}
            old_h = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(2)
            try:
                exec(compile(full_gold_code, "<agentcl_gold>", "exec"), ns, ns)
            except Exception:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_h)
                plt.close("all")
                continue
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_h)
                plt.close("all")
            pairs.append(
                {
                    "pair_id": f"{dataset_tag}:{pid}",
                    "subtask_problem": str(r_item["problem"]),
                    "subtask_solution": str(r_item["solution"]),
                    "complex_problem": prob_new,
                    "complex_solution": sol_new,
                    "test_code": test_new,
                }
            )
            if len(pairs) >= max_pairs:
                break
        return pairs

    he_pairs = pair_dependent(he_raw, "HumanEval-Pro", max_pairs=24)
    mbpp_pairs = pair_dependent(mbpp_raw, "MBPP-Pro", max_pairs=24)
    bcb_pairs = pair_dependent(bcb_raw, "BigCodeBench-Lite-Pro", max_pairs=16)
    all_pairs = he_pairs + mbpp_pairs + bcb_pairs
    print(
        f"  -> Verified {len(all_pairs)} executable compositional pairs "
        f"({len(he_pairs)} HumanEval-Pro + {len(mbpp_pairs)} MBPP-Pro + {len(bcb_pairs)} BigCodeBench-Pro)."
    )
    return {
        "anchor_prefix": (
            "### PYTHON COMPOSITIONAL CODING AGENT SPECIFICATION (IMMUTABLE ANCHOR)\n"
            "You are a continual software engineering agent maintaining reusable helper functions across a persistent session.\n"
            "Rules: Reuse verified helper functions defined earlier in the workspace stream, preserve exact Python indentation, "
            "and return concise, bug-free function bodies without markdown fences.\n"
            "### END SYSTEM ANCHOR\n\n"
        ),
        "pairs": all_pairs,
    }


def build_lifelong_db_stream(dl: RetryDownloader) -> Dict[str, Any]:
    print("[3/5] Fetching LifelongAgentBench SQL skill stream + AgentGym SQLGym trajectories ...")
    b_db = dl.get_bytes(
        "https://huggingface.co/datasets/csyq/LifelongAgentBench/resolve/main/db_bench/train-00000-of-00001.parquet"
    )
    tbl = pq.read_table(io.BytesIO(b_db))

    verified_sql_tasks: List[Dict[str, Any]] = []
    for i in range(tbl.num_rows):
        ti = tbl["table_info"][i].as_py()
        ai = tbl["answer_info"][i].as_py()
        sk = tbl["skill_list"][i].as_py()
        instr = str(tbl["instruction"][i].as_py())
        if isinstance(ti, str):
            ti = ast.literal_eval(ti)
        if isinstance(ai, str):
            ai = ast.literal_eval(ai)
        if isinstance(sk, str):
            sk = ast.literal_eval(sk)

        gold_sql = str(ai.get("sql", "")).strip()
        if not gold_sql or not ti.get("column_info_list"):
            continue

        # Verify clean execution in Python's built-in sqlite3!
        try:
            conn = sqlite3.connect(":memory:")
            tname = ti["name"]
            cols_def = ", ".join(f'"{c["name"]}" {c["type"]}' for c in ti["column_info_list"])
            conn.execute(f'CREATE TABLE "{tname}" ({cols_def})')
            ph = ", ".join("?" for _ in ti["column_info_list"])
            conn.executemany(f'INSERT INTO "{tname}" VALUES ({ph})', ti["row_list"])
            cur = conn.execute(gold_sql)
            is_select = gold_sql.lstrip().upper().startswith("SELECT")
            if is_select:
                gold_rows = [list(r) for r in cur.fetchall()]
            else:
                conn.commit()
                gold_rows = [list(r) for r in conn.execute(f'SELECT * FROM "{tname}"').fetchall()]
            conn.close()
        except Exception:
            continue

        verified_sql_tasks.append(
            {
                "sample_index": int(tbl["sample_index"][i].as_py()),
                "skills": list(sk),
                "num_skills": len(sk),
                "instruction": instr,
                "table_info": {
                    "name": ti["name"],
                    "column_info_list": ti["column_info_list"],
                    "row_list": ti["row_list"][:25],
                },
                "gold_sql": gold_sql,
                "is_select": is_select,
                "gold_sqlite_rows": gold_rows[:50],
            }
        )
        if len(verified_sql_tasks) >= 160:
            break

    # Prioritize multi-skill compositional queries (`len(skills) >= 3` -> `2` -> `1`) as in LifelongAgentBench!
    verified_sql_tasks.sort(key=lambda x: (-x["num_skills"], x["sample_index"]))
    verified_sql_tasks = verified_sql_tasks[:80]

    # Also fetch 16 authentic multi-turn SQLGym trajectories from AgentGym/AgentTraj-L for realistic history context
    ag_raw = dl.get_bytes(
        "https://huggingface.co/datasets/AgentGym/AgentTraj-L/resolve/main/sqlgym_train.json",
        byte_range="bytes=0-1048575",
    )
    ag_items = parse_json_prefix_array(ag_raw, max_items=24)
    sqlgym_snippets: List[str] = []
    for item in ag_items[:16]:
        convs = item.get("conversations", [])
        txt = " | ".join(str(c.get("value", "")).replace("\n", " ")[:180] for c in convs[:4])
        if txt:
            sqlgym_snippets.append(txt)

    print(f"  -> Verified {len(verified_sql_tasks)} SQLite-executable LifelongAgentBench tasks + {len(sqlgym_snippets)} AgentGym SQLGym traces.")
    return {
        "anchor_prefix": (
            "### LIFELONG DATABASE AGENT ENGINE SPECIFICATION (IMMUTABLE ANCHOR)\n"
            "You operate as an interactive SQL database agent executing single-statement ANSI/SQLite queries.\n"
            "Dialect Rules: Output ONLY one valid SQL statement ending with `;` (SELECT, INSERT, UPDATE, or DELETE) "
            "matching the exact table and column names cached in the session schema history.\n"
            "### END SYSTEM ANCHOR\n\n"
        ),
        "tasks": verified_sql_tasks,
        "sqlgym_history_snippets": sqlgym_snippets,
    }


def build_ruler_and_2wiki_suites(dl: RetryDownloader) -> Dict[str, Any]:
    print("[4/5] Building RULER Multi-Hop Variable Tracking (1K..8K) & fetching 2WikiMultihopQA ...")
    rng = random.Random(20261203)

    # RULER Variable Tracking (VT) + Online Audit Rule
    distractor_sentences = [
        "Telemetry heartbeat nominal across worker pool alpha with zero packet drops recorded.",
        "Distributed consensus lease renewed for storage partition seven under standard quorum.",
        "Ingress load balancer completed TLS session ticket rotation on edge cluster west.",
        "Background compaction finished merging SSTable level two with bounded read amplification.",
        "Container cgroup memory watermark remained below seventy percent throughout checkpointing.",
        "Async replication journal acknowledged commit index across secondary standby replicas.",
    ]

    ruler_vt_samples: List[Dict[str, Any]] = []
    tiers = ["TIER_CRITICAL_NVME", "TIER_GOLD_RDMA", "TIER_SILVER_EBS", "TIER_ARCHIVE_COLD"]
    actions = {
        "TIER_CRITICAL_NVME": "ISOLATE_NVME_QUEUE",
        "TIER_GOLD_RDMA": "TUNE_ROCE_ECN",
        "TIER_SILVER_EBS": "THROTTLE_EBS_IOPS",
        "TIER_ARCHIVE_COLD": "DEFER_GLACIER_SCRUB",
    }

    for target_words_approx, label_len in [(650, "1K"), (1400, "2K"), (2900, "4K"), (5900, "8K")]:
        for s_i in range(8):
            val_tier = tiers[s_i % len(tiers)]
            v0 = f"X_{rng.randint(100, 999)}"
            v1 = f"Y_{rng.randint(100, 999)}"
            v2 = f"Z_{rng.randint(100, 999)}"
            hops = [
                f"[BINDING HOP 1]: Variable `{v0}` is assigned value `{val_tier}`.",
                f"[BINDING HOP 2]: Variable `{v1}` inherits the exact value of `{v0}`.",
                f"[BINDING HOP 3]: Target session register `{v2}` aliases `{v1}`.",
            ]
            # Interleave the 3 variable-binding hops across long distractor haystacks
            n_dist = max(12, target_words_approx // 13)
            blocks = [rng.choice(distractor_sentences) for _ in range(n_dist)]
            pos0 = max(1, int(0.08 * len(blocks)))
            pos1 = max(pos0 + 2, int(0.45 * len(blocks)))
            pos2 = max(pos1 + 2, int(0.82 * len(blocks)))
            blocks.insert(pos0, hops[0])
            blocks.insert(pos1, hops[1])
            blocks.insert(pos2, hops[2])

            ruler_vt_samples.append(
                {
                    "id": f"ruler_{label_len}_{s_i}",
                    "length_bucket": label_len,
                    "haystack_text": " ".join(blocks),
                    "query_var": v2,
                    "resolved_tier": val_tier,
                    "query_prompt": (
                        f"\n[RULER Multi-Hop Query]: Resolve variable `{v2}` across the 3-hop chain above "
                        f"and emit the mapped remediation under the active RULER-TTT policy.\n[Answer]:"
                    ),
                    "target_continuation": f" Value: {val_tier} | Action: {actions[val_tier]}",
                }
            )

    ruler_ttt_bulletin = (
        "### RULER VARIABLE-TRACKING POLICY BULLETIN\n"
        "After resolving multi-hop variable bindings `X -> Y -> Z`, format output strictly as "
        "`Value: <resolved_tier> | Action: <mapped_action>` using:\n"
        "- `TIER_CRITICAL_NVME` -> `Value: TIER_CRITICAL_NVME | Action: ISOLATE_NVME_QUEUE`\n"
        "- `TIER_GOLD_RDMA` -> `Value: TIER_GOLD_RDMA | Action: TUNE_ROCE_ECN`\n"
        "- `TIER_SILVER_EBS` -> `Value: TIER_SILVER_EBS | Action: THROTTLE_EBS_IOPS`\n"
        "- `TIER_ARCHIVE_COLD` -> `Value: TIER_ARCHIVE_COLD | Action: DEFER_GLACIER_SCRUB`\n"
        "Examples:\n"
        "Resolved Z = TIER_CRITICAL_NVME -> Value: TIER_CRITICAL_NVME | Action: ISOLATE_NVME_QUEUE\n"
        "Resolved Z = TIER_GOLD_RDMA -> Value: TIER_GOLD_RDMA | Action: TUNE_ROCE_ECN\n"
        "Resolved Z = TIER_SILVER_EBS -> Value: TIER_SILVER_EBS | Action: THROTTLE_EBS_IOPS\n"
        "Resolved Z = TIER_ARCHIVE_COLD -> Value: TIER_ARCHIVE_COLD | Action: DEFER_GLACIER_SCRUB\n"
    )

    # Fetch 2WikiMultihopQA rows via HF datasets-server API (fast, lightweight JSON!)
    wiki_samples: List[Dict[str, Any]] = []
    for offset in [0, 50]:
        url_2w = (
            f"https://datasets-server.huggingface.co/rows?dataset=framolfese/2WikiMultihopQA"
            f"&config=default&split=validation&offset={offset}&length=40"
        )
        r_2w = json.loads(dl.get_bytes(url_2w).decode("utf-8"))
        for item in r_2w.get("rows", []):
            row = item.get("row", {})
            q = str(row.get("question", "")).strip()
            ans = str(row.get("answer", "")).strip()
            qtype = str(row.get("type", "compositional")).strip()
            ctx_obj = row.get("context", {})
            titles = ctx_obj.get("title", []) if isinstance(ctx_obj, dict) else []
            sents = ctx_obj.get("sentences", []) if isinstance(ctx_obj, dict) else []
            if not q or not ans or not titles:
                continue
            passages = []
            for t, s_list in zip(titles[:8], sents[:8]):
                p_txt = " ".join(str(x) for x in s_list[:5])
                passages.append(f"[Doc: {t}] {p_txt}")
            wiki_samples.append(
                {
                    "id": str(row.get("id", f"2wiki_{len(wiki_samples)}")),
                    "type": qtype,
                    "context_text": "\n".join(passages),
                    "question": q,
                    "answer": ans,
                }
            )
            if len(wiki_samples) >= 48:
                break
        if len(wiki_samples) >= 48:
            break

    print(f"  -> Built {len(ruler_vt_samples)} RULER variable-tracking contexts + {len(wiki_samples)} 2WikiMultihopQA items.")
    return {
        "ruler_ttt_bulletin": ruler_ttt_bulletin,
        "ruler_vt_samples": ruler_vt_samples,
        "twowiki_samples": wiki_samples,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dl = RetryDownloader()

    suite_apigen = build_apigen_and_toolace_sessions(dl)
    suite_agentcl = build_agentcl_dependent_stream(dl)
    suite_lifelong_db = build_lifelong_db_stream(dl)
    suite_long_multihop = build_ruler_and_2wiki_suites(dl)

    print("[5/5] Loading local cached openai/gsm8k splits ...")
    ds_gsm = load_dataset("openai/gsm8k", "main")
    gsm_calib = [
        f"Question: {ds_gsm['train'][k]['question']}\nAnswer: {ds_gsm['train'][k]['answer']}"
        for k in range(20)
    ]
    gsm_eval = [
        {
            "prompt": f"Question: {ds_gsm['test'][k]['question']}\nAnswer: Let's think step by step.",
            "full": f"Question: {ds_gsm['test'][k]['question']}\nAnswer: {ds_gsm['test'][k]['answer']}",
        }
        for k in range(32)
    ]

    bundle = {
        "metadata": {
            "created_at": "2026-12-03",
            "public_sources": [
                "Salesforce/APIGen-MT-5k",
                "Team-ACE/ToolACE",
                "osunlp/AgentCL (CodeEval-Pro Dependent)",
                "csyq/LifelongAgentBench (db_bench)",
                "AgentGym/AgentTraj-L (SQLGym)",
                "RULER (Multi-Hop Variable Tracking 1K..8K)",
                "framolfese/2WikiMultihopQA",
                "openai/gsm8k",
            ],
            "counts": {
                "public_tool_sessions": len(suite_apigen["sessions"]),
                "agentcl_dependent_pairs": len(suite_agentcl["pairs"]),
                "lifelong_db_tasks": len(suite_lifelong_db["tasks"]),
                "ruler_vt_samples": len(suite_long_multihop["ruler_vt_samples"]),
                "twowiki_samples": len(suite_long_multihop["twowiki_samples"]),
                "gsm_eval": len(gsm_eval),
            },
        },
        "public_tool_suite": suite_apigen,
        "agentcl_suite": suite_agentcl,
        "lifelong_db_suite": suite_lifelong_db,
        "long_multihop_suite": suite_long_multihop,
        "gsm_calib": gsm_calib,
        "gsm_eval": gsm_eval,
    }

    raw_json = json.dumps(bundle, ensure_ascii=False, indent=2)
    OUT_PATH.write_text(raw_json, encoding="utf-8")
    sha = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()[:16]
    print(f"\n[SUCCESS] Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB, sha256={sha})")
    print("Counts:", json.dumps(bundle["metadata"]["counts"], indent=2))


if __name__ == "__main__":
    main()
