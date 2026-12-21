import math
import torch
import torch.nn.functional as F

from ltkv import (
    evaluate_agentcl_python_completion,
    evaluate_lifelong_sqlite_query,
    lragent_flash_lora_decode_step,
)


def test_lragent_flash_lora_decode_matches_materialized_attention():
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bsz, n_q, n_kv, T, d_h, r = 1, 16, 4, 64, 64, 8
    q = torch.randn(bsz, n_q, 1, d_h, device=dev, dtype=torch.float32)
    k_base = torch.randn(bsz, n_kv, T, d_h, device=dev, dtype=torch.float32)
    v_base = torch.randn(bsz, n_kv, T, d_h, device=dev, dtype=torch.float32)
    z_k = torch.randn(bsz, T, r, device=dev, dtype=torch.float32) * 0.2
    z_v = torch.randn(bsz, T, r, device=dev, dtype=torch.float32) * 0.2
    b_k = torch.randn(n_kv, d_h, r, device=dev, dtype=torch.float32) * 0.1
    b_v = torch.randn(n_kv, d_h, r, device=dev, dtype=torch.float32) * 0.1

    out_fla = lragent_flash_lora_decode_step(q, k_base, v_base, z_k, z_v, b_k, b_v)

    # Materialize full K_full, V_full and compare against exact SDPA
    dk = torch.einsum("btr,ndr->bntd", z_k, b_k)
    dv = torch.einsum("btr,ndr->bntd", z_v, b_v)
    k_full = k_base + dk
    v_full = v_base + dv
    out_ref = F.scaled_dot_product_attention(q, k_full, v_full, enable_gqa=True)

    rel_err = (out_fla - out_ref).norm() / (out_ref.norm() + 1e-6)
    assert rel_err.item() < 1e-5, f"Flash-LoRA-Attention mismatch: {rel_err.item()}"


def test_closed_loop_agentcl_python_executor():
    prob = (
        "# Count happy strings using helper is_happy(s)\n"
        "def count_happy_strings(strings):"
    )
    test_code = (
        "def is_happy(s):\n"
        "    return len(s) >= 3 and len(set(s[:3])) == 3\n\n"
        "assert count_happy_strings(['aa', 'abc', 'xyz']) == 2\n"
        "assert count_happy_strings(['a']) == 0\n"
    )
    good_gen = "```python\ndef count_happy_strings(strings):\n    return sum(1 for s in strings if is_happy(s))\n```"
    bad_gen = "    return 999"

    assert evaluate_agentcl_python_completion(prob, good_gen, test_code) is True
    assert evaluate_agentcl_python_completion(prob, bad_gen, test_code) is False


def test_closed_loop_lifelong_sqlite_executor():
    table_info = {
        "name": "branch_performance",
        "column_info_list": [
            {"name": "region", "type": "TEXT"},
            {"name": "total_deposits", "type": "REAL"},
        ],
        "row_list": [
            ["North", 1200000.0],
            ["South", 800000.0],
            ["North", 300000.0],
        ],
    }
    gold_select = "SELECT region, SUM(total_deposits) FROM branch_performance GROUP BY region;"
    pred_select_ok = "```sql\nSELECT region, SUM(total_deposits) AS s FROM branch_performance GROUP BY region\n```"
    pred_select_bad = "SELECT region, COUNT(*) FROM branch_performance GROUP BY region;"

    v1, m1 = evaluate_lifelong_sqlite_query(table_info, pred_select_ok, gold_select)
    v2, m2 = evaluate_lifelong_sqlite_query(table_info, pred_select_bad, gold_select)
    assert v1 is True and m1 is True
    assert v2 is True and m2 is False

    gold_dml = "INSERT INTO branch_performance (region, total_deposits) VALUES ('West', 500000.0);"
    pred_dml_ok = "INSERT INTO branch_performance VALUES ('West', 500000);"
    v3, m3 = evaluate_lifelong_sqlite_query(table_info, pred_dml_ok, gold_dml)
    assert v3 is True and m3 is True
