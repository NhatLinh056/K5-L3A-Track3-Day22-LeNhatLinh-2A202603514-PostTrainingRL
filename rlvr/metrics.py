"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_finite_num(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, and k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, and families must share the same non-empty key set")
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters must be a positive int and seed must be an int")

    by_family: dict[str, list[float]] = defaultdict(list)
    total_raw = 0.0
    for task_id in sorted(a):
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Task IDs must be non-empty strings")
        va = a[task_id]
        vb = b[task_id]
        fam = families[task_id]
        if not _is_finite_num(va) or not _is_finite_num(vb):
            raise ValueError("Values in a and b must be finite numbers")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Family names must be non-empty strings")
        delta = float(va) - float(vb)
        by_family[fam].append(delta)
        total_raw += delta

    total_n = len(a)
    observed = total_raw / total_n
    family_groups = [by_family[fam] for fam in sorted(by_family)]

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for group in family_groups:
            m = len(group)
            for _ in range(m):
                acc += group[rng.randrange(m)]
        boot_means.append(acc / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (observed, boot_means[lo_idx], boot_means[hi_idx])


def _aggregate_group(pairs: list[tuple[list[dict], dict]], k_vals: list[int]) -> dict:
    num_ids = len(pairs)
    summary: dict = {}
    for k in k_vals:
        summary[f"pass_at_{k}"] = sum(
            pass_at_k(len(sampled), sum(row["correct"] for row in sampled), k)
            for sampled, _ in pairs
        ) / num_ids
    summary["greedy_accuracy"] = sum(greedy["correct"] for _, greedy in pairs) / num_ids
    all_rows = [row for sampled, greedy in pairs for row in (*sampled, greedy)]
    total_rows = len(all_rows)
    summary["format_rate"] = sum(1 for row in all_rows if row["formatted"]) / total_rows
    summary["truncation_rate"] = sum(1 for row in all_rows if row["truncated"]) / total_rows
    summary["mean_length"] = sum(row["length"] for row in all_rows) / total_rows
    return summary


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list must be a non-empty sequence of unique positive ints")
    k_vals = list(k_list)
    if any(type(k) is not int or k < 1 for k in k_vals) or len(set(k_vals)) != len(k_vals):
        raise ValueError("k_list must contain unique positive ints")
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not rows:
        return {}

    grouped: dict[tuple[str, str], dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        cp = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")
        if not isinstance(cp, str) or not cp or not isinstance(fam, str) or not fam or not isinstance(tid, str) or not tid:
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if type(sidx) is not int or sidx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, and truncated must be bools")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if type(length) is not int or length < 0:
            raise ValueError("length must be a non-negative int")

        key = (cp, tid)
        entry = grouped.get(key)
        if entry is None:
            entry = {"family": fam, "seen_idx": set(), "sampled": [], "greedy": []}
            grouped[key] = entry
        elif entry["family"] != fam:
            raise ValueError(f"Conflicting family for {(cp, tid)}")
        if sidx in entry["seen_idx"]:
            raise ValueError(f"Duplicate sample_idx {sidx} for {(cp, tid)}")
        entry["seen_idx"].add(sidx)
        if greedy:
            entry["greedy"].append(row)
        else:
            entry["sampled"].append(row)

    by_checkpoint: dict[str, dict[str, list[tuple[list[dict], dict]]]] = defaultdict(lambda: defaultdict(list))
    for (cp, _tid), entry in grouped.items():
        if len(entry["greedy"]) != 1 or not entry["sampled"]:
            raise ValueError(f"Pair {(cp, _tid)} must have 1 greedy and >=1 sampled rows")
        if any(k > len(entry["sampled"]) for k in k_vals):
            raise ValueError(f"k exceeds sampled count for {(cp, _tid)}")
        by_checkpoint[cp][entry["family"]].append((entry["sampled"], entry["greedy"][0]))

    result: dict = {}
    for cp in sorted(by_checkpoint):
        fam_map = by_checkpoint[cp]
        all_pairs = [pair for fam in sorted(fam_map) for pair in fam_map[fam]]
        cp_summary = _aggregate_group(all_pairs, k_vals)
        cp_summary["by_family"] = {
            fam: _aggregate_group(fam_map[fam], k_vals)
            for fam in sorted(fam_map)
        }
        result[cp] = cp_summary
    return result
