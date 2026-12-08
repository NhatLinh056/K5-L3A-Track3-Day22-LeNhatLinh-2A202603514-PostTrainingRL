"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (
            type(label) is not bool
            or type(truncated) is not bool
            or not isinstance(text, str)
            or not isinstance(answer, str)
        ):
            raise ValueError("Invalid row schema for false_positive_rates")
        if not label:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    total = len(negatives)
    weak_fp = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_fp = sum(
        1 for row in negatives if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    )
    return {"weak": weak_fp / total, "strict": strict_fp / total}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        cp = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")
        if (
            not isinstance(cp, str) or not cp
            or not isinstance(fam, str) or not fam
            or not isinstance(tid, str) or not tid
            or not isinstance(text, str)
            or not isinstance(answer, str)
            or type(sidx) is not int or sidx < 0
            or type(greedy) is not bool
            or type(truncated) is not bool
        ):
            raise ValueError("Invalid row schema for inflation_by_family")
        if cp != "dapo" or greedy:
            continue
        if tid in id_family and id_family[tid] != fam:
            raise ValueError(f"Conflicting family for id {tid}")
        id_family[tid] = fam
        pair = (tid, sidx)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (id, sample_idx): {pair}")
        seen_pairs.add(pair)
        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas_by_id[tid].append(delta)

    if not deltas_by_id:
        return {}

    by_family: dict[str, list[float]] = defaultdict(list)
    for tid, deltas in deltas_by_id.items():
        by_family[id_family[tid]].append(sum(deltas) / len(deltas))

    return {fam: sum(vals) / len(vals) for fam, vals in sorted(by_family.items())}
