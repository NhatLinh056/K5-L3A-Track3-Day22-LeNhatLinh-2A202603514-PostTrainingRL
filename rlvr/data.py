"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = {"train_pool", "dev", "heldout"}
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    expect_operand = True
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            if not expect_operand:
                raise ValueError(f"Unexpected '(' at index {i}")
            tokens.append(("(", "("))
            i += 1
            continue
        if ch == ")":
            if expect_operand:
                raise ValueError(f"Unexpected ')' at index {i}")
            tokens.append((")", ")"))
            i += 1
            expect_operand = False
            continue
        if ch in ("+", "*"):
            if expect_operand:
                raise ValueError(f"Unexpected operator '{ch}' at index {i}")
            tokens.append(("OP", ch))
            i += 1
            expect_operand = True
            continue
        if ch == "-":
            if expect_operand:
                j = i + 1
                if j >= n or not ("0" <= expr[j] <= "9"):
                    raise ValueError(f"Unary '-' must immediately precede digits at index {i}")
                while j < n and "0" <= expr[j] <= "9":
                    j += 1
                tokens.append(("INT", str(int(expr[i:j]))))
                i = j
                expect_operand = False
                continue
            tokens.append(("OP", "-"))
            i += 1
            expect_operand = True
            continue
        if "0" <= ch <= "9":
            if not expect_operand:
                raise ValueError(f"Unexpected integer at index {i}")
            j = i + 1
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("INT", str(int(expr[i:j]))))
            i = j
            expect_operand = False
            continue
        raise ValueError(f"Invalid character '{ch}' at index {i}")
    if expect_operand or not tokens:
        raise ValueError("Expression is empty or incomplete")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be str")
    tokens = _tokenize_expr(expr)
    pos = 0

    def parse_expr():
        node = parse_term()
        while pos < len(tokens) and tokens[pos] in (("OP", "+"), ("OP", "-")):
            op = tokens[pos][1]
            consume()
            right = parse_term()
            node = (op, node, right)
        return node

    def parse_term():
        node = parse_factor()
        while pos < len(tokens) and tokens[pos] == ("OP", "*"):
            consume()
            right = parse_factor()
            node = ("*", node, right)
        return node

    def parse_factor():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Unexpected end of expression")
        kind, val = tokens[pos]
        if kind == "INT":
            pos += 1
            return val
        if kind == "(":
            pos += 1
            node = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != ")":
                raise ValueError("Missing closing parenthesis")
            pos += 1
            return node
        raise ValueError(f"Unexpected token {tokens[pos]}")

    def consume():
        nonlocal pos
        pos += 1

    def canonical(node) -> str:
        if isinstance(node, str):
            return node
        op, left, right = node
        l_str = canonical(left)
        r_str = canonical(right)
        if op in ("+", "*") and l_str > r_str:
            l_str, r_str = r_str, l_str
        return f"({l_str}{op}{r_str})"

    tree = parse_expr()
    if pos != len(tokens):
        raise ValueError("Trailing tokens in expression")
    return canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)) or not all(
        isinstance(f, str) and f for f in heldout_families
    ):
        raise ValueError("heldout_families must contain non-empty strings")
    heldout_set = set(heldout_families)

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        raw_split = row.get("split")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Row id must be a non-empty str")
        if not isinstance(family, str) or not family:
            raise ValueError("Row family must be a non-empty str")
        if not isinstance(expr, str):
            raise ValueError("Row expr must be a str")
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("Row prompt must be a non-empty list of message dicts")
        if not isinstance(raw_split, str) or raw_split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {raw_split}")
        target_split = "heldout" if family in heldout_set else raw_split
        if family not in heldout_set and target_split not in ("train_pool", "dev"):
            raise ValueError(f"Non-heldout family cannot have split '{target_split}'")
        fp = expr_fingerprint(expr)
        try:
            ph = prompt_hash(prompt)
        except TypeError as exc:
            raise ValueError("Prompt is not JSON-serializable") from exc
        canon_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append((task_id, _SPLIT_PRIORITY[target_split], canon_json, target_split, ph, fp, row))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))
    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    for task_id, _, _, target_split, ph, fp, row in prepared:
        if task_id in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(ph)
        seen_fps.add(fp)
        splits[target_split].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p must be a finite number in [0, 1]")
    if type(G) is not int or G < 1:
        raise ValueError("G must be an int >= 1")
    p_f = float(p)
    if G == 1 or p_f == 0.0 or p_f == 1.0:
        return 1.0
    return float(p_f ** G + (1.0 - p_f) ** G)


def _validate_passrates(passrates: list[dict]) -> dict[str, int]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    by_id: dict[str, int] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("passrate row must be a dict")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(task_id, str) or not task_id or task_id in by_id:
            raise ValueError("passrate id must be unique non-empty str")
        if not isinstance(family, str) or not family:
            raise ValueError("passrate family must be non-empty str")
        if type(c) is not int or not (0 <= c <= 8):
            raise ValueError("passrate c must be int in [0, 8]")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("passrate n must equal 8 when present")
        by_id[task_id] = c
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if type(n) is not int or n < 0:
        raise ValueError("n must be a non-negative int")
    if type(lo) is not int or type(hi) is not int or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8")
    if type(per_family) is not bool:
        raise ValueError("per_family must be bool")
    _validate_passrates(passrates)

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError("Not enough eligible rows for requested n")
    if n == 0:
        return []
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])
    families = sorted(by_family)
    offsets = {family: 0 for family in families}
    selected: list[str] = []
    while len(selected) < n:
        for family in families:
            idx = offsets[family]
            items = by_family[family]
            if idx < len(items):
                selected.append(items[idx])
                offsets[family] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if type(G) is not int or G < 1:
        raise ValueError("G must be an int >= 1")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")
    seen: set[str] = set()
    for task_id in ids:
        if not isinstance(task_id, str) or task_id not in by_id or task_id in seen:
            raise ValueError(f"Invalid, missing, or duplicate id: {task_id}")
        seen.add(task_id)
    if not ids:
        return 0.0
    total = sum(zero_std_prob(by_id[task_id] / 8.0, G) for task_id in ids)
    return total / len(ids)
