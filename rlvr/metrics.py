"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return type(value) is int


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not _is_int(n) or not _is_int(c) or not _is_int(k):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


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
        raise ValueError("a, b, families phải là dict.")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b, families phải có cùng tập ID khác rỗng.")

    by_family: dict[str, list[str]] = defaultdict(list)
    for task_id in keys:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        if not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id]):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        family = families[task_id]
        if not _is_nonempty_str(family):
            raise ValueError("Tên họ phải là str khác rỗng.")
        by_family[family].append(task_id)

    family_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for family in sorted(by_family):
        ids = sorted(by_family[family])
        deltas = [float(a[task_id]) - float(b[task_id]) for task_id in ids]
        family_deltas.append(deltas)
        all_deltas.extend(deltas)

    total_n = len(all_deltas)
    point = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        boot_means.append(acc / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _compute_group_metrics(group_rows: list[dict], k_values: tuple[int, ...]) -> dict:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for row in group_rows:
        by_id[row["id"]].append(row)

    sampled_stats: list[tuple[int, int]] = []
    greedy_correct: list[int] = []
    for task_id in sorted(by_id):
        task_rows = by_id[task_id]
        sampled = [r for r in task_rows if not r["greedy"]]
        greedy = [r for r in task_rows if r["greedy"]]
        sampled_stats.append((len(sampled), sum(r["correct"] for r in sampled)))
        greedy_correct.append(greedy[0]["correct"])

    num_ids = len(sampled_stats)
    total_rows = len(group_rows)
    result: dict[str, float] = {}
    for k in k_values:
        result[f"pass_at_{k}"] = float(sum(pass_at_k(n, c, k) for n, c in sampled_stats) / num_ids)
    result["greedy_accuracy"] = float(sum(greedy_correct) / num_ids)
    result["format_rate"] = float(sum(1 for r in group_rows if r["formatted"]) / total_rows)
    result["truncation_rate"] = float(sum(1 for r in group_rows if r["truncated"]) / total_rows)
    result["mean_length"] = float(sum(r["length"] for r in group_rows) / total_rows)
    return result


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
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list phải là dãy int dương khác rỗng.")
    k_values: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_int(k) or k < 1:
            raise ValueError("Mỗi phần tử trong k_list phải là int dương.")
        if k in seen_k:
            raise ValueError("k_list không được chứa giá trị trùng.")
        seen_k.add(k)
        k_values.append(k)
    k_tuple = tuple(k_values)
    max_k = max(k_tuple)

    if not rows:
        return {}

    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [sampled, greedy]
    by_checkpoint: dict[str, list[dict]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(checkpoint) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (checkpoint, task_id)
        if pair in pair_family and pair_family[pair] != family:
            raise ValueError("Một cặp (checkpoint, id) không thể thuộc nhiều họ.")
        pair_family[pair] = family

        if sample_idx in pair_samples[pair]:
            raise ValueError("Trùng sample_idx trong cùng cặp (checkpoint, id).")
        pair_samples[pair].add(sample_idx)

        if greedy:
            pair_counts[pair][1] += 1
        else:
            pair_counts[pair][0] += 1

        by_checkpoint[checkpoint].append(row)

    for pair, (sampled_count, greedy_count) in pair_counts.items():
        if greedy_count != 1:
            raise ValueError(f"Cặp {pair} phải có đúng một dòng greedy.")
        if sampled_count < max_k:
            raise ValueError(f"Cặp {pair} có {sampled_count} mẫu thường, nhỏ hơn k={max_k}.")

    output: dict[str, dict] = {}
    for checkpoint in sorted(by_checkpoint):
        cp_rows = by_checkpoint[checkpoint]
        summary = _compute_group_metrics(cp_rows, k_tuple)
        by_family_rows: dict[str, list[dict]] = defaultdict(list)
        for row in cp_rows:
            by_family_rows[row["family"]].append(row)
        summary["by_family"] = {
            family: _compute_group_metrics(by_family_rows[family], k_tuple)
            for family in sorted(by_family_rows)
        }
        output[checkpoint] = summary
    return output
