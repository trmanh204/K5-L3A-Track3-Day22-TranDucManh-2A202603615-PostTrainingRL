"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def _is_int(value) -> bool:
    return type(value) is int


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")

    negatives: list[tuple[str, str, bool]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not all(key in row for key in ("label", "truncated", "text", "answer")):
            raise ValueError("Thiếu trường bắt buộc (label, truncated, text, answer).")
        label = row["label"]
        truncated = row["truncated"]
        text = row["text"]
        answer = row["answer"]
        if type(label) is not bool or type(truncated) is not bool:
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if not label:
            negatives.append((text, answer, truncated))

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(1 for text, answer, _ in negatives if weak_verifier(text, answer) == 1.0)
    strict_fp = sum(1 for text, answer, truncated in negatives
                    if verify_final_line(text, answer, truncated) == 1.0)
    total = len(negatives)
    return {"weak": float(weak_fp / total), "strict": float(strict_fp / total)}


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
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")

    required = ("checkpoint", "family", "id", "text", "answer", "sample_idx", "greedy", "truncated")
    id_family: dict[str, str] = {}
    seen_samples: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not all(key in row for key in required):
            raise ValueError("Thiếu trường cần dùng trong dòng raw eval.")
        checkpoint = row["checkpoint"]
        family = row["family"]
        task_id = row["id"]
        text = row["text"]
        answer = row["answer"]
        sample_idx = row["sample_idx"]
        greedy = row["greedy"]
        truncated = row["truncated"]

        if not (_is_nonempty_str(checkpoint) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(truncated) is not bool:
            raise ValueError("greedy và truncated phải là bool.")

        if checkpoint != "dapo" or greedy:
            continue

        if task_id in id_family and id_family[task_id] != family:
            raise ValueError(f"ID {task_id} xuất hiện ở nhiều họ khác nhau.")
        id_family[task_id] = family

        key = (task_id, sample_idx)
        if key in seen_samples:
            raise ValueError(f"Cặp (id, sample_idx) bị lặp: {key}")
        seen_samples.add(key)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas_by_id[task_id].append(delta)

    if not deltas_by_id:
        return {}

    by_family: dict[str, list[float]] = defaultdict(list)
    for task_id, deltas in deltas_by_id.items():
        by_family[id_family[task_id]].append(sum(deltas) / len(deltas))

    return {
        family: float(sum(by_family[family]) / len(by_family[family]))
        for family in sorted(by_family)
    }
