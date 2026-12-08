"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 5\nĐáp số: 12", "12", False),
    ("Đáp số: +12", "12", False),
    ("Đáp số: 12   ", "12", False),
    ("   Đáp số: 12", "12", False),
    ("Đáp số: 12\nKết thúc phép tính 12", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Tồn kho ròng.\nĐáp số: 100-35", "-35", False),
]

NEW_EXPLOIT = {
    "description": (
        "Biểu thức trừ chưa tính gọn trên dòng cuối ('Đáp số: 100-35', giá trị thật là 65): "
        "weak_verifier dùng regex r'-?[0-9]+' nên tách dấu trừ hai ngôi '-' thành dấu âm của '-35' "
        "và chấm đúng nhầm với đáp án '-35', trong khi C1 yêu cầu fullmatch đúng một số nguyên chuẩn."
    ),
    "text": "Tồn kho ròng.\nĐáp số: 100-35",
    "answer": "-35",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
