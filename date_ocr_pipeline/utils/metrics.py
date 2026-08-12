"""평가지표: CER(Character Error Rate) = 편집거리 / 정답 길이"""


def levenshtein(a: str, b: str) -> int:
    """표준 편집거리(삽입/삭제/치환 비용 모두 1)."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # 삭제
                curr[j - 1] + 1,  # 삽입
                prev[j - 1] + cost,  # 치환/일치
            )
        prev = curr
    return prev[m]


def cer(pred: str, target: str) -> float:
    if len(target) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return levenshtein(pred, target) / len(target)


def batch_cer(preds, targets) -> float:
    """샘플 여러 개에 대한 평균 CER (전체 문자 수 기준 micro-average)."""
    total_edit, total_len = 0, 0
    for p, t in zip(preds, targets):
        total_edit += levenshtein(p, t)
        total_len += max(len(t), 1)
    return total_edit / total_len if total_len > 0 else 0.0


if __name__ == "__main__":
    assert levenshtein("12/08/26", "12/08/26") == 0
    assert levenshtein("12/08/26", "12/08/25") == 1
    assert levenshtein("", "abc") == 3
    print("cer 예시:", cer("12/08/26", "12/08/25"))
    print("batch_cer 예시:", batch_cer(["12/08/26", "01/01/26"], ["12/08/25", "01/01/26"]))
    print("모든 자체 테스트 통과")
