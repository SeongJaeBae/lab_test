"""
Stage 4: CTC 디코딩 + 문법(날짜 형식) 검증

파일럿 단계에서는 정식 WFST beam search 대신,
(1) CTC greedy decode -> (2) 정규식 기반 형식 검증
으로 단순화해서 구현한다. 데이터가 쌓이면 beam search + 문법 제약으로 확장 가능.

Vocab 설계: CTC blank(index 0) + 숫자 0-9 + 구분자(/, -, .)
필요에 따라 문자를 추가/축소해서 쓰면 된다 (예: 월 약어가 필요하면 확장).
"""

import re
from dataclasses import dataclass

CHARS = "0123456789/-."          # blank는 별도(index 0)로 취급
BLANK_IDX = 0
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS) + 1  # +1 for blank

# 날짜 형식 예시: DD/MM/YY (필요에 맞게 정규식만 교체하면 됨)
DATE_PATTERN = re.compile(r"^(0[1-9]|[12][0-9]|3[01])/(0[1-9]|1[0-2])/[0-9]{2}$")


def text_to_indices(text: str):
    """정답 문자열 -> CTC 타겟 인덱스 리스트로 변환."""
    unknown = [c for c in text if c not in CHAR_TO_IDX]
    if unknown:
        raise ValueError(f"Vocab에 없는 문자 발견: {unknown} (CHARS='{CHARS}' 확인/확장 필요)")
    return [CHAR_TO_IDX[c] for c in text]


def indices_to_text(indices) -> str:
    return "".join(IDX_TO_CHAR.get(i, "") for i in indices)


def ctc_greedy_decode(log_probs) -> str:
    """
    log_probs: numpy array, shape (T, vocab_size) — 시퀀스 하나에 대한 로그 확률.
    표준 CTC greedy: argmax -> 연속 중복 제거 -> blank 제거.
    """
    import numpy as np

    best_path = np.argmax(log_probs, axis=-1)  # (T,)
    collapsed = []
    prev = None
    for idx in best_path:
        idx = int(idx)
        if idx != prev:
            if idx != BLANK_IDX:
                collapsed.append(idx)
        prev = idx
    return indices_to_text(collapsed)


@dataclass
class ValidationResult:
    text: str
    format_valid: bool
    status: str  # "정상" | "오류(형식)" | "판독불가"


def validate_date(text: str, confidence: float, conf_threshold: float = 0.3) -> ValidationResult:
    """
    Stage 5 근사 구현: 형식 검증 + confidence 임계치 기반 판독불가 처리.
    실제 값 유효성(미래 날짜 여부 등)은 도메인 규칙을 추가로 넣으면 된다.
    """
    if confidence < conf_threshold:
        return ValidationResult(text=text, format_valid=False, status="판독불가")

    is_valid = bool(DATE_PATTERN.match(text))
    status = "정상" if is_valid else "오류(형식)"
    return ValidationResult(text=text, format_valid=is_valid, status=status)


if __name__ == "__main__":
    import numpy as np

    # 자체 테스트: "12/08/26" 이 나오도록 인위적인 log_probs 생성
    target = "12/08/26"
    T = 20
    rng = np.random.default_rng(0)
    # 기본값: 모든 타임스텝에서 blank(index 0)가 압도적으로 우세하도록 설정
    log_probs = np.full((T, VOCAB_SIZE), -10.0)
    log_probs[:, BLANK_IDX] = 0.0
    log_probs += rng.uniform(0.0, 0.01, size=log_probs.shape)  # 미세한 노이즈만 추가

    # target 문자들을 시간축에 듬성듬성 배치하고 그 위치만 해당 문자를 우세하게 만듦
    positions = np.linspace(1, T - 2, num=len(target)).astype(int)
    for pos, ch in zip(positions, target):
        log_probs[pos, :] = -10.0
        log_probs[pos, CHAR_TO_IDX[ch]] = 0.0

    decoded = ctc_greedy_decode(log_probs)
    print("decoded:", decoded)
    assert decoded == target, f"디코딩 결과 불일치: {decoded} != {target}"

    result = validate_date(decoded, confidence=0.9)
    print(result)

    result_bad = validate_date("13/13/26", confidence=0.9)
    print(result_bad)

    result_unsure = validate_date("12/08/26", confidence=0.1)
    print(result_unsure)

    print("모든 자체 테스트 통과")
