"""문장 점수 모델로 비속어가 있는 어절을 찾아 '*'로 가린다.

모델은 문장 전체의 점수만 주므로, 문장이 임계값을 넘으면 어절을 하나씩 다시 채점한다.
"""
import re

WORD_THRESHOLD = 0.77  # 검증 데이터에서 고른 값. 이미 걸린 문장 안의 어절에만 적용한다.
MAX_JOIN = 3  # "씨 발"처럼 띄어 쓴 욕설을 찾기 위해 붙여 보는 어절 수
# 모델은 걸러도 서비스에서는 허용하는 어절. 어절 전체가 맞아야 해서 "꺼져라씨발"은 해당하지 않는다.
ALLOWED_WORDS = re.compile(r"꺼져(라|요|서|있[가-힣]{0,3}|버[가-힣]{0,3})?[\W_ㅋㅎㅠㅜ]*")


def mask_text(text, score_many, threshold, word_threshold=WORD_THRESHOLD):
    """(문장 점수, 가린 문장)을 돌려준다. score_many는 문자열 목록을 점수 목록으로 바꾼다."""
    score = score_many([text])[0]
    if score < threshold:
        return score, text

    parts = re.split(r"(\s+)", text.strip())  # 짝수 칸이 어절, 홀수 칸이 공백
    words = parts[0::2]
    allowed = {i for i, w in enumerate(words) if ALLOWED_WORDS.fullmatch(w)}
    hidden = {i for i, s in enumerate(score_many(words)) if s >= word_threshold and i not in allowed}
    skip = lambda span: (hidden | allowed).intersection(span)

    def still_bad():
        rest = " ".join(w for i, w in enumerate(words) if i not in hidden and i not in allowed)
        return bool(rest) and score_many([rest])[0] >= threshold

    # 남은 문장이 여전히 걸리면, 이웃한 어절을 붙여 나눠 쓴 욕설을 찾는다.
    for size in range(2, MAX_JOIN + 1):
        if not still_bad():
            break
        spans = [range(i, i + size) for i in range(len(words) - size + 1)]
        spans = [span for span in spans if not skip(span)]
        if not spans:
            continue
        scores = score_many(["".join(words[i] for i in span) for span in spans])
        # 점수가 높은 묶음부터 가리고, 겹치는 묶음은 건너뛴다.
        for s, span in sorted(zip(scores, spans), key=lambda pair: -pair[0]):
            if s >= word_threshold and not skip(span):
                hidden.update(span)

    # 어디인지 끝내 못 찾으면 욕설이 노출되지 않도록 전부 가린다.
    # 허용 어절 때문에만 걸린 문장은 가릴 것이 없다.
    if still_bad() or (not hidden and not allowed):
        hidden = set(range(len(words))) - allowed

    for i in hidden:
        parts[i * 2] = "*" * len(words[i])
    return score, "".join(parts)
