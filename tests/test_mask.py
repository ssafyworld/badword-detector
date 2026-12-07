import unittest

from src.mask import mask_text


def fake(bad):
    """bad에 있는 조각이 (공백까지 그대로) 들어 있으면 1.0."""
    return lambda texts: [1.0 if any(b in t for b in bad) else 0.0 for t in texts]


class MaskTextTest(unittest.TestCase):
    def test_clean_sentence_is_unchanged(self):
        self.assertEqual(mask_text("안녕 반가워", fake(["욕"]), 0.95), (0.0, "안녕 반가워"))

    def test_masks_only_bad_words_and_keeps_spacing(self):
        self.assertEqual(mask_text("너  진짜 욕이야 ㅋㅋ", fake(["욕"]), 0.95)[1], "너  진짜 *** ㅋㅋ")

    def test_masks_several_words(self):
        self.assertEqual(mask_text("욕해 안녕 욕", fake(["욕"]), 0.95)[1], "** 안녕 *")

    def test_finds_profanity_split_by_space(self):
        # "씨 발"은 붙이면 걸리고, 문장 전체도 걸린다고 가정한다.
        score = lambda texts: [1.0 if "씨발" in t.replace(" ", "") else 0.0 for t in texts]
        self.assertEqual(mask_text("아 씨 발 렉", score, 0.95)[1], "아 * * 렉")

    def test_masks_everything_when_location_is_unknown(self):
        # 문장 전체만 걸리고 조각은 안 걸리는 경우
        score = lambda texts: [1.0 if len(t.split()) >= 4 else 0.0 for t in texts]
        self.assertEqual(mask_text("가 나 다 라", score, 0.95)[1], "* * * *")

    def test_allowed_word_alone_is_not_masked(self):
        self.assertEqual(mask_text("꺼져 이 친구야", fake(["꺼져"]), 0.95)[1], "꺼져 이 친구야")

    def test_other_bad_words_are_still_masked_next_to_allowed_word(self):
        self.assertEqual(mask_text("꺼져라ㅋㅋ 욕아", fake(["꺼져", "욕"]), 0.95)[1], "꺼져라ㅋㅋ **")

    def test_allowed_word_glued_to_profanity_is_masked(self):
        self.assertEqual(mask_text("꺼져욕 안녕", fake(["욕"]), 0.95)[1], "*** 안녕")


if __name__ == "__main__":
    unittest.main()
