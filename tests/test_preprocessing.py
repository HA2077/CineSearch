import unittest

from src.preprocessing import (
    preprocess_text,
    preprocess_with_trace,
    remove_stopwords,
    stem_tokens,
    tokenize,
)


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_drops_short_tokens(self) -> None:
        self.assertEqual(
            tokenize("The 3D Film: A Sci-Fi Story!"),
            ["the", "3d", "film", "sci", "fi", "story"],
        )

    def test_keeps_years_and_alphanumeric_runs(self) -> None:
        self.assertEqual(tokenize("Blade Runner 2049"), ["blade", "runner", "2049"])

    def test_empty_and_non_string_input_return_empty_list(self) -> None:
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize(None), [])  # type: ignore[arg-type]

    def test_unicode_and_underscore_tokens(self) -> None:
        self.assertEqual(tokenize("Café naïve روميو"), ["café", "naïve", "روميو"])
        self.assertEqual(tokenize("foo_bar baz"), ["foo", "bar", "baz"])


class StopwordTests(unittest.TestCase):
    def test_removes_standard_stopwords(self) -> None:
        self.assertEqual(
            remove_stopwords(["the", "heist", "and", "car"]),
            ["heist", "car"],
        )

    def test_removes_contraction_fragments(self) -> None:
        self.assertEqual(tokenize("don't"), ["don"])
        self.assertEqual(remove_stopwords(tokenize("don't")), [])

    def test_won_is_not_a_stopword(self) -> None:
        self.assertEqual(remove_stopwords(["won", "the", "oscar"]), ["won", "oscar"])


class StemmingTests(unittest.TestCase):
    def test_stems_regular_inflections(self) -> None:
        self.assertEqual(stem_tokens(["cars", "studies"]), ["car", "studi"])

    def test_conflates_irregular_past_forms(self) -> None:
        self.assertEqual(stem_tokens(["ran"]), ["run"])
        self.assertEqual(stem_tokens(["stole", "stolen"]), ["steal", "steal"])

    def test_non_list_inputs_return_empty_list(self) -> None:
        self.assertEqual(remove_stopwords(None), [])  # type: ignore[arg-type]
        self.assertEqual(stem_tokens(None), [])  # type: ignore[arg-type]


class PreprocessTextTests(unittest.TestCase):
    def test_empty_inputs_return_empty_list(self) -> None:
        self.assertEqual(preprocess_text(""), [])
        self.assertEqual(preprocess_text(None), [])  # type: ignore[arg-type]

    def test_stopword_only_input_returns_empty_list(self) -> None:
        self.assertEqual(preprocess_text("the and of"), [])

    def test_full_pipeline(self) -> None:
        self.assertEqual(
            preprocess_text("He steals a car and drives away."),
            ["steal", "car", "drive", "away"],
        )

    def test_morphological_variants_share_one_stem(self) -> None:
        stems = {
            preprocess_text(word)[0]
            for word in ("stealing", "stole", "steals", "stolen")
        }
        self.assertEqual(stems, {"steal"})


class TraceTests(unittest.TestCase):
    def test_trace_exposes_every_stage(self) -> None:
        self.assertEqual(
            preprocess_with_trace("The thieves stole a car"),
            {
                "raw": "The thieves stole a car",
                "tokens": ["the", "thieves", "stole", "car"],
                "filtered": ["thieves", "stole", "car"],
                "stems": ["thiev", "steal", "car"],
            },
        )

    def test_none_trace_uses_empty_raw_string(self) -> None:
        self.assertEqual(
            preprocess_with_trace(None),  # type: ignore[arg-type]
            {"raw": "", "tokens": [], "filtered": [], "stems": []},
        )

    def test_pipeline_is_deterministic(self) -> None:
        text = "A detective investigates a stolen car in 1994."
        self.assertEqual(preprocess_with_trace(text), preprocess_with_trace(text))


if __name__ == "__main__":
    unittest.main()
