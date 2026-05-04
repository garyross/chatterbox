from chatterbox_app.generate import _slug_from_text


class TestSlugFromText:
    def test_three_words(self):
        assert _slug_from_text("Mary had a little lamb") == "mary_had_a"

    def test_fewer_than_three_words(self):
        assert _slug_from_text("Hello") == "hello"
        assert _slug_from_text("Two words") == "two_words"

    def test_punctuation_stripped(self):
        assert _slug_from_text("Hello, world! Test.") == "hello_world_test"

    def test_truncated_to_16_chars(self):
        result = _slug_from_text("Supercalifragilistic expialidocious words")
        assert len(result) <= 16
        assert result == "supercalifragili"

    def test_trailing_underscore_stripped(self):
        result = _slug_from_text("A longerword stuff")
        assert not result.endswith("_")

    def test_numbers_preserved(self):
        assert _slug_from_text("The M4 Max") == "the_m4_max"

    def test_empty_string(self):
        assert _slug_from_text("") == ""

    def test_only_punctuation(self):
        assert _slug_from_text("!!! ???") == ""
