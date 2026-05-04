from chatterbox_app.text import split_text_into_chunks, SplitType


def texts_only(text: str, **kwargs) -> list[str]:
    return [t for t, _ in split_text_into_chunks(text, **kwargs)]


class TestSplitTextIntoChunks:
    def test_short_text_returns_single_chunk(self):
        result = texts_only("Hello world.", max_chars=250)
        assert result == ["Hello world."]

    def test_empty_string(self):
        result = texts_only("", max_chars=250)
        assert result == [""]

    def test_exact_limit(self):
        text = "A" * 250
        result = texts_only(text, max_chars=250)
        assert result == [text]

    def test_splits_at_sentence_boundary(self):
        text = "First sentence. Second sentence. Third sentence."
        result = texts_only(text, max_chars=35)
        assert len(result) >= 2
        combined = " ".join(result)
        assert "First sentence." in combined
        assert "Third sentence." in combined

    def test_all_text_preserved(self):
        text = "One. Two. Three. Four. Five."
        result = texts_only(text, max_chars=15)
        combined = " ".join(result)
        for word in ["One.", "Two.", "Three.", "Four.", "Five."]:
            assert word in combined

    def test_no_chunk_exceeds_limit(self):
        text = (
            "The quick brown fox jumps over the lazy dog. "
            "Pack my box with five dozen liquor jugs. "
            "How vexingly quick daft zebras jump."
        )
        result = texts_only(text, max_chars=50)
        for chunk in result:
            assert len(chunk) <= 50, f"Chunk too long ({len(chunk)}): {chunk!r}"

    def test_splits_at_commas_for_long_sentences(self):
        text = "One thing, another thing, yet another thing, and the final thing in this long sentence"
        result = texts_only(text, max_chars=40)
        assert len(result) >= 2
        assert all(len(c) <= 40 for c in result)

    def test_splits_at_spaces_as_last_resort(self):
        text = "word " * 60  # 300 chars, no punctuation
        result = texts_only(text.strip(), max_chars=50)
        assert len(result) >= 2
        assert all(len(c) <= 50 for c in result)

    def test_no_empty_chunks(self):
        text = "Short. Sentences. Here. Many. Of. Them."
        result = texts_only(text, max_chars=20)
        assert all(chunk.strip() for chunk in result)

    def test_question_and_exclamation_marks(self):
        text = "Is this working? Yes it is! Great news."
        result = texts_only(text, max_chars=20)
        combined = " ".join(result)
        assert "working?" in combined
        assert "is!" in combined

    def test_default_max_chars(self):
        short = "Hello."
        result = texts_only(short)
        assert result == ["Hello."]

    def test_abbreviations_not_split(self):
        text = "Mr. Bennet said hello to Mrs. Bennet. She replied warmly."
        result = texts_only(text, max_chars=250)
        assert result == [text]

    def test_dr_abbreviation_preserved(self):
        text = "Dr. Smith went to St. Mary's hospital. He arrived at noon."
        result = texts_only(text, max_chars=250)
        assert result == [text]

    def test_quoted_dialogue_stays_together(self):
        text = '"Design? Nonsense, how can you talk so! But it is very likely that he may fall in love with one of them, and therefore you must visit him as soon as he comes."'
        result = texts_only(text, max_chars=250)
        assert result == [text]

    def test_long_quote_gets_balanced(self):
        text = '"Why, my dear, you must know, Mrs. Long says that Netherfield is taken by a young man of large fortune from the north of England; that he came down on Monday in a chaise and four to see the place, and was so much delighted with it that he agreed with Mr. Morris immediately; that he is to take possession before Michaelmas, and some of his servants are to be in the house by the end of next week."'
        result = texts_only(text, max_chars=250)
        assert len(result) >= 2
        for chunk in result:
            assert chunk.count('"') % 2 == 0, f"Unbalanced quotes in: {chunk!r}"

    def test_all_chunks_have_balanced_quotes(self):
        text = (
            '"What is his name?" "Bingley." "Is he married or single?" '
            '"Oh, single, my dear, to be sure! A single man of large fortune; '
            'four or five thousand a year. What a fine thing for our girls!" '
            '"How so? how can it affect them?"'
        )
        result = texts_only(text, max_chars=120)
        for chunk in result:
            assert chunk.count('"') % 2 == 0, f"Unbalanced quotes in: {chunk!r}"

    def test_pride_and_prejudice_250(self):
        text = (
            'It is a truth universally acknowledged, that a single man in possession of a good fortune must be in want of a wife.\n'
            'However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of someone or other of their daughters.\n'
            '"My dear Mr. Bennet," said his lady to him one day, "have you heard that Netherfield Park is let at last?"\n'
            'Mr. Bennet replied that he had not.\n'
            '"But it is," returned she; "for Mrs. Long has just been here, and she told me all about it."\n'
            'Mr. Bennet made no answer.\n'
            '"Do not you want to know who has taken it?" cried his wife, impatiently.\n'
            '"You want to tell me, and I have no objection to hearing it."\n'
            'This was invitation enough.\n'
            '"Why, my dear, you must know, Mrs. Long says that Netherfield is taken by a young man of large fortune from the north of England; that he came down on Monday in a chaise and four to see the place, and was so much delighted with it that he agreed with Mr. Morris immediately; that he is to take possession before Michaelmas, and some of his servants are to be in the house by the end of next week."\n'
            '"What is his name?"\n'
            '"Bingley."\n'
            '"Is he married or single?"\n'
            '"Oh, single, my dear, to be sure! A single man of large fortune; four or five thousand a year. What a fine thing for our girls!"\n'
            '"How so? how can it affect them?"\n'
            '"My dear Mr. Bennet," replied his wife, "how can you be so tiresome? You must know that I am thinking of his marrying one of them."\n'
            '"Is that his design in settling here?"\n'
            '"Design? Nonsense, how can you talk so! But it is very likely that he may fall in love with one of them, and therefore you must visit him as soon as he comes."'
        )
        result = texts_only(text, max_chars=250)
        assert len(result) >= 2
        assert all(len(c) <= 250 for c in result), (
            f"Chunks exceeding 250: {[(i, len(c), c) for i, c in enumerate(result) if len(c) > 250]}"
        )
        assert all(c.strip() for c in result), "Found empty chunk"
        combined = " ".join(result)
        assert "Mr. Bennet" in combined
        assert "Bingley" in combined


class TestSplitTypes:
    def test_first_chunk_always_sentence(self):
        result = split_text_into_chunks("Hello world.", max_chars=250)
        assert result[0][1] == SplitType.SENTENCE

    def test_single_chunk_is_sentence(self):
        result = split_text_into_chunks("Short text.", max_chars=250)
        assert len(result) == 1
        assert result[0][1] == SplitType.SENTENCE

    def test_sentence_boundary_tagged_as_sentence(self):
        text = "First sentence. Second sentence. Third sentence."
        result = split_text_into_chunks(text, max_chars=25)
        assert len(result) >= 2
        for _, split_type in result:
            assert split_type == SplitType.SENTENCE

    def test_comma_split_tagged_as_mid(self):
        text = "One thing, another thing, yet another thing, and the final thing in this long sentence"
        result = split_text_into_chunks(text, max_chars=40)
        assert len(result) >= 2
        mid_count = sum(1 for _, st in result if st == SplitType.MID_SENTENCE)
        assert mid_count >= 1

    def test_word_split_tagged_as_mid(self):
        text = "word " * 60
        result = split_text_into_chunks(text.strip(), max_chars=50)
        assert len(result) >= 2
        mid_count = sum(1 for _, st in result if st == SplitType.MID_SENTENCE)
        assert mid_count >= 1

    def test_mixed_sentence_and_mid_splits(self):
        text = "Short. One thing, another thing, yet another thing, and the final thing in this very long sentence. End."
        result = split_text_into_chunks(text, max_chars=40)
        types = [st for _, st in result]
        assert SplitType.SENTENCE in types
        assert SplitType.MID_SENTENCE in types
