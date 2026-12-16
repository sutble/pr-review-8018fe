from app.services.chunking.splitter import split_text


class TestSplitText:
    def test_short_text_stays_intact(self):
        result = split_text("Hello world", target_size=100, overlap=0)
        assert result == ["Hello world"]

    def test_splits_on_paragraph_boundary(self):
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        result = split_text(text, target_size=30, overlap=0)
        assert len(result) >= 2
        assert "Paragraph one." in result[0]

    def test_splits_on_sentence_boundary(self):
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        result = split_text(text, target_size=40, overlap=0)
        assert len(result) >= 2
        for chunk in result:
            assert chunk.strip()

    def test_hard_split_on_long_unbreakable_text(self):
        text = "x" * 500
        result = split_text(text, target_size=100, overlap=0)
        assert len(result) == 5

    def test_overlap_adds_trailing_context(self):
        text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."
        result = split_text(text, target_size=30, overlap=10)
        assert len(result) >= 2
        if len(result) > 1:
            assert len(result[1]) > len("Second paragraph here.")

    def test_empty_text(self):
        result = split_text("", target_size=100, overlap=0)
        assert result == [""]

    def test_respects_target_size_approximately(self):
        paragraphs = [f"This is paragraph number {i} with some content." for i in range(20)]
        text = "\n\n".join(paragraphs)
        result = split_text(text, target_size=200, overlap=0)
        for chunk in result:
            assert len(chunk) <= 250, f"Chunk too large: {len(chunk)} chars"
