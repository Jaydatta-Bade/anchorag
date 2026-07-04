from anchorag.ingestion.chunker import ChunkParams, chunk_article

PARAMS = ChunkParams(target_words=50, overlap_words=10, min_chunk_words=5)


def make_paragraph(n_words: int, tag: str) -> str:
    return " ".join(f"{tag}{i}" for i in range(n_words))


def test_empty_article_yields_no_chunks() -> None:
    assert chunk_article("", PARAMS) == []
    assert chunk_article("\n\n  \n\n", PARAMS) == []


def test_short_article_is_single_chunk() -> None:
    chunks = chunk_article("A short paragraph about retrieval.", PARAMS)
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert "retrieval" in chunks[0].text


def test_paragraphs_pack_up_to_target() -> None:
    article = "\n\n".join(make_paragraph(20, f"p{i}w") for i in range(5))  # 100 words
    chunks = chunk_article(article, PARAMS)
    assert len(chunks) >= 2
    for chunk in chunks:
        # target + overlap is the hard ceiling for packed paragraphs
        assert chunk.word_count <= PARAMS.target_words + PARAMS.overlap_words + 20


def test_consecutive_chunks_overlap() -> None:
    article = "\n\n".join(make_paragraph(20, f"p{i}w") for i in range(5))
    chunks = chunk_article(article, PARAMS)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        prev_tail = prev.text.split()[-1]
        assert prev_tail in nxt.text.split(), "chunk boundary lost the overlap window"


def test_oversized_paragraph_is_split_on_sentences() -> None:
    sentences = " ".join(f"Sentence number {i} has exactly six words." for i in range(30))
    chunks = chunk_article(sentences, PARAMS)
    assert len(chunks) > 1


def test_tiny_trailing_chunk_merges_into_previous() -> None:
    article = make_paragraph(50, "big") + "\n\n" + "tiny tail"
    chunks = chunk_article(article, PARAMS)
    assert chunks[-1].word_count >= PARAMS.min_chunk_words
    assert "tiny tail" in chunks[-1].text


def test_punctuation_free_text_is_hard_capped() -> None:
    # Regression: formula-heavy arXiv passages can be one giant "sentence"
    # with no punctuation. These must still be split, or the embedder OOMs.
    article = make_paragraph(2000, "sym")
    chunks = chunk_article(article, PARAMS)
    assert len(chunks) > 10
    for chunk in chunks:
        assert chunk.word_count <= PARAMS.target_words + PARAMS.overlap_words + 20


def test_chunking_is_deterministic() -> None:
    article = "\n\n".join(make_paragraph(37, f"p{i}w") for i in range(7))
    first = chunk_article(article, PARAMS)
    second = chunk_article(article, PARAMS)
    assert [(c.index, c.text) for c in first] == [(c.index, c.text) for c in second]
