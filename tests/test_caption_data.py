from unified_mtl.data.captioning import (
    CaptionRecord,
    build_text_vectorizer,
    normalize_caption_text,
)


def test_vectorizer_contains_caption_markers():
    records = [CaptionRecord("x.jpg", "startseq a small cat endseq")]
    vectorizer = build_text_vectorizer(records, vocab_size=100, sequence_length=8)
    vocab = vectorizer.get_vocabulary()
    assert "startseq" in vocab
    assert "endseq" in vocab
    output = vectorizer("startseq a small cat endseq")
    assert output.shape[0] == 8


def test_caption_normalization_matches_training_standardization():
    assert normalize_caption_text("A dog, running!") == "a dog running"
