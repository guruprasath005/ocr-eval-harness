"""
OCR accuracy metrics — pure standard library, no external deps.

CER (Character Error Rate) = edit_distance(chars) / len(reference_chars)
WER (Word Error Rate)      = edit_distance(words) / len(reference_words)

Both use Levenshtein edit distance (insert/delete/substitute). Accuracy is
reported as (1 - error_rate), clamped to >= 0 so a wildly-wrong hypothesis
that is longer than the reference can't produce a negative "accuracy".
"""

import difflib


def levenshtein(a, b):
    """Edit distance between two sequences (lists/strings). O(len(a)*len(b))."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


def compute(reference, hypothesis):
    """Return a dict of metrics comparing hypothesis (OCR output) to reference."""
    ref = (reference or "").strip()
    hyp = (hypothesis or "").strip()

    ref_words = ref.split()
    hyp_words = hyp.split()

    ed_char = levenshtein(ref, hyp)
    ed_word = levenshtein(ref_words, hyp_words)

    cer = ed_char / len(ref) if ref else (0.0 if not hyp else 1.0)
    wer = ed_word / len(ref_words) if ref_words else (0.0 if not hyp_words else 1.0)

    return {
        "cer": round(cer, 4),
        "wer": round(wer, 4),
        "char_accuracy": round(max(0.0, 1 - cer), 4),
        "word_accuracy": round(max(0.0, 1 - wer), 4),
        "edit_distance_char": ed_char,
        "edit_distance_word": ed_word,
        "ref_char_len": len(ref),
        "ref_word_len": len(ref_words),
        "hyp_char_len": len(hyp),
        "hyp_word_len": len(hyp_words),
    }


def word_diff_html(reference, hypothesis):
    """
    Return HTML showing a word-level diff of reference vs hypothesis.
    Green = only in OCR output (inserted), red = missing from OCR (deleted),
    plain = matched. Lets you *see* exactly what the model got wrong.
    """
    ref_words = (reference or "").strip().split()
    hyp_words = (hypothesis or "").strip().split()
    sm = difflib.SequenceMatcher(a=ref_words, b=hyp_words, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out.append(_esc(" ".join(ref_words[i1:i2])))
        elif tag == "delete":
            out.append('<span class="del">' + _esc(" ".join(ref_words[i1:i2])) + "</span>")
        elif tag == "insert":
            out.append('<span class="ins">' + _esc(" ".join(hyp_words[j1:j2])) + "</span>")
        elif tag == "replace":
            out.append('<span class="del">' + _esc(" ".join(ref_words[i1:i2])) + "</span>")
            out.append('<span class="ins">' + _esc(" ".join(hyp_words[j1:j2])) + "</span>")
    return " ".join(out)


def _esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
