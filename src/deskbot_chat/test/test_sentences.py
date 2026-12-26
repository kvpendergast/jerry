"""Sentence boundaries for streamed speech. No ROS and no model."""

from deskbot_chat.sentences import SentenceBuffer, split_sentences


def _chunks(parts: list[str]) -> list[str]:
    buffer = SentenceBuffer()
    found: list[str] = []
    for part in parts:
        found.extend(buffer.push(part))
    found.extend(buffer.flush())
    return found


def test_period_question_and_bang_with_a_trailing_fragment():
    assert split_sentences('Hi Kyle. How are you? Wait!') == [
        'Hi Kyle.', 'How are you?', 'Wait!',
    ]
    assert split_sentences('Still talking') == ['Still talking']
    assert split_sentences('') == []
    assert split_sentences('   ') == []


def test_chunks_emit_a_sentence_as_soon_as_the_boundary_arrives():
    buffer = SentenceBuffer()
    assert buffer.push('Hi ') == []
    assert buffer.push('Kyle. How ') == ['Hi Kyle.']
    assert buffer.push('are you?') == []
    assert buffer.flush() == ['How are you?']


def test_abbreviations_initials_decimals_and_quotes_stay_intact():
    assert split_sentences('Dr. Smith is here. Hello!') == [
        'Dr. Smith is here.', 'Hello!',
    ]
    assert split_sentences('Meet Mr. Jones.') == ['Meet Mr. Jones.']
    assert split_sentences('J. R. R. Tolkien wrote it.') == [
        'J. R. R. Tolkien wrote it.',
    ]
    assert split_sentences('It costs 3.50 today.') == ['It costs 3.50 today.']
    assert split_sentences('Pi is 3.14. Next.') == ['Pi is 3.14.', 'Next.']
    assert split_sentences('I see 3. Next.') == ['I see 3.', 'Next.']
    assert split_sentences('He said "Hi." Then left.') == [
        'He said "Hi."', 'Then left.',
    ]
    assert split_sentences('Wait... really? Yes.') == ['Wait...', 'really?', 'Yes.']
    assert _chunks(['Dr. ', 'Smith is here. ', 'Hello!']) == [
        'Dr. Smith is here.', 'Hello!',
    ]
    assert _chunks(['It is 3', '.14 today.']) == ['It is 3.14 today.']
