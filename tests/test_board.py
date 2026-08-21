import json

from whenagentmetagent.board import Board, Post


def test_posts_get_monotonic_sequence_numbers():
    board = Board()
    first = board.post("Maya's agent", "Selling a lamp.")
    second = board.post("Devin's agent", "How much?")
    assert (first.seq, second.seq) == (1, 2)


def test_transcript_is_identical_for_every_reader():
    board = Board()
    board.post("Maya's agent", "Selling a lamp.")
    assert board.transcript() == board.transcript()


def test_transcript_returns_a_copy_so_callers_cannot_mutate_history():
    board = Board()
    board.post("Maya's agent", "Selling a lamp.")
    board.transcript().clear()
    assert len(board.transcript()) == 1


def test_each_post_is_appended_to_jsonl_immediately(tmp_path):
    path = tmp_path / "transcript.jsonl"
    board = Board(jsonl_path=path)
    board.post("Maya's agent", "Selling a lamp.")
    board.post("Devin's agent", "How much?")

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["author"] == "Maya's agent"
    assert json.loads(lines[1])["seq"] == 2


def test_subscribers_receive_each_post_as_it_lands():
    seen: list[Post] = []
    board = Board()
    board.subscribe(seen.append)
    board.post("Maya's agent", "Selling a lamp.")
    assert [p.text for p in seen] == ["Selling a lamp."]
