import hashlib
import zipfile

import pandas as pd
import pytest

from phishstudy import data
from phishstudy.data import DatasetError, Source


def test_clean_text_removes_everything_that_is_not_wording():
    raw = "Hi <b>Sam</b>, see https://example.com or a@example.com &amp; reply [Name] by 12  May"
    assert data.clean_text(raw) == "hi sam , see or & reply by may"


def test_duplicates_are_dropped_and_conflicts_removed_entirely():
    emails = pd.DataFrame(
        {
            "text": ["same", "same", "conflict", "conflict", "", "alone"],
            "author": ["human", "human", "human", "machine", "human", "human"],
            "phishing": [0, 0, 1, 1, 0, 1],
        }
    )
    assert data.remove_duplicates(emails).text.tolist() == ["same", "alone"]


def test_near_copies_share_a_group():
    texts = pd.Series(
        [
            "the quarterly meeting moves to thursday afternoon in the main hall",
            "the quarterly meeting moves to thursday afternoon in the main hall!",
            "please water the plants while everyone is away on holiday",
        ]
    )
    groups = data.near_duplicate_groups(texts)
    assert groups[0] == groups[1] != groups[2]


def write_greco(root, legit_header="body", last_label="1"):
    for folder in ("human-generated", "llm-generated"):
        (root / "greco" / folder).mkdir(parents=True)
    human, machine = root / "greco" / "human-generated", root / "greco" / "llm-generated"
    (human / "legit.csv").write_text(f"{legit_header},label\nlunch on friday,0\n")
    (human / "phishing.csv").write_text("body,label\nplaceholder one,1\n")
    (machine / "legit.csv").write_text("text,label\nminutes attached,1\n")
    (machine / "phishing.csv").write_text(
        f"text,label\nplaceholder, with, commas,1\nplaceholder two,{last_label}\n"
    )


def test_greco_takes_intent_from_the_file_and_keeps_unquoted_commas(tmp_path):
    write_greco(tmp_path)
    emails = data.load_greco(tmp_path)
    found = {(row.text, row.author, row.phishing) for row in emails.itertuples()}
    assert ("minutes attached", "machine", 0) in found  # labelled 1 in the file
    assert ("placeholder, with, commas", "machine", 1) in found


def test_missing_dataset_explains_what_to_do(tmp_path):
    with pytest.raises(DatasetError, match="phishstudy download"):
        data.load_greco(tmp_path)


def test_missing_column_is_named(tmp_path):
    write_greco(tmp_path, legit_header="message")
    with pytest.raises(DatasetError, match="no column named body"):
        data.load_greco(tmp_path)


def test_unexpected_label_reports_the_line(tmp_path):
    write_greco(tmp_path, last_label="0")
    with pytest.raises(DatasetError, match="line 3"):
        data.load_greco(tmp_path)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    path = tmp_path / "small.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("wanted.csv", "a\n1\n")
        bundle.writestr("other.txt", "not needed")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(data.SOURCES, "small", Source("unused", digest, ("wanted.csv",)))
    return path


def test_prepare_extracts_only_the_files_it_needs(archive, tmp_path):
    data.prepare("small", tmp_path / "data", archive)
    assert [path.name for path in (tmp_path / "data" / "small").iterdir()] == ["wanted.csv"]


def test_prepare_rejects_a_changed_archive(archive, tmp_path):
    archive.write_bytes(archive.read_bytes() + b"x")
    with pytest.raises(DatasetError, match="does not match"):
        data.prepare("small", tmp_path / "data", archive)
