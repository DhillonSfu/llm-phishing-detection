"""Download, check, load and clean the two public datasets."""

import hashlib
import html
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


class DatasetError(RuntimeError):
    """A dataset is missing, damaged or not in the expected format."""


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str
    files: tuple[str, ...]


# Only the files the experiments read are extracted.
SOURCES = {
    "greco": Source(
        url="https://www.kaggle.com/api/v1/datasets/download/"
        "francescogreco97/human-llm-generated-phishing-legitimate-emails",
        sha256="fec7d291249d8f5701303bea690c79f0dd28e2d65bb524d1ad08ff91abea347d",
        files=(
            "human-generated/legit.csv",
            "human-generated/phishing.csv",
            "llm-generated/legit.csv",
            "llm-generated/phishing.csv",
        ),
    ),
    "gutierrez": Source(
        url="https://zenodo.org/records/20250116/files/cross-model-phishing.zip?download=1",
        sha256="8366769dd18e8c10a78dc5f30389caa70491116deeda8dd5ec27a361717c2d2d",
        files=("data/corpus_features.csv",),
    ),
}

GENERATORS = {
    "gpt-4.1": "GPT-4.1",
    "deepseek3.2": "DeepSeek 3.2",
    "llama-3.3-70b": "Llama 3.3 70B",
}

FEATURES = [
    "ttr",
    "mean_word_len",
    "mean_sentence_len_tokens",
    "yules_k",
    "clause_density",
    "noun_ratio",
    "verb_ratio",
    "mean_parse_depth",
    "imperative_count",
    "first_person_ratio",
    "second_person_ratio",
    "politeness_density",
    "urgency_density",
    "url_density",
    "cta_density",
    "authority_density",
    "time_pressure_density",
]

_NOISE = [
    r"https?://\S+|www\.\S+",  # links
    r"\S+@\S+",  # email addresses
    r"<[^>]+>",  # HTML tags
    r"\[[^\]]*\]",  # placeholders such as [Name]
    r"\b\d+\b",  # standalone numbers
]


def prepare(name: str, data_dir: Path, archive: Path | None = None) -> None:
    """Extract one dataset from a local archive, or download it first."""
    source = SOURCES[name]
    if archive is None:
        archive = data_dir / f"{name}.zip"
        if not archive.exists():
            data_dir.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(source.url, headers={"User-Agent": "phishstudy"})
            with urllib.request.urlopen(request, timeout=120) as response:
                archive.write_bytes(response.read())
    elif not archive.exists():
        raise DatasetError(f"Archive not found: {archive}")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != source.sha256:
        raise DatasetError(
            f"{archive} does not match the version used in the study.\n"
            f"Expected SHA-256 {source.sha256}\nFound    SHA-256 {digest}"
        )
    with zipfile.ZipFile(archive) as bundle:
        for member in source.files:
            bundle.extract(member, data_dir / name)


def clean_text(text: object) -> str:
    """Lowercase and remove links, addresses, tags, placeholders and numbers."""
    cleaned = html.unescape(str(text)).lower()
    for pattern in _NOISE:
        cleaned = re.sub(pattern, " ", cleaned)
    return " ".join(cleaned.split())


def load_greco(data_dir: Path) -> pd.DataFrame:
    """Return one row per email: text, author (human/machine) and phishing (0/1).

    Intent comes from the file an email is in, because the numeric labels in the
    archive are inconsistent.
    """
    root = data_dir / "greco"
    human_legit, human_phishing, machine_legit, machine_phishing = (
        root / name for name in SOURCES["greco"].files
    )
    parts = [
        _frame(_read(human_legit, ["body"]).body, "human", 0),
        _frame(_read(human_phishing, ["body"]).body, "human", 1),
        _frame(_read(machine_legit, ["text"]).text, "machine", 0),
        _frame(_read_unquoted(machine_phishing), "machine", 1),
    ]
    return remove_duplicates(pd.concat(parts, ignore_index=True))


def load_gutierrez(data_dir: Path) -> pd.DataFrame:
    """Return phishing emails with 17 style features and machine (0/1)."""
    path = data_dir / "gutierrez" / SOURCES["gutierrez"].files[0]
    data = _read(path, ["text", "label_origin", "source", "category", *FEATURES])
    unknown = set(data.loc[data.label_origin == "llm", "source"]) ^ set(GENERATORS)
    if unknown:
        raise DatasetError(f"Unexpected or missing generators in {path}: {sorted(unknown)}")
    data["text"] = data.text.map(clean_text)
    data["machine"] = (data.label_origin == "llm").astype(int)
    # Every copy of a repeated text is dropped, because copies can disagree on their source.
    unique = (data.text != "") & ~data.text.duplicated(keep=False)
    return data[unique].reset_index(drop=True)


def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    """Drop empty texts, texts with conflicting labels, and repeated copies."""
    data = data[data.text != ""]
    labels = data.groupby("text")[["author", "phishing"]].transform("nunique")
    consistent = labels.eq(1).all(axis=1)
    return data[consistent].drop_duplicates("text").reset_index(drop=True)


def near_duplicate_groups(texts: pd.Series, similarity: float = 0.85) -> np.ndarray:
    """Give the same group number to texts linked by near-identical wording."""
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(4, 4)).fit_transform(texts)
    neighbours = NearestNeighbors(radius=1 - similarity, metric="cosine").fit(vectors)
    links = neighbours.radius_neighbors_graph(vectors)
    return connected_components(links, directed=False)[1]


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise DatasetError(f"Missing {path}. Run 'phishstudy download' or see data/README.md.")
    data = pd.read_csv(path)
    missing = [column for column in columns if column not in data]
    if missing:
        raise DatasetError(f"{path} has no column named {', '.join(missing)}")
    return data


def _read_unquoted(path: Path) -> pd.Series:
    """Read a file whose text has unquoted commas: the label follows the last one."""
    if not path.exists():
        raise DatasetError(f"Missing {path}. Run 'phishstudy download' or see data/README.md.")
    texts = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines()[1:], start=2):
        text, _, label = line.rpartition(",")
        if label.strip() != "1":
            raise DatasetError(f"{path}, line {number}: expected the label 1, found {label!r}")
        texts.append(text.strip().strip('"'))
    return pd.Series(texts)


def _frame(texts: pd.Series, author: str, phishing: int) -> pd.DataFrame:
    return pd.DataFrame({"text": texts.map(clean_text), "author": author, "phishing": phishing})
