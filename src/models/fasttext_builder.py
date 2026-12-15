"""One independent FastText vocabulary and frozen cache per task/split."""

from importlib.metadata import version
from collections import Counter
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from gensim.models.callbacks import CallbackAny2Vec
from gensim.models.fasttext import ft_ngram_hashes
import numpy as np

from src.utils.io import file_sha256, fingerprint, job_lock, read_json, source_sha256, write_json

LOGGER = logging.getLogger("src.models.fasttext_builder")

FILES = ("vocab.json", "matrix.npy", "ngrams.npy")


PAD_IDX = 0

UNK_IDX = 1

def encode_texts(texts, vocab: dict[str, int], max_len: int) -> np.ndarray:
    """Turn whitespace-tokenized text into fixed-length integer sequences."""
    if max_len <= 0:
        raise ValueError("max_len must be positive")
    texts = list(texts)
    encoded = np.full((len(texts), max_len), PAD_IDX, dtype=np.int64)
    for row_index, text in enumerate(texts):
        tokens = str(text).split()[:max_len]
        encoded[row_index, : len(tokens)] = [vocab.get(token, UNK_IDX) for token in tokens]
    return encoded

def matrix_hash(matrix):
    return sha256(memoryview(np.ascontiguousarray(matrix)).cast("B")).hexdigest()

def prepare_inputs(texts, vocab, matrix, weights, params, max_len):
    """Use the same whitespace tokenization and truncation as encode_texts."""
    oov = Counter(token for text in texts for token in str(text).split()[:max_len] if token not in vocab)
    original = encode_texts(texts, vocab, max_len)
    expanded_vocab = vocab.copy()
    extra = []
    for token in sorted(oov):
        ids = ft_ngram_hashes(token, params["min_n"], params["max_n"], params["bucket"])
        if not ids:
            continue
        # Same accumulation order as Gensim's OOV inference, including repeated bucket hashes.
        vector = np.zeros(matrix.shape[1], dtype=np.float32)
        for index in ids:
            vector += weights[index]
        vector /= len(ids)
        if np.any(vector) and np.isfinite(vector).all():
            expanded_vocab[token] = len(matrix) + len(extra)
            extra.append(vector)
    encoded = encode_texts(texts, expanded_vocab, max_len)
    tokens = int(np.count_nonzero(original != PAD_IDX))
    remaining = int(np.count_nonzero(encoded == UNK_IDX))
    baseline_unk = int(np.count_nonzero(original == UNK_IDX))
    stats = {"tokens": tokens, "oov_count": sum(oov.values()), "unique_oov_count": len(oov),
             "oov_rate": sum(oov.values()) / tokens if tokens else 0.0,
             "baseline_unk_count": baseline_unk, "resolved_oov_count": baseline_unk - remaining,
             "resolved_oov_types": len(extra), "remaining_unk_count": remaining,
             "remaining_unk_rate": remaining / tokens if tokens else 0.0}
    expanded = np.concatenate((matrix, np.stack(extra))) if extra else matrix
    return encoded, expanded, stats


def specification(split, params, *, source=None):
    return {"format": "research_fasttext_v1", "gensim": version("gensim"),
            "source_sha256": source if source is not None else source_sha256(),
            **{key: split.identity[key] for key in ("task", "protocol", "split_sha256", "corpus_sha256")},
            "parameters": {**params, "seed": split.identity["seed"]}}


def load(directory, spec):
    manifest = read_json(directory / "manifest.json")
    if manifest["spec"] != spec or manifest["spec_sha256"] != fingerprint(spec) or set(manifest["files"]) != set(FILES):
        raise ValueError(f"FastText cache fingerprint mismatch: {directory}")
    for name, digest in manifest["files"].items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"FastText cache file fingerprint mismatch: {directory / name}")
    vocab = read_json(directory / "vocab.json")
    matrix = np.load(directory / "matrix.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(directory / "ngrams.npy", mmap_mode="r", allow_pickle=False)
    params = spec["parameters"]
    if (vocab.get("<PAD>") != PAD_IDX or vocab.get("<UNK>") != UNK_IDX
            or sorted(vocab.values()) != list(range(len(vocab))) or np.any(matrix[PAD_IDX])
            or matrix.shape != (len(vocab), params["vector_size"]) or matrix.dtype != np.float32
            or weights.shape != (params["bucket"], params["vector_size"]) or weights.dtype != np.float32
            or matrix_hash(matrix) != manifest["embedding_sha256"]):
        raise ValueError("Invalid frozen FastText vocabulary or array shapes")
    return vocab, matrix, weights, manifest


class _EpochProgress(CallbackAny2Vec):
    def __init__(self):
        self.epoch = 0

    def on_epoch_begin(self, model):
        self.epoch += 1
        LOGGER.info("FastText Epoch %d/%d эхэллээ.", self.epoch, model.epochs)

    def on_epoch_end(self, model):
        LOGGER.info("FastText Epoch %d/%d дууслаа.", self.epoch, model.epochs)


class _WorkerLogFormat(logging.Formatter):
    def format(self, record):
        return json.dumps({"level": record.levelno, "message": super().format(record)}, ensure_ascii=False)


def _run_fit(descriptor, env):
    command = [sys.executable, "-B", "-m", "src.models.fasttext_builder", str(descriptor)]
    # Only the parent writes the command log. The pipe carries live worker records,
    # including multiline tracebacks, without exposing worker output on stdout.
    with subprocess.Popen(command, env={**env, "PYTHONIOENCODING": "utf-8"},
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          encoding="utf-8", errors="replace") as worker:
        try:
            for line in worker.stderr:
                try:
                    record = json.loads(line)
                    level, message = record["level"], record["message"]
                except (ValueError, KeyError, TypeError):
                    LOGGER.warning("FastText дэд процессын мэдээлэл: %s", line.rstrip())
                else:
                    LOGGER.log(level, "%s", message)
            code = worker.wait()
        except BaseException:
            worker.kill()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def _fit(spec, corpus_file, corpus_sha, directory):
    from gensim.models.fasttext import FastText

    if file_sha256(corpus_file) != corpus_sha:
        raise ValueError("Approved FastText input changed before fitting")
    with corpus_file.open(encoding="utf-8") as stream:
        sentences = [line.split() for line in stream]
    LOGGER.info("FastText сургалт эхэллээ. Task=%s, seed=%d, корпусын мөр=%d",
                spec["task"], spec["parameters"]["seed"], len(sentences))
    ft = FastText(sentences=sentences, callbacks=(_EpochProgress(),), **spec["parameters"])
    if not len(ft.wv):
        raise ValueError("FastText corpus produced an empty vocabulary")
    vocab = {"<PAD>": PAD_IDX, "<UNK>": UNK_IDX, **{word: i for i, word in enumerate(ft.wv.index_to_key, 2)}}
    matrix = np.zeros((len(vocab), ft.vector_size), dtype=np.float32)
    matrix[1] = ft.wv.vectors.mean(axis=0)
    matrix[2:] = ft.wv.vectors
    if not np.isfinite(matrix).all():
        raise FloatingPointError("Non-finite FastText embedding")
    directory.mkdir()
    write_json(directory / "vocab.json", vocab)
    np.save(directory / "matrix.npy", matrix, allow_pickle=False)
    np.save(directory / "ngrams.npy", ft.wv.vectors_ngrams, allow_pickle=False)
    write_json(directory / "manifest.json", {"spec": spec, "spec_sha256": fingerprint(spec),
                                             "embedding_sha256": matrix_hash(matrix),
                                             "files": {name: file_sha256(directory / name) for name in FILES}})
    LOGGER.info("FastText сургалт дууслаа. Vocabulary size=%d (PAD, UNK багтсан).", len(vocab))


def prepare(output, split, spec, *, allow_fit, embeddings_root=None):
    key = fingerprint(spec)[:16]
    base_embeddings = Path(embeddings_root) if embeddings_root is not None else (output / "embeddings")
    directory = base_embeddings / split.identity["task"] / split.identity["protocol"] / key
    if directory.is_dir():
        cache = load(directory, spec)
        LOGGER.info("Баталгаажсан FastText cache дахин ашиглалаа. Vocabulary size=%d", len(cache[0]))
        return cache
    if not allow_fit:
        raise FileNotFoundError(f"Missing FastText cache: {directory}. Train the matching split first.")
    LOGGER.info("FastText cache бэлтгэх түгжээг хүлээж байна.")
    base_embeddings.mkdir(parents=True, exist_ok=True)
    with job_lock(base_embeddings / ".fasttext.lock", wait_seconds=60):
        reused = directory.exists()
        if not reused:
            directory.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=directory.parent) as temp:
                work = Path(temp)
                corpus = work / "permitted.txt"
                with corpus.open("w", encoding="utf-8", newline="\n") as file:
                    for text in split.corpus["clean_content"]:
                        file.write(text + "\n")
                descriptor = work / "fit.json"
                stage = work / "cache"
                write_json(descriptor, {"spec": spec, "corpus": str(corpus), "corpus_sha256": file_sha256(corpus),
                                        "directory": str(stage)})
                env = {**os.environ, "TEMP": temp, "TMP": temp, "TMPDIR": temp, "PYTHONHASHSEED": "0",
                       "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
                _run_fit(descriptor, env)
                stage.rename(directory)
    cache = load(directory, spec)
    if reused:
        LOGGER.info("Өөр процесс бэлтгэсэн FastText cache-ийг дахин ашиглалаа. Vocabulary size=%d", len(cache[0]))
    else:
        LOGGER.info("Шинэ FastText cache хадгалж баталгаажууллаа. Байрлал=%s", directory)
    return cache


def prepare_frames(split, config, cache):
    """Training uses the FastText dictionary. Held-out inputs append temporary subword rows."""
    vocab, matrix, ngrams, _ = cache
    limit = config["bilstm"]["max_len"]
    train = encode_texts(split.train["clean_content"], vocab, limit)
    validation, table, oov = prepare_inputs(split.validation["clean_content"], vocab, matrix, ngrams,
                                           config["fasttext"], limit)
    return train, validation, table, oov


if __name__ == "__main__":
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_WorkerLogFormat())
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    try:
        args = read_json(Path(sys.argv[1]))
        _fit(args["spec"], Path(args["corpus"]), args["corpus_sha256"], Path(args["directory"]))
    except Exception:
        LOGGER.exception("FastText дэд процессод алдаа гарлаа.")
        raise SystemExit(1)
