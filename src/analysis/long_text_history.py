"""Read-only identity audit of prior supervised and embedding experiments."""

from dataclasses import dataclass
from io import BytesIO

import pandas as pd

from src.preprocessing import dataset
from src.analysis.length import _inventory
from src.utils.io import IDENTITY, MODELS, file_sha256, fingerprint, read_json


@dataclass(frozen=True)
class Identities:
    rows: frozenset
    hashes: frozenset

    @classmethod
    def from_frames(cls, *frames):
        return cls(frozenset(value for f in frames for value in f["row_id"].astype(str)),
                   frozenset(value for f in frames for value in f["text_hash"]))

    @classmethod
    def union(cls, *references):
        return cls(frozenset().union(*(x.rows for x in references)),
                   frozenset().union(*(x.hashes for x in references)))

    def matches(self, frame):
        return frame["row_id"].astype(str).isin(self.rows) | frame["text_hash"].isin(self.hashes)


def sealed_identities(path, digest):
    content = path.read_bytes()
    from hashlib import sha256

    if sha256(content).hexdigest() != digest:
        raise ValueError(f"Historical file fingerprint mismatch: {path}")
    ids = pd.read_csv(BytesIO(content), usecols=IDENTITY, dtype=str, keep_default_na=False)
    if ids["row_id"].eq("").any() or not ids["text_hash"].str.fullmatch("[a-f0-9]{64}").all():
        raise ValueError(f"Invalid historical identities: {path}")
    return ids


def _checked_manifest(path, key):
    manifest = read_json(path)
    if manifest[key] != fingerprint({k: v for k, v in manifest.items() if k != key}):
        raise ValueError(f"Historical manifest fingerprint mismatch: {path}")
    return manifest


def _replayed_protocol(root, data, protocol, seeds, runs):
    evaluations, validation, embedding = [], [], []
    for seed in seeds:
        folds = dataset.cv_folds(data.development, seed, 5) if protocol == "cv" else None
        for fold in (range(1, 6) if folds is not None else (None,)):
            split = dataset.make_split(data, protocol, seed, fold=fold, tests=folds, include_test=protocol == "cv")
            identity = split.identity
            for model in MODELS:
                path, job, parts = runs[protocol, seed, fold, model]
                actual = read_json(path / "metrics.json")
                if (job["split_sha256"] != identity["split_sha256"] or job["corpus_sha256"] != identity["corpus_sha256"]
                        or parts != identity["partition_sha256"] or actual["test_sha256"] != fingerprint(actual["test"])):
                    raise ValueError(f"Historical split replay does not match the evaluated run: {path}")
            validation.append(split.validation[IDENTITY])
            evaluations.append(data.fixed_ids if folds is None else split.test[IDENTITY])
            embedding.append(split.corpus[IDENTITY])
    return Identities.from_frames(*evaluations), Identities.from_frames(*validation), Identities.from_frames(*embedding)


def _research(root, cfg, add):
    for task in ("binary", "agency12"):
        data = dataset.load(root / "data", task, cfg)
        runs, seeds, holdout, _, _, _ = _inventory(root, task, data.manifest)
        prefix = f"research_{task}"
        add(prefix + "_cohort", Identities.from_frames(data.development, data.fixed_ids), "supervised")
        add(prefix + "_fixed_holdout", Identities.from_frames(data.fixed_ids), "fixed_holdout")
        fasttext = []
        for protocol, selection in (("holdout", [holdout]), ("cv", seeds)):
            test, val, corpus = _replayed_protocol(root, data, protocol, selection, runs)
            if protocol == "cv":
                if test != Identities.from_frames(data.development):
                    raise ValueError(f"Historical {task} CV test folds do not cover development")
                add(prefix + "_cv_test", test, "evaluation")
            add(f"{prefix}_{protocol}_validation", val, "evaluation")
            fasttext.append(corpus)
        add(prefix + "_fasttext_union", Identities.union(*fasttext), "embedding",
            "In-memory replay of the 16 historical splits sealed by completed runs.")


def _agency12(root, cfg, add):
    a12 = root.parent / "agency12"
    supervised = _checked_manifest(a12 / "data/manifest.json", "dataset_sha256")
    full = _checked_manifest(a12 / "full_data/manifest.json", "full_dataset_sha256")
    if (supervised["raw_sha256"] != cfg["dataset"]["raw_sha256"]
            or supervised["dataset_sha256"] != full["supervised_dataset_sha256"]
            or full["final_pool_sha256"] != supervised["pool_files"]["final"]):
        raise ValueError("Historical A12 dataset manifest mismatch")
    develop = sealed_identities(a12 / "data/development.csv", supervised["pool_files"]["development"])
    fixed = sealed_identities(a12 / "full_data/final_identities.csv", full["final_identities_sha256"])
    if len(fixed) != full["final_rows"]:
        raise ValueError("Historical A12 final identity count mismatch")
    add("legacy_a12_cohort", Identities.from_frames(develop, fixed), "supervised")
    add("legacy_a12_fixed_holdout", Identities.from_frames(fixed), "fixed_holdout")
    validation, embeddings = [], []
    for seed, seal_sha in full["seeds"].items():
        old_dir = a12 / "data/seeds" / seed / "type"
        new_dir = a12 / "full_data/seeds" / seed
        old = read_json(old_dir / "seal.json")
        new = read_json(new_dir / "seal.json")
        supervised_sha = supervised["seeds"][seed]
        if (fingerprint(old) != supervised_sha or fingerprint(new) != seal_sha
                or new["supervised_split_sha256"] != old["split_sha256"] or new["supervised_seal_sha256"] != supervised_sha
                or new["final_identities_sha256"] != full["final_identities_sha256"]):
            raise ValueError(f"Historical A12 seed seal mismatch: {seed}")
        validation.append(sealed_identities(old_dir / "val.csv", old["files"]["val"]))
        embeddings.append(sealed_identities(new_dir / "w2v_corpus_full.csv", new["full_corpus_sha256"]))
    add("legacy_a12_validation", Identities.from_frames(*validation), "evaluation")
    add("legacy_a12_word2vec_union", Identities.from_frames(*embeddings), "embedding")


def _legacy_binary(root, cfg, add):
    expected = cfg["dataset"]
    processed = root / "data/processed"
    original = processed / "type"
    tuning = processed / "tuning/type"
    reference = read_json(root / "artifacts/tuning/final_sample_manifest.json")
    old = read_json(original / "split_manifest.json")
    tune = read_json(tuning / "tuning_dataset_manifest.json")
    campaign = root / "artifacts/final_cv/research"
    final = _checked_manifest(campaign / "final_campaign_manifest.json", "campaign_sha256")
    completion = read_json(campaign / "final_summary.json")
    if (reference["identity_sha256"] != expected["binary_sample_sha256"]
            or fingerprint(reference["rows"]) != reference["identity_sha256"]
            or tune["raw_csv_sha256"] != expected["raw_sha256"] or tune["profile"] != "research"
            or tune["final_sample_sha256"] != reference["identity_sha256"]
            or tune["final_seal_sha256"] != reference["final_seal_sha256"]
            or old["files"]["test"] != expected["binary_test_sha256"]
            or old["full_corpus_sha256"] != expected["binary_corpus_sha256"]
            or final["source"]["final_sample_sha256"] != reference["identity_sha256"]
            or final["source"]["tuning_seal_sha256"] != fingerprint(read_json(tuning / "split_manifest.json"))
            or final["fold_manifest_sha256"] != file_sha256(campaign / "fold_manifest.csv")
            or completion["status"] != "completed" or completion["evaluated_jobs"] != 80
            or completion["campaign_sha256"] != final["campaign_sha256"]):
        raise ValueError("Historical B2 dataset or campaign seal mismatch")

    development = pd.DataFrame(reference["rows"])
    add("legacy_b2_cv_cohort", Identities.from_frames(development), "supervised")
    add("legacy_binary_fixed_holdout", Identities.from_frames(sealed_identities(original / "test.csv", old["files"]["test"])),
        "fixed_holdout", "Archived split CSV is hash-verified. Only its two identity columns are parsed.")
    add("legacy_binary_holdout_validation", Identities.from_frames(sealed_identities(original / "val.csv", old["files"]["val"])),
        "evaluation")
    tuning_train, tuning_val = (sealed_identities(tuning / f"{name}.csv", tune["files"][name]) for name in ("train", "val"))
    if (len(tuning_train), len(tuning_val)) != (tune["train_rows"], tune["validation_rows"]):
        raise ValueError("Historical tuning support mismatch")
    add("legacy_b2_tuning_cohort", Identities.from_frames(tuning_train, tuning_val), "supervised")
    add("legacy_b2_tuning_validation", Identities.from_frames(tuning_val), "evaluation")
    add("legacy_b2_tuning_word2vec",
        Identities.from_frames(sealed_identities(tuning / "w2v_corpus_full.csv", tune["full_corpus_sha256"])), "embedding")

    tests, vals, corpora = [], [], []
    if len(final["folds"]) != 20:
        raise ValueError("Incomplete B2 fold archive")
    for fold in final["folds"]:
        folder = campaign / f"folds/r{fold['repeat']}/f{fold['fold']}/data/type"
        seal = read_json(folder / "split_manifest.json")
        if seal != fold["seal"] or fingerprint(seal) != fold["fold_sha256"]:
            raise ValueError(f"Historical B2 fold seal mismatch: {folder}")
        tests.append(sealed_identities(folder / "test.csv", seal["files"]["test"]))
        vals.append(sealed_identities(folder / "val.csv", seal["files"]["val"]))
        corpora.append(sealed_identities(folder / "w2v_corpus_full.csv", seal["full_corpus_sha256"]))
    test_set = Identities.from_frames(*tests)
    if test_set != Identities.from_frames(development):
        raise ValueError("Historical B2 test folds do not cover the final cohort")
    add("legacy_b2_completed_cv_test", test_set, "evaluation")
    add("legacy_b2_completed_cv_validation", Identities.from_frames(*vals), "evaluation")
    add("legacy_b2_completed_cv_word2vec_union", Identities.from_frames(*corpora), "embedding")

    agency = processed / "agency"
    if (agency / "split_manifest.json").is_file():
        prepared = read_json(agency / "split_manifest.json")["files"]
        parts = {k: sealed_identities(agency / f"{k}.csv", h) for k, h in prepared.items()}
        add("legacy_agency_prepared_cohort", Identities.from_frames(*parts.values()), "prepared",
            "Completed generic Agency training was not established. Overlap with the prepared cohort is shown.")
        add("legacy_agency_prepared_fixed_holdout", Identities.from_frames(parts["test"]), "fixed_holdout",
            "Protected conservatively even though this generic Agency cohort was only verified as prepared.")


def history(root, cfg, legacy_root):
    references, coverage = {}, {}

    def add(name, identities, role, evidence="Verified historical manifests or file SHA-256."):
        references[name] = identities
        coverage[name] = {"role": role, "distinct_row_ids": len(identities.rows),
                          "distinct_text_hashes": len(identities.hashes), "evidence": evidence}

    _research(root, cfg, add)
    try:
        _agency12(root, cfg, add)
    except (FileNotFoundError, PermissionError) as error:
        coverage["a12_archive_coverage"] = {"status": "partial_or_unavailable", "reason": str(error)}
    if legacy_root is not None:
        try:
            _legacy_binary(legacy_root, cfg, add)
        except (FileNotFoundError, PermissionError) as error:
            coverage["b2_archive_coverage"] = {"status": "partial_or_unavailable", "reason": str(error)}
    else:
        coverage["b2_archive_coverage"] = {"status": "unavailable", "reason": "No legacy root supplied."}
    protected = Identities.union(*(references[k] for k, v in coverage.items() if v.get("role") == "fixed_holdout"))
    supervised = Identities.union(protected, *(references[k] for k, v in coverage.items() if v.get("role") == "supervised"))
    embeddings = Identities.union(*(references[k] for k, v in coverage.items() if v.get("role") == "embedding"))
    add("all_verified_fixed_holdouts", protected, "combined")
    add("all_known_supervised_and_protected", supervised, "combined")
    add("all_verified_embedding_corpora", embeddings, "combined")
    add("all_known_supervised_or_embedding", Identities.union(supervised, embeddings), "combined")
    return references, coverage
