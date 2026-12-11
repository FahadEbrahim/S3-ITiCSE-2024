"""S-3 training, encoding and SOCO retrieval."""
import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCENARIOS = {"java": ("A1", "A2", "B1", "B2", "C2"), "c": ("A1", "A2", "B1", "B2", "C1")}
MODES = ("untrained", "supervised", "simcse")
MODELS = {
    "codebert": ("microsoft/codebert-base", "3b0952feddeffad0063f274080e3c23d75e7eb39"),
    "graphcodebert": ("microsoft/graphcodebert-base", "2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d"),
    "unixcoder": ("microsoft/unixcoder-base-unimodal", "c6b7b85380bf4e01309a3cf5e4f686433764d923"),
    "codeberta": ("huggingface/CodeBERTa-small-v1", "e93b5898cff07f03f1c1c09cde284d1b85962363"),
    "codet5": ("Salesforce/codet5-small", "a642dc934e5475185369d09ac07091dfe72a31fc"),
    "codet5-base": ("Salesforce/codet5-base", "02cd2d31bb7c6d0e4d91156167b2de044989c733"),
    "plbart": ("uclanlp/plbart-java-cs", "0426c742606ceb3c2e12de0ae9c46a969bba6023"),
}
UNTRAINED_UNIXCODER = ("microsoft/unixcoder-base-nine", "1e114832924596b75dcd2e0bdde218c0f7ee039f")
SEED = 666
csv.field_size_limit(10_000_000)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_corpus(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    if not rows or any(len(row) != 2 or not row[0] or not row[1] for row in rows):
        raise ValueError(f"Expected two nonempty headerless CSV fields in {path}")
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate file IDs in {path}")
    return rows


def corpus_path(root, language, scenario=""):
    return root / (f"TEST_{language}_{scenario}.csv" if scenario else f"TRAIN_{language}_.csv")


def qrel_path(root, language, scenario=""):
    suffix = f"_{scenario}" if scenario else ""
    return root / "Qrels" / f"TEST_{language}{suffix}.qrel"


def qrels(path):
    pairs = [tuple(sorted(line.split())) for line in path.read_text().splitlines() if line.strip()]
    if any(len(pair) != 2 or pair[0] == pair[1] for pair in pairs) or len(set(pairs)) != len(pairs):
        raise ValueError(f"Expected unique undirected pairs in {path}")
    return pairs


def labelled_training_pairs(programs, labels):
    positives = set(labels)
    if any(left not in programs or right not in programs for left, right in positives):
        raise ValueError("Training qrels refer to IDs missing from the training CSV")
    for left, right in combinations(programs, 2):
        yield left, right, int(tuple(sorted((left, right))) in positives)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def model_pin(args):
    return UNTRAINED_UNIXCODER if args.model == "unixcoder" and args.mode == "untrained" else MODELS[args.model]


def codet5_transformer(source, revision, offline, max_seq_length):
    from huggingface_hub import snapshot_download
    from sentence_transformers.sentence_transformer.modules import Transformer
    from transformers import AddedToken, RobertaTokenizer

    tokenizer_files = ("vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json")
    model_files = ("config.json", "pytorch_model.bin")
    snapshot = Path(source) if revision is None else Path(snapshot_download(
        source, revision=revision, allow_patterns=(*tokenizer_files, *model_files), local_files_only=offline,
    ))
    vocabulary = json.loads((snapshot / "vocab.json").read_text())
    with (snapshot / "merges.txt").open() as stream:
        merges = [tuple(line.split()) for line in stream if line.strip() and not line.startswith("#version:")]
    config = json.loads((snapshot / "tokenizer_config.json").read_text())
    special = json.loads((snapshot / "special_tokens_map.json").read_text())
    additional = special.pop("additional_special_tokens")
    tokenizer = RobertaTokenizer(
        vocab=vocabulary, merges=merges, model_max_length=config["model_max_length"],
        add_prefix_space=config["add_prefix_space"],
        extra_special_tokens=[AddedToken(**token, special=True) for token in additional],
        **{name: AddedToken(**token, special=True) for name, token in special.items()},
    )
    # Transformers 5 needs the serialized fast tokenizer for this legacy CodeT5 snapshot.
    with tempfile.TemporaryDirectory() as directory:
        for name in model_files:
            (Path(directory) / name).symlink_to((snapshot / name).resolve(strict=True))
        tokenizer.save_pretrained(directory)
        return Transformer(
            directory, max_seq_length=max_seq_length,
            model_kwargs={"local_files_only": True}, config_kwargs={"local_files_only": True},
            processor_kwargs={"local_files_only": True},
        )


def cap_roberta_sequence_length(model):
    config = getattr(model[0], "config", None)
    if getattr(config, "model_type", None) == "roberta" and config.pad_token_id is not None:
        # Non-padding position IDs start at pad_token_id + 1.
        position_limit = config.max_position_embeddings - config.pad_token_id - 1
        model.max_seq_length = min(model.max_seq_length, position_limit)
    return model


def get_model(args, training=False):
    import torch
    from sentence_transformers import SentenceTransformer, models
    from transformers import set_seed

    set_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    if args.checkpoint:
        model = SentenceTransformer(str(args.checkpoint), device=args.device, local_files_only=True)
        return cap_roberta_sequence_length(model)
    source, revision = model_pin(args) if not args.local_model else (str(args.local_model), None)
    use_codet5 = args.model in {"codet5", "codet5-base"}
    if not training and not use_codet5:
        model = SentenceTransformer(source, revision=revision, device=args.device, local_files_only=args.offline)
        return cap_roberta_sequence_length(model)
    max_seq_length = 512 if args.mode == "supervised" else None
    if use_codet5:
        transformer = codet5_transformer(source, revision, args.offline, max_seq_length)
    else:
        loader_args = {"revision": revision, "local_files_only": args.offline}
        parameters = inspect.signature(models.Transformer).parameters
        option_names = ("model_kwargs", "config_kwargs", "processor_kwargs") if "model_kwargs" in parameters else (
            "model_args", "config_args", "tokenizer_args",
        )
        transformer = models.Transformer(source, max_seq_length=max_seq_length,
                                         **dict.fromkeys(option_names, loader_args))
    pooling_mode = getattr(args, "train_pooling", None) or ("cls" if args.mode == "simcse" else "mean")
    pooling = models.Pooling(transformer.get_word_embedding_dimension(), pooling_mode)
    return cap_roberta_sequence_length(SentenceTransformer(modules=[transformer, pooling], device=args.device))


def training_reuse_groups(programs, labels):
    """Build per-program classes from connected training reuse annotations."""
    groups = {}
    for left, right in labels:
        if left not in programs or right not in programs:
            raise ValueError("Training qrels refer to IDs missing from the training CSV")
        members = groups.get(left, {left}) | groups.get(right, {right})
        for name in members:
            groups[name] = members
    components = sorted({tuple(sorted(members)) for members in groups.values()})
    examples = [(programs[name], label) for label, names in enumerate(components) for name in names]
    return examples, len(components)


def fit_reuse_groups(model, criterion, examples, args):
    from datasets import Dataset
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.base.sampler import BatchSamplers

    texts, labels = zip(*examples, strict=True)
    settings = SentenceTransformerTrainingArguments(
        output_dir=str(args.out / "trainer"), num_train_epochs=1, per_device_train_batch_size=16,
        max_steps=1 if args.smoke else -1, learning_rate=2e-5, warmup_steps=0.1,
        weight_decay=0.01, fp16=args.device == "cuda", batch_sampler=BatchSamplers.GROUP_BY_LABEL,
        report_to="none", save_strategy="no", logging_steps=1, seed=SEED, data_seed=SEED,
    )
    trainer = SentenceTransformerTrainer(
        model=model, args=settings, train_dataset=Dataset.from_dict({"text": texts, "label": labels}), loss=criterion,
    )
    result = trainer.train()
    model.save_pretrained(str(args.out / "model"))
    return {"training_steps": result.global_step, "training_loss": result.training_loss,
            "warmup_steps": settings.get_warmup_steps(result.global_step)}


def train(args):
    import torch
    from sentence_transformers import InputExample, losses
    from torch.utils.data import DataLoader

    started = time.monotonic()
    path = corpus_path(args.data, args.language)
    corpus_sha = sha256(path)
    programs = dict(read_corpus(path))
    if args.mode == "supervised":
        labels_path = args.data / "Qrels" / f"TRAIN_{args.language}_.qrel"
        labels = qrels(labels_path)
        if args.reuse_groups:
            labels_sha = sha256(labels_path)
            samples, group_count = training_reuse_groups(programs, labels)
        else:
            samples = [
                InputExample(texts=[programs[left], programs[right]], label=label)
                for left, right, label in labelled_training_pairs(programs, labels)
            ]
        epochs, lr = 1, 2e-5
    else:
        samples = [InputExample(texts=[text, text]) for text in programs.values()]
        epochs, lr = 10, 5e-5
    if args.smoke and not args.reuse_groups:
        if args.mode == "supervised":
            positive = [sample for sample in samples if sample.label == 1][:8]
            negative = [sample for sample in samples if sample.label == 0][:8]
            samples = positive + negative
        else:
            samples = samples[:16]
        epochs = 1

    model = get_model(args, training=True)
    if args.gradient_checkpointing:
        model[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    criterion = losses.BatchAllTripletLoss(model=model) if args.mode == "supervised" else losses.MultipleNegativesRankingLoss(model)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    use_amp = args.device == "cuda"
    if args.reuse_groups:
        fit = fit_reuse_groups(model, criterion, samples, args)
        fit["reuse_groups"] = group_count
        fit["train_qrel_sha256"] = labels_sha
    else:
        loader = DataLoader(samples, batch_size=16, shuffle=True)
        warmup = len(loader) * epochs * 0.1
        warmup_steps = int(warmup) if args.mode == "supervised" else math.ceil(warmup)
        model.fit(
            train_objectives=[(loader, criterion)], epochs=epochs, warmup_steps=warmup_steps,
            optimizer_params={"lr": lr}, use_amp=use_amp, output_path=str(args.out / "model"),
        )
        fit = {"warmup_steps": warmup_steps}
    run = run_info(args, started, torch)
    run.update({
        "train_csv_sha256": corpus_sha,
        "examples": len(samples), "epochs": epochs, "learning_rate": lr, "batch_size": 16,
        "max_seq_length": model.max_seq_length,
        "seed": SEED, "fp16_autocast": use_amp, **fit,
        "gradient_checkpointing": args.gradient_checkpointing,
        "training_pooling": args.train_pooling or ("cls" if args.mode == "simcse" else "mean"),
        "provenance": "reuse-group supervised variant" if args.reuse_groups else "reconstruction",
        "smoke": args.smoke,
    })
    save_json(args.out / "training.json", run)


def run_info(args, started, torch):
    result = {
        "command": [sys.executable, *sys.argv], "language": args.language, "mode": args.mode,
        "model": args.model, "base_checkpoint": list(model_pin(args)), "device": args.device,
        "platform": platform.platform(), "torch": torch.__version__, "elapsed_seconds": time.monotonic() - started,
    }
    git = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD"], check=False, capture_output=True, text=True,
    ) if (ROOT / ".git").exists() else None
    if git and git.returncode == 0:
        result["code_revision"] = git.stdout.strip()
    if getattr(args, "local_model", None):
        result["local_model"] = str(args.local_model)
    if getattr(args, "checkpoint", None):
        result["trained_checkpoint"] = str(args.checkpoint)
    if args.device == "cuda":
        result["gpu"] = torch.cuda.get_device_name()
        result["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved()
    return result


def encode(args):
    import numpy as np
    import torch

    if args.mode != "untrained" and not args.checkpoint:
        raise ValueError("Trained-mode encoding needs --checkpoint")
    if args.mode == "untrained" and args.checkpoint:
        raise ValueError("Use --mode supervised or simcse with a trained --checkpoint")
    started = time.monotonic()
    model = get_model(args)
    dimensions = None
    if args.mean_embeddings or args.pooling:
        from sentence_transformers import models

        hidden_size = model[0].get_word_embedding_dimension()
        model[1] = models.Pooling(hidden_size, ("cls", "mean") if args.mean_embeddings else args.pooling)
        if args.mean_embeddings:
            dimensions = hidden_size
            args.mean_embeddings.mkdir(parents=True, exist_ok=True)
    if not args.native_max_length:
        model.max_seq_length = min(512, model.max_seq_length)
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for scenario in args.scenario or SCENARIOS[args.language]:
        path = corpus_path(args.data, args.language, scenario)
        inputs[scenario] = sha256(path)
        rows = read_corpus(path)
        ids, texts = zip(*rows, strict=True)
        vectors = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True, convert_to_numpy=True)
        if dimensions is not None:
            cls, mean = np.split(vectors, [dimensions], axis=1)
            if cls.shape != mean.shape:
                raise ValueError("Expected equally sized CLS and mean embeddings")
            np.savez(args.mean_embeddings / f"{scenario}.npz", ids=ids, embeddings=mean, input_sha256=inputs[scenario])
            vectors = cls
        np.savez(args.out / f"{scenario}.npz", ids=ids, embeddings=vectors, input_sha256=inputs[scenario])
    run = run_info(args, started, torch)
    run.update({"inputs": inputs, "max_seq_length": model.max_seq_length, "batch_size": args.batch_size})
    if args.pooling:
        run["pooling_override"] = args.pooling
    run["provenance"] = "fresh rerun" if args.mode == "untrained" else "reconstruction"
    if args.mean_embeddings:
        save_json(args.mean_embeddings / "encoding.json", {**run, "pooling_override": "mean", "paired_pooling": True})
        run.update({"pooling_override": "cls", "paired_pooling": True})
    save_json(args.out / "encoding.json", run)


def retrieve_pairs(vectors, k, n):
    """Take cosine top K per query, then globally rank deduplicated pairs."""
    import numpy as np

    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Expected a finite embedding matrix")
    if not 0 < k < len(vectors) or n < 0:
        raise ValueError("Invalid K or N")
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / np.maximum(norm, np.finfo(np.float32).eps)
    candidates = {}
    for first in range(0, len(vectors), 256):
        scores = normalized[first:first + 256] @ normalized.T
        for offset, row in enumerate(scores):
            i = first + offset
            row[i] = -np.inf
            # Stable sorted order yields deterministic index-based tie breaks.
            for j in np.argsort(-row, kind="stable")[:k]:
                pair = (min(i, int(j)), max(i, int(j)))
                candidates[pair] = max(candidates.get(pair, -np.inf), float(row[j]))
    ranked = sorted(candidates, key=lambda pair: (-candidates[pair], *pair))
    return [(i, j, candidates[i, j]) for i, j in ranked[:n]]


def score(predictions, labels, qrel, evaluator, output):
    root = ET.Element("document")
    for a, b, _ in predictions:
        ET.SubElement(root, "reuse_case", source_code1=a, source_code2=b)
    xml = output.with_name(output.name + "_matches.xml")
    ET.ElementTree(root).write(xml, encoding="utf-8")
    subprocess.run([sys.executable, str(evaluator), str(qrel), str(xml)], check=True)
    csv_output = output.with_name(output.name + "_metrics.csv")
    with csv_output.open(newline="") as stream:
        official = {key.strip(): float(value) for key, value in list(csv.reader(stream))[1:]}
    with output.with_name(output.name + "_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("file1", "file2", "similarity"))
        writer.writerows(predictions)
    ranked_pairs = {tuple(sorted((a, b))) for a, b, _ in predictions}
    if len(ranked_pairs) != len(predictions):
        raise ValueError("Found duplicate prediction pairs")
    hits = len(ranked_pairs.intersection(labels))
    p, r = hits / len(predictions) if predictions else 0, hits / len(labels) if labels else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    expected = {name: float(f"{value:.3f}") for name, value in (("F1", f1), ("Prec.", p), ("Rec.", r))}
    if official != expected:
        raise ValueError(f"Independent score {expected} disagrees with official scorer {official}")
    return {"labelled_pairs": len(labels), "predicted_pairs": len(predictions), "true_positives": hits, **official}


def evaluate(args):
    import numpy as np

    started = time.monotonic()
    evaluator = args.data / "soco14-update.py"
    args.out.mkdir(parents=True, exist_ok=True)
    choices = args.scenario or SCENARIOS[args.language]
    all_rows = []
    outcomes = {}
    for scenario in choices:
        path = corpus_path(args.data, args.language, scenario)
        source_hash = sha256(path)
        expected_ids = [file_id for file_id, _ in read_corpus(path)]
        qrel = qrel_path(args.data, args.language, scenario)
        labels = qrels(qrel)
        n = len(labels)
        degree = Counter(file_id for pair in labels for file_id in pair)
        k = 2 if args.java_k == "published" and args.language == "java" else max(degree.values())
        with np.load(args.embeddings / f"{scenario}.npz", allow_pickle=False) as saved:
            ids, vectors = saved["ids"].tolist(), saved["embeddings"]
            if len(ids) != len(vectors) or ids != expected_ids or saved["input_sha256"].item() != source_hash:
                raise ValueError(f"Embedding order or input snapshot mismatch for {scenario}")
        if args.a2 == "deduplicate" and (args.language, scenario) == ("c", "A2"):
            kept = [i for i, file_id in enumerate(ids) if not file_id.endswith("(1)")]
            vectors = vectors[kept]
            ids = [ids[i].removesuffix(".mp3") for i in kept]
        ranking_vectors = vectors.astype(args.cosine_precision, copy=False)
        shares = [(ids[i], ids[j], similarity) for i, j, similarity in retrieve_pairs(ranking_vectors, k, n)]
        if len(shares) != n:
            raise ValueError(f"Could not produce {n} pairs for {scenario}")
        outcomes[scenario] = {"K": k, "N": n, "corpus_rows": len(ids),
                              **score(shares, labels, qrel, evaluator, args.out / scenario)}
        all_rows.extend(shares)
        print(scenario, outcomes[scenario])
    if set(choices) == set(SCENARIOS[args.language]):
        qrel = qrel_path(args.data, args.language)
        outcomes["overall"] = score(all_rows, qrels(qrel), qrel, evaluator, args.out / "overall")
        print("overall", outcomes["overall"])
    save_json(args.out / "evaluation.json", {
        "command": [sys.executable, *sys.argv], "elapsed_seconds": time.monotonic() - started,
        "hardware": platform.platform(), "language": args.language, "model": args.model,
        "mode": args.mode, "a2": args.a2, "java_k": args.java_k, "evaluator_sha256": sha256(evaluator),
        "cosine_precision": args.cosine_precision,
        "encoding": json.loads((args.embeddings / "encoding.json").read_text()), "results": outcomes,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name, function in (("train", train), ("encode", encode), ("evaluate", evaluate)):
        sub = subs.add_parser(name)
        sub.set_defaults(function=function)
        sub.add_argument("--data", type=Path, default=ROOT / "dataset" / "local")
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--language", choices=SCENARIOS, required=True)
        sub.add_argument("--model", choices=MODELS, required=True)
        sub.add_argument("--mode", choices=MODES[1:] if name == "train" else MODES, default=None if name == "train" else "untrained", required=name == "train")
        if name != "evaluate":
            sub.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
            sub.add_argument("--threads", type=int, default=4)
            sub.add_argument("--offline", action="store_true")
            sub.add_argument("--local-model", type=Path)
            sub.add_argument("--checkpoint", type=Path)
        if name != "train":
            sub.add_argument("--scenario", action="append", choices=("A1", "A2", "B1", "B2", "C1", "C2"))
        else:
            sub.add_argument("--smoke", action="store_true")
            sub.add_argument("--gradient-checkpointing", action="store_true")
            sub.add_argument("--reuse-groups", action="store_true", help="Train supervised triplets using reuse groups.")
            sub.add_argument("--train-pooling", choices=("cls", "mean"), help="Pooling used inside the SimCSE loss.")
        if name == "evaluate":
            sub.add_argument("--embeddings", type=Path, required=True)
            sub.add_argument("--a2", choices=("historical", "deduplicate"), default="historical")
            sub.add_argument("--java-k", choices=("notebook", "published"), default="notebook")
            sub.add_argument("--cosine-precision", choices=("float32", "float64"), default="float32")
        if name == "encode":
            sub.add_argument("--native-max-length", action="store_true")
            sub.add_argument("--batch-size", type=int, default=32)
            sub.add_argument("--pooling", choices=("mean", "cls"), help="Override checkpoint pooling for a diagnostic run.")
            sub.add_argument("--mean-embeddings", type=Path, help="Save paired mean embeddings from the same SimCSE forward pass.")
    args = parser.parse_args()
    if getattr(args, "scenario", None) and (len(set(args.scenario)) != len(args.scenario) or not set(args.scenario).issubset(SCENARIOS[args.language])):
        parser.error("Each scenario must occur once and belong to the language")
    if args.command == "train" and args.checkpoint:
        parser.error("Training starts from the pinned base model")
    if args.command == "train" and args.reuse_groups and args.mode != "supervised":
        parser.error("Reuse-group batches require supervised mode")
    if args.command == "train" and args.train_pooling and args.mode != "simcse":
        parser.error("Training pooling overrides require SimCSE mode")
    if args.command == "encode" and args.batch_size < 1:
        parser.error("Encoding batch size must be positive")
    if args.command == "encode" and args.mean_embeddings and (
        args.mode != "simcse" or args.pooling or args.mean_embeddings.resolve() == args.out.resolve()
    ):
        parser.error("Paired pooling requires SimCSE mode, separate output folders and no pooling override")
    if getattr(args, "offline", False):
        os.environ["HF_HUB_OFFLINE"] = "1"
    args.function(args)


if __name__ == "__main__":
    main()
