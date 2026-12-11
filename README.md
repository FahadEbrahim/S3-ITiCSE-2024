# Semantic Similarity Search for Source Code Plagiarism Detection

Fahad Ebrahim and Mike Joy, ITiCSE 2024. [Paper](https://doi.org/10.1145/3649217.3653622)

## Setup and quick run

Use Python 3.11. Download the historical SOCO snapshot to `dataset/local/`, or pass `--data PATH` to use an existing copy. [Dataset sources and layout](dataset/README.md)

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python dataset/download.py
python run.py encode --language java --model plbart --scenario C2 --out work/plbart-c2
python run.py evaluate --language java --model plbart --scenario C2 --java-k published \
  --embeddings work/plbart-c2 --out results/plbart-c2
```

Omit `--scenario` for all five scenarios and an overall score. Java runs that follow the paper use `--java-k published`. To test the smaller C/C++ A2 split, pass `--a2 deduplicate` to evaluation.

## Supervised and unsupervised training

The completed S-3 matrix uses connected reuse groups for supervised triplets. Remove `--smoke` to train on the full split. Add `--offline` when the model is cached. Use `--device cuda` for GPU training and `--gradient-checkpointing` to reduce memory use.

```sh
python run.py train --language c --model codeberta --mode supervised --reuse-groups \
  --smoke --out work/supervised
python run.py encode --language c --model codeberta --mode supervised --scenario C1 \
  --checkpoint work/supervised/model --out work/supervised-c1
python run.py evaluate --language c --model codeberta --mode supervised --scenario C1 \
  --embeddings work/supervised-c1 --out results/supervised-c1
```

SimCSE trains on duplicate views with CLS pooling by default. Use `--mean-embeddings` to write a second readout from the same forward pass. To test mean pooling during training, add `--train-pooling mean`. Choose `codet5` for CodeT5-small or `codet5-base` for the larger checkpoint. [Training notebook](https://colab.research.google.com/drive/1Pn1gpeEFDZW1G3vuUxLs6j8I7Mhz84)

```sh
python run.py train --language c --model codet5 --mode simcse --smoke --out work/simcse
python run.py encode --language c --model codet5 --mode simcse --scenario C1 \
  --checkpoint work/simcse/model --out work/simcse-cls --mean-embeddings work/simcse-mean
python run.py evaluate --language c --model codet5 --mode simcse --scenario C1 \
  --embeddings work/simcse-mean --out results/simcse-mean
```

To evaluate an author checkpoint, pass its local Sentence Transformers model directory to `--checkpoint` with `--mode supervised`. Encoding uses up to 512 tokens by default. Use `--native-max-length` to test the model's native limit.

## Baselines

Run Dolos 2.5.1 on the historical TEST_FULL ZIP or run JPlag 2.12.1-SNAPSHOT on the extracted benchmark. Both commands score fresh rankings against the historical SOCO qrels. [Dolos 2.5.1](https://github.com/dodona-edu/dolos/releases/tag/v2.5.1) · [Historical TEST_FULL folder](https://drive.google.com/drive/folders/1ZLyYqcpEtQB7KFiGZHVQsFEzJDISb73C) · [ConPlag artifact with the legacy JAR](https://zenodo.org/records/7332790)

```sh
DATA=/path/to/SOCO_SBERT
python -m tools.run_dolos --data "$DATA" --raw-zip /path/to/TEST_FULL.zip \
  --language java --scenario C2 --out results/dolos-java-c2
python -m tools.run_jplag --data "$DATA" --benchmark /path/to/benchmark \
  --jar /path/to/jplag-2.12.1-SNAPSHOT-jar-with-dependencies.jar \
  --language java --scenario C2 --out results/jplag-java-c2
```

Use `--dolos PATH` if Dolos 2.5.1 is installed alongside another release. The JPlag `--benchmark` folder must contain `TEST_FULL/<language>/<scenario>/`. Use `--language c --scenario C1` for the C/C++ smoke.
