# Historical SOCO inputs

Download the exact historical SOCO_SBERT snapshot from Hugging Face. The downloader verifies the archive checksum and extracts the 27 source files into `dataset/local/`. Pass `--data PATH` to the runner if you keep the extracted files elsewhere. [Hugging Face dataset](https://huggingface.co/datasets/buelfhood/soco-sbert-historical) · [FIRE 2014 SOCO archives](https://doi.org/10.5281/zenodo.7433031)

```sh
python dataset/download.py
```

```text
dataset/local/
  TRAIN_java_.csv
  TRAIN_c_.csv
  TEST_java_{A1,A2,B1,B2,C2}.csv
  TEST_c_{A1,A2,B1,B2,C1}.csv
  Qrels/
  soco14-update.py
```

Each UTF-8 CSV contains headerless file ID and program text columns. Use the historical qrels and Python 3 evaluator alongside them. With `--reuse-groups`, supervised training builds one class per connected group of programs in `Qrels/TRAIN_java_.qrel` or `Qrels/TRAIN_c_.qrel`. The pair-label variant builds pairs in CSV order. The recovered Java notebook used a different pair order.
