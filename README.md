# Ad email classifier

Six-class email classifier (labels 0 to 5): word-level encoding, trainable embedding, bidirectional LSTM (TensorFlow/Keras).

## Layout

```
src/preprocessing.py   clean_email_text, tokenize, build_vocab, encode (same code as the notebook)
src/predictor.py       EmailClassifier: loads the model and vocab, predicts on raw text
scripts/predict_csv.py batch predictions from a CSV
tests/                 preprocessing tests
artifacts/             model.keras and vocab.json go here (not included)
```

## Setup

```bash
pip install -r requirements.txt
pytest
```

## Export the model and vocab from the notebook

Run once, in the notebook, after training:

```python
model_lstm.save("artifacts/model.keras")
# vocab.json is already written by the encoding cell; copy it into artifacts/
```

`vocab.json` and `model.keras` must come from the same training run, and `src/preprocessing.py` must not change after training: any change to the cleaner or tokenizer changes which tokens the model sees.

## Use

```python
from src.predictor import EmailClassifier

clf = EmailClassifier()
clf.predict(["Anniversary special: buy one get one free at example.com/6058"])
```

```bash
python scripts/predict_csv.py emails.csv predictions.csv --text-col text
```
