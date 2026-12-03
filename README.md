# ner

Named entities for [Telvax](https://github.com/telvax/telvax) with a token-classification model exported to ONNX
(BERT, DistilBERT), on `std.onnx` and `std.tokenize`. It needs the `telvax-onnx` build.

```sh
optimum-cli export onnx --model dslim/distilbert-NER --task token-classification models/ner
```

```telvax
from ner import load, entities

fn main() -> Result[(), Text]:
    let r = load("models/ner", std.map.new())?
    for e in entities(r, "Barack Obama visited Berlin.")?:
        std.io.println(f"{e.start} {e.end} {e.label} {e.score} {e.text}")
    Ok(())
```

`load(dir, rename)` reads `model.onnx` (or `model_quantized.onnx`), `tokenizer.json` and `config.json`; `rename` maps
the model's types to yours (`PER` to `PERSON`). `entities` is the `simple` aggregation of `transformers`' pipeline,
with the position of each entity in characters.

## Checked against transformers

On `dslim/distilbert-NER`, three sentences with seven entities: the same spans, labels and scores (to four decimals) as
`pipeline("token-classification", aggregation_strategy="simple")`. The only difference is cosmetic: `transformers`
shows a word piece as `##o`, here the text of the span.
