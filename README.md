# Abstractive Text Summarization with Transformers

A small NLP application that uses a pretrained encoder-decoder transformer to generate concise summaries from user-provided text.

## Features
- Uses Hugging Face Transformers.
- Splits long input into manageable chunks.
- Generates abstractive summaries and combines them.
- Provides a simple command-line interface.

## Setup
```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
python src/summarize.py --text "Paste a paragraph or article here."
```

You can also summarize a UTF-8 text file:
```bash
python src/summarize.py --file sample.txt
```

The first run downloads the model and requires internet access. Model choice, output quality, latency and memory use depend on your hardware and input. This demo is not a substitute for checking the original document.
