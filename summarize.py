import argparse
import re
import torch
from transformers import pipeline

MODEL_NAME = "sshleifer/distilbart-cnn-12-6"

def split_text(text: str, max_words: int = 450):
    words = re.findall(r"\S+", text.strip())
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]

def summarize(text: str) -> str:
    if not text.strip():
        raise ValueError("Input text is empty.")
    device = 0 if torch.cuda.is_available() else -1
    summarizer = pipeline("summarization", model=MODEL_NAME, device=device)
    summaries = []
    for chunk in split_text(text):
        result = summarizer(
            chunk,
            max_length=130,
            min_length=30,
            do_sample=False,
            truncation=True
        )
        summaries.append(result[0]["summary_text"])
    if len(summaries) == 1:
        return summaries[0]
    combined = " ".join(summaries)
    # One final pass makes the chunk summaries more coherent.
    final = summarizer(combined, max_length=160, min_length=40, do_sample=False, truncation=True)
    return final[0]["summary_text"]

def main():
    parser = argparse.ArgumentParser(description="Summarize text with a pretrained transformer.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--file")
    args = parser.parse_args()
    text = args.text if args.text is not None else open(args.file, encoding="utf-8").read()
    print("\nSUMMARY\n-------")
    print(summarize(text))

if __name__ == "__main__":
    main()
