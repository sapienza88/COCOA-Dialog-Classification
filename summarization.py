from transformers import pipeline, AutoTokenizer

def summarize_dialog(dialog):
    summarizer = pipeline("summarization", model="allenai/led-large-16384")
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large")
    input_tokens = tokenizer.encode(dialog, truncation=True)
    max_length =  int(len(input_tokens)/2)
    min_length = int(len(input_tokens)/4)
    # Generate the summary
    summary = summarizer(
        dialog,
        max_length=max_length,
        min_length=min_length,
        do_sample=False #deterministic
    )
    return str(summary[0]["summary_text"])
