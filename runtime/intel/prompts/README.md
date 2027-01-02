# Milestone prompts

`summary` asks for a summary of a short original story.

1. Tokenize `summary-document.txt` and `summary-request.txt` separately,
   with the tokenizer of the pinned model and without special tokens.
2. Keep the whole request. Cut the end of the document tokens so that both
   parts together hold exactly 1,000 tokens.
3. Write the document tokens and then the request tokens as little-endian
   u32 values: 4,000 bytes.

Stop if the document is too short to fill its part. Do not pad it.
The model may finish its summary before 256 tokens. Decoding continues to
256 in any case, so text after an end-of-text token is not part of it.

`chat-ids.txt` holds a conversation as token IDs of the pinned model, one
line per user message, with the chat markers around each message. The
llama.cpp benchmark printed them, so both programs read the same messages.
The first line starts with 400 tokens of an earlier `runtime/intel/README.md`, followed by the first
question.
