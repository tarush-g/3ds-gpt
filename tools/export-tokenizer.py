import struct
import sentencepiece as spm

sp = spm.SentencePieceProcessor(
    model_file="models/mobilellm-q2/tokenizer.model"
)

vocab_size = sp.get_piece_size()

tokens = []
scores = []

for i in range(vocab_size):
    piece = sp.id_to_piece(i)

    if i == sp.bos_id():
        piece = "\n<s>\n"
    elif i == sp.eos_id():
        piece = "\n</s>\n"

    piece = piece.replace("▁", " ")

    tokens.append(piece.encode("utf-8"))
    scores.append(sp.get_score(i))

max_token_length = max(len(t) for t in tokens)

with open("models/mobilellm-tokenizer.bin", "wb") as f:

    f.write(struct.pack("<I", max_token_length))

    for token, score in zip(tokens, scores):
        f.write(struct.pack("<fI", score, len(token)))
        f.write(token)

print("Vocabulary:", vocab_size)
print("Max token length:", max_token_length)
print("Tokenizer exported successfully.")