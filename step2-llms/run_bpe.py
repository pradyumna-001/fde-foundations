from bpe import train_bpe, encode, decode

corpus = open("corpus_pt.txt", encoding="utf-8").read()

merges = train_bpe(corpus, vocab_size=80)
print("merges aprendidos:", merges)

texto = "o cliente perguntou o preço da moto"
tokens = encode(texto, merges)
print("tokens:", tokens)
print("roundtrip ok:", decode(tokens) == texto)