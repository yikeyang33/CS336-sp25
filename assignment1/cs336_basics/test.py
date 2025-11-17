from tokenizer import BPETokenizer
import cProfile, pstats, io

tokenizer = BPETokenizer(vocab_size=260, special_tokens=['<|endoftext|>'], PAT=r"[\p{L}]+|[\p{N}]+|[^\s\p{L}\p{N}]+")
tokenizer.train('/home/yangyike/self-learning/cs336/assignment1/data/toy_example.txt')
