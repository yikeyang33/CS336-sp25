import os
from tabnanny import process_tokens
import regex as re
import multiprocessing as mp
from typing import DefaultDict, Tuple, BinaryIO
from collections import defaultdict

class BPETokenizer:
	def __init__(self, vocab_size:int, special_tokens:list[str], **kwargs):
		self.vocab_size = vocab_size
		self.special_tokens = special_tokens
		self.PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""" # 分词匹配规则

		self.pre_token_cnt: DefaultDict[Tuple[bytes, ...], int] = defaultdict(int)

		self.vocab: dict[int, bytes] = {}
		self.merges: list[tuple[bytes, bytes]] = []
	def _find_chunk_boundaries(
		self,
		file: BinaryIO,
		desired_num_chunks: int,
		split_special_token: bytes,
	) -> list[int]:
		"""
		Chunk the file into parts that can be counted independently.
		May return fewer chunks if the boundaries end up overlapping.
		"""
		assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

		# Get total file size in bytes
		file.seek(0, os.SEEK_END)
		file_size = file.tell()
		file.seek(0)

		chunk_size = file_size // desired_num_chunks

		# Initial guesses for chunk boundary locations, uniformly spaced
		# Chunks start on previous index, don't include last index
		chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
		chunk_boundaries[-1] = file_size

		mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

		for bi in range(1, len(chunk_boundaries) - 1):
			initial_position = chunk_boundaries[bi]
			file.seek(initial_position)  # Start at boundary guess
			while True:
				mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

				# If EOF, this boundary should be at the end of the file
				if mini_chunk == b"":
					chunk_boundaries[bi] = file_size
					break

				# Find the special token in the mini chunk
				found_at = mini_chunk.find(split_special_token)
				if found_at != -1:
					chunk_boundaries[bi] = initial_position + found_at
					break
				initial_position += mini_chunk_size

		# Make sure all boundaries are unique, but might be fewer than desired_num_chunks
		return sorted(set(chunk_boundaries))
	def _process_chunk(self, args:tuple[str | os.PathLike, int, int, list[str]]) -> list[list[bytes]]:
		input_path, start, end, special_tokens = args
		with open(input_path, "rb") as file:
			file.seek(start)
			chunk = file.read(end - start).decode("utf-8", errors="ignore")
		pattern = "|".join(re.escape(tok) for tok in self.special_tokens)
		documents = re.split(pattern, chunk)

		pre_token_bytes: list[list[bytes]] = []
		for doc in documents:
			tokens = [match.group(0).encode("utf-8") for match in re.finditer(self.PAT, doc)]
			for token in tokens:
				token_bytes = [bytes([b]) for b in token]
				pre_token_bytes.append(token_bytes)
		return pre_token_bytes
	
	def train(self, path: str | os.PathLike, num_processes:int=4):
		# 1. Vocabulary initialization
		self.vocab = {i: bytes([i]) for i in range(256)} # the trained vocabulary dictionary
		for special_token in self.special_tokens:
			self.vocab[len(self.vocab)] = special_token.encode("utf-8")
		# 2. Pre-tokenization
		with open(path, "rb") as f:
			boundaries = self._find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

		task_args = [(path, start, end, self.special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]
		with mp.Pool(processes=num_processes) as pool:
			chunk_results = pool.map(self._process_chunk, task_args)
							
		# step3: Merges
		pre_tokens_bytes:list[list[bytes]] = [token for chunk in chunk_results for token in chunk]
		pair_to_indices = defaultdict(set)
		counts = defaultdict(int)
		for idx, token in enumerate(pre_tokens_bytes):
			for i in range(len(token)-1):
				pair = (token[i], token[i+1])
				counts[pair] += 1
				pair_to_indices[pair].add(idx)
		check = 0


		while len(self.vocab) < self.vocab_size:
			if not counts: # 没有任何可以合并的pair了，直接break
				break
			if check == 1:
						# --- 打印 pair 统计信息（按出现次数降序） ---
				sorted_pairs = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
				print("Pair statistics (top 50 shown):")
				for pair, count in sorted_pairs[:50]:  # 只显示前50条
					indices = pair_to_indices[pair]
					pair_str = b"".join(pair).decode(errors="replace")
					print(f"{pair_str}: count={count}, indices={list(indices)[:10]}...")  # indices只显示前10个
			check += 1
			max_pair = max(counts.items(),key=lambda x: (x[1], x[0]))[0]  # 先比较 cnt，再比较 pair
			self.merges.append(max_pair)
			self.vocab[len(self.vocab)] = max_pair[0] + max_pair[1]

			affected_indices = pair_to_indices[max_pair].copy()
			for j in affected_indices:
				token = pre_tokens_bytes[j]
				for i in range(len(token) - 1):
					old_pair = (token[i], token[i+1])
					pair_to_indices[old_pair].discard(j)
					counts[old_pair] -= 1
					if counts[old_pair] == 0:
						counts.pop(old_pair)
						pair_to_indices.pop(old_pair, None)

				merged = []
				i = 0
				while i < len(token):
					if i < len(token) - 1 and token[i] == max_pair[0] and token[i+1]== max_pair[1]:
						merged.append(max_pair[0]+max_pair[1])
						i += 2
					else:
						merged.append(token[i])
						i += 1
				pre_tokens_bytes[j]=merged

				token = pre_tokens_bytes[j]
				for i in range(len(token) - 1):
					pair = (token[i], token[i + 1])
					counts[pair] += 1
					pair_to_indices[pair].add(j)

	