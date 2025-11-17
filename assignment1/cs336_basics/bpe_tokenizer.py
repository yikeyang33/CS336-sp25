import os
import regex as re
import multiprocessing as mp
from typing import DefaultDict, Tuple, BinaryIO
from collections import defaultdict, Counter


class BytePair:
	__slots__ = ("count", "indices")
	def __init__(self):
		self.count = 0
		self.indices = Counter()
	def add(self, idx, cnt=1):
		self.count += cnt
		self.indices[idx] += 1
	def remove(self, idx, cnt=1):
		if self.indices.get(idx, 0) > 0:
			self.count -= cnt
			self.indices[idx] -= 1
			if self.indices[idx] == 0:
				del self.indices[idx]
class TokenEntry:
	__slots__ = ("token", "count")
	def __init__(self, token: tuple[bytes, ...], count: int):
		self.token = list(token)
		self.count = count
	def __repr__(self):
		token_str = [t.decode(errors='replace') if isinstance(t, bytes) else str(t) for t in self.token]
		return "[" + str(token_str) + ", " + str(self.count) + "]"

class BPETokenizer:
	def __init__(self, 
			  vocab_size:int, 
			  special_tokens:list[str], 
			  PAT:str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
			  **kwargs):
		self.vocab_size = vocab_size
		self.special_tokens = special_tokens
		self.PAT = PAT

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
	def _format_pair_stats(self, stats):
		parts = []
		for k, v in stats.items():
			key_str = b"".join(k).decode(errors='replace')  # 将 (b'l',b'o') -> "lo"
			parts.append(f"{key_str}: {v.count}")
		return ", ".join(parts)
	
	def train(self, path: str | os.PathLike, num_processes:int=8):
		# 1. Vocabulary initialization
		print("Initializing Vocabulary...")
		self.vocab = {i: bytes([i]) for i in range(256)} # the trained vocabulary dictionary
		for special_token in self.special_tokens:
			self.vocab[len(self.vocab)] = special_token.encode("utf-8")
		print("Finish initializing vocabulary")
		print("starting pre_tokenization...")
		# 2. Pre-tokenization
		with open(path, "rb") as f:
			boundaries = self._find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

		task_args = [(path, start, end, self.special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]
		with mp.Pool(processes=num_processes) as pool:
			chunk_results = pool.map(self._process_chunk, task_args)
		print("pre_tokenization finished")
		print("starting merging...")			
		# step3: Merges
		pre_tokens_bytes:list[list[bytes]] = [token for chunk in chunk_results for token in chunk]
		token_counter = Counter((tuple(token)) for token in pre_tokens_bytes)
		token_entries = [TokenEntry(token, cnt) for token, cnt in token_counter.items()]

		pair_stats = defaultdict(BytePair)
		for idx, entry in enumerate(token_entries):
			token = entry.token
			cnt = entry.count
			for i in range(len(token) - 1):
				pair = (token[i], token[i+1])
				pair_stats[pair].add(idx, cnt)

		while len(self.vocab) < self.vocab_size and pair_stats:
			if len(self.vocab) % 10 == 0:
				print("Vocab_size: " + str(len(self.vocab)))
			max_pair = max(pair_stats.items(), key=lambda x: (x[1].count, x[0]))[0]
			
			self.merges.append(max_pair)
			self.vocab[len(self.vocab)] = max_pair[0] + max_pair[1]

			affected_indices = list(pair_stats[max_pair].indices.keys())
			del pair_stats[max_pair]

			for idx in affected_indices:
				entry = token_entries[idx]
				token = entry.token
				cnt = entry.count
				# 删除旧pair
				for i in range(len(token) - 1):
					old_pair = (token[i], token[i+1])
					if old_pair in pair_stats:
						pair_stats[old_pair].remove(idx, cnt)
						if pair_stats[old_pair].count <= 0:
							del pair_stats[old_pair]
				# 合并max_pair
				new_token = []
				i = 0
				while i < len(token):
					if i < len(token) - 1 and token[i] == max_pair[0] and token[i+1] == max_pair[1]:
						new_token.append(max_pair[0]+max_pair[1])
						i += 2
					else:
						new_token.append(token[i])
						i += 1
				entry.token = new_token
				# 添加新pair
				for i in range(len(new_token) - 1):
					new_pair = (new_token[i], new_token[i+1])
					pair_stats[new_pair].add(idx, cnt)
	