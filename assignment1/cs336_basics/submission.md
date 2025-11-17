# assignment 1

Problem: transformer counting

(a) 

vocab_size : 50,257

context_length : 1,024

num_layers : 48

d_model : 1,600

num_heads : 25

d_ff : 6,400

Embedding: vocab_size * d_model = 50257 * 1600 = 80411200

Transformer_blocks: num_layer * (Q, K, V, O, ffn, ln) = 48 * (4 * 1600 * 1600 + 1600 * 6400 + 2*1600) = 512080000

output: norm + vocabsize * d_model（不用算，与开始的共享权重） = 80412800

Params: 212032000 flaots


