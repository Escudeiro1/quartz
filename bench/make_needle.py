#!/usr/bin/env python3
"""Needle-in-a-haystack prompts: paragraphs of docs_corpus.txt (shuffled, repeated as needed) up to about
N tokens (~3.0 characters per token for this text), one unique fact inserted at a relative depth, then a question.
  make_needle.py TOKENS DEPTH SEED OUT"""
import random, sys
toks, depth, seed, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
paras = [p.strip() for p in open(__file__.rsplit('/', 1)[0] + '/docs_corpus.txt').read().split('\n\n') if len(p.strip()) > 80]
rng = random.Random(seed)
project = rng.choice(['lighthouse', 'orchard', 'glacier', 'harbor', 'meadow'])
code = str(rng.randint(10000, 99999))
needle = f"One of the special magic numbers for the {project} project is: {code}."
target = toks * 3.0
body, n = [], 0
while n < target:
    p = rng.choice(paras); body.append(p); n += len(p) + 2
k = int(len(body) * depth)
body.insert(k, needle)
text = "Read the following documentation carefully.\n\n" + "\n\n".join(body) + \
       f"\n\nQuestion: what is the special magic number for the {project} project mentioned in the documentation above? Answer with the number only."
open(out, 'w').write(text)
print(code)
