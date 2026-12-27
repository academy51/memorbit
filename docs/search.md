# Search

--8<-- "README.md:meaning"

## How results are ranked

1. memorbit takes the memories in scope: one user's, and one agent's if you name it.
2. Each gets a word score with BM25, a standard formula that favours rare words and
   short texts. The best match gets 1.
3. If you passed an embedder, each also gets a meaning score, the cosine similarity
   of the two vectors. The final score is 70% meaning and 30% words.
   In a large scope, only the memories that look most alike are compared in full.
4. Memories that score zero are left out, and the rest come back best first.

A score compares results within one search. It is not a probability, and scores from
two searches cannot be compared.

## Limits today

--8<-- "README.md:limits"
