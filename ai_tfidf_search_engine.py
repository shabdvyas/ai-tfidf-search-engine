"""TF-IDF search engine - rank documents by relevance, stdlib only.

Builds an inverted index over a small study-notes corpus, computes
TF-IDF weights, and answers queries with cosine similarity - the
classic algorithm behind early search engines.
"""
import math
import re
from collections import Counter, defaultdict

DOCUMENTS = {
    "Photosynthesis Notes": "Plants convert sunlight water and carbon dioxide "
                            "into glucose and oxygen inside chloroplasts",
    "Cell Biology": "The mitochondria produces energy for the cell while the "
                    "nucleus stores DNA and controls cell activities",
    "Newton Laws": "Force equals mass times acceleration and every action has "
                   "an equal opposite reaction in mechanics",
    "Quadratic Equations": "Solve quadratic equations using factorisation "
                           "completing the square or the quadratic formula",
    "French Revolution": "The French Revolution began in 1789 and changed "
                         "politics society and monarchy in France",
    "Water Cycle": "Evaporation condensation and precipitation move water "
                    "between oceans land and atmosphere continuously",
    "Neural Networks": "Neural networks learn patterns from data using layers "
                       "of neurons weights activation functions and training",
    "Machine Learning Basics": "Machine learning models learn from data to "
                               "classify predict and cluster patterns",
}
STOPWORDS = {"the", "a", "an", "and", "or", "of", "to", "in", "for",
             "using", "while", "between", "into", "has", "is"}


def tokenise(text):
    return [w for w in re.findall(r"[a-z]+", text.lower())
            if w not in STOPWORDS]


class TfidfIndex:
    def __init__(self, documents):
        self.documents = documents
        self.tokens = {t: tokenise(b) for t, b in documents.items()}
        self.idf = self._compute_idf()
        self.vectors = {t: self._vectorise(toks)
                        for t, toks in self.tokens.items()}

    def _compute_idf(self):
        n = len(self.documents)
        df = Counter()
        for toks in self.tokens.values():
            df.update(set(toks))
        return {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}

    def _vectorise(self, toks):
        if not toks:
            return {}
        tf = Counter(toks)
        vec = {w: (count / len(toks)) * self.idf.get(w, 1.0)
               for w, count in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}

    def search(self, query, top=3):
        qvec = self._vectorise(tokenise(query))
        scored = []
        for title, dvec in self.vectors.items():
            score = sum(qvec.get(w, 0) * dvec.get(w, 0) for w in qvec)
            scored.append((score, title))
        return sorted(scored, reverse=True)[:top]

    def top_terms(self, title, n=4):
        vec = self.vectors[title]
        return sorted(vec.items(), key=lambda kv: -kv[1])[:n]


def main():
    index = TfidfIndex(DOCUMENTS)
    print("=== TF-IDF Search Engine ===")
    print(f"Indexed {len(DOCUMENTS)} documents, "
          f"vocabulary {len(index.idf)} terms")
    print("\nRarest (most informative) terms by IDF:")
    for word, idf in sorted(index.idf.items(), key=lambda kv: -kv[1])[:6]:
        print(f"  {word:16s} idf={idf:.3f}")
    print("\nTop TF-IDF terms per document:")
    for title in DOCUMENTS:
        terms = ", ".join(f"{w}({s:.2f})" for w, s in index.top_terms(title, 3))
        print(f"  {title:26s} {terms}")
    queries = ["how do plants make food from sunlight",
               "learn patterns from data",
               "force mass acceleration",
               "water evaporation rain"]
    for query in queries:
        print(f"\nQuery: \"{query}\"")
        for score, title in index.search(query):
            bar = "#" * int(score * 40)
            print(f"  {score:.3f}  {title:26s} {bar}")
    print("\nInsight: rare query terms get high IDF, so documents")
    print("matching them rank above documents matching common words.")


if __name__ == "__main__":
    main()
