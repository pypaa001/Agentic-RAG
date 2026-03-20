# RAG Multi-Agent Q&A System
### AI Engineering Class Project

This project implements a multi-agent Retrieval-Augmented Generation (RAG) system for scientific literature Q&A. Given a set of PDF papers, it builds a FAISS vector index and answers questions using a swarm of specialised AI agents powered by [OpenAI Swarm](https://github.com/openai/swarm).

**Architecture:**
- **Indexer** — extracts and chunks PDF text, embeds it using `sentence-transformers/all-mpnet-base-v2`, and stores it in a FAISS vector index
- **Router agent** — classifies each question and routes it to the most appropriate specialist
- **Specialist agents** — Methods Analyst, Results Extractor, Skeptical Reviewer, General Synthesizer — each retrieves relevant context from FAISS at handoff time and answers directly
- **Langfuse** (optional) — provides observability tracing for agent runs, retrievals, and handoffs

---

## Setup

1. Copy `.env.example` to `.env` and fill in your `API_BASE_URL` (and optionally Langfuse keys)
2. Place PDF papers in the `./papers/` directory

## Execution

**Start Langfuse (optional tracing UI at http://localhost:3000):**
```bash
docker compose up langfuse-db langfuse -d
```

**Build the Docker image:**
```bash
docker compose build
```

**Index PDFs into the FAISS vector store:**
```bash
docker compose run --rm indexer
```
Or with custom paths:
```bash
docker compose run --rm indexer python indexer.py --pdf_dir /data/papers --index_dir /data/faiss_index
```

**Run the interactive Q&A agent:**
```bash
docker compose run --rm query
```
Or with a custom config or index path:
```bash
docker compose run --rm query python query.py --index_dir /data/faiss_index --config ./agents.yaml
```

**Stop Langfuse:**
```bash
docker compose stop langfuse langfuse-db
```

## Configuration

Agent behaviour, routing logic, retrieval settings (k, search type, score threshold), and model selection are all controlled via `agents.yaml` — no rebuild required when editing this file.

# File names

1. On the Theoretical Limitations of Embedding-Based Retrieval
2. Language Models Do Not Embed Numbers Continuously
3. Precise Zero-Shot Dense Retrieval without Relevance Labels

# Questions

Please do not include the text inside the "()" when you run the RAG.

There are three questions for each paper

1.(Methods) What theoretical framework and experimental setup do the authors use to establish a lower bound on the embedding dimension required to represent all top-k document subsets?
2.(Results) How do Gemini Embed and Qwen3 Embed score on the LIMIT benchmark (Recall@100), and what does their performance reveal about the role of embedding dimensionality?
3.(Limitations) What does the paper acknowledge about the inability to extend its theoretical guarantees to multi-vector or non-single-vector retrieval architectures?

4.(Methods) What three metrics do the authors use to evaluate how faithfully embedding models encode scalar numerical values, and how are these metrics defined?
5.(Results) How does linear reconstruction quality (R²) change across models as decimal precision increases, and which model family degrades most severely with mixed-sign inputs?
6.(Limitations) What does the consistently low PCA explained variance (below 40%) imply about the structure of embedding spaces, and what limitations does this place on using these models for numerical reasoning tasks?

7.(Methods) How does HyDE decompose the dense retrieval problem into two sub-tasks, and what roles do the instruction-following language model and the contrastive encoder each play?
8.(Results) How does HyDE compare to supervised baselines like ContrieverFT on TREC DL19/DL20, and on which metrics does it fall short?
9.(Limitations) What challenges does the multilingual setting expose in the HyDE framework, and what does the paper hypothesize as the root cause of the performance gap relative to fine-tuned models?

# Answers

1.[Methods Analyst]
The authors establish a theoretical lower bound on the embedding dimension required to represent all top-k document subsets by drawing on classical sphere-packing results from high-dimensional geometry. They consider document vectors \(v_1, \ldots, v_n \in \mathbb{R}^d\) and unit query vectors \(u \in \mathbb{R}^d\) with a fixed margin \(\gamma > 0\). A top-k subset \(S \subseteq [n]\) is realized with margin \(\gamma\) if there exists a unit query vector \(u_S\) such that the minimum inner product of \(u_S\) with any vector in \(S\) exceeds the maximum 
inner product with vectors outside \(S\) by at least \(2\gamma\). This setup allows them to apply geometry principles to establish an extreme lower bound on the embedding dimension necessary to represent certain sets as top-k retrievals (2508.21038v2.pdf, p.3-4).

To validate this theoretical limit experimentally, the authors directly optimize the document and query vectors with the test data in a setting free from usual model training constraints. This approach empirically shows how embedding dimension \(d\) enables solving retrieval tasks and reveals a "crucial point" for each \(d\) where the number of documents becomes too large for the embedding dimension to encode all combinations. These crucial points are gathered across various embedding dimensions and the relationship is modeled empirically with a polynomial function. Furthermore, they create a realistic and simple dataset, called LIMIT, based on these theoretical findings to stress test embedding models and observe these fundamental limitations in practice (2508.21038v2.pdf, p.2, 10).

In summary, their theoretical framework is grounded in geometric sphere-packing bounds related to the margin separation conditions for top-k retrieval subsets, and their experimental setup involves direct vector optimization and a specially constructed dataset to empirically confirm and explore these limits (2508.21038v2.pdf, p.3-4, 2, 10).

2.[Results Extractor]
Gemini Embed and Qwen3 Embed performance on the LIMIT benchmark (Recall@100) varies notably with embedding dimensionality. According to Table 5 on page 22 of 2508.21038v2.pdf:

- Qwen3 Embed shows Recall@100 scores increasing with dimension from near 0 at 32 and 64 dimensions, to 4.8 at 4096 dimensions.
- Gemini Embed starts near 0 at low dimensions, rising significantly only at higher dimensions, reaching 10.0 at 3072 dimensions.

This demonstrates a clear positive correlation between embedding dimensionality and performance on LIMIT recall, with much higher dimensions needed to achieve reasonable recall values. The embedding dimension acts as a bottleneck—low-dimensional embeddings perform very poorly, while larger embeddings enable better recall.

This reveals that higher embedding dimensionality is crucial for recall performance on the LIMIT benchmark, indicating that embedding models require sufficiently large vector dimensions to capture the complexity of the retrieval task effectively (2508.21038v2.pdf, p.22).

In summary, both Gemini Embed and Qwen3 Embed perform poorly at low dimensions but improve significantly at higher embedding dimensions, highlighting that embedding dimensionality plays a critical role in achieving high recall in retrieval benchmarks like LIMIT.

3.[Skeptical Reviewer]
The paper explicitly acknowledges that its theoretical insights and guarantees are limited to the most common type of embedding model, which are single-vector models. It states that these theoretical results do not necessarily hold for other architectures, such as multi-vector models. While the paper provides some initial empirical results involving non-single-vector models, it leaves the extension of its theoretical connections to these more complex settings as future work (2508.21038v2.pdf, p.10).

This limitation underlines an important assumption and threat to validity: the theoretical bounds and conclusions drawn in the paper about embedding dimension and retrieval capacity are restricted to single-vector retrieval architectures. The inability to generalize to multi-vector or non-single-vector architectures means that the paper's results may not apply to many state-of-the-art or emerging retrieval models that use these approaches, calling for caution in interpreting the findings in broader retrieval contexts (2508.21038v2.pdf, p.10).

4.[Methods Analyst]
The authors use three complementary metrics to evaluate how faithfully embedding models encode scalar numerical values. These metrics are defined as follows:

1. **Linear Reconstruction Correlation**: They assess how well a linear model can reconstruct the original scalar values \(X\) from the embeddings \(\hat{X}\). Formally, a linear model is trained such that \(\text{lin}(\hat{X}) \to X'\), with perfect reconstruction meaning \(\text{lin}(\hat{X}) = X\). The metric is the correlation between the predicted values \(X'\) from this linear model and the original scalars \(X\):
\[
\text{corr}(X', X) \approx 1
\]
This measures how well the numeric values can be linearly recovered from the embedding space (Eq. 1).

2. **Explained Variance Ratio by the First Principal Component**: Since the original scalar data have rank 1 (one dimension of variation), the embeddings \(\hat{X}\) are expected to have a principal component that explains almost all variance if they encode numbers faithfully. Principal Component Analysis (PCA) is applied to \(\hat{X}\), and the explained variance ratio (VR) of the first principal component (eigenvalue \(\lambda_0\)) relative to the sum of all eigenvalues is computed:
\[
\text{VR} = \frac{\lambda_0}{\sum_i \lambda_i} \approx 1
\]
This metric quantifies how much of the embedding variance is captured by a single principal dimension corresponding to the scalar values (Eq. 2).

3. **Correlation between the First Principal Component and the Original Scalars**: The PCA's first principal component is expected to align 
with the original scalar data. The correlation between the first principal component scores (PCA0) and the original scalars \(X\) is computed:
\[
\text{corr}(\text{PCA0}, X) \approx 1
\]
This quantifies whether the direction of maximal variance in the embedding matches the numeric ordering of the original values (Eq. 3).     

Together, these metrics evaluate the linear reconstructability, the dimensionality (single principal component dominance), and the alignment of embeddings with the numerical values, providing a principled framework for quantifying numerical embedding quality (2510.08009v1.pdf, pp. 2-3).

5.[Results Extractor]
As decimal precision increases, linear reconstruction quality (R²) degrades across all models for positive decimals, though most models maintain a high correlation (corr(X, X′) ≥ 0.95), indicating that the original samples can still be well-reconstructed from the embedding space 
even at very high precisions (2510.08009v1.pdf, p.5). However, when mixed-sign decimals are introduced, performance degrades for all models, most notably for condensed models. OpenAI models in particular degrade far more with decimal precision when negative decimals are included. Furthermore, Google’s Gemini-based model suffers the most severe degradation, dropping to at best medium correlation with precision beyond 
a = b = 7 (2510.08009v1.pdf, p.5).

In summary:
- Linear reconstruction R² decreases with increasing decimal precision for all models but generally remains high for positive decimals.     
- Mixed-sign inputs cause greater degradation across models.
- Condensed models degrade most severely.
- OpenAI models show particularly pronounced degradation with mixed-sign decimals.
- Google's Gemini model shows the most severe drop, falling to medium correlation at higher precisions.

(2510.08009v1.pdf, pp.5-6)

6.[Skeptical Reviewer]
The consistently low PCA explained variance (below 40%) in the embedding spaces implies that the embeddings do not preserve the one-dimensional nature of numerical magnitude effectively. Ideally, since the input scalars have rank 1 (one component of variation), a strong numeric embedding would also have a rank close to 1, meaning nearly all variance should be captured by the first principal component (explained variance ratio close to 1). The low explained variance indicates that the embedding space is high-dimensional and the numerical information is dispersed across multiple directions, rather than aligned primarily along a single principal component reflecting numeric value (2510.08009v1.pdf, pp.3-5).

This deficiency means the embeddings encode complex, multi-faceted features with additional "noise" rather than a clean, linear numeric structure. As a consequence, the models show volatile preservation of numeric relationships, especially with increasing decimal precision, and do not maintain strong correlation between the primary PCA component and the original scalar values (2510.08009v1.pdf, p.5).

Regarding limitations on numerical reasoning, this structural weakness restricts the ability of embedding models to support tasks requiring 
precise numerical understanding or linear numeric reconstruction. The failure to capture numbers in a low-rank, well-structured manner implies that the embeddings might be unable to accurately represent some numeric combinations or reason about numbers consistently. While some instruction-following or reasoning tasks may still be solved, there exist tasks that these models will never solve perfectly due to fundamental representational constraints (2508.21038v2.pdf, p.10). This raises concerns for applications in scientific domains or safety-critical fields where precise numerical representation is essential (2510.08009v1.pdf, p.1-2).

In summary, the low PCA explained variance indicates a dispersal of numeric information in embedding space, limiting the models' capacity for robust and reliable numerical reasoning, particularly at high precision or across large magnitude ranges. This represents a fundamental limitation on their use in tasks requiring precise numeric understanding.

7.[Methods Analyst]
HyDE decomposes the dense retrieval problem into two sub-tasks by leveraging two main components: an instruction-following language model (generative LLM) and a contrastive encoder. The generative language model is tasked with relevance modeling and instruction understanding, essentially capturing the concept of relevance through language generation rather than traditional numerical relevance scores. This allows bypassing the need for relevance labels. On the other hand, the contrastive encoder serves as a lossy compressor that outputs dense vectors representing documents, filtering out extra details and grounding the hypothetical relevance vectors to the actual corpus and real documents. Together, the two components form the backbone of HyDE, where the language model handles understanding and generation, while the encoder grounds those generated representations in the corpus for search (2212.10496v1.pdf, pp.4,7).

8.[Results Extractor]
On TREC DL19, HyDE shows comparable MAP and NDCG@10 to ContrieverFT and achieves the best recall@1k. However, on TREC DL20, HyDE obtains around 10% lower MAP and NDCG@10 than ContrieverFT, while having similar recall@1k. Thus, HyDE falls short compared to ContrieverFT specifically on MAP and NDCG@10 metrics on TREC DL20 (2212.10496v1.pdf, p.5).

Additionally, although HyDE is generally competitive with fine-tuned models like ContrieverFT, the fine-tuned ContrieverFT tends to perform 
better on FiQA and DBPedia datasets, which involve retrieval of financial posts or entities, suggesting some domain-specific advantages (2212.10496v1.pdf, p.5).

9.[Skeptical Reviewer]
The multilingual setting in HyDE exposes several challenges primarily related to training saturation and under-training across different languages. Specifically, the small-sized contrastive encoder becomes saturated as the number of languages increases, limiting its effectiveness (Conneau et al., 2020; Izacard et al., 2021). In contrast, the high-capacity generative LLM faces an issue of being under-trained for languages with fewer resources compared to English or French (Hoffmann et al., 2022). This combination of encoder saturation and generative model under-training poses difficulties for HyDE in multilingual retrieval settings (2212.10496v1.pdf, p.6).

Regarding the performance gap relative to fine-tuned models, the paper hypothesizes that the root cause lies in the under-training of non-English languages in both the pre-training and instruction learning stages. Although HyDE uses similar contrastive encoders as fine-tuned models like mContrieverFT, non-English languages have not been sufficiently represented or trained in these stages, leading to the observed performance margin (2212.10496v1.pdf, p.6).


# Any additional comments (optional)


