# Self-Attention in Transformers: From Dot Products to Multi-Head Blocks

## Why self-attention exists: the problem with fixed context

Before self-attention, sequence models compressed history into a fixed-size state. A recurrent neural network (RNN) reads one token at a time and updates a hidden state, `h_t = f(h_{t-1}, x_t)`. If token 1 must influence token 50, that information has to survive 49 state updates. Each update can dilute or overwrite it, and gradients must travel back along the same chain. The path length between two tokens grows as O(n).

Self-attention changes this. Each token computes a weighted combination of every other token in one step, so the path length between any two positions is O(1). The connection is a single hop, not a chain.

Consider this sentence:

> "The trophy didn't fit in the suitcase because it was too big."

To resolve "it," the model must link the pronoun to "trophy," even though "suitcase" is closer. The correct referent depends on meaning ("too big" applies to the trophy). A model that only looks at the last few words may miss "trophy" entirely. A recurrent model must carry the representation of "trophy" through every intervening token. Self-attention lets the representation of "it" score "trophy" directly, regardless of distance.

Self-attention also enables parallelism. In an RNN, computing `h_t` requires `h_{t-1}`, so positions are processed sequentially. Self-attention computes all positions together. With token embeddings stacked as an `n × d` matrix `X`, the projections `Q = X W_Q`, `K = X W_K`, and `V = X W_V` produce every query, key, and value at once. The scores `Q Kᵀ / √d_k` cover all pairwise interactions in a few matrix multiplications, which is the kind of batched linear algebra that modern hardware handles well.

The trade-off is cost. The score matrix has `n × n` entries, so doubling the sequence length quadruples the number of scores and the memory needed to store them in a naive implementation. Self-attention therefore trades the linear-time chain of an RNN for constant path length and quadratic cost in sequence length. Later sections cover how practical systems manage that quadratic term.

## Queries, keys, and values from the same input

Self-attention starts by turning each token's vector into three different vectors: a query, a key, and a value. This section shows how those vectors are computed from one input matrix.

Let the input be a matrix $X \in \mathbb{R}^{n \times d_{\text{model}}}$, where $n$ is the number of tokens and each row is one token's embedding of size $d_{\text{model}}$. We have three learned weight matrices:

- $W_Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$
- $W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$
- $W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}$

The projections are matrix products:

$$
Q = X W_Q, \quad K = X W_K, \quad V = X W_V
$$

The shapes are $Q \in \mathbb{R}^{n \times d_k}$, $K \in \mathbb{R}^{n \times d_k}$, and $V \in \mathbb{R}^{n \times d_v}$. Row $i$ of each matrix belongs to token $i$. Queries and keys must share dimension $d_k$ so they can be compared with a dot product. Values can use a different width $d_v$, though many implementations set $d_v = d_k$.

**A lookup analogy, with a caveat.** It helps to think of attention as a soft dictionary lookup. A query is a search request, a key is a label each item advertises, and a value is the content returned when the label matches. The analogy breaks down in one important way: nothing is stored. The keys are computed from the input by $W_K$, and the weights are learned during training. The model learns what a useful "label" and a useful "content" look like for the task.

**A 3-token example.** Use $n = 3$ and $d_{\text{model}} = 4$, so $d_k = d_v = 2$:

$$
X = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 2 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{bmatrix}, \quad
W_Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad
W_K = \begin{bmatrix} 0 & 1 \\ 1 & 0 \\ 0 & 1 \\ 1 & 0 \end{bmatrix}, \quad
W_V = \begin{bmatrix} 1 & 1 \\ 0 & 0 \\ 0 & 1 \\ 1 & 0 \end{bmatrix}
$$

Computing $Q = XW_Q$ gives one row per token:

$$
Q = \begin{bmatrix} 2 & 0 \\ 0 & 3 \\ 1 & 1 \end{bmatrix}
$$

Similarly, $K = XW_K$ and $V = XW_V$ give:

$$
K = \begin{bmatrix} 0 & 2 \\ 3 & 0 \\ 1 & 1 \end{bmatrix}, \quad
V = \begin{bmatrix} 1 & 2 \\ 1 & 0 \\ 1 & 1 \end{bmatrix}
$$

Token 2, for example, has query $[0, 3]$, key $[3, 0]$, and value $[1, 0]$. All three come from the same embedding $[0, 2, 0, 1]$, but each projection extracts a different view of it.

**Why "self"?** In self-attention, $Q$, $K$, and $V$ all come from the same sequence $X$. Every token asks questions, advertises keys, and provides values within one sequence. In cross-attention, queries come from one sequence while keys and values come from another. The projection math is identical; only the source of the inputs changes.


> **[IMAGE GENERATION FAILED]** One input matrix X is projected three ways into queries, keys, and values, all from the same sequence.
>
> **Alt:** Diagram showing one input matrix X projected by three weight matrices into Q, K, and V
>
> **Prompt:** Clean technical diagram on white background: an input matrix X (n tokens × d_model) on the left, with three arrows labeled W_Q, W_K, W_V leading to three matrices Q (n × d_k), K (n × d_k), V (n × d_v). Minimal flat style, labeled shapes, no decorative elements.
>
> **Error:** 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\nPlease retry in 4h41m54.893695412s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://aistudio.google.com/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'description': 'Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaDimensions': {'model': 'gemini-2.5-flash-preview-image', 'location': 'global'}}, {'description': 'Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}, {'description': 'Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_input_token_count', 'quotaId': 'GenerateContentInputTokensPerModelPerMinute-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '16914s'}]}}


## Scaled dot-product attention step by step

We start with the input matrix $X$ of shape $n \times d_{\text{model}}$, where $n$ is the sequence length. Learned projections produce the queries, keys, and values:

$$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$

Here $Q$ and $K$ have shape $n \times d_k$, and $V$ has shape $n \times d_v$. This section uses a tiny example to walk through each step.

### Step 1: Scores $S = QK^\top$

Entry $S[i][j]$ is the dot product between query $i$ and key $j$. It measures how strongly position $i$ wants to attend to position $j$.

Take $d_k = 2$ with:

$$Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad K = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$$

Then

$$S = QK^\top = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$$

Row 1 is query $(1,0)$ compared against both keys, giving $[1, 1]$.

### Step 2: Scale and apply row-wise softmax

Divide by $\sqrt{d_k} = \sqrt{2} \approx 1.414$:

$$\frac{S}{\sqrt{d_k}} = \begin{bmatrix} 0.707 & 0.707 \\ 0 & 0.707 \end{bmatrix}$$

Softmax is applied **over the key dimension**, so each row becomes a probability distribution:

- Row 1: $[0.5, 0.5]$
- Row 2: $\left[\frac{1}{3.028}, \frac{2.028}{3.028}\right] \approx [0.330, 0.670]$

Each row sums to 1.

### Step 3: Weighted sum with $V$

Let $V = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$. The output is $Z = \text{softmax}(QK^\top / \sqrt{d_k})\, V$:

- $Z_1 = 0.5[1,2] + 0.5[3,4] = [2.00, 3.00]$
- $Z_2 = 0.330[1,2] + 0.670[3,4] \approx [2.34, 3.34]$

Each output row is a convex combination of the value rows.

### Step 4: Why scale by $1/\sqrt{d_k}$?

If the entries of $q$ and $k$ are roughly independent with zero mean and unit variance, then $q \cdot k$ is a sum of $d_k$ such terms. Its variance is $d_k$, so its standard deviation is $\sqrt{d_k}$. Scores therefore grow with dimension.

Consider $d_k = 64$, with unscaled scores $[8, 0]$:

- Unscaled softmax: $p_1 \approx 0.99966$, so $p_1(1-p_1) \approx 0.00034$. The gradient is nearly zero.
- Scaled by $\sqrt{64} = 8$, scores become $[1, 0]$: $p_1 \approx 0.731$, with $p_1(1-p_1) \approx 0.197$.

Scaling keeps the logits in a range where softmax still has useful gradients.

### Step 5: Verify shapes

Check dimensions at each stage:

```python
import numpy as np

n_q, n_k, d_k, d_v = 3, 5, 4, 6
Q = np.random.randn(n_q, d_k)
K = np.random.randn(n_k, d_k)
V = np.random.randn(n_k, d_v)

S = Q @ K.T / np.sqrt(d_k)                      # (n_q, n_k)
W = np.exp(S - S.max(1, keepdims=True))
W /= W.sum(1, keepdims=True)                     # softmax over keys
Z = W @ V                                        # (n_q, d_v)

assert Z.shape == (n_q, d_v)  # rows follow queries, not keys
```

In self-attention, $n_q = n_k = n$, so the distinction is easy to miss. The rule still holds: the output has one row per query.


> **[IMAGE GENERATION FAILED]** Scaled dot-product attention: compute QKᵀ, scale by 1/√d_k, apply row-wise softmax over keys, then weight V.
>
> **Alt:** Pipeline diagram of scaled dot-product attention: scores, scale, softmax, weighted sum with V
>
> **Prompt:** Clean left-to-right flowchart on white background showing scaled dot-product attention: Q and Kᵀ multiply to form S (n×n), then divide by √d_k, then row-wise softmax over keys producing weights (n×n), then multiply by V (n×d_v) to produce output Z (n×d_v). Label each arrow with the operation. Minimal flat style.
>
> **Error:** 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\nPlease retry in 4h41m54.696875007s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://aistudio.google.com/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'description': 'Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}, {'description': 'Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', 'quotaDimensions': {'model': 'gemini-2.5-flash-preview-image', 'location': 'global'}}, {'description': 'Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_input_token_count', 'quotaId': 'GenerateContentInputTokensPerModelPerMinute-FreeTier', 'quotaDimensions': {'model': 'gemini-2.5-flash-preview-image', 'location': 'global'}}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '16914s'}]}}


## Minimal NumPy implementation

This section builds a single-head self-attention function from scratch, adds an optional causal mask, and checks the result with assertions and a PyTorch reference.

Shapes and notation:

- `X`: input, shape `(n, d_model)`, one row per token
- `W_Q`, `W_K`: projections, shape `(d_model, d_k)`
- `W_V`: projection, shape `(d_model, d_v)`
- Softmax runs over the key dimension, so each row of weights sums to 1.

### The function

Subtracting the row maximum before `exp` keeps the values from overflowing. Softmax is shift-invariant, so the result is unchanged. A `-inf` score becomes exactly 0 after `exp`, which is how the causal mask removes positions.

```python
import numpy as np

def softmax(scores, axis=-1):
    shifted = scores - scores.max(axis=axis, keepdims=True)  # numerical stability
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)

def self_attention(X, W_Q, W_K, W_V, causal=False):
    Q = X @ W_Q                          # (n, d_k)
    K = X @ W_K                          # (n, d_k)
    V = X @ W_V                          # (n, d_v)
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)      # (n, n): rows = queries, cols = keys
    if causal:
        n = X.shape[0]
        future = np.triu(np.ones((n, n), dtype=bool), k=1)  # True above diagonal
        scores = np.where(future, -np.inf, scores)
    weights = softmax(scores, axis=-1)   # softmax over key dimension
    return weights @ V, weights          # (n, d_v), (n, n)
```

The diagonal is never masked, so every row has at least one finite score. That keeps the row maximum finite.

### Tests

The assertions check the output shape, that each attention row sums to 1, and that masked positions have exactly zero weight.

```python
def make_inputs(n=5, d_model=8, d_k=4, d_v=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d_model))
    W_Q = rng.standard_normal((d_model, d_k))
    W_K = rng.standard_normal((d_model, d_k))
    W_V = rng.standard_normal((d_model, d_v))
    return X, W_Q, W_K, W_V

def test_self_attention(causal):
    X, W_Q, W_K, W_V = make_inputs()
    n, d_v = X.shape[0], W_V.shape[1]
    out, w = self_attention(X, W_Q, W_K, W_V, causal=causal)

    assert out.shape == (n, d_v)
    assert w.shape == (n, n)
    assert np.allclose(w.sum(axis=-1), 1.0)
    if causal:
        future = np.triu(np.ones((n, n), dtype=bool), k=1)
        assert np.all(w[future] == 0.0)
    return out, w

for causal in (False, True):
    test_self_attention(causal)
print("NumPy checks passed")
```

### Comparing with PyTorch

Transposition and axis bugs can pass shape checks when the matrices are square, so compare against an independent implementation. `F.scaled_dot_product_attention` applies the same formula. Its `attn_mask` convention is the reverse of ours (`True` means "attend"), so this test uses `is_causal` to avoid mixing conventions.

```python
import torch
import torch.nn.functional as F

def check_against_torch(causal):
    X, W_Q, W_K, W_V = make_inputs()
    out, _ = self_attention(X, W_Q, W_K, W_V, causal=causal)

    Q, K, V = X @ W_Q, X @ W_K, X @ W_V
    ref = F.scaled_dot_product_attention(
        torch.from_numpy(Q), torch.from_numpy(K), torch.from_numpy(V),
        is_causal=causal,
    ).numpy()
    assert np.allclose(out, ref, atol=1e-10), "mismatch with PyTorch reference"

for causal in (False, True):
    check_against_torch(causal)
print("PyTorch reference matches")
```

### Edge cases and costs

- **Masking convention:** Our `causal=True` flag and PyTorch's boolean `attn_mask` use opposite meanings. Mixing them is a common source of silent errors.
- **Full mask rows:** If every key in a row is masked, softmax produces `NaN`. The causal mask avoids this by keeping the diagonal. A custom padding mask needs its own guard.
- **Memory:** The `scores` and `weights` matrices are `(n, n)`. Memory and compute grow as O(n²) in sequence length, so this version suits short sequences and teaching, not long-context inference.

## Multi-head attention and what each head can learn

A single attention head produces one attention map per sequence: one set of weights saying how much each token should draw from every other token. Multi-head attention runs several heads in parallel, each with its own learned projections, so the model can compute several different weightings over the same input.

### Splitting d_model into heads

Start with the input $X \in \mathbb{R}^{n \times d_{\text{model}}}$, where $n$ is the sequence length. The projections $W_Q$, $W_K$, and $W_V$ are each $d_{\text{model}} \times d_{\text{model}}$. After projecting, we slice the result into $h$ chunks, one per head. Each head works in a subspace of size

$$d_k = \frac{d_{\text{model}}}{h}$$

so $h$ must divide $d_{\text{model}}$ evenly.

Total compute stays close to that of one wide head. Each head computes an $n \times n$ score matrix from $d_k$-dimensional vectors, so the score cost across $h$ heads is $h \cdot n^2 \cdot d_k = n^2 \cdot d_{\text{model}}$. The projection cost is also unchanged. What changes is that you get $h$ independent attention maps instead of one. The tradeoff is that each head sees a smaller vector, so its individual capacity is lower.

### Concatenation and the output projection

Each head $i$ computes

$$\text{head}_i = \text{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right) V_i$$

with the softmax taken over the key dimension, so each row of weights sums to 1. Each head output has shape $n \times d_k$. We concatenate the heads along the feature axis to get $n \times d_{\text{model}}$, then apply the output projection:

$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W_O$$

$W_O$ is $d_{\text{model}} \times d_{\text{model}}$. It mixes information across heads, so the block's output is not just $h$ separate results placed side by side.

### What heads tend to learn

In trained models, heads often show distinct patterns. Some attend mostly to nearby tokens, some to specific relative positions, and some to tokens in syntactic relationships. This is an observed tendency, not a design guarantee. Training decides what each head learns, and many heads are redundant. Pruning a subset often costs little accuracy. Treat specialization as a useful mental model for debugging, not as a property you can rely on.

### The KV cache and memory cost

During autoregressive decoding, the model generates one token at a time. Recomputing keys and values for all previous tokens at every step would be wasteful, so implementations cache $K$ and $V$ for each layer. Each new token then computes only its own query, key, and value, and attends to the cache.

The cache is a memory cost. For standard multi-head attention, per layer and per sequence, it stores roughly $2 \cdot n \cdot d_{\text{model}}$ values. As an illustration with a hypothetical configuration of $d_{\text{model}} = 4096$, $n = 8192$, fp16 storage (2 bytes), and 32 layers, one sequence needs about $2 \cdot 8192 \cdot 4096 \cdot 2 \cdot 32 \approx 4.3$ GB. The cache grows linearly with both sequence length and batch size, so it often limits serving throughput before compute does.

Two variants reduce this cost:

- **Multi-query attention (MQA):** all query heads share one key head and one value head. The cache shrinks by a factor of $h$.
- **Grouped-query attention (GQA):** query heads share keys and values within $g$ groups. The cache shrinks by a factor of $h/g$.

Both trade some modeling capacity in keys and values for a smaller memory footprint, and the quality impact depends on the model and task.


> **[IMAGE GENERATION FAILED]** Multi-head attention runs several independent attention heads in parallel, then concatenates and projects their outputs.
>
> **Alt:** Diagram of multi-head attention: input split into parallel heads, each with its own projections, concatenated and projected out
>
> **Prompt:** Clean technical diagram on white background: input X feeds into h parallel attention head boxes, each labeled with its own W_Q^i, W_K^i, W_V^i and a small attention-map icon; outputs are concatenated and passed through W_O to produce the final output. Minimal flat style, labeled arrows.
>
> **Error:** 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\nPlease retry in 4h41m54.551372478s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://aistudio.google.com/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'description': 'Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_input_token_count', 'quotaId': 'GenerateContentInputTokensPerModelPerMinute-FreeTier', 'quotaDimensions': {'model': 'gemini-2.5-flash-preview-image', 'location': 'global'}}, {'description': 'Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}, {'description': 'Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaDimensions': {'model': 'gemini-2.5-flash-preview-image', 'location': 'global'}}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '16914s'}]}}


## Performance, memory, and numerical pitfalls

Self-attention is simple on paper, but its cost comes from the score matrix. For sequence length `n`, the scores `S = Q Kᵀ / √d_k` form an `n × n` matrix per head. Memory grows with `n²`, not `n`.

### Estimating the score matrix

Take `n = 4096` with fp16 values (2 bytes each):

- Entries per head: 4096 × 4096 ≈ 16.8M
- Bytes per head: ≈ 33.5 MB (32 MiB)
- 32 heads, batch size 1: ≈ 1 GiB per layer for scores alone

Softmax produces another `n × n` matrix, and training stores intermediates for backpropagation, so the real footprint is often higher.

Compare this with the feed-forward block. With `d_model = 4096` and a hidden width of `4 × d_model`, the FFN intermediate for 4096 tokens is 4096 × 16384 × 2 bytes ≈ 128 MiB. One head's scores (32 MiB) are smaller, but all 32 heads together (1 GiB) are about eight times larger. Doubling `n` quadruples the attention cost but only doubles the FFN cost, so attention becomes the bottleneck at long sequences.

### Why tiled kernels help

FlashAttention-style kernels process attention in blocks. They load tiles of Q, K, and V into fast on-chip memory (SRAM), maintain a running softmax, and write only the output to high-bandwidth memory (HBM). The full `n × n` matrix is never stored. The trade-off is some recomputation and more complex kernels, but reduced memory traffic usually dominates. The math is identical; only the order of operations changes.

### Failure modes

- **Fully masked rows produce NaN.** If every key is masked for a query, the softmax denominator is zero. Use a large finite negative value instead of `-inf`, or explicitly zero the output for those rows.
- **Padding leaks into softmax.** Apply the mask to logits *before* softmax. Multiplying weights by a mask afterward leaves rows unnormalized.
- **Wrong softmax axis.** Scores are indexed `[query, key]`, so normalize over keys (`dim=-1`). Using `dim=-2` normalizes over queries, which yields plausible-looking numbers and fails silently.

### Debugging checks

- **Row sums:** for non-fully-masked queries, each row of weights should sum to 1 within floating-point tolerance.
- **Attention entropy per head:** `H = -Σ p log p` per query. Near-zero entropy everywhere suggests hard, possibly collapsed attention. Entropy near `log n` everywhere suggests the head is diffuse, often from a wrong scale or mask.
- **Length-1 test:** with `n = 1`, softmax must return exactly 1, so the output must equal `V`. Failure points to shape or masking bugs.

```python
w = torch.softmax(scores, dim=-1)                 # softmax over keys
assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-3)
entropy = -(w * (w + 1e-12).log()).sum(-1)        # per query, per head
```

## Putting it together: the transformer block and key takeaways

Self-attention is one sublayer inside a transformer block, which is the unit that gets stacked to form the full model. A common (pre-norm) arrangement processes an input matrix `X` of shape `(n, d_model)`, where `n` is the sequence length, in four steps:

1. **Attention sublayer:** compute `A = Attention(LN(X))`.
2. **Residual connection:** add the sublayer output back to the input, `X' = X + A`. This gives gradients a direct path through the block.
3. **Layer normalization (LN):** normalize each token's feature vector before a sublayer. In the pre-norm form shown here, LN sits inside each sublayer's input path rather than after the residual add.
4. **Feed-forward sublayer:** apply a position-wise MLP, `F = FFN(LN(X'))`, then add the residual, `Y = X' + F`.

Each step keeps the shape `(n, d_model)`, so blocks can be stacked without changing dimensions.

**Positional information.** Self-attention is permutation-equivariant: if you reorder the rows of `X`, the output rows are reordered the same way, and nothing in the computation knows which token came first. Word order must therefore be injected explicitly. Positional encodings are added to the embeddings before the first block, `X = token_embeddings + positional_encodings`, so that `Q`, `K`, and `V` all carry position information.

**Reference table**

| Quantity | Formula | Shape |
|---|---|---|
| Queries | `Q = X W_Q` | `(n, d_k)` |
| Keys | `K = X W_K` | `(n, d_k)` |
| Values | `V = X W_V` | `(n, d_v)` |
| Scores | `S = Q Kᵀ / √d_k` | `(n, n)` |
| Weights | `softmax(S)`, over the key dimension (each row sums to 1) | `(n, n)` |
| Output | `softmax(S) V` | `(n, d_v)` |
| Multi-head | `concat(head_1…head_h) W_O` | `(n, d_model)` |

**Trade-offs to remember.** The score matrix is `n × n`, so attention compute and memory grow quadratically with sequence length. Multi-head attention usually sets `d_k = d_model / h`, which keeps total projection cost roughly constant as heads are added.

**Next steps**

- Implement multi-head attention by splitting `Q`, `K`, and `V` into `h` heads and concatenating the outputs.
- Add masking, such as a causal mask that sets future scores to `-∞` before the softmax.
- Add a KV cache so autoregressive decoding reuses past keys and values instead of recomputing them.
