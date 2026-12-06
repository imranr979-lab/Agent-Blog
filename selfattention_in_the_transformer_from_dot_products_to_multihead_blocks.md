# Self-Attention in the Transformer: From Dot Products to Multi-Head Blocks

## Why attention exists: the problem with fixed context

Recurrent models like RNNs and LSTMs process a sequence one token at a time. At each step they update a hidden state `h_t`, and that fixed-size vector is the only channel carrying information forward. Anything the model needs from position 3 when it reaches position 300 must survive repeated compression into the same vector. LSTM gates help the state keep information over longer spans, but the bottleneck remains. Distant tokens influence the current step only through a chain of intermediate updates.

Attention changes the access pattern. Instead of routing everything through one state, each token can read directly from every other token, regardless of distance. The path between any two positions is a single step.

Self-attention is the case where queries, keys, and values all come from the same sequence. Given an input matrix `X` with one row per token, we compute

```
Q = X W_Q,   K = X W_K,   V = X W_V
```

Each token therefore produces a query (what it is looking for), a key (what it offers), and a value (the content it passes along).

The intuition is a soft, differentiable lookup. A dictionary lookup matches a query to exactly one key and returns its value. Attention instead scores the query against every key with dot products, normalizes those scores with a softmax over the key dimension, and returns a weighted average of the values. Strong matches dominate, but every entry contributes somewhat. Because the whole operation is differentiable, the projection matrices `W_Q`, `W_K`, and `W_V` can be learned by gradient descent.

This flexibility has a cost. The core operation is permutation-equivariant: shuffle the tokens and the attention scores shuffle with them, and nothing in the computation records that "dog" came before "bites." Attention captures which tokens relate to which, but not where they sit. Positional information must be injected explicitly, typically through positional encodings.

## The core math: queries, keys, values, and scaled dot-product

Self-attention starts with a matrix of token representations and produces a new matrix of the same length, where each row mixes information from the other rows. This section derives the formula and checks the shapes at each step.

### Inputs and projections

Let $n$ be the sequence length and $d_{\text{model}}$ the embedding width. The input is

$$
X \in \mathbb{R}^{n \times d_{\text{model}}}
$$

Each row $x_i$ is the embedding of token $i$. Self-attention learns three projection matrices:

$$
W_Q \in \mathbb{R}^{d_{\text{model}} \times d_k}, \quad W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}, \quad W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}
$$

The projections are

$$
Q = X W_Q \in \mathbb{R}^{n \times d_k}, \quad K = X W_K \in \mathbb{R}^{n \times d_k}, \quad V = X W_V \in \mathbb{R}^{n \times d_v}
$$

Row $i$ of $Q$ is the query for token $i$, the question it asks of the sequence. Row $j$ of $K$ is the key for token $j$, a label describing what it offers. Row $j$ of $V$ is the value, the content that gets copied if $j$ is attended to.

### The attention formula

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V
$$

Shapes flow through the expression as follows:

- $Q K^\top$: $(n \times d_k)(d_k \times n) = n \times n$. Entry $(i, j)$ is the dot product $q_i \cdot k_j$.
- Scaling by $1/\sqrt{d_k}$ leaves the shape unchanged.
- Softmax is applied **row-wise over keys**. For each query $i$, the weights $\alpha_{i,j}$ over $j = 1 \dots n$ are non-negative and sum to 1:

$$
\alpha_{i,j} = \frac{\exp(s_{i,j})}{\sum_{k=1}^{n} \exp(s_{i,k})}, \quad s_{i,j} = \frac{q_i \cdot k_j}{\sqrt{d_k}}
$$

- Multiplying by $V$: $(n \times n)(n \times d_v) = n \times d_v$.

The output row $i$ is a weighted average of value rows: $\sum_j \alpha_{i,j} v_j$.

### A 3-token example

Take $n = 3$, $d_{\text{model}} = d_k = d_v = 2$, and set $W_Q = W_K = W_V = I$, so $Q = K = V = X$ with

$$
X = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}
$$

The raw dot products $QK^\top$ are

$$
\begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \end{bmatrix}
$$

Dividing by $\sqrt{2} \approx 1.414$ gives scores $0.707$, $0$, and $1.414$ in the appropriate positions. Applying row-wise softmax:

- Row 1: $[0.401,\ 0.198,\ 0.401]$
- Row 2: $[0.198,\ 0.401,\ 0.401]$
- Row 3: $[0.248,\ 0.248,\ 0.503]$ (rounded)

Each row sums to 1. The output for token 1 is

$$
0.401\,[1,0] + 0.198\,[0,1] + 0.401\,[1,1] = [0.802,\ 0.599]
$$

### Why divide by $\sqrt{d_k}$?

Suppose the entries of $q$ and $k$ are independent, zero-mean, unit-variance random variables. Then $q \cdot k = \sum_{m=1}^{d_k} q_m k_m$ has variance $d_k$. For $d_k = 64$, the standard deviation of the raw scores is 8. Softmax then receives inputs with large gaps, so one weight approaches 1 and the rest approach 0. In that regime, gradients through the softmax are close to zero and learning stalls.

Dividing by $\sqrt{d_k}$ restores variance 1 regardless of $d_k$, keeping the softmax in a range where it still distributes weight across keys.


> **[IMAGE GENERATION FAILED]** Self-attention data flow: X is projected into queries, keys, and values; scaled dot products form an n×n weight matrix that mixes the value rows.
>
> **Alt:** Diagram of self-attention: input X projected into Q, K, V, then QK^T scaled and softmaxed into weights that mix V
>
> **Prompt:** Clean technical diagram, white background, flat style. Left to right flow: input matrix X (n × d_model) branches into three boxes labeled Q = XW_Q, K = XW_K, V = XW_V. Q and K meet at a box 'QKᵀ / √d_k' producing an n×n grid labeled 'scores', then 'softmax (row-wise over keys)' producing 'weights α (n×n)', which multiplies V in a final box 'α V' producing output (n × d_v). Use consistent colors, clear arrows, minimal text, shape annotations on each arrow.
>
> **Error:** 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\nPlease retry in 14h12m53.217158086s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://aistudio.google.com/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'description': 'Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaDimensions': {'model': 'gemini-2.5-flash-preview-image', 'location': 'global'}}, {'description': 'Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}, {'description': 'Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_input_token_count', 'quotaId': 'GenerateContentInputTokensPerModelPerMinute-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '51173s'}]}}


## Minimal implementation: single-head self-attention in NumPy

This section implements scaled dot-product self-attention with a causal mask and checks the result against properties that must hold for any correct implementation. The code uses the notation from earlier in the post: $X \in \mathbb{R}^{n \times d_{model}}$, projection matrices $W_Q, W_K \in \mathbb{R}^{d_{model} \times d_k}$, and $W_V \in \mathbb{R}^{d_{model} \times d_v}$.

### Numerically stable softmax

Softmax is applied over the key dimension, so each row of the score matrix becomes a probability distribution over positions. Subtracting the row-wise maximum does not change the result, because softmax is invariant to adding a constant to every entry in a row. It does prevent `np.exp` from overflowing on large scores.

```python
import numpy as np

def softmax(scores: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(scores, axis=axis, keepdims=True)
    e = np.exp(scores - m)  # largest exponent is 0, so no overflow
    return e / np.sum(e, axis=axis, keepdims=True)
```

### Attention with a causal mask

```python
def causal_self_attention(X, W_Q, W_K, W_V):
    """Single-head scaled dot-product self-attention with a causal mask.

    X:   (n, d_model)
    W_Q: (d_model, d_k)
    W_K: (d_model, d_k)
    W_V: (d_model, d_v)
    Returns: output (n, d_v), weights (n, n)
    """
    Q = X @ W_Q                      # (n, d_k)
    K = X @ W_K                      # (n, d_k)
    V = X @ W_V                      # (n, d_v)
    d_k = Q.shape[-1]

    scores = Q @ K.T / np.sqrt(d_k)  # (n, n)

    n = X.shape[0]
    future = np.triu(np.ones((n, n), dtype=bool), k=1)  # True above diagonal
    scores = np.where(future, -np.inf, scores)          # mask BEFORE softmax

    weights = softmax(scores, axis=-1)                  # (n, n)
    out = weights @ V                                   # (n, d_v)
    return out, weights
```

### Why `-inf` and not `0`

The mask must be applied to the scores before the softmax, and the masked value must be `-inf`.

- Setting masked scores to `0` is wrong. Then $\exp(0) = 1$, so future positions still receive weight and contribute to the normalizer.
- Setting masked scores to `-inf` gives $\exp(-\infty) = 0$ exactly. Those positions drop out of both the numerator and the denominator, so each row is a correct distribution over the visible prefix.
- Masking after the softmax and renormalizing is also valid in principle, but it is easy to get wrong. A row that is entirely masked then divides by zero.

The diagonal is never masked, so every row has at least one finite score and the max-subtraction stays well defined.

### Verification

The following checks test properties that any correct causal attention must satisfy.

```python
n, d_model, d_k, d_v = 5, 8, 4, 6
rng = np.random.default_rng(0)
X = rng.standard_normal((n, d_model))
W_Q = rng.standard_normal((d_model, d_k))
W_K = rng.standard_normal((d_model, d_k))
W_V = rng.standard_normal((d_model, d_v))

out, A = causal_self_attention(X, W_Q, W_K, W_V)

# 1. Output shape is (n, d_v)
assert out.shape == (n, d_v)

# 2. Each attention row is a valid distribution
assert np.all(A >= 0)
assert np.allclose(A.sum(axis=-1), 1.0)

# 3. Masked weights are exactly zero (not just small)
upper = np.triu_indices(n, k=1)
assert np.all(A[upper] == 0.0)

# 4. Causality: changing a future token must not change earlier outputs
X2 = X.copy()
X2[-1] += 10.0
out2, _ = causal_self_attention(X2, W_Q, W_K, W_V)
assert np.allclose(out[:-1], out2[:-1])

print("all checks passed")
```

The fourth check catches masking bugs that the first three can miss. For example, a mask that is transposed or off by one still produces normalized rows, but it leaks information from future tokens. Comparing outputs under a perturbation of the future input exposes that leak directly.

### Failure modes to keep in mind

- **Numerical instability:** Without max-subtraction, large scores overflow to `inf` and then produce `nan`. The $1/\sqrt{d_k}$ scaling also keeps score variance from growing with dimension.
- **Quadratic memory:** The `(n, n)` weight matrix dominates memory for long sequences. This implementation materializes it in full, so memory grows as $O(n^2)$.
- **Masking bugs:** Masking after softmax, using `0` instead of `-inf`, or using the wrong diagonal offset in `np.triu` all produce plausible-looking output. The causality check above is the most direct way to catch them.

## Multi-head attention and the rest of the block

A single attention head produces one set of mixing weights over the sequence. Multi-head attention lets the model track several kinds of relationships at once by giving each head its own subspace of the representation.

### Splitting d_model into heads

Project the input into queries, keys, and values at full model width:

- Q = X W_Q, K = X W_K, V = X W_V, each of shape (n, d_model)

Choose a head count h and set d_k = d_model / h. This division must be exact. Slice each projection into h column blocks of width d_k:

- Q_i = Q[:, i·d_k : (i+1)·d_k], and likewise K_i and V_i

Each head runs scaled dot-product attention on its own slice:

- head_i = softmax(Q_i K_iᵀ / √d_k) V_i, with shape (n, d_k)

The heads share no intermediate state, so they can run in parallel. Real implementations usually reshape the projections into a single batched tensor of shape (h, n, d_k) rather than looping over heads. Total compute is similar to one full-width attention, because each head works in a d_k-dimensional space.

### Concatenating and projecting with W_O

Concatenate the head outputs along the feature axis:

- Concat(head_1, …, head_h) has shape (n, h·d_k) = (n, d_model)

Then apply the output projection W_O of shape (d_model, d_model):

- MHA(X) = Concat(head_1, …, head_h) W_O

Without W_O, each head's result would stay confined to its own block of coordinates. The output projection lets information from different heads mix, so downstream layers see a single representation rather than h separate ones.

### Placing attention inside a block

Attention is only one sublayer. A standard Transformer block wraps it with residual connections and layer normalization (LN), then adds a position-wise feed-forward network (FFN):

1. Attention sublayer: the residual connection adds the attention output back to its input.
2. Feed-forward sublayer: the same residual pattern applies to FFN(x), typically two linear layers with a nonlinearity and a wider hidden size.

The residual connection gives gradients a direct path through the stack and lets each sublayer learn a correction to its input. Layer normalization rescales each token's feature vector across d_model, which keeps activations in a predictable range.

### Pre-norm vs post-norm

The two conventions differ only in where LN sits relative to the residual addition.

- **Post-norm:** x ← LN(x + Sublayer(x)). This matches the original Transformer formulation. Every residual path passes through a normalization, which can make very deep stacks harder to optimize without careful learning-rate warmup.
- **Pre-norm:** x ← x + Sublayer(LN(x)). The residual path is an unnormalized sum, which tends to keep gradients well behaved in deep networks.

Pre-norm is the more common choice in modern implementations. When you use it, remember to apply one final LN after the last block, since the residual stream itself is never normalized. Forgetting that step is a frequent source of subtle bugs.


> **[IMAGE GENERATION FAILED]** Multi-head attention splits the model width into h heads, concatenates their outputs, and applies W_O before the residual and feed-forward sublayers.
>
> **Alt:** Diagram of multi-head attention: input split into h heads, each computing attention, concatenated and projected by W_O, then residual and FFN
>
> **Prompt:** Clean technical block diagram, white background, flat style. Input X (n × d_model) flows into a multi-head attention box showing h parallel head boxes labeled 'head_1 ... head_h, each (n × d_k)', then a 'Concat (n × d_model)' box, then 'W_O' box, then a '+ residual' circle, then 'LayerNorm', then 'FFN' box, then another '+ residual' and 'LayerNorm', output arrow. Arrows labeled with shapes. Minimal text, consistent colors.
>
> **Error:** 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/rate-limit. \n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\n* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-2.5-flash-preview-image, description: Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.\nPlease retry in 14h12m53.053562209s.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.Help', 'links': [{'description': 'Learn more about Gemini API quotas', 'url': 'https://aistudio.google.com/docs/rate-limits'}]}, {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'description': 'Generate content input tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_input_token_count', 'quotaId': 'GenerateContentInputTokensPerModelPerMinute-FreeTier', 'quotaDimensions': {'model': 'gemini-2.5-flash-preview-image', 'location': 'global'}}, {'description': 'Generate content requests per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}, {'description': 'Generate content requests per day limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.', 'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaDimensions': {'location': 'global', 'model': 'gemini-2.5-flash-preview-image'}}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '51173s'}]}}


## Cost, scaling, and efficiency trade-offs

Self-attention is expressive, but its cost grows quickly with sequence length. Let `n` be the number of tokens, `d` the model width, and `d_k` the query/key width. The input is `X ∈ R^{n×d}`, and we form `Q = X W_Q`, `K = X W_K`, and `V = X W_V`.

### The n × n attention matrix

The score matrix `S = QKᵀ / √d_k` has shape `n × n`. Every token scores every other token, so the matrix holds `n²` entries regardless of how small `d` is. Softmax over the key dimension produces another `n × n` matrix of weights `A`.

With float32 storage, each entry takes 4 bytes, so one head's weights need `4n²` bytes. For `n = 4096`, that is about 16.8M entries, or roughly 64 MiB per head. Doubling `n` quadruples this cost. Across `H` heads and batch size `B`, the attention weights alone need about `4·B·H·n²` bytes per layer, before counting activations saved for backpropagation.

### Counting the FLOPs

Computing `QKᵀ` multiplies an `n × d_k` matrix by a `d_k × n` matrix, which costs about `2n²d_k` FLOPs. Computing `AV` multiplies `n × n` by `n × d_v`, costing about `2n²d_v`. For one head with `d_k = d_v = d_h`, the total is about `4n²d_h`. Summing over heads with `H·d_h = d` gives roughly `4n²d`, so the attention core is **O(n²d)** in time.

The projections `Q`, `K`, `V`, and the output projection cost about `8nd²` FLOPs in total. Attention dominates when `4n²d > 8nd²`, that is, when `n > 2d`. Short sequences are dominated by the linear projections, while long sequences are dominated by the quadratic term.

### KV caching during decoding

During autoregressive generation, token `t` attends to all previous positions. Without caching, each step recomputes keys and values for the entire prefix, repeating work that has not changed.

A KV cache stores `K` and `V` for past positions. Each new step computes only the new token's `q`, `k`, and `v`, appends `k` and `v` to the cache, and attends over the cache. Per-step attention cost drops to about `O(td)`, but cache memory grows linearly with sequence length, roughly `2·n·d` values per layer per sequence. The trade is memory for recomputation. In serving, this cache is often the binding resource.

### Mitigation strategies

- **Sparse or windowed attention:** Each token attends to a local window of size `w` or a fixed sparse pattern. Pair count falls from `n²` to about `n·w`. The cost is that long-range information must propagate through multiple layers or through designated global tokens.
- **Low-rank approximations:** The attention map or the keys and values are projected into a smaller space, reducing cost toward linear in `n`. The cost is approximation error, which depends on the data and the task.
- **FlashAttention-style tiling:** The computation is restructured into blocks that fit in fast on-chip memory, using an online softmax so the full `n × n` matrix is never written to slow memory. The result is still exact attention. Memory traffic and peak score-matrix storage drop, but the FLOP count stays `O(n²d)`. This is an IO-aware improvement, not a change in asymptotic compute.

The right choice depends on whether you can accept approximation, whether you are training or decoding, and whether the bottleneck is compute, memory capacity, or memory bandwidth.

## Failure modes and debugging checklist

Self-attention bugs rarely crash. They usually produce plausible-looking tensors that train poorly or generate odd outputs. The checks below cover four common failure families.

### 1. Masking bugs

- **Wrong triangular direction.** A causal mask must block future keys, so query position `i` may attend only to keys `j <= i`. Using `np.triu` where you need `np.tril` (or the reverse) lets tokens see the future without any error.
- **Padding not masked.** Padding keys should receive zero weight from every query. Build a batch with padding and verify that the weights on padded columns are exactly zero.
- **Mask applied after softmax.** Multiplying probabilities by a 0/1 mask breaks the normalization, so rows no longer sum to 1. Masks belong in the scores, as `-inf` or a large negative value, before softmax.

**Check:** assert that masked entries are zero and that each row sums to 1.

### 2. Numerical issues

- **NaN rows from fully masked queries.** If every key for a query is masked, softmax computes `0/0`. Make sure each query has at least one valid key, or explicitly zero out those rows.
- **Overflow from missing scaling.** Without dividing by `sqrt(d_k)`, dot products grow with dimension and softmax saturates into near one-hot rows, which starves gradients. Subtracting the row maximum before `exp` prevents overflow.
- **fp16 range limits.** Scores that are fine in fp32 can overflow fp16, whose maximum is about 65504. Compute scores and softmax in fp32 and cast the result back. If you use a large negative mask value, pick one that is finite in your dtype.

### 3. Shape errors

Trace shapes explicitly. Start with `X` of shape `(B, n, d_model)`. After projecting with `W_Q`, `W_K`, `W_V` and splitting heads, `Q`, `K`, `V` should be `(B, H, n, d_k)`. Scores `Q @ K^T` should be `(B, H, n, n)`, and the merged output should be `(B, n, H*d_v)`.

Common mistakes:
- Reshaping `(B, n, H, d_k)` directly to `(B, H, n, d_k)` without a transpose, which mixes tokens and heads.
- Transposing the wrong axes before `K^T`, so the product is over the wrong dimension.
- Forgetting to transpose back before merging heads.

**Check:** add assertions after every reshape and transpose. They are cheap and localize the bug immediately.

### 4. Attention map sanity

Dump the weights for one example and inspect them.

| Symptom | Likely cause |
|---|---|
| Rows do not sum to 1 | Mask applied after softmax, or softmax over the wrong axis |
| Nonzero weights above the diagonal in a causal model | Wrong mask direction |
| Every row near `1/n` (uniform) | Scores too small, bad initialization, or scaling applied incorrectly |
| Every row one-hot on the same token | Saturated scores, often from missing `sqrt(d_k)` scaling |
| Strong diagonal or previous-token pattern | Often normal in early layers; verify rather than assume a bug |

Softmax must run over the key dimension, the last axis of the `(n, n)` score matrix. Running it over queries is a common, silent error.

## Security and privacy considerations when serving attention models

Serving a transformer is more than running a forward pass. The intermediate state attention creates is sensitive, and it can outlive the request that produced it. Treat it as user data.

**KV caches hold user content.** During autoregressive decoding, each layer stores the key and value tensors (K and V) for every prompt and generated token so later steps can reuse them. These tensors are learned projections of the input, and they can carry enough information to reconstruct or infer what the user typed. Cache entries must be isolated per session. Never reuse a cache slot for another request without clearing it, and free it when the session ends.

**Attention maps and activations can leak content through logs.** Debugging tools often dump attention weights, per-layer activations, or logits. An attention map shows which tokens the model focused on, and activations are a compressed encoding of the prompt. If these reach a log aggregator or crash report, you have copied sensitive input into a system with weaker access control. Log metadata such as shapes, latencies, and token counts instead. If you must inspect tensors, do it offline on synthetic data.

**Padding and batching can cross request boundaries.** Batched inference packs several sequences into one tensor. If the attention mask is wrong, or cache slots or padding positions are reused incorrectly, a token from request A can be attended to by request B. Common causes include:

- A padding mask built from the wrong lengths, so pad positions are not excluded
- A reused cache slot that still holds the previous sequence's K and V
- A causal mask applied per batch rather than per sequence

Add a test that runs two different prompts in one batch and asserts that each output matches its solo run.

**Practical controls:**

- **Per-request cache isolation:** allocate or namespace cache memory per session, and clear it on completion, timeout, or error.
- **Redacted logging:** log request IDs, sequence lengths, and timings, and hash or drop content fields. Keep attention and activation dumps behind debug flags that are off in production.
- **Input length limits:** cap prompt and generation lengths. This bounds the quadratic attention cost and the KV cache size per request, which limits both denial-of-service risk and the memory holding user data.

These controls keep attention state scoped to the request that created it, which is the core privacy property to protect.

## Putting It Together: A Checklist and Next Steps

Self-attention reduces to a short pipeline. Once you can name each stage and check its shapes, the full Transformer block becomes much easier to reason about.

### The pipeline in one pass

Given an input matrix `X` of shape `(n, d_model)`, where `n` is the sequence length:

1. **Project:** compute `Q = X W_Q`, `K = X W_K`, and `V = X W_V`.
2. **Score:** compute `S = Q Kᵀ / √d_k`. Entry `S[i, j]` measures how much position `i` should attend to position `j`.
3. **Mask:** set disallowed entries (for example, future positions in a causal model) to `-∞` before normalizing.
4. **Softmax:** apply softmax over the key dimension, so each row `A[i, :]` is a probability distribution.
5. **Weight values:** compute `O_h = A V`.
6. **Project output:** concatenate heads and apply `W_O` to produce the layer output.

Keep the shapes in view at every step. Most bugs appear as silent shape broadcasts or as a softmax taken over the wrong axis.

### Implementation checklist

- [ ] Shapes: `Q`, `K`, `V` are `(n, d_k)` (or `(n, d_v)` for `V`); `S` and `A` are `(n, n)`.
- [ ] Scaling: you divide by `√d_k`, not by `d_k` or `d_model`.
- [ ] Softmax axis: normalization runs over keys (the last axis of `S`).
- [ ] Numerical stability: subtract the row maximum before exponentiating, and handle fully masked rows explicitly.
- [ ] Causal mask: the upper triangle above the diagonal is masked, and the mask is applied before softmax, not after.
- [ ] Memory: you understand that `S` costs O(n²) memory per head, so long sequences need chunking or other approaches.
- [ ] Tests: output shape is correct, rows of `A` sum to 1, and a causal model's output at position `i` does not change when you alter inputs at positions `j > i`.

### Suggested extensions

Once the single-head version passes these checks, try the following:

- **Cross-attention:** in encoder-decoder models, queries come from the decoder while keys and values come from the encoder output. Only the source of `K` and `V` changes; the rest of the pipeline is identical.
- **Relative or rotary position encodings:** instead of adding absolute position vectors to `X`, modify `Q` and `K` (or the scores) to encode relative offsets. Rotary encodings rotate pairs of dimensions in `Q` and `K` by position-dependent angles.
- **Masked multi-head variants:** split `d_model` into `h` heads, apply the same causal mask to each head, then concatenate and project with `W_O`. Verify that each head's mask is identical and that the head dimension is `d_k = d_model / h`.

### Verification exercise

Pick a reference framework you already use and check your implementation against it:

1. Fix random weights `W_Q`, `W_K`, `W_V` and an input `X` with a small `n` and `d_model`.
2. Run your NumPy function and the framework's attention module with those exact weights, with and without the causal mask.
3. Compare outputs using `np.allclose` with a tight tolerance, and also compare the attention matrices `A`.

If they differ, check the scaling factor, the mask direction, and the softmax axis first. Those three account for most discrepancies.
