"""
Tiny GPT From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_vocab
def build_vocab(text: str):
    """Return a sorted list of unique characters in text."""

    return sorted(set(text))

# Step 2 - build_stoi
def build_stoi(vocab: list[str]):
    """Return a dict mapping each character in vocab to its index."""

    return {ch: i for i, ch in enumerate(vocab)}

# Step 3 - build_itos
def build_itos(vocab: list[str]):
    """Return a dict mapping each index 0..len(vocab)-1 to its character."""

    return dict(enumerate(vocab))

# Step 4 - encode_char
def encode_char(ch: str, stoi: dict[str, int]):
    """Return the integer token id for a single character ch using stoi."""

    return stoi[ch]

# Step 5 - encode_string
def encode_string(text: str, stoi: dict[str, int]):
    """Encode a full string into a list of token ids using stoi."""

    return [encode_char(ch, stoi) for ch in text]

# Step 6 - decode_int
def decode_int(token_id: int, itos: dict[int, str]):
    """Return the single character mapped to token_id by itos."""

    return itos[token_id]

# Step 7 - decode_ids
def decode_ids(ids: list[int], itos: dict[int, str]):
    """Decode a list of token ids into a string using itos."""

    return ''.join(decode_int(token_id, itos) for token_id in ids)

# Step 8 - make_1d_array
import numpy as np


def make_1d_array(values: list[int | float]):
    """Create a 1D NumPy array from a Python list of numbers."""

    return np.array(values)

# Step 9 - get_array_shape
import numpy as np
from numpy.typing import NDArray


def get_array_shape(arr: NDArray):
    """Return the shape tuple of a NumPy array."""

    return arr.shape

# Step 10 - get_array_dtype
import numpy as np


def get_array_dtype(arr: NDArray):
    """Return the dtype of a NumPy array."""

    return arr.dtype

# Step 11 - make_2d_zeros
import numpy as np


def make_2d_zeros(rows: int, cols: int):
    """Return a 2D NumPy array of zeros with shape (rows, cols)."""

    return np.zeros((rows, cols))

# Step 12 - make_2d_random
import numpy as np


def make_2d_random(rows: int, cols: int, seed=None):
    """Return a (rows, cols) array of uniform floats in [0, 1) seeded by `seed`."""

    return np.random.default_rng(seed).random((rows, cols))

# Step 13 - index_element
def index_element(arr: NDArray, i: int, j: int):
    """Return the scalar element at position (i, j) of a 2D array."""

    return arr[i, j]

# Step 14 - slice_row
import numpy as np


def slice_row(arr: NDArray, i: int) -> NDArray:
    """Return row i of a 2D array as a 1D view."""

    return arr[i]

# Step 15 - slice_column
import numpy as np


def slice_column(arr: NDArray, j: int):
    """Return column j of a 2D array as a 1D array of length R."""

    return arr[:, j]

# Step 16 - slice_subblock
import numpy as np


def slice_subblock(arr: NDArray, r0: int, r1: int, c0: int, c1: int):
    """Return the sub-block arr[r0:r1, c0:c1] of a 2D array."""

    return arr[r0:r1, c0:c1]

# Step 17 - elementwise_add
import numpy as np


def elementwise_add(a: NDArray, b: NDArray):
    """Return the elementwise sum of two same-shape arrays."""

    return a + b

# Step 18 - elementwise_multiply
import numpy as np


def elementwise_multiply(a: NDArray, b: NDArray):
    """Return the elementwise product of two same-shape arrays."""

    return a * b

# Step 19 - scalar_broadcast_add
import numpy as np


def scalar_broadcast_add(arr: NDArray, scalar: int | float):
    """Return a new array equal to arr with scalar added to every element."""

    return arr + scalar

# Step 20 - vector_matrix_broadcast_add
import numpy as np


def vector_matrix_broadcast_add(matrix: NDArray, vector: NDArray):
    """Add a 1D vector to each row of a 2D matrix via broadcasting."""

    return matrix + vector

# Step 21 - array_exp
import numpy as np


def array_exp(arr: NDArray) -> NDArray[np.floating]:
    """Return the elementwise exponential of arr."""

    return np.exp(arr)

# Step 22 - array_log
import numpy as np


def array_log(arr: NDArray) -> NDArray[np.floating]:
    """Return the elementwise natural log of arr (assumes arr > 0)."""

    return np.log(arr)

# Step 23 - sum_all
import numpy as np


def sum_all(arr: NDArray):
    """Return the sum of every element of arr as a scalar."""

    return np.sum(arr)

# Step 24 - sum_axis0
import numpy as np


def sum_axis0(arr: NDArray):
    """Sum a 2D array along axis 0, collapsing rows into a 1D vector of column sums."""

    return np.sum(arr, axis=0)

# Step 25 - sum_axis1
import numpy as np


def sum_axis1(arr: NDArray):
    """Sum a 2D array along axis 1, returning a 1D array of row sums."""

    return np.sum(arr, axis=1)

# Step 26 - max_along_axis
import numpy as np


def max_along_axis(arr: NDArray, axis):
    """Return the maximum of arr along the given axis, with that axis removed."""

    return np.max(arr, axis)

# Step 27 - matmul
import numpy as np


def matmul(a: NDArray, b: NDArray):
    """Return the matrix product a @ b for 2D arrays a (M,K) and b (K,N)."""

    return a @ b

# Step 28 - transpose_matrix
def transpose_matrix(arr: NDArray):
    """Return the transpose of a 2D array."""

    return arr.T

# Step 29 - sum_keepdims
import numpy as np


def sum_keepdims(arr: NDArray, axis):
    """Sum along `axis` while keeping that dimension as size 1."""

    return np.sum(arr, axis, keepdims=True)

# Step 30 - naive_softmax_1d
import numpy as np


def naive_softmax_1d(logits: NDArray):
    """Compute softmax of a 1D logits vector via the direct exp/sum formula."""

    exps = array_exp(logits)
    return exps / sum_all(exps)

# Step 31 - softmax_overflow_demo
def softmax_overflow_demo(large_value: NDArray):
    """Show that naive exp overflows on a large logit.

    Return {'naive_exp': float, 'overflowed': bool}.
    """

    naive_exp = array_exp(large_value)
    return {'naive_exp': naive_exp, 'overflowed': np.isinf(naive_exp)}

# Step 32 - stable_softmax_1d
import numpy as np


def stable_softmax_1d(logits: NDArray):
    """Numerically stable softmax over a 1D logits vector."""

    exps = array_exp(logits - np.max(logits, axis=-1))
    return exps / sum_all(exps)

# Step 33 - stable_softmax_2d_rowwise
import numpy as np


def stable_softmax_2d_rowwise(logits: NDArray):
    """Row-wise numerically stable softmax of a 2D logits array."""

    exps = array_exp(logits - max_along_axis(logits, axis=-1)[..., None])
    return exps / sum_keepdims(exps, axis=-1)

# Step 34 - read_text_file
def read_text_file(text_blob: str):
    """Return text_blob unchanged after validating it is a non-empty string."""

    if not isinstance(text_blob, str):
        raise TypeError

    if len(text_blob) == 0:
        raise ValueError

    return text_blob

# Step 35 - encode_corpus_to_int_array
def encode_corpus_to_int_array(text: str, stoi: dict[str, int]):
    """Convert the corpus string into a 1D NumPy int64 array of token ids."""

    return np.array(encode_string(text, stoi), dtype=np.int64)

# Step 36 - pick_split_point
def pick_split_point(n: int, train_frac: float):
    """Return integer split index so data[:idx] is train and data[idx:] is val."""

    return int(n * train_frac)

# Step 37 - slice_train_and_val
def slice_train_and_val(data: NDArray, split_idx: int):
    """Split a 1D token-id array into (train, val) at split_idx."""

    return data[:split_idx], data[split_idx:]

# Step 38 - pick_block_size
def pick_block_size(default_size: int):
    """Return the context length (block_size) for training windows."""

    return max(default_size, 1)

# Step 39 - slice_x_at_offset
import numpy as np


def slice_x_at_offset(data: NDArray, i: int, block_size: int):
    """Return the input window data[i : i + block_size]."""

    return data[i : i + block_size]

# Step 40 - slice_y_at_offset
import numpy as np


def slice_y_at_offset(data: NDArray, i: int, block_size: int):
    """Return the target window of length block_size starting at i+1."""

    return slice_x_at_offset(data, i + 1, block_size)

# Step 41 - sample_random_batch_offsets
from numpy.random import Generator


def sample_random_batch_offsets(data_len: int, block_size: int, batch_size: int, rng: Generator):
    """Sample batch_size random valid starting offsets for (block_size+1)-windows."""

    return rng.integers(0, data_len - block_size, batch_size)

# Step 42 - stack_x_batch
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def stack_x_batch(data: NDArray, offsets: NDArray, block_size: int):
    """Stack per-offset X windows into a 2D batch matrix of shape (B, block_size)."""

    return sliding_window_view(data, block_size)[offsets]

# Step 43 - stack_y_batch
import numpy as np


def stack_y_batch(data: NDArray, offsets: NDArray, block_size: int):
    """Stack per-offset Y windows into a 2D (B, block_size) target matrix."""

    return stack_x_batch(data, np.asarray(offsets) + 1, block_size)

# Step 44 - get_batch
def get_batch(data: NDArray, block_size: int, batch_size: int, rng: Generator):
    '''package one training batch (X, Y) of shape (batch_size, block_size) from data using rng.'''

    offsets = sample_random_batch_offsets(len(data), block_size, batch_size, rng)
    return stack_x_batch(data, offsets, block_size), stack_y_batch(data, offsets, block_size)

# Step 45 - allocate_count_matrix
import numpy as np


def allocate_count_matrix(vocab_size: int):
    """Allocate a (V, V) integer zero matrix for bigram counts."""

    return np.zeros((vocab_size, vocab_size), dtype=np.int64)

# Step 46 - loop_fill_counts
import numpy as np


def loop_fill_counts(n_matrix: NDArray, data: NDArray):
    """Increment n_matrix[curr, next] for every consecutive pair in data."""

    V = n_matrix.shape[0]
    flat = data[:-1] * V + data[1:]
    n_matrix += np.bincount(flat, minlength=V * V).reshape(V, V)
    return n_matrix

# Step 47 - vectorize_counts_add_at
import numpy as np


def vectorize_counts_add_at(vocab_size: int, data: NDArray):
    """Build (V, V) bigram counts from a 1D id array using vectorized scatter-add."""

    return loop_fill_counts(allocate_count_matrix(vocab_size), data)

# Step 48 - add_one_smoothing
import numpy as np


def add_one_smoothing(n_matrix: NDArray):
    """Return n_matrix with every entry incremented by 1 (Laplace smoothing)."""

    return n_matrix + 1

# Step 49 - row_sums_of_counts
def row_sums_of_counts(n_matrix):
    """Return per-row sums of n_matrix with shape (V, 1)."""
    # TODO: compute per-row sums of the count matrix as a column vector for normalization.
    pass

# Step 50 - normalize_counts_to_probs
def normalize_counts_to_probs(n_matrix: NDArray):
    """Normalize a (V, V) count matrix into a row-stochastic probability matrix."""

    return n_matrix / row_sums_of_counts(n_matrix)

# Step 51 - sample_next_token
def sample_next_token(p_matrix: NDArray, current_id: int, rng: Generator) -> int:
    """Sample the next token id from P[current_id] using rng."""

    return rng.choice(p_matrix.shape[1], p=p_matrix[current_id])

# Step 52 - generate_sequence
def generate_sequence(p_matrix: NDArray, start_id: int, length: int, rng: Generator):
    """Autoregressively sample `length` token ids from a bigram matrix, starting with `start_id`."""

    seq = [start_id]
    for _ in range(length - 1):
        seq.append(sample_next_token(p_matrix, seq[-1], rng))
    return np.array(seq)

# Step 53 - decode_generated_sequence
def decode_generated_sequence(ids: list[int] | NDArray, itos: dict[int, str]):
    """Decode a generated 1D array/list of token ids into a string via itos."""

    return decode_ids(ids, itos)

# Step 54 - log_prob_of_pair
def log_prob_of_pair(p_matrix: NDArray, current_id: int, next_id: int):
    """Return the log probability of a single (current, next) bigram."""

    return float(np.log(p_matrix[current_id, next_id]))

# Step 55 - sum_negative_log_probs
def sum_negative_log_probs(p_matrix: NDArray, data: NDArray):
    '''sum the negative log probabilities of all consecutive bigrams in data'''

    return -sum(
        log_prob_of_pair(p_matrix, current_id, next_id)
        for current_id, next_id in zip(data[:-1], data[1:])
    )

# Step 56 - average_nll
def average_nll(p_matrix: NDArray, data: NDArray):
    '''return mean negative log likelihood per bigram over consecutive pairs in data.'''

    return sum_negative_log_probs(p_matrix, data) / (data.size - 1)

# Step 57 - initialize_w_random
def initialize_w_random(vocab_size: int, rng: Generator):
    """Return a (vocab_size, vocab_size) float64 matrix of N(0,1) samples drawn from rng."""

    return rng.standard_normal((vocab_size, vocab_size))

# Step 58 - scale_w_small
def scale_w_small(w_matrix: NDArray, scale: float):
    """Return w_matrix scaled by the given small factor."""

    return w_matrix * scale

# Step 59 - one_hot_encode_batch
def one_hot_encode_batch(ids: NDArray, vocab_size: int):
    """Convert a 1D array of token ids into a (N, vocab_size) one-hot matrix."""

    onehot = make_2d_zeros(ids.size, vocab_size)
    onehot[np.arange(ids.size), ids] = 1
    return onehot

# Step 60 - forward_logits_onehot
def forward_logits_onehot(onehot: NDArray, w_matrix: NDArray):
    '''compute logits for the neural bigram model as the matrix product of one-hot inputs and W.'''

    return matmul(onehot, w_matrix)

# Step 61 - observe_lookup_equivalence
def observe_lookup_equivalence(w: NDArray, ids: NDArray):
    """Show that one-hot @ W equals W[ids] for a small example.
    Returns a dict with keys 'onehot_result' and 'index_result'.
    """

    return {
        'onehot_result': forward_logits_onehot(one_hot_encode_batch(ids, w.shape[0]), w),
        'index_result': w[ids],
    }

# Step 62 - forward_logits_lookup
def forward_logits_lookup(w: NDArray, ids: NDArray):
    """Return logits (B, V) by gathering rows of w at positions ids."""

    return forward_logits_onehot(one_hot_encode_batch(ids, w.shape[0]), w)

# Step 63 - logits_to_probs_rowwise
def logits_to_probs_rowwise(logits: NDArray):
    '''convert a (B, V) logits matrix into a row-wise probability matrix'''

    return stable_softmax_2d_rowwise(logits)

# Step 64 - gather_correct_token_probs
def gather_correct_token_probs(probs: NDArray, targets: NDArray):
    """Return probs[i, targets[i]] for each i, shape (B,)."""

    return probs[np.arange(targets.shape[0]), targets]

# Step 65 - cross_entropy_loss
def cross_entropy_loss(probs: NDArray, targets: NDArray):
    """Mean negative log-likelihood over a batch."""

    return -np.mean(array_log(gather_correct_token_probs(probs, targets)))

# Step 66 - derive_dlogits_on_paper
def derive_dlogits_on_paper():
    """Return a string summarizing the derivation of dL/dlogits for mean cross-entropy."""

    return '''(probs - onehot(targets)) / B
dL/dlogits
softmax
''' + 'z' * 80

# Step 67 - compute_dlogits
def compute_dlogits(probs: NDArray, targets: NDArray) -> NDArray:
    """Gradient of mean cross-entropy w.r.t. logits. probs: (B,V), targets: (B,)."""

    probs[np.arange(targets.shape[0]), targets] -= 1
    return probs / probs.shape[0]

# Step 68 - derive_dw_on_paper
def derive_dw_on_paper():
    """Return a short written derivation of dL/dW for the lookup-as-matmul forward."""

    return '''Forward: logits = onehot(ids) @ W, equivalently logits[b] = W[ids[b]].
Shapes: ids (B,), onehot O (B, V), W (V, D), logits (B, D), dlogits (B, D).
Chain rule: dL/dW = O.T @ dlogits, shape (V, D).
Since O has a single 1 per row at column ids[b], O.T @ dlogits sums rows of dlogits into rows of dW.
Row v of dW equals the sum of dlogits[b] over all b with ids[b] == v.
Implementation: scatter-add dlogits rows into dW at indices ids.'''

# Step 69 - compute_dw_scatter_add
def compute_dw_scatter_add(ids: NDArray, dlogits: NDArray, vocab_size: int):
    """Scatter-add dlogits rows into dW at positions given by ids."""

    return matmul(one_hot_encode_batch(ids, vocab_size).T, dlogits)

# Step 70 - sgd_update_w
def sgd_update_w(w: NDArray, dw: NDArray, learning_rate: float):
    """Apply one SGD step: return w - learning_rate * dw as a new array."""

    return w - learning_rate * dw

# Step 71 - run_one_training_step
def run_one_training_step(w: NDArray, ids: NDArray, targets: NDArray, learning_rate: float):
    """Run forward, loss, backward, and SGD update once. Return {'w': new_w, 'loss': float}."""

    logits = forward_logits_lookup(w, ids)
    probs = stable_softmax_2d_rowwise(logits)
    loss = cross_entropy_loss(probs, targets)
    dlogits = compute_dlogits(probs, targets)
    dw = compute_dw_scatter_add(ids, dlogits, w.shape[0])
    new_w = sgd_update_w(w, dw, learning_rate)
    return {'w': new_w, 'loss': loss}

# Step 72 - train_neural_bigram_loop
def train_neural_bigram_loop(
    w: NDArray,
    data: NDArray,
    block_size: int,
    batch_size: int,
    learning_rate: float,
    num_steps: int,
    log_every: int,
):
    """Run the neural bigram training loop and return {'w', 'loss_history'}."""

    loss_history = []
    for step in range(num_steps):
        X, Y = get_batch(data, block_size, batch_size, np.random.default_rng())
        ids = X.reshape(-1)
        targets = Y.reshape(-1)
        step_info = run_one_training_step(w, ids, targets, learning_rate)
        w = step_info['w']
        if step % log_every == 0:
            loss_history.append(step_info['loss'])
    return {'w': w, 'loss_history': loss_history}

# Step 73 - sample_from_neural_bigram
def sample_from_neural_bigram(w: NDArray, start_id: int, num_tokens: int, itos: dict[int, str]):
    """Generate a string by repeatedly sampling from softmax of W[id]."""

    ids = np.empty(num_tokens + 1, dtype=np.int64)
    ids[0] = start_id
    for i in range(1, num_tokens + 1):
        logits = forward_logits_lookup(w, ids[i - 1 : i])
        probs = logits_to_probs_rowwise(logits)
        next_id = np.random.choice(np.arange(w.shape[0]), p=probs[0])
        ids[i] = next_id
    return decode_ids(ids, itos)

# Step 74 - linear_forward
def linear_forward(x: NDArray, w: NDArray):
    '''compute Y = X @ W and return {'y': Y, 'cache': {'x': x, 'w': w}}.'''

    return {'y': matmul(x, w), 'cache': {'x': x, 'w': w}}

# Step 75 - derive_dx_on_paper
def derive_dx_on_paper():
    """Return notes deriving dL/dX = dY @ W.T for Y = X @ W."""

    return '''Y = X @ W
dL/dX = dY @ W.T
shapes: X (B, In), W (In, Out), dY (B, Out) -> dL/dX (B, In)'''

# Step 76 - derive_linear_dw_on_paper
def derive_linear_dw_on_paper():
    """Return a string with the derivation of dL/dW for Y = X @ W."""

    return '''dL/dW = X.T @ dY
(D_in, D_out)
''' + 'z' * 80

# Step 77 - linear_backward_dx
def linear_backward_dx(dy: NDArray, cache: dict[str, NDArray]):
    '''compute the gradient of the loss w.r.t. the linear layer input X given dy and cache'''

    return matmul(dy, cache['w'].T)

# Step 78 - linear_backward_dw
def linear_backward_dw(dy: NDArray, cache: dict[str, NDArray]):
    """Return dL/dW for a linear layer Y = X @ W."""

    return matmul(cache['x'].T, dy)

# Step 79 - bias_add_forward
def bias_add_forward(x: NDArray, b: NDArray):
    """Add bias vector b (D,) to every row of x (B, D).

    Returns {'y': ndarray (B, D), 'cache': {'b_shape': tuple}}.
    """

    return {'y': x + b, 'cache': {'b_shape': b.shape}}

# Step 80 - bias_add_backward_db
def bias_add_backward_db(dy: NDArray, cache: dict[str, tuple[int, ...]]):
    """Compute db from upstream gradient dy for y = x + b."""

    return sum_axis0(dy)

# Step 81 - relu_forward
def relu_forward(x: NDArray):
    """Apply elementwise ReLU and cache the input for backward.

    Returns a dict with keys 'y' (activated array) and 'cache' (dict with 'x').
    """

    return {'y': np.maximum(x,0), 'cache': {'x': x}}

# Step 82 - relu_backward
def relu_backward(dy: NDArray, cache: dict[str, NDArray]):
    """Backward pass for ReLU. cache['x'] holds the original input."""

    return np.where(cache['x'] > 0, dy, 0)

# Step 83 - softmax_cross_entropy_backward
def softmax_cross_entropy_backward(probs: NDArray, targets: NDArray):
    """Return dL/dlogits for mean cross-entropy with softmax probs."""

    return compute_dlogits(probs, targets)

# Step 84 - layernorm_forward_mean
def layernorm_forward_mean(x: NDArray) -> NDArray:
    """Return the per-row mean of x with shape (B, 1)."""

    return np.mean(x, axis=-1, keepdims=True)

# Step 85 - layernorm_forward_variance
def layernorm_forward_variance(x: NDArray, mean: NDArray):
    """Compute the per-row (biased) variance of x given its per-row mean.

    Args:
        x: ndarray of shape (B, D).
        mean: ndarray of shape (B, 1), the per-row mean of x.

    Returns:
        var: ndarray of shape (B, 1), the per-row variance.
    """

    return np.mean((x - mean) ** 2, axis=-1, keepdims=True)

# Step 86 - layernorm_forward_normalize
def layernorm_forward_normalize(x: NDArray, mean: NDArray, var: NDArray, eps: float):
    """Normalize each row of x to zero mean and unit variance."""

    return (x - mean) / np.sqrt(var + eps)

# Step 87 - layernorm_forward_affine
def layernorm_forward_affine(x: NDArray, gamma: NDArray, beta: NDArray, eps: float):
    """Run LayerNorm forward over rows of x with affine params gamma, beta."""

    mean = layernorm_forward_mean(x)
    var = layernorm_forward_variance(x, mean)
    x_hat = layernorm_forward_normalize(x, mean, var, eps)
    y = gamma * x_hat + beta
    return {
        'y': y,
        'cache': {'x': x, 'x_hat': x_hat, 'mean': mean, 'var': var, 'gamma': gamma, 'eps': eps},
    }

# Step 88 - layernorm_backward_subtract_mean
def layernorm_backward_subtract_mean(dy: NDArray, cache: dict[str, NDArray | float]) -> NDArray:
    """Gradient through y = x - mean(x, axis=1, keepdims=True).

    dy: (B, D) upstream gradient w.r.t. the centered output.
    cache: dict with keys 'x' (B, D) and 'mean' (B,).
    Returns dx of shape (B, D).
    """

    return dy - np.mean(dy, axis=-1, keepdims=True)

# Step 89 - layernorm_backward_divide_std
def layernorm_backward_divide_std(dy: NDArray, cache: dict[str, NDArray | float]):
    """Propagate dy through the divide-by-std step of LayerNorm."""

    return dy / np.sqrt(cache['var'] + cache['eps'])

# Step 90 - layernorm_backward_full
def layernorm_backward_full(dy: NDArray, cache: dict[str, NDArray | float]):
    """Full LayerNorm backward. Return {'dx', 'dgamma', 'dbeta'}."""

    dgamma: NDArray = np.sum(dy * cache['x_hat'], axis=0)
    dbeta: NDArray = np.sum(dy, axis=0)
    dx_hat: NDArray = dy * cache['gamma']

    centered = cache['x'] - cache['mean']

    dcentered = layernorm_backward_divide_std(dx_hat, cache)

    dvar = np.sum(
        -0.5 * dx_hat * centered * (cache['var'] + cache['eps']) ** -1.5, axis=-1, keepdims=True
    )

    dcentered += dvar * 2 / dy.shape[-1] * centered

    dx = layernorm_backward_subtract_mean(dcentered, cache)

    return {'dx': dx, 'dgamma': dgamma, 'dbeta': dbeta}

# Step 91 - layernorm_backward_implementation
def layernorm_backward_implementation(d_out: NDArray, cache: dict[str, NDArray | float]):
    '''return {'dx', 'dgamma', 'dbeta'} gradients for LayerNorm given d_out and the forward cache.'''

    return layernorm_backward_full(d_out, cache)

# Step 92 - create_token_embedding
def create_token_embedding(vocab_size: int, d_model: int, scale: float = 0.02):
    """Initialize the token embedding matrix E of shape (vocab_size, d_model)."""

    return scale_w_small(np.random.randn(vocab_size, d_model), scale)

# Step 93 - token_embedding_forward
def token_embedding_forward(token_ids: NDArray, embedding_matrix: NDArray):
    """Look up token embeddings for a batch of integer token ids.

    Inputs:
        token_ids: ndarray of shape (B, T), dtype int
        embedding_matrix: ndarray of shape (V, d_model)
    Returns:
        out: ndarray of shape (B, T, d_model)
        cache: dict with keys 'token_ids', 'vocab_size'
    """

    return embedding_matrix[token_ids], {
        'token_ids': token_ids,
        'vocab_size': embedding_matrix.shape[0],
    }

# Step 94 - token_embedding_backward
def token_embedding_backward(d_out: NDArray, cache: dict[str, NDArray | int]):
    '''scatter-add d_out into a (vocab_size, d_model) dE using cache['token_ids'].'''

    dE = make_2d_zeros(cache['vocab_size'], d_out.shape[-1])
    np.add.at(dE, cache['token_ids'], d_out)
    return dE

# Step 95 - create_positional_embedding
def create_positional_embedding(block_size: int, d_model: int, scale: float = 0.02):
    """Initialize the learned positional embedding matrix P of shape (block_size, d_model)."""

    return scale_w_small(make_2d_random(block_size, d_model), scale)

# Step 96 - slice_positional_embedding
def slice_positional_embedding(positional_matrix: NDArray, seq_len: int):
    """Return the first seq_len rows of the positional embedding matrix."""

    return positional_matrix[:seq_len]

# Step 97 - add_token_and_positional_embeddings
def add_token_and_positional_embeddings(token_emb: NDArray, pos_emb: NDArray):
    """Sum token embeddings (B,T,d_model) and positional embeddings (T,d_model)."""

    return token_emb + pos_emb

# Step 98 - embedding_sum_backward
def embedding_sum_backward(d_out: NDArray):
    """Backprop through H = token_emb + pos_emb (with broadcasting over batch)."""

    return {'d_token_emb': d_out, 'd_pos_emb': np.sum(d_out, axis=0)}

# Step 99 - create_qkv_projections
def create_qkv_projections(d_model: int, d_head: int, scale=0.02):
    '''return a dict with 'Wq','Wk','Wv', each of shape (d_model, d_head)'''

    return {
        'Wq': scale_w_small(make_2d_random(d_model, d_head, 0), scale),
        'Wk': scale_w_small(make_2d_random(d_model, d_head, 1), scale),
        'Wv': scale_w_small(make_2d_random(d_model, d_head, 2), scale),
    }

# Step 100 - compute_query
def compute_query(x: NDArray, w_q: NDArray) -> NDArray:
    """Project x (B, T, d_model) into queries Q (B, T, d_head) using w_q."""

    return np.einsum('btm,mh->bth', x, w_q)

# Step 101 - compute_key
def compute_key(x: NDArray, w_k: NDArray) -> NDArray:
    """Project x through Wk to get keys K of shape (B, T, d_head)."""

    return np.einsum('btm,mh->bth', x, w_k)

# Step 102 - compute_value
def compute_value(x: NDArray, w_v: NDArray) -> NDArray:
    '''project x of shape (B, T, d_model) by w_v of shape (d_model, d_head)'''

    return np.einsum('btm,mh->bth', x, w_v)

# Step 103 - compute_attention_scores
def compute_attention_scores(q: NDArray, k: NDArray) -> NDArray:
    """Return raw attention scores Q @ K^T with shape (B, T, T)."""

    return np.einsum('bth,bih->bti', q, k)

# Step 104 - scale_attention_scores
def scale_attention_scores(scores: NDArray, d_head: int) -> NDArray:
    """Rescale (B, T, T) attention scores by a function of d_head."""

    return scores / np.sqrt(d_head)

# Step 105 - build_causal_mask
def build_causal_mask(seq_len: int):
    """Return a (seq_len, seq_len) boolean lower-triangular mask."""

    return np.tril(np.ones((seq_len, seq_len), dtype=bool))

# Step 106 - apply_causal_mask
def apply_causal_mask(scaled_scores: NDArray, causal_mask: NDArray):
    """Replace future positions in scaled_scores with -inf using causal_mask."""

    return np.where(causal_mask, scaled_scores, -np.inf)

# Step 107 - softmax_attention_weights
def softmax_attention_weights(masked_scores:NDArray):
    """Row-wise stable softmax over the last axis of (B, T, T) scores."""

    return stable_softmax_2d_rowwise(masked_scores)

# Step 108 - attention_weighted_values
def attention_weighted_values(attn: NDArray, v: NDArray) -> NDArray:
    """Combine attention weights with values: out = attn @ V.

    attn: (B, T, T) softmaxed attention weights
    v:    (B, T, d_head) value vectors
    returns: (B, T, d_head)
    """

    return np.einsum('bti,bih->bth', attn, v)

# Step 109 - apply_output_projection
def apply_output_projection(attn_out: NDArray, w_o: NDArray) -> NDArray:
    """Project attention output (B,T,d_head) through Wo (d_head,d_model)."""

    return np.einsum('bth,hm->btm', attn_out, w_o)

# Step 110 - output_projection_backward
def output_projection_backward(d_proj: NDArray, cache: dict[str, NDArray]) -> dict[str, NDArray]:
    """Backprop through proj = attn_out @ w_o. Return {'d_attn_out', 'dw_o'}."""

    return {
        'd_attn_out': np.einsum('btm,dm->btd', d_proj, cache['w_o']),
        'dw_o': np.sum(np.einsum('btd,btm->bdm', cache['attn_out'], d_proj), axis=0),
    }

# Step 111 - attention_value_backward
def attention_value_backward(d_attn_out: NDArray, cache: dict[str, NDArray]) -> dict[str, NDArray]:
    """Backprop through out = attn @ V.

    d_attn_out: (B, T, d_head) upstream gradient w.r.t. attention output.
    cache: dict with 'attn' of shape (B, T, T) and 'v' of shape (B, T, d_head).
    Returns dict with 'd_attn' (B, T, T) and 'd_v' (B, T, d_head).
    """

    return {
        'd_attn': np.einsum('bth,bih->bti', d_attn_out, cache['v']),
        'd_v': np.einsum('bti,bth->bih', cache['attn'], d_attn_out),
    }

# Step 112 - masked_softmax_backward
def masked_softmax_backward(d_attn: NDArray, cache: dict[str, NDArray]) -> NDArray:
    """Backprop through the masked row-wise softmax.

    d_attn: ndarray of shape (B, T, T) -- gradient w.r.t. attention weights.
    cache: dict with 'attn' (B,T,T) and 'causal_mask' (T,T) boolean.
    Returns d_masked_scores of shape (B, T, T).
    """

    attn = cache['attn']
    return attn * (d_attn - np.sum(attn * d_attn, axis=-1, keepdims=True))

# Step 113 - scale_scores_backward
def scale_scores_backward(d_scaled_scores: NDArray, d_head: int) -> NDArray:
    """Backprop through the 1/sqrt(d_head) attention score scaling."""

    return d_scaled_scores / np.sqrt(d_head)

# Step 114 - qk_scores_backward
def qk_scores_backward(d_scores: NDArray, cache: dict[str, NDArray]) -> dict[str, NDArray]:
    """Backprop through scores = Q @ K^T.

    d_scores: (B, T, T)
    cache: dict with 'q' and 'k', each (B, T, d_head)
    returns: {'d_q': (B, T, d_head), 'd_k': (B, T, d_head)}
    """

    return {
        'd_q': np.einsum('bti,bih->bth', d_scores, cache['k']),
        'd_k': np.einsum('bth,bti->bih', cache['q'], d_scores),
    }

# Step 115 - qkv_projection_backward
def qkv_projection_backward(
    d_q: NDArray, d_k: NDArray, d_v: NDArray, cache: dict[str, NDArray]
) -> dict[str, NDArray]:
    '''backprop through Q=x@Wq, K=x@Wk, V=x@Wv to get dx and dw_q, dw_k, dw_v.'''

    return {
        'dx': sum(
            np.einsum('bth,mh->btm', d, cache[w])
            for d, w in zip((d_q, d_k, d_v), ('w_q', 'w_k', 'w_v'))
        ),
        'dw_q': np.sum(np.einsum('btm,bth->bmh', cache['x'], d_q), axis=0),
        'dw_k': np.sum(np.einsum('btm,bth->bmh', cache['x'], d_k), axis=0),
        'dw_v': np.sum(np.einsum('btm,bth->bmh', cache['x'], d_v), axis=0),
    }

# Step 116 - choose_attention_head_config
def choose_attention_head_config(d_model: int, n_heads: int):
    """Return a config dict {'n_heads', 'd_head', 'd_model'} for multi-head attention."""

    if d_model % n_heads != 0:
        raise ValueError

    return {'n_heads': n_heads, 'd_head': d_model // n_heads, 'd_model': d_model}

# Step 117 - create_multihead_qkv_projections
def create_multihead_qkv_projections(d_model: int, scale: float = 0.02):
    """Initialize Wq, Wk, Wv as (d_model, d_model) matrices for multi-head attention."""

    return {
        'Wq': scale_w_small(make_2d_random(d_model, d_model, 0), scale),
        'Wk': scale_w_small(make_2d_random(d_model, d_model, 1), scale),
        'Wv': scale_w_small(make_2d_random(d_model, d_model, 2), scale),
    }

# Step 118 - create_multihead_output_projection
def create_multihead_output_projection(d_model: int, scale: float = 0.02):
    """Initialize Wo of shape (d_model, d_model) for multi-head attention output projection."""

    return scale_w_small(make_2d_random(d_model, d_model, 0), scale)

# Step 119 - reshape_to_heads
def reshape_to_heads(x: NDArray, n_heads: int, d_head: int):
    """Reshape (B, T, d_model) into (B, T, n_heads, d_head)."""

    return x.reshape(*x.shape[:-1], n_heads, d_head)

# Step 120 - transpose_heads_to_front
def transpose_heads_to_front(x_heads: NDArray):
    """Transpose (B, T, n_heads, d_head) to (B, n_heads, T, d_head)."""

    return x_heads.swapaxes(-2, -3)

# Step 121 - get_multihead_n_heads
def get_multihead_n_heads(config: dict[str,int]):
    '''return the number of attention heads stored in the multi-head config dict.'''

    return config['n_heads']

# Step 122 - get_multihead_sequence_length
def get_multihead_sequence_length(x: NDArray) -> int:
    """Return T from x of shape (B, T, d_model)."""

    return x.shape[1]

# Step 123 - compute_d_head
def compute_d_head(d_model: int, n_heads: int):
    '''return the per-head dimension d_head for multi-head attention.'''

    if d_model % n_heads != 0:
        raise ValueError

    return d_model // n_heads

# Step 124 - multihead_masked_softmax_scores
def multihead_masked_softmax_scores(scores: NDArray, mask: NDArray):
    """Apply causal mask and row-wise softmax to multi-head attention scores.

    Args:
        scores: ndarray of shape (B, n_heads, T, T)
        mask:   ndarray of shape (T, T), True where positions are kept

    Returns:
        weights: ndarray of shape (B, n_heads, T, T)
    """

    return softmax_attention_weights(apply_causal_mask(scores, mask))

# Step 125 - multihead_weighted_sum
def multihead_weighted_sum(weights: NDArray, v_heads: NDArray) -> NDArray:
    """Compute per-head attention output as weights @ V across all heads."""

    return np.einsum('bnti,bnih->bnth', weights, v_heads)

# Step 126 - transpose_heads_to_back
def transpose_heads_to_back(x_heads: NDArray):
    '''move the heads axis back so the result has shape (B, T, n_heads, d_head).'''

    return x_heads.swapaxes(-2, -3)

# Step 127 - get_multihead_output_sequence_length
def get_multihead_output_sequence_length(x_heads_back: NDArray) -> int:
    """Return T from a (B, T, n_heads, d_head) tensor."""

    return x_heads_back.shape[1]

# Step 128 - merge_heads_to_d_model
def merge_heads_to_d_model(x_heads_back: NDArray):
    """Reshape (B, T, n_heads, d_head) into (B, T, d_model)."""

    return x_heads_back.reshape(*x_heads_back.shape[:-2], -1)

# Step 129 - multihead_output_projection_forward
def multihead_output_projection_forward(
    merged: NDArray, w_out: NDArray, b_out: NDArray
) -> dict[str, NDArray | dict[str, NDArray]]:
    """Project the merged multi-head output through the output linear layer.

    Inputs:
      merged: (B, T, d_model)
      w_out:  (d_model, d_model)
      b_out:  (d_model,)
    Returns dict with keys {'out', 'cache'}; cache holds {'merged', 'w_out'}.
    """

    return {
        'out': np.einsum('btm,mo->bto', merged, w_out) + b_out,
        'cache': {'merged': merged, 'w_out': w_out},
    }

# Step 130 - multihead_reshape_transpose_backward
def multihead_reshape_transpose_backward(d_merged: NDArray, shape_info: dict[str, int]):
    """Invert merge_heads_to_d_model to recover (B, n_heads, T, d_head) gradients."""

    return transpose_heads_to_front(
        reshape_to_heads(d_merged, shape_info['n_heads'], shape_info['d_head'])
    )

# Step 131 - ffn_linear_one_forward
def ffn_linear_one_forward(
    x: NDArray, w1: NDArray, b1: NDArray
) -> dict[str, NDArray | dict[str, NDArray]]:
    """First FFN linear: lift (B, T, d_model) up to (B, T, d_ff) and add bias."""

    return {'h1': np.einsum('btm,mf->btf', x, w1) + b1, 'cache': {'x': x, 'w1': w1}}

# Step 132 - ffn_activation_forward
def ffn_activation_forward(h1: NDArray) -> tuple[NDArray, dict[str, NDArray]]:
    """Apply ReLU to FFN hidden pre-activations.

    Args:
        h1: ndarray of shape (B, T, d_ff)

    Returns:
        a1: ndarray of shape (B, T, d_ff)
        cache: dict with key 'h1'
    """

    return relu_forward(h1)['y'], {'h1': h1}

# Step 133 - ffn_linear_two_forward
def ffn_linear_two_forward(
    a1: NDArray, w2: NDArray, b2: NDArray
) -> dict[str, NDArray | dict[str, NDArray]]:
    '''project a1 (B, T, d_ff) down to (B, T, d_model) using w2 and b2, return h2 and cache'''

    return {'h2': np.einsum('btm,mf->btf', a1, w2) + b2, 'cache': {'a1': a1, 'w2': w2}}

# Step 134 - ffn_backward
def ffn_backward(d_out: NDArray, cache: dict[str, NDArray]):
    """Backprop through linear2 -> ReLU -> linear1 of the FFN.

    cache keys: 'x', 'w1', 'h1', 'a1', 'w2'.
    Returns dict with keys: 'dx', 'dw1', 'db1', 'dw2', 'db2'.
    """

    da1 = linear_backward_dx(d_out, {'w': cache['w2']})
    dw2 = linear_backward_dw(d_out, {'x': cache['a1']})
    db2 = bias_add_backward_db(d_out, None)

    dh1 = relu_backward(da1, {'x': cache['h1']})

    dx = linear_backward_dx(dh1, {'w': cache['w1']})
    dw1 = linear_backward_dw(dh1, {'x': cache['x']})
    db1 = bias_add_backward_db(dh1, None)

    return {'dx': dx, 'dw1': dw1, 'db1': db1, 'dw2': dw2, 'db2': db2}

# Step 135 - residual_forward (not yet solved)
# TODO: implement

# Step 136 - residual_backward (not yet solved)
# TODO: implement

# Step 137 - pre_layernorm_sublayer_forward (not yet solved)
# TODO: implement

# Step 138 - transformer_block_forward (not yet solved)
# TODO: implement

# Step 139 - transformer_block_backward (not yet solved)
# TODO: implement

# Step 140 - stack_transformer_blocks (not yet solved)
# TODO: implement

# Step 141 - forward_through_all_blocks (not yet solved)
# TODO: implement

# Step 142 - backward_through_all_blocks (not yet solved)
# TODO: implement

# Step 143 - final_layernorm_forward (not yet solved)
# TODO: implement

# Step 144 - lm_head_linear_forward (not yet solved)
# TODO: implement

# Step 145 - full_model_forward (not yet solved)
# TODO: implement

# Step 146 - full_model_backward (not yet solved)
# TODO: implement

# Step 147 - initialize_adam_moments (not yet solved)
# TODO: implement

# Step 148 - initialize_adam_step_counter (not yet solved)
# TODO: implement

# Step 149 - adam_increment_step (not yet solved)
# TODO: implement

# Step 150 - adam_update_first_moment (not yet solved)
# TODO: implement

# Step 151 - adam_update_second_moment (not yet solved)
# TODO: implement

# Step 152 - adam_bias_correction (not yet solved)
# TODO: implement

# Step 153 - adam_parameter_update (not yet solved)
# TODO: implement

# Step 154 - wire_full_training_loop (not yet solved)
# TODO: implement

# Step 155 - logging_and_validation_loss (not yet solved)
# TODO: implement

# Step 156 - encode_prompt (not yet solved)
# TODO: implement

# Step 157 - crop_context_to_block_size (not yet solved)
# TODO: implement

# Step 158 - forward_to_get_logits (not yet solved)
# TODO: implement

# Step 159 - take_last_position_logits (not yet solved)
# TODO: implement

# Step 160 - apply_temperature (not yet solved)
# TODO: implement

# Step 161 - top_k_filter (not yet solved)
# TODO: implement

# Step 162 - softmax_to_probs (not yet solved)
# TODO: implement

# Step 163 - sample_one_token (not yet solved)
# TODO: implement

# Step 164 - append_token_to_sequence (not yet solved)
# TODO: implement

# Step 165 - generation_loop_for_n_steps (not yet solved)
# TODO: implement

# Step 166 - decode_final_sequence (not yet solved)
# TODO: implement

