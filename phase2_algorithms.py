"""Phase 2 advanced data structures for Marketly.

All indexes are deterministic, dependency-free teaching implementations.
They operate on supplied snapshots/fixtures and do not replace Phase 1 services.
"""
from __future__ import annotations
from collections import defaultdict
from math import ceil, sqrt
import random
import time


class FenwickTree:
    """1-indexed Fenwick tree; point additions and inclusive range sums."""
    def __init__(self, values):
        self.n = len(values)
        self.bit = [0] * (self.n + 1)
        for i, value in enumerate(values, 1):
            self.add(i, value)

    def add(self, index, delta):
        if not 1 <= index <= self.n:
            raise IndexError("Fenwick index is 1-based and must be within the array")
        while index <= self.n:
            self.bit[index] += delta
            index += index & -index

    def prefix_sum(self, index):
        if not 0 <= index <= self.n:
            raise IndexError("Prefix endpoint must be between 0 and n")
        total = 0
        while index:
            total += self.bit[index]
            index -= index & -index
        return total

    def range_sum(self, left, right):
        """Inclusive, 1-based. Empty range is represented by left > right."""
        if left > right:
            if 1 <= left <= self.n + 1 and 0 <= right <= self.n:
                return 0
            raise IndexError("Invalid empty range")
        if left < 1 or right > self.n:
            raise IndexError("Range must be within 1..n")
        return self.prefix_sum(right) - self.prefix_sum(left - 1)


class LazySegmentTree:
    """Range-add / range-sum segment tree with lazy propagation."""
    def __init__(self, values):
        self.n = len(values)
        size = max(1, 4 * self.n)
        self.tree = [0] * size
        self.lazy = [0] * size
        if self.n:
            self._build(1, 0, self.n - 1, values)

    def _build(self, node, lo, hi, values):
        if lo == hi:
            self.tree[node] = values[lo]
            return
        mid = (lo + hi) // 2
        self._build(node * 2, lo, mid, values)
        self._build(node * 2 + 1, mid + 1, hi, values)
        self.tree[node] = self.tree[node * 2] + self.tree[node * 2 + 1]

    def _apply(self, node, lo, hi, delta):
        self.tree[node] += (hi - lo + 1) * delta
        self.lazy[node] += delta

    def _push(self, node, lo, hi):
        if self.lazy[node] and lo != hi:
            mid = (lo + hi) // 2
            self._apply(node * 2, lo, mid, self.lazy[node])
            self._apply(node * 2 + 1, mid + 1, hi, self.lazy[node])
            self.lazy[node] = 0

    def range_add(self, left, right, delta):
        if left > right:
            return
        self._check(left, right)
        self._update(1, 0, self.n - 1, left, right, delta)

    def _update(self, node, lo, hi, ql, qr, delta):
        if ql <= lo and hi <= qr:
            self._apply(node, lo, hi, delta)
            return
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        if ql <= mid:
            self._update(node * 2, lo, mid, ql, qr, delta)
        if qr > mid:
            self._update(node * 2 + 1, mid + 1, hi, ql, qr, delta)
        self.tree[node] = self.tree[node * 2] + self.tree[node * 2 + 1]

    def range_sum(self, left, right):
        if left > right:
            return 0
        self._check(left, right)
        return self._query(1, 0, self.n - 1, left, right)

    def _query(self, node, lo, hi, ql, qr):
        if ql <= lo and hi <= qr:
            return self.tree[node]
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        result = 0
        if ql <= mid:
            result += self._query(node * 2, lo, mid, ql, qr)
        if qr > mid:
            result += self._query(node * 2 + 1, mid + 1, hi, ql, qr)
        return result

    def _check(self, left, right):
        if self.n == 0 or left < 0 or right >= self.n:
            raise IndexError("Range must be within 0..n-1")


class PersistentSegmentTree:
    """Path-copying persistent range-sum tree. Roots identify immutable versions."""
    class Node:
        __slots__ = ("total", "left", "right")
        def __init__(self, total=0, left=None, right=None):
            self.total, self.left, self.right = total, left, right

    def __init__(self, values):
        self.n = len(values)
        self.roots = [self._build(values, 0, self.n - 1)] if self.n else [None]

    def _build(self, a, lo, hi):
        if lo == hi:
            return self.Node(a[lo])
        mid = (lo + hi) // 2
        left, right = self._build(a, lo, mid), self._build(a, mid + 1, hi)
        return self.Node(left.total + right.total, left, right)

    def update(self, version, index, value):
        if not self.n or not 0 <= index < self.n:
            raise IndexError("Invalid update index")
        root = self._update(self.roots[version], 0, self.n - 1, index, value)
        self.roots.append(root)
        return len(self.roots) - 1

    def _update(self, node, lo, hi, index, value):
        if lo == hi:
            return self.Node(value)
        mid = (lo + hi) // 2
        if index <= mid:
            left = self._update(node.left, lo, mid, index, value)
            right = node.right
        else:
            left = node.left
            right = self._update(node.right, mid + 1, hi, index, value)
        return self.Node(left.total + right.total, left, right)

    def range_sum(self, version, left, right):
        if left > right:
            return 0
        if not self.n or left < 0 or right >= self.n:
            raise IndexError("Range must be within 0..n-1")
        return self._query(self.roots[version], 0, self.n - 1, left, right)

    def _query(self, node, lo, hi, ql, qr):
        if ql <= lo and hi <= qr:
            return node.total
        mid = (lo + hi) // 2
        total = 0
        if ql <= mid:
            total += self._query(node.left, lo, mid, ql, qr)
        if qr > mid:
            total += self._query(node.right, mid + 1, hi, ql, qr)
        return total

    @property
    def version_count(self):
        return len(self.roots)


def suffix_array(text):
    """Prefix-doubling suffix array; O(n log^2 n) with Python sorting."""
    n = len(text)
    sa = list(range(n))
    rank = [ord(c) for c in text]
    k = 1
    while k < n:
        sa.sort(key=lambda i: (rank[i], rank[i + k] if i + k < n else -1))
        new_rank = [0] * n
        for j in range(1, n):
            a, b = sa[j - 1], sa[j]
            prev = (rank[a], rank[a + k] if a + k < n else -1)
            curr = (rank[b], rank[b + k] if b + k < n else -1)
            new_rank[b] = new_rank[a] + (curr != prev)
        rank = new_rank
        if rank[sa[-1]] == n - 1:
            break
        k *= 2
    return sa


def lcp_array(text, sa=None):
    """Kasai LCP array; lcp[i] compares sa[i] with sa[i-1], lcp[0]=0."""
    sa = suffix_array(text) if sa is None else sa
    n = len(text)
    rank = [0] * n
    for i, pos in enumerate(sa):
        rank[pos] = i
    lcp = [0] * n
    h = 0
    for i in range(n):
        r = rank[i]
        if r == 0:
            continue
        j = sa[r - 1]
        while i + h < n and j + h < n and text[i + h] == text[j + h]:
            h += 1
        lcp[r] = h
        if h:
            h -= 1
    return lcp



def dc3_guided_trace(text):
    """Teaching trace of the DC3/skew stages for a short string.

    This is a trace aid, not a second production suffix-array implementation.
    It displays sample triples, rank naming, mod-0 ordering keys and merge rules.
    """
    n = len(text)
    padded = text + chr(0) * 3
    sample_positions = [i for i in range(n) if i % 3 in (1, 2)]
    triples = [(i, padded[i:i+3]) for i in sample_positions]
    sorted_triples = sorted(triples, key=lambda item: item[1])
    rank_names = {}
    previous = None
    rank = 0
    for pos, triple in sorted_triples:
        if triple != previous:
            rank += 1
            previous = triple
        rank_names[pos] = rank
    mod0 = []
    for i in range(0, n, 3):
        mod0.append({
            "position": i,
            "first_character": padded[i],
            "next_sample_rank": rank_names.get(i + 1, 0),
            "sorting_key": (padded[i], rank_names.get(i + 1, 0))
        })
    mod0.sort(key=lambda row: row["sorting_key"])
    return {
        "sample_triples": [{"position": p, "triple": t, "rank": rank_names[p]}
                           for p, t in sorted_triples],
        "mod0_order": mod0,
        "merge_rule": "Compare mod-1 suffixes using (first character, next rank); compare mod-2 suffixes using (first two characters, rank two positions ahead). Merge the sorted sample suffixes with mod-0 suffixes."
    }


class SuffixArrayIndex:
    """Separate per-document suffix arrays avoid cross-document matches."""
    def __init__(self, documents):
        self.documents = {str(k): str(v) for k, v in documents.items()}
        self.indexes = {
            key: (suffix_array(value), lcp_array(value))
            for key, value in self.documents.items()
        }

    def contains(self, pattern):
        return bool(self.matching_documents(pattern)) or pattern == ""

    def matching_documents(self, pattern):
        if not pattern:
            return list(self.documents)
        matches = []
        for doc_id, text in self.documents.items():
            sa, _ = self.indexes[doc_id]
            lo, hi = 0, len(sa)
            while lo < hi:
                mid = (lo + hi) // 2
                part = text[sa[mid]:sa[mid] + len(pattern)]
                if part < pattern:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < len(sa) and text[sa[lo]:sa[lo] + len(pattern)] == pattern:
                matches.append(doc_id)
        return matches


class SuffixAutomaton:
    """Online suffix automaton for one text; supports substring membership."""
    def __init__(self, text=""):
        self.next = [{}]
        self.link = [-1]
        self.length = [0]
        self.last = 0
        self.trace = []
        for ch in text:
            self.extend(ch)

    def extend(self, ch):
        cur = len(self.next)
        clone_created = None
        self.next.append({})
        self.length.append(self.length[self.last] + 1)
        self.link.append(0)
        p = self.last
        while p != -1 and ch not in self.next[p]:
            self.next[p][ch] = cur
            p = self.link[p]
        if p == -1:
            self.link[cur] = 0
        else:
            q = self.next[p][ch]
            if self.length[p] + 1 == self.length[q]:
                self.link[cur] = q
            else:
                clone = len(self.next)
                clone_created = clone
                self.next.append(self.next[q].copy())
                self.length.append(self.length[p] + 1)
                self.link.append(self.link[q])
                while p != -1 and self.next[p].get(ch) == q:
                    self.next[p][ch] = clone
                    p = self.link[p]
                self.link[q] = self.link[cur] = clone
        self.last = cur
        self.trace.append({
            "character": ch, "new_state": cur,
            "new_state_length": self.length[cur],
            "suffix_link": self.link[cur],
            "clone_created": clone_created,
            "state_count_after_extension": len(self.next)
        })

    def contains(self, pattern):
        state = 0
        for ch in pattern:
            if ch not in self.next[state]:
                return False
            state = self.next[state][ch]
        return True

    @property
    def state_count(self):
        return len(self.next)


class HeavyLightDecomposition:
    """Static rooted tree path-sum queries; nodes are integer IDs."""
    def __init__(self, adjacency, values, root=0):
        self.adj = adjacency
        self.values = values
        self.parent, self.depth, self.size, self.heavy = {}, {}, {}, {}
        self.head, self.pos = {}, {}
        self._timer = 0
        self._dfs_size(root, None)
        self._decompose(root, root)
        ordered = [0] * len(values)
        for node, p in self.pos.items():
            ordered[p] = values[node]
        self.seg = LazySegmentTree(ordered)

    def _dfs_size(self, u, p):
        self.parent[u] = p
        self.depth[u] = 0 if p is None else self.depth[p] + 1
        self.size[u] = 1
        best, best_size = None, 0
        for v in self.adj.get(u, []):
            if v == p:
                continue
            self._dfs_size(v, u)
            self.size[u] += self.size[v]
            if self.size[v] > best_size:
                best, best_size = v, self.size[v]
        self.heavy[u] = best

    def _decompose(self, u, h):
        self.head[u] = h
        self.pos[u] = self._timer
        self._timer += 1
        if self.heavy[u] is not None:
            self._decompose(self.heavy[u], h)
        for v in self.adj.get(u, []):
            if v != self.parent[u] and v != self.heavy[u]:
                self._decompose(v, v)

    def path_sum(self, u, v):
        total = 0
        while self.head[u] != self.head[v]:
            if self.depth[self.head[u]] < self.depth[self.head[v]]:
                u, v = v, u
            h = self.head[u]
            total += self.seg.range_sum(self.pos[h], self.pos[u])
            u = self.parent[h]
        if self.depth[u] > self.depth[v]:
            u, v = v, u
        total += self.seg.range_sum(self.pos[u], self.pos[v])
        return total


class LinkCutTree:
    """Link-cut forest supporting link, cut and path sum (splay-based)."""
    class Node:
        __slots__ = ("ch", "p", "rev", "val", "total")
        def __init__(self, value):
            self.ch = [None, None]
            self.p = None
            self.rev = False
            self.val = value
            self.total = value

    def __init__(self, values):
        self.nodes = [self.Node(v) for v in values]

    def _is_root(self, x):
        p = x.p
        return p is None or (p.ch[0] is not x and p.ch[1] is not x)

    def _pull(self, x):
        x.total = x.val + sum(c.total for c in x.ch if c)

    def _toggle(self, x):
        if x:
            x.ch.reverse()
            x.rev = not x.rev

    def _push(self, x):
        if x.rev:
            self._toggle(x.ch[0]); self._toggle(x.ch[1])
            x.rev = False

    def _rotate(self, x):
        p, g = x.p, x.p.p
        d = 1 if p.ch[1] is x else 0
        b = x.ch[d ^ 1]
        if not self._is_root(p):
            g.ch[1 if g.ch[1] is p else 0] = x
        x.p = g
        x.ch[d ^ 1] = p; p.p = x
        p.ch[d] = b
        if b: b.p = p
        self._pull(p); self._pull(x)

    def _splay(self, x):
        stack = [x]; y = x
        while not self._is_root(y):
            y = y.p; stack.append(y)
        for y in reversed(stack): self._push(y)
        while not self._is_root(x):
            p, g = x.p, x.p.p
            if not self._is_root(p):
                if (p.ch[0] is x) == (g.ch[0] is p): self._rotate(p)
                else: self._rotate(x)
            self._rotate(x)

    def _access(self, x):
        last = None
        y = x
        while y:
            self._splay(y)
            y.ch[1] = last
            self._pull(y)
            last = y
            y = y.p
        self._splay(x)

    def _make_root(self, x):
        self._access(x); self._toggle(x)

    def _find_root(self, x):
        self._access(x)
        while True:
            self._push(x)
            if not x.ch[0]: break
            x = x.ch[0]
        self._splay(x)
        return x

    def connected(self, u, v):
        a, b = self.nodes[u], self.nodes[v]
        return a is b or self._find_root(a) is self._find_root(b)

    def link(self, u, v):
        a, b = self.nodes[u], self.nodes[v]
        self._make_root(a)
        if self._find_root(b) is a:
            return False
        a.p = b
        return True

    def cut(self, u, v):
        a, b = self.nodes[u], self.nodes[v]
        self._make_root(a); self._access(b)
        if b.ch[0] is not a or a.ch[1] is not None:
            return False
        b.ch[0] = None; a.p = None
        self._pull(b)
        return True

    def path_sum(self, u, v):
        a, b = self.nodes[u], self.nodes[v]
        self._make_root(a)
        if self._find_root(b) is not a:
            raise ValueError("Nodes are disconnected")
        self._make_root(a); self._access(b)
        return b.total


def mo_range_distinct(values, queries):
    """Mo's algorithm. Queries are inclusive zero-based (left, right)."""
    n = len(values)
    if not queries:
        return [], 0
    block = max(1, int(sqrt(max(1, n))))
    ordered = sorted(enumerate(queries),
                     key=lambda x: (x[1][0] // block,
                                    x[1][1] if (x[1][0] // block) % 2 == 0
                                    else -x[1][1]))
    freq = defaultdict(int)
    current_l, current_r = 0, -1
    distinct = moves = 0
    answers = [0] * len(queries)
    for idx, (left, right) in ordered:
        if left > right:
            answers[idx] = 0
            continue
        if left < 0 or right >= n:
            raise IndexError("Query must be within 0..n-1")
        while current_l > left:
            current_l -= 1; x = values[current_l]; freq[x] += 1
            if freq[x] == 1: distinct += 1
            moves += 1
        while current_r < right:
            current_r += 1; x = values[current_r]; freq[x] += 1
            if freq[x] == 1: distinct += 1
            moves += 1
        while current_l < left:
            x = values[current_l]; freq[x] -= 1
            if freq[x] == 0: distinct -= 1
            current_l += 1; moves += 1
        while current_r > right:
            x = values[current_r]; freq[x] -= 1
            if freq[x] == 0: distinct -= 1
            current_r -= 1; moves += 1
        answers[idx] = distinct
    return answers, moves


class SortedBlockCounter:
    """Square-root decomposition for range count of values <= threshold."""
    def __init__(self, values):
        self.values = list(values)
        self.n = len(values)
        self.block_size = max(1, int(sqrt(max(1, self.n))))
        self.blocks = [sorted(self.values[i:i+self.block_size])
                       for i in range(0, self.n, self.block_size)]

    def trace_count_leq(self, left, right, threshold):
        if left > right:
            return 0, []
        if left < 0 or right >= self.n:
            raise IndexError("Range must be within 0..n-1")
        import bisect
        total, trace, i = 0, [], left
        while i <= right:
            block_id = i // self.block_size
            block_end = min(self.n - 1, (block_id + 1) * self.block_size - 1)
            if i % self.block_size == 0 and block_end <= right:
                count = bisect.bisect_right(self.blocks[block_id], threshold)
                trace.append({"block": block_id, "method": "binary search in sorted block",
                              "covered_indices": f"{i}..{block_end}", "count": count})
                total += count
                i = block_end + 1
            else:
                hit = int(self.values[i] <= threshold)
                trace.append({"block": block_id, "method": "scan boundary element",
                              "covered_indices": str(i), "count": hit})
                total += hit
                i += 1
        return total, trace

    def count_leq(self, left, right, threshold):
        if left > right: return 0
        if left < 0 or right >= self.n:
            raise IndexError("Range must be within 0..n-1")
        total = 0
        i = left
        while i <= right:
            block_id = i // self.block_size
            block_end = min(self.n - 1, (block_id + 1) * self.block_size - 1)
            if i % self.block_size == 0 and block_end <= right:
                import bisect
                total += bisect.bisect_right(self.blocks[block_id], threshold)
                i = block_end + 1
            else:
                total += self.values[i] <= threshold
                i += 1
        return total


def naive_range_sum(values, left, right):
    return sum(values[left:right+1]) if left <= right else 0


def naive_distinct(values, left, right):
    return len(set(values[left:right+1])) if left <= right else 0


def benchmark_range_structures(size=4096, query_count=1200, seed=31):
    """Reproducible local comparison of Fenwick range sums vs naive scans."""
    rng = random.Random(seed)
    values = [rng.randint(0, 100) for _ in range(size)]
    queries = []
    for _ in range(query_count):
        left = rng.randrange(size)
        right = rng.randrange(left, size)
        queries.append((left, right))
    fenwick = FenwickTree(values)
    start = time.perf_counter()
    fenwick_results = [fenwick.range_sum(l + 1, r + 1) for l, r in queries]
    fenwick_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    naive_results = [sum(values[l:r+1]) for l, r in queries]
    naive_ms = (time.perf_counter() - start) * 1000
    return {
        "size": size, "queries": query_count,
        "fenwick_ms": fenwick_ms, "naive_ms": naive_ms,
        "all_results_match": fenwick_results == naive_results,
        "seed": seed
    }


def naive_tree_path_sum(adjacency, values, start, target):
    """Reference BFS path sum for validating tree-path structures."""
    from collections import deque
    parent = {start: None}
    queue = deque([start])
    while queue and target not in parent:
        node = queue.popleft()
        for neighbour in adjacency.get(node, []):
            if neighbour not in parent:
                parent[neighbour] = node
                queue.append(neighbour)
    if target not in parent:
        raise ValueError("Nodes are disconnected")
    total, node = 0, target
    while node is not None:
        total += values[node]
        node = parent[node]
    return total
