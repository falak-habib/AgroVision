"""
Exact (SHA-256) and perceptual (dHash) deduplication utilities for AgroVision evaluation datasets.
Ensures exact and near-duplicate clusters never cross between calibration and held-out splits.
"""

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest for exact duplicate detection."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """
    Compute 64-bit difference hash (dHash) on a PIL Image.
    Resizes to (hash_size + 1, hash_size) grayscale and compares horizontal gradients.
    """
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    width = hash_size + 1
    bits = 0
    for row in range(hash_size):
        row_start = row * width
        for col in range(hash_size):
            left = pixels[row_start + col]
            right = pixels[row_start + col + 1]
            bits = (bits << 1) | (1 if right > left else 0)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Compute bit-wise Hamming distance between two 64-bit hashes."""
    return (h1 ^ h2).bit_count()


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_duplicates(
    sha256_list: List[str],
    dhash_list: List[int],
    hamming_threshold: int = 4,
) -> Tuple[List[str], Dict[str, int]]:
    """
    Group images into exact and near-duplicate clusters using Union-Find.
    Returns:
      - cluster_ids: list of cluster ID strings (one per image)
      - stats: summary counts of exact duplicate groups, near-duplicate groups, and total clusters
    """
    n = len(sha256_list)
    uf = _UnionFind(n)

    # 1. Exact SHA-256 duplicates
    sha_map: Dict[str, int] = {}
    exact_pairs = 0
    for idx, sha in enumerate(sha256_list):
        if sha in sha_map:
            uf.union(sha_map[sha], idx)
            exact_pairs += 1
        else:
            sha_map[sha] = idx

    # 2. Perceptual dHash near-duplicates (O(N^2) fast bitcount for ~2k images -> <0.2s)
    near_pairs = 0
    for i in range(n):
        hi = dhash_list[i]
        for j in range(i + 1, n):
            if hamming_distance(hi, dhash_list[j]) <= hamming_threshold:
                if uf.find(i) != uf.find(j):
                    near_pairs += 1
                uf.union(i, j)

    # Assign deterministic cluster labels
    root_to_label: Dict[int, str] = {}
    cluster_ids: List[str] = []
    cluster_sizes: Dict[str, int] = {}

    for i in range(n):
        r = uf.find(i)
        if r not in root_to_label:
            root_to_label[r] = f"cluster_{len(root_to_label):05d}"
        cid = root_to_label[r]
        cluster_ids.append(cid)
        cluster_sizes[cid] = cluster_sizes.get(cid, 0) + 1

    multi_image_clusters = sum(1 for sz in cluster_sizes.values() if sz > 1)
    images_in_dup_clusters = sum(sz for sz in cluster_sizes.values() if sz > 1)

    stats = {
        "total_images": n,
        "unique_clusters": len(root_to_label),
        "exact_duplicate_files": exact_pairs,
        "near_duplicate_links": near_pairs,
        "multi_image_clusters": multi_image_clusters,
        "images_in_duplicate_clusters": images_in_dup_clusters,
    }
    return cluster_ids, stats
