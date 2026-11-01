# Level 3 — Feature Similarity (SIFT)

Extracting image features to build an appearance-based similarity metric between camera
positions, instead of relying on raw pixel differences.

## What this level does

1. **Feature extraction** — runs SIFT on every rendered view (from Level 1/2's
   `generated_views/`) and averages each image's descriptors into one feature vector per
   view. Saved as `features.npy`.
2. **Similarity matrix** — computes pairwise cosine similarity between every pair of
   views' feature vectors, producing a full view-to-view similarity matrix
   (`similarity_matrix.npy`).
3. **Ranking / clustering / reporting** — several small scripts consume that similarity
   matrix to find the single best view, the top-K most representative views, image-based
   clusters (as opposed to Level 2's spatial clusters), and a final summary report.

## Code (`code/`)

| File | Role |
|---|---|
| `8.level3_features.py` | Runs SIFT on every image in `generated_views/`, averages descriptors per image, saves `level3/features.npy` |
| `1.compute_similarity.py` | Loads `features.npy`, computes the pairwise cosine-similarity matrix, saves `level3/similarity_matrix.npy` |
| `3.similarity_clusters.py` | K-Means clusters views based on their similarity-matrix rows (visual similarity, not spatial position) |
| `4.best_view.py` | Averages each view's similarity to all others and reports the single best (most representative) view |
| `5.top_k_views.py` | Same idea as `4.best_view.py`, but reports the top-10 ranked views |
| `6.inspect_similarity.py` | Prints basic stats on the similarity matrix (shape, min/max/mean, a 5×5 block) for debugging |
| `7.final_report.py` | Combines best-view + top-5 into one printed summary report |

## Dataset (`dataset/`)

| File | Role |
|---|---|
| `features.npy` | SIFT feature vector per rendered view (output of `8.level3_features.py`) |
| `similarity_matrix.npy` | Pairwise cosine-similarity matrix between all views (output of `1.compute_similarity.py`) |

## How to run

Requires `generated_views/` from Level 1/2 to already exist (SIFT runs on those images).

```bash
mkdir -p level3
cp dataset/features.npy level3/features.npy
cp dataset/similarity_matrix.npy level3/similarity_matrix.npy

# to regenerate from scratch instead:
python3 code/8.level3_features.py       # -> level3/features.npy
python3 code/1.compute_similarity.py    # -> level3/similarity_matrix.npy

python3 code/4.best_view.py
python3 code/5.top_k_views.py
python3 code/3.similarity_clusters.py
python3 code/6.inspect_similarity.py
python3 code/7.final_report.py
```
