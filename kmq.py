import os
import sys
import numpy as np
import torch
from datasets import load_dataset
from transformers import CLIPModel, CLIPProcessor
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import warnings
import random
import contextlib
import io
from clip_quality import CLIPQualityScorer

warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'


class SuppressOutput:
    def __enter__(self):
        self._original_stderr = sys.stderr
        sys.stderr = io.StringIO()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stderr = self._original_stderr


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_flickr_data(max_samples=None):
    """load the flickr dataset"""
    print("Loading Flickr30k...")
    
    with SuppressOutput():
        ds = load_dataset("nlphuji/flickr30k", revision="refs/convert/parquet")
        data = ds['test']  # only split available
    
    if max_samples and max_samples < len(data):
        data = data.select(range(max_samples))
    
    print(f"Got {len(data)} samples")
    return data


def get_clip_stuff():
    """Load CLIP model and processor"""
    print("Loading CLIP...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using {device}")
    
    with SuppressOutput():
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model.eval()
    
    return model, processor, device


def get_text_embeddings(model, processor, data, device, batch_size=32):
    """Extract text embeddings from captions"""
    print("Getting text embeddings...")
    
    all_embeddings = []
    all_captions = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(data), batch_size)):
            # Get this batch
            end_idx = min(i + batch_size, len(data))
            batch = [data[j] for j in range(i, end_idx)]
            
            # Extract captions and clean them up
            captions = []
            for item in batch:
                caption = item['caption']
                # Sometimes it's a list, sometimes not
                if isinstance(caption, list):
                    caption = caption[0] if caption else "A photo"
                captions.append(str(caption))
            
            # Run through CLIP
            try:
                inputs = processor(
                    text=captions,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77
                ).to(device)
                
                features = model.get_text_features(**inputs)
                features = features.cpu().numpy()
                
                all_embeddings.extend(features)
                all_captions.extend(captions)
                
            except Exception as e:
                print(f"Batch {i} failed: {e}")
                continue
    
    embeddings = np.array(all_embeddings)
    print(f"Embeddings shape: {embeddings.shape}")
    
    return embeddings, all_captions


def find_best_k(embeddings, max_clusters=10):
    """Figure out how many clusters we want"""
    print("Finding best number of clusters...")
    
    # Don't go crazy with clusters
    max_clusters = min(max_clusters, len(embeddings) // 20)
    if max_clusters < 2:
        return 2
    
    scores = []
    k_range = range(2, max_clusters + 1)
    
    for k in tqdm(k_range):
        with SuppressOutput():
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(embeddings)
                
                # Need at least 2 different clusters for silhouette score
                if len(np.unique(labels)) > 1:
                    score = silhouette_score(embeddings, labels)
                    scores.append(score)
                else:
                    scores.append(0)
            except:
                scores.append(0)
    
    best_k = k_range[np.argmax(scores)]
    print(f"Best k: {best_k} (score: {max(scores):.3f})")
    
    return best_k




def do_kmq_selection(data, target_size=5000, batch_size=32):
    """The main KMQ algorithm with CLIP-based quality scoring"""
    print(f"Running KMQ to select {target_size} samples...")
    
    set_seeds(42)
    
    # Initialize CLIP quality scorer
    quality_scorer = CLIPQualityScorer()
    
    # Get multimodal embeddings (image + text combined)
    embeddings, captions = quality_scorer.get_multimodal_embeddings(data, batch_size)
    
    # Find good number of clusters
    k = find_best_k(embeddings)
    
    # Do the clustering
    print(f"Clustering into {k} groups...")
    with SuppressOutput():
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings)
    
    # Get CLIP-based quality scores
    print("Computing CLIP-based quality scores...")
    quality_scores, clip_scores, _ = quality_scorer.compute_quality_scores(data, batch_size)
    
    # Figure out how many to take from each cluster
    cluster_sizes = np.bincount(cluster_labels)
    proportions = cluster_sizes / len(cluster_labels)
    budgets = (proportions * target_size).astype(int)
    
    # Make sure we hit the target exactly
    total_budget = np.sum(budgets)
    if total_budget < target_size:
        # Add extras to biggest clusters first
        remaining = target_size - total_budget
        biggest_clusters = np.argsort(cluster_sizes)[::-1]
        for i in range(remaining):
            budgets[biggest_clusters[i % len(biggest_clusters)]] += 1
    elif total_budget > target_size:
        # Remove from smallest clusters first
        excess = total_budget - target_size
        smallest_clusters = np.argsort(cluster_sizes)
        for i in range(excess):
            if budgets[smallest_clusters[i % len(smallest_clusters)]] > 0:
                budgets[smallest_clusters[i % len(smallest_clusters)]] -= 1
    
    print(f"Budget per cluster: {budgets}")
    
    # Select the best from each cluster
    selected_indices = []
    selected_scores = []
    
    for cluster_id in range(k):
        cluster_mask = cluster_labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        cluster_qualities = quality_scores[cluster_mask]
        
        budget = budgets[cluster_id]
        
        if budget > 0 and len(cluster_indices) > 0:
            # Take the best quality ones from this cluster
            best_in_cluster = np.argsort(cluster_qualities)[::-1][:budget]
            chosen_indices = cluster_indices[best_in_cluster]
            chosen_scores = cluster_qualities[best_in_cluster]
            
            selected_indices.extend(chosen_indices)
            selected_scores.extend(chosen_scores)
    
    # Build the selected dataset
    print("Building selected dataset...")
    selected_data = []
    for idx in selected_indices:
        try:
            selected_data.append(data[int(idx)])
        except:
            continue
    
    print(f"Selected {len(selected_data)} samples")
    print(f"Average quality: {np.mean(selected_scores):.3f}")
    
    selected_clip_scores = clip_scores[selected_indices]
    
    print(f"Average CLIPScore (quality): {np.mean(selected_clip_scores):.3f}")
    print(f"CLIPScore improvement: {np.mean(selected_clip_scores) - np.mean(clip_scores):.3f}")
    
    selected_lengths = [len(captions[i].split()) for i in selected_indices]
    print(f"Average caption length: {np.mean(selected_lengths):.1f} words")
    
    return selected_data, selected_indices, selected_scores


def perform_kmq_selection(dataset, target_size=5000, batch_size=32):
    """Public interface for the selection algorithm"""
    return do_kmq_selection(dataset, target_size, batch_size)


def main():
    print("KMQ Data Selection")
    print("=" * 40)
    
    # Load data
    data = load_flickr_data()
    
    # Run selection
    selected, indices, scores = do_kmq_selection(data, target_size=5000)
    
    print("\nDone!")
    print(f"Selected {len(selected)} samples with average quality {np.mean(scores):.3f}")


if __name__ == "__main__":
    main()
