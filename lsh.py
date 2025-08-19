import os
import sys
import warnings
import numpy as np
import torch
from datasets import load_dataset
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import re
import json
from collections import Counter, defaultdict
import random
import hashlib

# Import our new CLIP quality scorer
from clip_quality import CLIPQualityScorer

warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

def set_all_seeds(seed=42):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class LSHDataSelector:
    """LSH (Locality-Sensitive Hashing) Data Selection Algorithm"""
    
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading CLIP model: {model_name}")
        print(f"Using device: {self.device}")
        
        # Load model with error handling
        try:
            self.model = CLIPModel.from_pretrained(model_name).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model.eval()
        except Exception as e:
            print(f"Error loading CLIP model: {e}")
            sys.exit(1)
    

    
    def create_lsh_hash(self, vector, random_vectors, hash_size=3):
        """Create LSH hash for a vector using random projections"""
        hashes = []
        
        for i, random_vector in enumerate(random_vectors):
            # Project the vector
            projection = np.dot(vector, random_vector)
            
            # Create hash bits using simple sign-based thresholding
            hash_bits = []
            
            # Use multiple thresholds to create multiple bits per hash
            for j in range(hash_size):
                # Use different scaling factors for different bits
                scale_factor = 1.0 + j * 0.5  # 1.0, 1.5, 2.0 for j=0,1,2
                threshold = 0.0 if j == 0 else np.std(vector) * scale_factor
                
                bit = '1' if projection >= threshold else '0'
                hash_bits.append(bit)
            
            hashes.append(''.join(hash_bits))
        
        return tuple(hashes)
    
    def perform_lsh_bucketing(self, embeddings, num_hashes=6, hash_size=2):
        """Perform LSH bucketing to group similar embeddings"""
        print(f"Performing LSH bucketing with {num_hashes} hashes and {hash_size} bits...")
        
        # Pre-generate random vectors for consistent hashing
        np.random.seed(42)  # Set seed for reproducible random vectors
        random_vectors = [np.random.randn(embeddings.shape[1]) for _ in range(num_hashes)]
        
        # Create hash buckets
        hash_buckets = defaultdict(list)
        
        for i, embedding in tqdm(enumerate(embeddings), desc="Creating LSH buckets", total=len(embeddings)):
            # Normalize embedding for consistent hashing
            normalized_embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            
            # Create LSH hash
            lsh_hash = self.create_lsh_hash(normalized_embedding, random_vectors, hash_size)
            
            # Add to bucket
            hash_buckets[lsh_hash].append(i)
        
        print(f"Created {len(hash_buckets)} unique hash buckets")
        
        # Analyze bucket distribution
        bucket_sizes = [len(bucket) for bucket in hash_buckets.values()]
        print(f"Bucket size statistics:")
        print(f"  Min: {min(bucket_sizes)}")
        print(f"  Max: {max(bucket_sizes)}")
        print(f"  Mean: {np.mean(bucket_sizes):.2f}")
        print(f"  Median: {np.median(bucket_sizes):.2f}")
        print(f"  Buckets with >1 sample: {sum(1 for size in bucket_sizes if size > 1)}")
        print(f"  Buckets with >10 samples: {sum(1 for size in bucket_sizes if size > 10)}")
        print(f"  Buckets with >50 samples: {sum(1 for size in bucket_sizes if size > 50)}")
        
        return hash_buckets
    

    
    def lsh_selection(self, dataset, target_size=5000, num_hashes=6, hash_size=2):
        """Perform LSH-based data selection with CLIP-based quality scoring"""
        print(f"Starting LSH selection for {target_size} samples...")
        
        # Set seeds for reproducibility
        set_all_seeds(42)
        
        # Initialize CLIP quality scorer
        quality_scorer = CLIPQualityScorer()
        
        # Get multimodal embeddings (image + text combined)
        embeddings, captions = quality_scorer.get_multimodal_embeddings(dataset)
        
        # Compute CLIP-based quality scores
        quality_scores, clip_scores, _ = quality_scorer.compute_quality_scores(dataset)
        
        # Perform LSH bucketing with optimized parameters
        hash_buckets = self.perform_lsh_bucketing(embeddings, num_hashes, hash_size)
        
        # Sort buckets by size for balanced selection
        sorted_buckets = sorted(hash_buckets.items(), key=lambda x: len(x[1]), reverse=True)
        
        # Calculate samples per bucket
        num_buckets = len(sorted_buckets)
        base_samples_per_bucket = target_size // num_buckets
        remaining_samples = target_size % num_buckets
        
        print(f"Selecting from {num_buckets} buckets:")
        print(f"  Base samples per bucket: {base_samples_per_bucket}")
        print(f"  Buckets with extra sample: {remaining_samples}")
        
        selected_indices = []
        selected_scores = []
        bucket_counts = []
        
        # Improved selection strategy: prioritize larger buckets with quality weighting
        for i, (bucket_hash, bucket_indices) in enumerate(sorted_buckets):
            # Calculate samples for this bucket with size-based weighting
            bucket_size = len(bucket_indices)
            bucket_weight = min(bucket_size / 10, 3.0)  # Larger buckets get more weight, capped at 3x
            
            samples_for_bucket = int(base_samples_per_bucket * bucket_weight)
            if i < remaining_samples:
                samples_for_bucket += 1
            
            # Don't select more than available in bucket
            samples_for_bucket = min(samples_for_bucket, len(bucket_indices))
            
            if samples_for_bucket > 0:
                # Get quality scores for this bucket
                bucket_qualities = quality_scores[bucket_indices]
                
                # Enhanced selection: combine quality ranking with some randomness for diversity
                if len(bucket_indices) > samples_for_bucket * 2:
                    # For large buckets, use quality-weighted random selection
                    # This ensures high quality but maintains some diversity
                    quality_weights = np.exp(bucket_qualities * 5)  # Exponential weighting
                    quality_probs = quality_weights / np.sum(quality_weights)
                    
                    # Select without replacement using weighted probabilities
                    selected_bucket_indices = np.random.choice(
                        bucket_indices, size=samples_for_bucket, 
                        replace=False, p=quality_probs
                    ).tolist()
                else:
                    # For small buckets, just take the best
                    top_indices = np.argsort(bucket_qualities)[-samples_for_bucket:]
                    selected_bucket_indices = [bucket_indices[idx] for idx in top_indices]
                
                selected_indices.extend(selected_bucket_indices)
                selected_scores.extend(quality_scores[selected_bucket_indices])
                bucket_counts.append(samples_for_bucket)
        
        # If we have fewer samples than target, add more from largest buckets
        if len(selected_indices) < target_size:
            needed = target_size - len(selected_indices)
            print(f"Need {needed} more samples to reach target...")
            
            # Sort buckets by size and add more samples from largest buckets
            for bucket_hash, bucket_indices in sorted_buckets:
                if needed <= 0:
                    break
                    
                # Find samples from this bucket not already selected
                bucket_set = set(bucket_indices)
                selected_set = set(selected_indices)
                available = list(bucket_set - selected_set)
                
                if available:
                    # Get quality scores for available samples
                    available_qualities = quality_scores[available]
                    # Sort by quality and take the best
                    best_indices = np.argsort(available_qualities)
                    to_add = min(needed, len(available))
                    
                    for idx in best_indices[-to_add:]:
                        selected_indices.append(available[idx])
                        selected_scores.append(available_qualities[idx])
                    
                    needed -= to_add
        
        # If we have too many samples, remove the lowest quality ones
        elif len(selected_indices) > target_size:
            excess = len(selected_indices) - target_size
            print(f"Removing {excess} lowest quality samples...")
            
            # Sort by quality and keep only the best target_size samples
            quality_indices = np.argsort(selected_scores)[-target_size:]
            selected_indices = [selected_indices[i] for i in quality_indices]
            selected_scores = [selected_scores[i] for i in quality_indices]
        
        print(f"Total selected samples: {len(selected_indices)}")
        
        # Create selected dataset
        print("Creating selected dataset...")
        selected_dataset = dataset.select(selected_indices)
        
        # Analyze results
        selected_scores = np.array(selected_scores)
        print("Analyzing selection results...")
        print(f"Total samples: {len(dataset)}")
        print(f"Selected samples: {len(selected_indices)}")
        print(f"Selection ratio: {len(selected_indices) / len(dataset) * 100:.2f}%")
        
        # Safety check for empty arrays
        if len(selected_scores) > 0:
            print(f"Selected quality - Mean: {selected_scores.mean():.4f}, Std: {selected_scores.std():.4f}")
            print(f"Overall quality - Mean: {quality_scores.mean():.4f}, Std: {quality_scores.std():.4f}")
            
            # Show CLIPScore details (quality = CLIPScore)
            selected_clip_scores = clip_scores[selected_indices]
            print(f"Selected CLIPScore (quality) - Mean: {selected_clip_scores.mean():.4f}")
            print(f"CLIPScore improvement: {selected_clip_scores.mean() - clip_scores.mean():.4f}")
        else:
            print("Warning: No samples selected!")
            print(f"Overall quality - Mean: {quality_scores.mean():.4f}, Std: {quality_scores.std():.4f}")
        
        print(f"Samples per bucket: {bucket_counts[:10]}...")  # Show first 10
        
        # Calculate selected caption statistics
        if len(selected_indices) > 0:
            selected_captions = [captions[i] for i in selected_indices]
            selected_lengths = [len(cap.split()) for cap in selected_captions]
            print(f"Selected caption lengths - Mean: {np.mean(selected_lengths):.1f}, Std: {np.std(selected_lengths):.1f}")
        else:
            print("No caption statistics available (no samples selected)")
        
        return selected_dataset, selected_indices, selected_scores
    
    def create_visualizations(self, embeddings, selected_indices, quality_scores, selected_scores):
        """Create visualizations for LSH selection results"""
        print("Creating visualizations...")
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('LSH Data Selection Analysis', fontsize=16, fontweight='bold')
        
        # 1. Quality score distribution
        axes[0, 0].hist(quality_scores, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].hist(selected_scores, bins=30, alpha=0.8, color='orange', edgecolor='black')
        axes[0, 0].set_xlabel('Quality Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Quality Score Distribution')
        axes[0, 0].legend(['All Samples', 'Selected Samples'])
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Selection improvement
        improvement = selected_scores.mean() - quality_scores.mean()
        categories = ['All Samples', 'Selected Samples']
        means = [quality_scores.mean(), selected_scores.mean()]
        stds = [quality_scores.std(), selected_scores.std()]
        
        bars = axes[0, 1].bar(categories, means, yerr=stds, capsize=5, 
                             color=['lightcoral', 'lightgreen'], alpha=0.8, edgecolor='black')
        axes[0, 1].set_ylabel('Quality Score')
        axes[0, 1].set_title(f'Quality Improvement: +{improvement:.4f}')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, mean in zip(bars, means):
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{mean:.4f}', ha='center', va='bottom')
        
        # 3. Embedding visualization (2D projection using PCA)
        from sklearn.decomposition import PCA
        
        # Sample embeddings for visualization (too many points slow down plotting)
        n_viz = min(2000, len(embeddings))
        viz_indices = np.random.choice(len(embeddings), n_viz, replace=False)
        viz_embeddings = embeddings[viz_indices]
        
        # Create binary mask for selected samples in visualization
        selected_set = set(selected_indices)
        viz_selected_mask = np.array([i in selected_set for i in viz_indices])
        
        # PCA projection
        pca = PCA(n_components=2, random_state=42)
        embeddings_2d = pca.fit_transform(viz_embeddings)
        
        # Plot all samples
        axes[0, 2].scatter(embeddings_2d[~viz_selected_mask, 0], 
                          embeddings_2d[~viz_selected_mask, 1],
                          c='lightblue', alpha=0.6, s=20, label='Not Selected')
        
        # Plot selected samples
        if np.any(viz_selected_mask):
            axes[0, 2].scatter(embeddings_2d[viz_selected_mask, 0], 
                              embeddings_2d[viz_selected_mask, 1],
                              c='red', alpha=0.8, s=30, label='Selected')
        
        axes[0, 2].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        axes[0, 2].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        axes[0, 2].set_title('Embedding Space Visualization (PCA)')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Selection statistics
        total_samples = len(quality_scores)
        selected_samples = len(selected_indices)
        selection_ratio = selected_samples / total_samples
        
        stats_text = f"""
        LSH Selection Statistics:
        
        Total Samples: {total_samples:,}
        Selected Samples: {selected_samples:,}
        Selection Ratio: {selection_ratio:.1%}
        
        Quality Improvement:
        Original Mean: {quality_scores.mean():.4f}
        Selected Mean: {selected_scores.mean():.4f}
        Improvement: +{improvement:.4f}
        
        Quality Std:
        Original: {quality_scores.std():.4f}
        Selected: {selected_scores.std():.4f}
        """
        
        axes[1, 0].text(0.05, 0.95, stats_text, transform=axes[1, 0].transAxes,
                        fontsize=10, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
        axes[1, 0].set_xlim(0, 1)
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].axis('off')
        axes[1, 0].set_title('Selection Summary')
        
        # 5. Quality score correlation
        # Sample for correlation analysis
        sample_size = min(1000, len(quality_scores))
        sample_indices = np.random.choice(len(quality_scores), sample_size, replace=False)
        sample_qualities = quality_scores[sample_indices]
        sample_embeddings = embeddings[sample_indices]
        
        # Calculate embedding norms as a simple diversity measure
        embedding_norms = np.linalg.norm(sample_embeddings, axis=1)
        
        axes[1, 1].scatter(sample_qualities, embedding_norms, alpha=0.6, s=20)
        axes[1, 1].set_xlabel('Quality Score')
        axes[1, 1].set_ylabel('Embedding Norm')
        axes[1, 1].set_title('Quality vs Embedding Magnitude')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Calculate and display correlation
        correlation = np.corrcoef(sample_qualities, embedding_norms)[0, 1]
        axes[1, 1].text(0.05, 0.95, f'Correlation: {correlation:.3f}',
                        transform=axes[1, 1].transAxes, bbox=dict(boxstyle="round", facecolor="white"))
        
        # 6. Selection efficiency comparison
        random_indices = np.random.choice(len(quality_scores), len(selected_indices), replace=False)
        random_scores = quality_scores[random_indices]
        
        methods = ['Random', 'LSH Selection']
        method_means = [random_scores.mean(), selected_scores.mean()]
        method_stds = [random_scores.std(), selected_scores.std()]
        
        bars = axes[1, 2].bar(methods, method_means, yerr=method_stds, capsize=5,
                             color=['lightblue', 'orange'], alpha=0.8, edgecolor='black')
        axes[1, 2].set_ylabel('Quality Score')
        axes[1, 2].set_title('LSH vs Random Selection')
        axes[1, 2].grid(True, alpha=0.3)
        
        # Add value labels and improvement
        for bar, mean in zip(bars, method_means):
            height = bar.get_height()
            axes[1, 2].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{mean:.4f}', ha='center', va='bottom')
        
        lsh_improvement = selected_scores.mean() - random_scores.mean()
        axes[1, 2].text(0.5, 0.95, f'Improvement: +{lsh_improvement:.4f}',
                        transform=axes[1, 2].transAxes, ha='center',
                        bbox=dict(boxstyle="round", facecolor="yellow", alpha=0.7))
        
        plt.tight_layout()
        plt.savefig('images/lsh_data_selection_analysis.png', dpi=300, bbox_inches='tight')
        print("Visualizations saved to 'images/lsh_data_selection_analysis.png'")
        
        return fig

def load_flickr30k_dataset(split='test', max_samples=None):
    """Load Flickr30k dataset"""
    print(f"Loading Flickr30k dataset (split: {split})...")
    
    ds = load_dataset("nlphuji/flickr30k", revision="refs/convert/parquet")
    dataset = ds[split]
    
    if max_samples and max_samples < len(dataset):
        dataset = dataset.select(range(max_samples))
    
    print(f"Loaded {len(dataset)} samples")
    return dataset

def perform_lsh_selection(dataset, target_size=5000, batch_size=32, num_hashes=6, hash_size=2):
    """Perform LSH selection on dataset"""
    
    # Set seeds for reproducibility
    set_all_seeds(42)
    
    # Initialize LSH selector
    selector = LSHDataSelector()
    
    # Perform LSH selection
    selected_dataset, selected_indices, selected_scores = selector.lsh_selection(
        dataset, target_size=target_size, num_hashes=num_hashes, hash_size=hash_size
    )
    
    # Create visualizations using CLIP quality scorer
    quality_scorer = CLIPQualityScorer()
    embeddings, captions = quality_scorer.get_multimodal_embeddings(dataset, batch_size)
    quality_scores, _, _ = quality_scorer.compute_quality_scores(dataset, batch_size)
    
    # Ensure images directory exists
    os.makedirs('images', exist_ok=True)
    
    selector.create_visualizations(embeddings, selected_indices, quality_scores, selected_scores)
    
    # Save results
    results = {
        "total_samples": len(dataset),
        "selected_samples": len(selected_indices),
        "selection_ratio": len(selected_indices) / len(dataset),
        "selected_quality_mean": float(selected_scores.mean()),
        "selected_quality_std": float(selected_scores.std()),
        "overall_quality_mean": float(quality_scores.mean()),
        "overall_quality_std": float(quality_scores.std()),
        "num_hash_buckets": num_hashes,
        "hash_size": hash_size
    }
    
    os.makedirs('results', exist_ok=True)
    with open('results/lsh_selection_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("Results saved to results/lsh_selection_results.json")
    
    return selected_dataset, selected_indices, selected_scores

def main():
    """Main function to demonstrate LSH data selection"""
    print("=== LSH Data Selection for Flickr30k ===")
    
    # Load dataset
    dataset = load_flickr30k_dataset('test', max_samples=10000)  # Use subset for demo
    
    # Perform LSH selection
    selected_dataset, selected_indices, selected_scores = perform_lsh_selection(
        dataset, target_size=2000, num_hashes=6, hash_size=2
    )
    
    print(f"\n=== Selection Complete ===")
    print(f"Selected {len(selected_dataset)} samples")
    print(f"Average quality score: {selected_scores.mean():.4f}")
    print("Done!")

if __name__ == "__main__":
    main()
