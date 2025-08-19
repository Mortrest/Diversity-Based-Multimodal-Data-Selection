import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import CLIPModel, CLIPProcessor
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import json
from datetime import datetime
from PIL import Image
import requests
from io import BytesIO
from datasets import load_dataset
import random
import scipy.stats as stats

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from kmq import perform_kmq_selection
from lsh import perform_lsh_selection

def set_all_seeds(seed=42):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Flickr30kDataset(Dataset):
    """Flickr30k dataset loader using the specified method"""
    
    def __init__(self, dataset, split="train", max_samples=None):
        self.dataset = dataset
        self.split = split
        self.max_samples = max_samples
        
        # Limit samples if specified
        if max_samples and len(self.dataset) > max_samples:
            self.dataset = self.dataset.select(range(max_samples))
        
        print(f"Loaded {len(self.dataset)} samples from Flickr30k {split} split")
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        # Handle different possible field names for images and captions
        if 'image' in item:
            image = item['image']
        elif 'img' in item:
            image = item['img']
        elif 'pixel_values' in item:
            image = item['pixel_values']
        else:
            raise ValueError(f"No image field found in dataset item: {list(item.keys())}")
        
        # Get caption
        if 'caption' in item:
            caption = item['caption']
            # Handle case where caption is a list
            if isinstance(caption, list):
                caption = caption[0]  # Take the first caption
        elif 'text' in item:
            caption = item['text']
        elif 'sentence' in item:
            caption = item['sentence']
        elif 'description' in item:
            caption = item['description']
        else:
            raise ValueError(f"No caption field found in dataset item: {list(item.keys())}")
        
        # Handle image loading
        try:
            if isinstance(image, str):
                # Image is a URL or path
                if image.startswith('http'):
                    response = requests.get(image, timeout=10)
                    image = Image.open(BytesIO(response.content)).convert('RGB')
                else:
                    image = Image.open(image).convert('RGB')
            elif hasattr(image, 'convert'):
                # Image is already a PIL Image
                image = image.convert('RGB')
            else:
                # Convert numpy array or tensor to PIL Image
                if isinstance(image, np.ndarray):
                    image = Image.fromarray(image)
                elif isinstance(image, torch.Tensor):
                    image = transforms.ToPILImage()(image)
                else:
                    raise ValueError(f"Unsupported image type: {type(image)}")
        except Exception as e:
            raise ValueError(f"Error loading image: {e}")
        
        # Apply transforms
        image = self.transform(image)
        
        return {
            'image': image,
            'caption': caption
        }

class CLIPFineTuner:
    def __init__(self, model_name="openai/clip-vit-base-patch32", learning_rate=1e-5, weight_decay=0.01):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        # Load model and processor
        print(f"Loading CLIP model: {model_name}")
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        # Randomly initialize some last layers with fixed seed
        self.randomize_last_layers(seed=42)
        
        self.model.to(self.device)
        print(f"Model loaded on device: {self.device}")
        
        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
    
    def randomize_last_layers(self, num_layers_to_randomize=2, model=None, seed=42):
        """Randomly initialize the last few layers of CLIP"""
        target_model = model if model is not None else self.model
        print(f"Randomly initializing last {num_layers_to_randomize} layers with seed {seed}...")
        
        # Set seed for reproducible randomization
        torch.manual_seed(seed)
        
        # Randomize last layers of vision transformer
        if hasattr(target_model.vision_model, 'encoder') and hasattr(target_model.vision_model.encoder, 'layers'):
            vision_layers = target_model.vision_model.encoder.layers
            for i in range(max(0, len(vision_layers) - num_layers_to_randomize), len(vision_layers)):
                print(f"Randomizing vision layer {i}")
                # Reinitialize the layer weights
                for name, module in vision_layers[i].named_modules():
                    if isinstance(module, (nn.Linear, nn.Conv2d)):
                        torch.nn.init.xavier_uniform_(module.weight)
                        if module.bias is not None:
                            torch.nn.init.zeros_(module.bias)
                    elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
                        if hasattr(module, 'weight'):
                            torch.nn.init.ones_(module.weight)
                        if hasattr(module, 'bias') and module.bias is not None:
                            torch.nn.init.zeros_(module.bias)
        
        # Randomize last layers of text transformer
        if hasattr(target_model.text_model, 'encoder') and hasattr(target_model.text_model.encoder, 'layers'):
            text_layers = target_model.text_model.encoder.layers
            for i in range(max(0, len(text_layers) - num_layers_to_randomize), len(text_layers)):
                print(f"Randomizing text layer {i}")
                # Reinitialize the layer weights
                for name, module in text_layers[i].named_modules():
                    if isinstance(module, (nn.Linear, nn.Conv2d)):
                        torch.nn.init.xavier_uniform_(module.weight)
                        if module.bias is not None:
                            torch.nn.init.zeros_(module.bias)
                    elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
                        if hasattr(module, 'weight'):
                            torch.nn.init.ones_(module.weight)
                        if hasattr(module, 'bias') and module.bias is not None:
                            torch.nn.init.zeros_(module.bias)
        
        # Randomize projection layers
        if hasattr(target_model, 'visual_projection'):
            print("Randomizing visual projection layer")
            torch.nn.init.xavier_uniform_(target_model.visual_projection.weight)
            if target_model.visual_projection.bias is not None:
                torch.nn.init.zeros_(target_model.visual_projection.bias)
        
        if hasattr(target_model, 'text_projection'):
            print("Randomizing text projection layer")
            torch.nn.init.xavier_uniform_(target_model.text_projection.weight)
            if target_model.text_projection.bias is not None:
                torch.nn.init.zeros_(target_model.text_projection.bias)
        
        print("Layer randomization completed!")
    
    def prepare_batch(self, batch):
        """Prepare a batch of data for training"""
        images = batch['image'].to(self.device)
        captions = batch['caption']
        
        # Process text
        text_inputs = self.processor(
            text=captions,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        ).to(self.device)
        
        return images, text_inputs
    
    def train_epoch(self, dataloader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(dataloader, desc="Training")
        
        for batch in progress_bar:
            self.optimizer.zero_grad()
            
            # Prepare batch
            images, text_inputs = self.prepare_batch(batch)
            
            # Forward pass
            outputs = self.model(
                input_ids=text_inputs['input_ids'],
                attention_mask=text_inputs['attention_mask'],
                pixel_values=images,
                return_loss=True
            )
            
            loss = outputs.loss
            total_loss += loss.item()
            num_batches += 1
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Update progress bar
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            
        
        return total_loss / num_batches
    
    def evaluate(self, dataloader, model_name="Current Model", model=None):
        """Evaluate model performance"""
        # Use provided model or default to self.model
        eval_model = model if model is not None else self.model
        eval_model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        num_batches = 0
        
        with torch.no_grad():
            progress_bar = tqdm(dataloader, desc=f"Evaluating {model_name}")
            
            for batch in progress_bar:
                # Prepare batch
                images, text_inputs = self.prepare_batch(batch)
                
                # Forward pass
                outputs = eval_model(
                    input_ids=text_inputs['input_ids'],
                    attention_mask=text_inputs['attention_mask'],
                    pixel_values=images,
                    return_loss=True
                )
                
                loss = outputs.loss
                total_loss += loss.item()
                num_batches += 1
                
                # Get logits for evaluation
                logits_per_image = outputs.logits_per_image
                
                # Calculate accuracy
                predictions = torch.argmax(logits_per_image, dim=1)
                labels = torch.arange(logits_per_image.size(0)).to(self.device)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # Update progress bar
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / num_batches
        accuracy = accuracy_score(all_labels, all_predictions)
        
        # Calculate additional metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted'
        )
        
        metrics = {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        print(f"\n{model_name} Evaluation Results:")
        for metric, value in metrics.items():
            print(f"  {metric.capitalize()}: {value:.4f}")
        
        return metrics
    
    def fine_tune(self, train_dataloader, val_dataloader, num_epochs=10, save_path="proper_finetuned_clip"):
        """Fine-tune the CLIP model"""
        print(f"Starting fine-tuning for {num_epochs} epochs...")
        
        best_val_loss = float('inf')
        train_losses = []
        val_losses = []
        val_accuracies = []
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Train
            train_loss = self.train_epoch(train_dataloader)
            train_losses.append(train_loss)
            
            # Evaluate
            val_metrics = self.evaluate(val_dataloader, f"Epoch {epoch + 1}")
            val_losses.append(val_metrics['loss'])
            val_accuracies.append(val_metrics['accuracy'])
            

            
            # Save best model
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                self.save_model(save_path)
                print(f"New best model saved with validation loss: {best_val_loss:.4f}")
        
        return train_losses, val_losses, val_accuracies
    
    def save_model(self, save_path):
        """Save the fine-tuned model"""
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.processor.save_pretrained(save_path)
        print(f"Model saved to {save_path}")

def create_dataloader(dataset, batch_size=16, shuffle=True):
    """Create a DataLoader from dataset"""
    def collate_fn(batch):
        images = torch.stack([item['image'] for item in batch])
        captions = [item['caption'] for item in batch]
        return {
            'image': images,
            'caption': captions
        }
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=2
    )

def select_random_data(dataset, target_size, seed=42):
    """Select random subset of data"""
    print(f"Selecting {target_size} random samples with seed {seed}...")
    total_samples = len(dataset)
    if target_size >= total_samples:
        return dataset
    
    random.seed(seed)
    indices = random.sample(range(total_samples), target_size)
    selected_dataset = dataset.select(indices)
    print(f"Selected {len(selected_dataset)} random samples")
    return selected_dataset

def select_kmq_data(dataset, target_size):
    """Select data using KMQ algorithm"""
    print(f"Selecting {target_size} samples using KMQ...")
    selected_dataset, selected_indices, selected_scores = perform_kmq_selection(
        dataset, target_size=target_size, batch_size=32
    )
    print(f"Selected {len(selected_dataset)} KMQ samples")
    return selected_dataset

def select_lsh_data(dataset, target_size):
    """Select data using optimized LSH algorithm"""
    print(f"Selecting {target_size} samples using optimized LSH...")
    selected_dataset, selected_indices, selected_scores = perform_lsh_selection(
        dataset, target_size=target_size, batch_size=32, num_hashes=6, hash_size=2
    )
    print(f"Selected {len(selected_dataset)} LSH samples")
    return selected_dataset

def run_single_experiment(seed, train_dataset, val_dataset, test_dataset, target_size, num_epochs=10):
    """Run a single experiment with given seed"""
    print(f"\n{'='*80}")
    print(f"RUNNING EXPERIMENT WITH SEED {seed}")
    print(f"{'='*80}")
    
    # Set all seeds
    set_all_seeds(seed)
    
    # Create datasets using different selection methods
    print(f"\nData selection with seed {seed}...")
    random_train_data = select_random_data(train_dataset, target_size, seed=seed)
    kmq_train_data = select_kmq_data(train_dataset, target_size)
    lsh_train_data = select_lsh_data(train_dataset, target_size)
    
    # Create dataset objects
    random_train_dataset = Flickr30kDataset(random_train_data, split=f"train_random_seed{seed}")
    kmq_train_dataset = Flickr30kDataset(kmq_train_data, split=f"train_kmq_seed{seed}")
    lsh_train_dataset = Flickr30kDataset(lsh_train_data, split=f"train_lsh_seed{seed}")
    val_dataset_obj = Flickr30kDataset(val_dataset, split="validation")
    test_dataset_obj = Flickr30kDataset(test_dataset, split="test")
    
    # Create dataloaders
    batch_size = 16
    random_train_dataloader = create_dataloader(random_train_dataset, batch_size=batch_size)
    kmq_train_dataloader = create_dataloader(kmq_train_dataset, batch_size=batch_size)
    lsh_train_dataloader = create_dataloader(lsh_train_dataset, batch_size=batch_size)
    val_dataloader = create_dataloader(val_dataset_obj, batch_size=batch_size, shuffle=False)
    test_dataloader = create_dataloader(test_dataset_obj, batch_size=batch_size, shuffle=False)
    
    results = {}
    
    # Experiment 1: Random Data Selection
    print(f"\n{'-'*60}")
    print(f"EXPERIMENT 1: Random Data Selection (Seed {seed})")
    print(f"{'-'*60}")
    
    set_all_seeds(seed)  # Reset seeds before each experiment
    random_fine_tuner = CLIPFineTuner()
    random_before_metrics = random_fine_tuner.evaluate(test_dataloader, "Random Data - Before Training")
    random_train_losses, random_val_losses, random_val_accuracies = random_fine_tuner.fine_tune(
        random_train_dataloader, val_dataloader, num_epochs=num_epochs, save_path=f"random_finetuned_clip_seed{seed}"
    )
    random_after_metrics = random_fine_tuner.evaluate(test_dataloader, "Random Data - After Training")
    
    results["random"] = {
        "before_training": random_before_metrics,
        "after_training": random_after_metrics,
        "improvement": random_after_metrics['accuracy'] - random_before_metrics['accuracy'],
        "train_losses": random_train_losses,
        "val_losses": random_val_losses,
        "val_accuracies": random_val_accuracies
    }
    
    # Experiment 2: KMQ Data Selection
    print(f"\n{'-'*60}")
    print(f"EXPERIMENT 2: KMQ Data Selection (Seed {seed})")
    print(f"{'-'*60}")
    
    set_all_seeds(seed)  # Reset seeds before each experiment
    kmq_fine_tuner = CLIPFineTuner()
    kmq_before_metrics = kmq_fine_tuner.evaluate(test_dataloader, "KMQ Data - Before Training")
    kmq_train_losses, kmq_val_losses, kmq_val_accuracies = kmq_fine_tuner.fine_tune(
        kmq_train_dataloader, val_dataloader, num_epochs=num_epochs, save_path=f"kmq_finetuned_clip_seed{seed}"
    )
    kmq_after_metrics = kmq_fine_tuner.evaluate(test_dataloader, "KMQ Data - After Training")
    
    results["kmq"] = {
        "before_training": kmq_before_metrics,
        "after_training": kmq_after_metrics,
        "improvement": kmq_after_metrics['accuracy'] - kmq_before_metrics['accuracy'],
        "train_losses": kmq_train_losses,
        "val_losses": kmq_val_losses,
        "val_accuracies": kmq_val_accuracies
    }
    
    # Experiment 3: LSH Data Selection
    print(f"\n{'-'*60}")
    print(f"EXPERIMENT 3: LSH Data Selection (Seed {seed})")
    print(f"{'-'*60}")
    
    set_all_seeds(seed)  # Reset seeds before each experiment
    lsh_fine_tuner = CLIPFineTuner()
    lsh_before_metrics = lsh_fine_tuner.evaluate(test_dataloader, "LSH Data - Before Training")
    lsh_train_losses, lsh_val_losses, lsh_val_accuracies = lsh_fine_tuner.fine_tune(
        lsh_train_dataloader, val_dataloader, num_epochs=num_epochs, save_path=f"lsh_finetuned_clip_seed{seed}"
    )
    lsh_after_metrics = lsh_fine_tuner.evaluate(test_dataloader, "LSH Data - After Training")
    
    results["lsh"] = {
        "before_training": lsh_before_metrics,
        "after_training": lsh_after_metrics,
        "improvement": lsh_after_metrics['accuracy'] - lsh_before_metrics['accuracy'],
        "train_losses": lsh_train_losses,
        "val_losses": lsh_val_losses,
        "val_accuracies": lsh_val_accuracies
    }
    
    # Summary for this seed
    print(f"\n{'-'*60}")
    print(f"SEED {seed} RESULTS")
    print(f"{'-'*60}")
    
    for method, data in results.items():
        print(f"{method.upper()}: {data['after_training']['accuracy']:.4f} accuracy (+{data['improvement']:+.4f})")
    
    return results

def analyze_multi_seed_results(all_results):
    """Analyze results across multiple seeds with statistical testing"""
    print(f"\n{'='*80}")
    print("STATISTICAL ANALYSIS ACROSS ALL SEEDS")
    print(f"{'='*80}")
    
    # Collect accuracies for each method
    methods = ['random', 'kmq', 'lsh']
    method_accuracies = {method: [] for method in methods}
    method_improvements = {method: [] for method in methods}
    
    for seed_results in all_results:
        for method in methods:
            method_accuracies[method].append(seed_results[method]['after_training']['accuracy'])
            method_improvements[method].append(seed_results[method]['improvement'])
    
    # Calculate statistics
    print("\nFinal Accuracy Results:")
    
    method_stats = {}
    for method in methods:
        accs = np.array(method_accuracies[method])
        imps = np.array(method_improvements[method])
        
        method_stats[method] = {
            'accuracies': accs,
            'improvements': imps,
            'mean_acc': np.mean(accs),
            'std_acc': np.std(accs),
            'min_acc': np.min(accs),
            'max_acc': np.max(accs),
            'mean_imp': np.mean(imps)
        }
        
        print(f"{method:6s} | {method_stats[method]['mean_acc']:.4f}±{method_stats[method]['std_acc']:.4f} | {method_stats[method]['min_acc']:.4f} | {method_stats[method]['max_acc']:.4f} | +{method_stats[method]['mean_imp']:.4f}")
    
    # Statistical significance testing
    print(f"\nStatistical Significance Tests (p-values):")
    
    comparisons = [
        ('kmq', 'random', 'KMQ vs Random'),
        ('lsh', 'random', 'LSH vs Random'), 
        ('lsh', 'kmq', 'LSH vs KMQ')
    ]
    
    for method1, method2, name in comparisons:
        acc1 = method_stats[method1]['accuracies']
        acc2 = method_stats[method2]['accuracies']
        
        t_stat, p_value = stats.ttest_rel(acc1, acc2)
        significant = "YES" if p_value < 0.05 else "NO"
        
        print(f"{name:29s} | {t_stat:11.3f} | {p_value:7.4f} | {significant:11s}")
    
    # Determine winner
    best_method = max(method_stats.keys(), key=lambda m: method_stats[m]['mean_acc'])
    best_acc = method_stats[best_method]['mean_acc']
    
    print(f"\n🏆 Winner: {best_method.upper()} with {best_acc:.4f} ± {method_stats[best_method]['std_acc']:.4f} accuracy")
    
    # Effect sizes
    print(f"\nEffect Sizes (Cohen's d):")
    for method1, method2, name in comparisons:
        acc1 = method_stats[method1]['accuracies'] 
        acc2 = method_stats[method2]['accuracies']
        
        pooled_std = np.sqrt((np.std(acc1)**2 + np.std(acc2)**2) / 2)
        cohens_d = (np.mean(acc1) - np.mean(acc2)) / pooled_std
        
        effect_size = "negligible" if abs(cohens_d) < 0.2 else "small" if abs(cohens_d) < 0.5 else "medium" if abs(cohens_d) < 0.8 else "large"
        print(f"{name}: d = {cohens_d:.3f} ({effect_size})")
    
    return method_stats

def main():

    
    # Load Flickr30k dataset
    print("Loading Flickr30k dataset...")
    try:
        ds = load_dataset(
            "nlphuji/flickr30k",
            revision="refs/convert/parquet"
        )
        
        print("Successfully loaded Flickr30k dataset!")
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    # Create dataset splits
    total_samples = len(ds['test'])
    train_size = int(0.7 * total_samples)
    val_size = int(0.15 * total_samples)
    test_size = total_samples - train_size - val_size
    
    print(f"Total samples: {total_samples}")
    print(f"Splitting into:")
    print(f"  Train: {train_size} samples")
    print(f"  Validation: {val_size} samples")
    print(f"  Test: {test_size} samples")
    
    # Create full datasets
    full_train_dataset = ds['test'].select(range(train_size))
    val_dataset = ds['test'].select(range(train_size, train_size + val_size))
    test_dataset = ds['test'].select(range(train_size + val_size, total_samples))
    
    # Calculate 25% of training data
    target_percentage = 0.25
    target_size = int(train_size * target_percentage)
    print(f"Target size: {target_size} samples ({target_percentage*100}% of training data)")
    
    # Run experiments with multiple seeds
    seeds = [42, 123, 456]
    all_results = []
    
    for seed in seeds:
        results = run_single_experiment(
            seed=seed,
            train_dataset=full_train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            target_size=target_size,
            num_epochs=10
        )
        all_results.append(results)
        
        # Save individual seed results
        os.makedirs('results', exist_ok=True)
        with open(f'results/proper_three_way_seed{seed}_results.json', 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            serializable_results = {}
            for method, data in results.items():
                serializable_results[method] = {
                    'before_training': data['before_training'],
                    'after_training': data['after_training'],
                    'improvement': data['improvement'],
                    'train_losses': [float(x) for x in data['train_losses']],
                    'val_losses': [float(x) for x in data['val_losses']],
                    'val_accuracies': [float(x) for x in data['val_accuracies']]
                }
            json.dump(serializable_results, f, indent=2)
    
    # Analyze results across all seeds
    method_stats = analyze_multi_seed_results(all_results)
    
    # Save final aggregated results
    with open('results/proper_three_way_final_results.json', 'w') as f:
        serializable_stats = {}
        for method, stats in method_stats.items():
            serializable_stats[method] = {
                'mean_accuracy': float(stats['mean_acc']),
                'std_accuracy': float(stats['std_acc']),
                'min_accuracy': float(stats['min_acc']),
                'max_accuracy': float(stats['max_acc']),
                'mean_improvement': float(stats['mean_imp']),
                'all_accuracies': [float(x) for x in stats['accuracies']],
                'all_improvements': [float(x) for x in stats['improvements']]
            }
        json.dump(serializable_stats, f, indent=2)
    
    print("Results saved")

if __name__ == "__main__":
    main()
