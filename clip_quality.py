import os
import sys
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import requests
from io import BytesIO
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


class CLIPQualityScorer:
    """CLIP-based quality scoring using image-text alignment"""
    
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading CLIP for quality scoring: {model_name}")
        print(f"Using device: {self.device}")
        
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
    
    def load_image(self, image_item):
        """Load image from different sources"""
        try:
            # If it's already a PIL image
            if isinstance(image_item, Image.Image):
                return image_item
            
            # If it's a path string
            if isinstance(image_item, str):
                if image_item.startswith('http'):
                    # URL
                    response = requests.get(image_item)
                    return Image.open(BytesIO(response.content)).convert('RGB')
                else:
                    # Local path
                    return Image.open(image_item).convert('RGB')
            
            # If it's from datasets library (has 'image' field)
            if hasattr(image_item, 'convert'):
                return image_item.convert('RGB')
            
            # Try direct conversion
            return Image.fromarray(image_item).convert('RGB')
            
        except Exception as e:
            print(f"Error loading image: {e}")
            return None
                
    def get_clip_embeddings(self, data_batch):
        """Get CLIP embeddings for a batch of image-text pairs"""
        images = []
        captions = []
        
        # Process the batch
        for item in data_batch:
            # Extract image
            image = self.load_image(item['image'])
            images.append(image)
            
            # Extract caption
            caption = item['caption']
            if isinstance(caption, list):
                # Take first caption if multiple available
                caption = caption[0] if caption else "A photo"
            captions.append(str(caption))
        
        with torch.no_grad():
            # Process images and text
            inputs = self.processor(
                text=captions,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            ).to(self.device)
            
            # Get embeddings
            outputs = self.model(**inputs)
            image_embeddings = outputs.image_embeds.cpu().numpy()
            text_embeddings = outputs.text_embeds.cpu().numpy()
        
        return image_embeddings, text_embeddings, captions
    
    def compute_clip_score(self, image_embeddings, text_embeddings):
        """Compute CLIPScore (cosine similarity between normalized embeddings)"""
        # Normalize embeddings
        image_norm = image_embeddings / (np.linalg.norm(image_embeddings, axis=1, keepdims=True) + 1e-8)
        text_norm = text_embeddings / (np.linalg.norm(text_embeddings, axis=1, keepdims=True) + 1e-8)
        
        # Compute cosine similarity
        clip_scores = np.sum(image_norm * text_norm, axis=1)
        
        return clip_scores
        
    def compute_quality_scores(self, dataset, batch_size=16):
        """Compute comprehensive quality scores for a dataset"""
        print("Computing CLIP-based quality scores...")
        
        all_clip_scores = []
        all_captions = []
        
        with torch.no_grad():
            for i in tqdm(range(0, len(dataset), batch_size), desc="Quality scoring"):
                # Get batch
                end_idx = min(i + batch_size, len(dataset))
                batch = [dataset[j] for j in range(i, end_idx)]
                
                try:
                    # Get CLIP embeddings
                    img_embeds, txt_embeds, captions = self.get_clip_embeddings(batch)
                    
                    # Compute CLIPScore (alignment)
                    clip_scores = self.compute_clip_score(img_embeds, txt_embeds)
                    
                    
                    all_clip_scores.extend(clip_scores)
                    all_captions.extend(captions)
                    
                except Exception as e:
                    print(f"Error processing batch {i}: {e}")
                    continue
        
        clip_scores = np.array(all_clip_scores)
        
        # Use only CLIPScore as quality metric
        quality_scores = clip_scores
        
        print(f"Quality scores computed:")
        print(f"  CLIPScore (quality) - Mean: {clip_scores.mean():.4f}, Std: {clip_scores.std():.4f}")
        
        return quality_scores, clip_scores, all_captions
    
    def get_multimodal_embeddings(self, dataset, batch_size=16):
        """Get combined image-text embeddings for clustering/hashing"""
        print("Computing multimodal embeddings...")
        
        all_embeddings = []
        all_captions = []
        
        with torch.no_grad():
            for i in tqdm(range(0, len(dataset), batch_size), desc="Computing embeddings"):
                end_idx = min(i + batch_size, len(dataset))
                batch = [dataset[j] for j in range(i, end_idx)]
                
                try:
                    img_embeds, txt_embeds, captions = self.get_clip_embeddings(batch)
                    
                    # Combine image and text embeddings
                    # Simple concatenation approach
                    combined_embeds = np.concatenate([img_embeds, txt_embeds], axis=1)
                    
                    all_embeddings.extend(combined_embeds)
                    all_captions.extend(captions)
                    
                except Exception as e:
                    print(f"Error processing batch {i}: {e}")
                    continue
        
        embeddings = np.array(all_embeddings)
        print(f"Multimodal embeddings shape: {embeddings.shape}")
        
        return embeddings, all_captions


def get_clip_quality_scorer(model_name="openai/clip-vit-base-patch32", device=None):
    """Function to get a CLIPQualityScorer instance"""
    return CLIPQualityScorer(model_name, device)


