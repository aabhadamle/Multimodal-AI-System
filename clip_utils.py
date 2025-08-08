import os
import requests
from PIL import Image
from io import BytesIO
import torch
import clip
import chromadb
from chromadb.config import Settings

# Get API key from environment variable with fallback
PEXELS_API_KEY = os.getenv("PEXELS_API_KEY", "PItFFel7QpHLRrvXvh3J8fQ3BcQWrhOi54gn7qsHTgnczAanjhclCFPl")
PEXELS_URL = "https://api.pexels.com/v1/search"
IMAGES_DIR = "images"
os.makedirs(IMAGES_DIR, exist_ok=True)

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Initialize ChromaDB
chroma_client = chromadb.Client(Settings(anonymized_telemetry=False))
if "pexels_collection" in [c.name for c in chroma_client.list_collections()]:
    chroma_client.delete_collection("pexels_collection")
collection = chroma_client.create_collection("pexels_collection")


def fetch_image_urls(query, num_images=10):
    """Fetch image URLs from Pexels API"""
    headers = {"Authorization": PEXELS_API_KEY}
    params = {"query": query, "per_page": num_images}
    response = requests.get(PEXELS_URL, headers=headers, params=params)
    data = response.json()
    return [photo["src"]["medium"] for photo in data["photos"]]


def download_image(url, img_id):
    """Download image from URL and save locally"""
    response = requests.get(url)
    image = Image.open(BytesIO(response.content)).convert("RGB")
    path = os.path.join(IMAGES_DIR, f"{img_id}.jpg")
    image.save(path)
    return path


def encode_images(image_urls):
    """Encode images and store embeddings in ChromaDB"""
    print("Encoding and storing image embeddings...")
    for idx, url in enumerate(image_urls):
        try:
            img_path = download_image(url, idx)
            image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
            with torch.no_grad():
                image_embedding = model.encode_image(image).cpu().numpy()[0]

            collection.add(
                documents=[f"Image from {url}"],
                embeddings=[image_embedding.tolist()],
                ids=[f"img_{idx}"],
                metadatas=[{"url": url, "path": img_path}]
            )
        except Exception as e:
            print(f"Error processing image {url}: {e}")


def search_by_text(query_text, top_k=1):
    """Search for images by text query using CLIP embeddings"""
    try:
        with torch.no_grad():
            text_tokens = clip.tokenize([query_text]).to(device)
            text_embedding = model.encode_text(text_tokens).cpu().numpy()[0]

        results = collection.query(
            query_embeddings=[text_embedding.tolist()],
            n_results=top_k
        )

        if results['metadatas'] and len(results['metadatas'][0]) > 0:
            metadata = results['metadatas'][0][0] if isinstance(results['metadatas'][0], list) else results['metadatas'][0]
            score = results['distances'][0][0] if isinstance(results['distances'][0], list) else results['distances'][0]
            url = metadata['url']
            
            print(f"Top match for '{query_text}': {url} | Score: {score:.4f}")
            return [url]
        else:
            print(f"No matches found for '{query_text}'")
            return []
            
    except Exception as e:
        print(f"Error searching by text: {e}")
        return []


def main():
    """Main function for standalone usage"""
    search_term = input("Enter a topic to fetch and search images (e.g. 'mountains', 'cats', 'space'): ")
    image_urls = fetch_image_urls(search_term, num_images=10)
    encode_images(image_urls)
    while True:
        query = input("\nEnter a text query to search (or type 'exit' to quit): ")
        if query.lower() == "exit":
            break
        search_by_text(query)


if __name__ == "__main__":
    main()
