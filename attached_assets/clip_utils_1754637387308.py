import os
import requests
from PIL import Image
from io import BytesIO
import torch
import clip
import chromadb
from chromadb.config import Settings
# from tqdm import tqdm

PEXELS_API_KEY = "PItFFel7QpHLRrvXvh3J8fQ3BcQWrhOi54gn7qsHTgnczAanjhclCFPl"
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
    headers = {"Authorization": PEXELS_API_KEY}
    params = {"query": query, "per_page": num_images}
    response = requests.get(PEXELS_URL, headers=headers, params=params)
    data = response.json()
    return [photo["src"]["medium"] for photo in data["photos"]]


def download_image(url, img_id):
    response = requests.get(url)
    image = Image.open(BytesIO(response.content)).convert("RGB")
    path = os.path.join(IMAGES_DIR, f"{img_id}.jpg")
    image.save(path)
    return path


def encode_images(image_urls):
    print("Encoding and storing image embeddings...")
    for idx, url in enumerate((image_urls)):
        img_path = download_image(url, idx)
        image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
        with torch.no_grad():
            image_embedding = model.encode_image(image).cpu().numpy()[0]

        collection.add(
            documents=[f"Image from {url}"],
            embeddings=[image_embedding.tolist()],
            ids=[f"img_{idx}"],
            metadatas=[{"url": url}]
        )


# def search_by_text(query_text, top_k=5):
#     with torch.no_grad():
#         text_tokens = clip.tokenize([query_text]).to(device)
#         text_embedding = model.encode_text(text_tokens).cpu().numpy()[0]

#     results = collection.query(
#         query_embeddings=[text_embedding.tolist()],
#         n_results=top_k
#     )
#     print("\nTop matches for your query:")
#     for metadata, doc, score_list in zip(results['metadatas'], results['documents'], results['distances']):
#         score = score_list[0] if isinstance(score_list, list) else score_list
#         url = metadata[0]['url'] if isinstance(metadata, list) else metadata['url']
#         print(f"- {doc} | Score: {score:.4f} | URL: {url}")


def search_by_text(query_text, top_k=1):
    with torch.no_grad():
        text_tokens = clip.tokenize([query_text]).to(device)
        text_embedding = model.encode_text(text_tokens).cpu().numpy()[0]

    results = collection.query(
        query_embeddings=[text_embedding.tolist()],
        n_results=top_k
    )

    print("\nTop match for your query:")
    metadata = results['metadatas'][0][0] if isinstance(results['metadatas'][0], list) else results['metadatas'][0]
    score = results['distances'][0][0] if isinstance(results['distances'][0], list) else results['distances'][0]
    url = metadata['url']
    
    print(f"URL: {url} | Score: {score:.4f}")

def main():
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
