from pinecone import Pinecone
import os
from dotenv import load_dotenv
import pandas as pd
from tqdm import tqdm
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import time

# Load environment variables
load_dotenv()

# API Keys
pinecone_api_key = os.environ.get('PINECONE_API_KEY')
google_api_key = os.environ.get('GOOGLE_API_KEY')

# Initialize Pinecone
pc = Pinecone(api_key=pinecone_api_key)
index_name = "YOUR-INDEX-NAME"

# Initialize index and embeddings
index = pc.Index(name=index_name)
embeddings = GoogleGenerativeAIEmbeddings(google_api_key=google_api_key, model="models/embedding-001")

# Load CSV (limit to 10,000 rows)
df = pd.read_csv('animes.csv').head(10000)
df = df.fillna("Unknown")

# Prepare and upload vectors
batch_size = 20
vectors = []

for i, row in tqdm(df.iterrows(), total=len(df)):
    clean_row = row.where(pd.notnull(row), None)
    
    text = (
        f"anime {clean_row['title']} ({clean_row['alternative_title']}) is a {clean_row['type']} released in {clean_row['year']}, "
        f"scored {clean_row['score']} with {clean_row['episodes']} episodes. Genres: {clean_row['genres']}. "
        f"Detailed tags: {clean_row['genres_detailed']}."
    )
    vector = embeddings.embed_query(text)

    metadata = {
    "title": str(clean_row["title"]),
    "alternative_title": clean_row["alternative_title"],
    "type": clean_row["type"],
    "year": clean_row["year"],
    "score": clean_row["score"],
    "episodes": clean_row["episodes"],
    "mal_url": clean_row["mal_url"],
    "sequel": clean_row["sequel"],
    "image_url": clean_row["image_url"],
    "genres": clean_row["genres"],
    "genres_detailed": clean_row["genres_detailed"]
    }


    vectors.append({
        "id": str(i),
        "values": vector,
        "metadata": metadata
    })

    if len(vectors) >= batch_size:
        index.upsert(vectors)
        vectors = []
        time.sleep(5)

if vectors:
    index.upsert(vectors)