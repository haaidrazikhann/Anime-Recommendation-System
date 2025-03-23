from pinecone import Pinecone
from pinecone import ServerlessSpec
import os
from dotenv import load_dotenv
from langchain.document_loaders import CSVLoader
import pandas as pd
from tqdm import tqdm
from langchain_google_genai import GoogleGenerativeAIEmbeddings


load_dotenv()

pinecone_api_key = os.environ.get('PINECONE_API_KEY')
google_api_key = os.environ.get('GOOGLE_API_KEY')

pc = Pinecone(api_key=pinecone_api_key)
index = pc.Index("YOUR-INDEX-NAME")

index_name = "YOUR-INDEX-NAME"

if index_name not in pc.list_indexes():
    pc.create_index(
    name=index_name,
    dimension=768, # Replace with your model dimensions
    metric="cosine", # Replace with your model metric
    spec=ServerlessSpec(
        cloud="aws",
        region="us-east-1"
    )
    )

index = pc.Index(index_name)

loader = CSVLoader("rentals.csv")
documents = loader.load()

embeddings = GoogleGenerativeAIEmbeddings(google_api_key=google_api_key, model="models/embedding-001")

def query_embedding(query):
    embedding = embeddings.embed_query(query)
    return embedding

df = pd.read_csv('rentals.csv')
batch_size = 20
vectors = []

index = pc.Index("python-index")

for i,row in tqdm(df.iterrows(),total=df.shape[0]):
    text = f"car{row['car_model']} costs {row['price_in_rupees']} has rental status {row['rental_status']}. has mileage {row['mileage']},model year{row['year']} and maintenance status{row['maintenance_status']} "
    vector = embeddings.embed_query(text)

    metadata = {
        "car_model": str(row["car_model"]),
        "price_in_rupees": row["price_in_rupees"],
        "rental_status": row["rental_status"],
        "mileage": row["mileage"],
        "year": row["year"],
        "maintenance_status": row["maintenance_status"]
    }

    vectors.append((str(i), vector, metadata))

    if len(vectors) >= batch_size:
        index.upsert(vectors)
        vectors = []

if vectors:
    index.upsert(vectors)