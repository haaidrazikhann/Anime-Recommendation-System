from dotenv import load_dotenv
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
from pinecone import Pinecone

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

def query_embedding(query):
    embedding = embeddings.embed_query(query)
    return embedding

def query_pinecone(embedding):
    query_result = index.query(
        vector=embedding,
        top_k=20,
        include_metadata=True
    )
    return query_result

model = ChatGoogleGenerativeAI(api_key=google_api_key, model="gemini-1.5-flash", temperature=0.7)

memory = ConversationBufferMemory(memory_key="chat_history",input_key="query")

def generate_response(query, query_result):
    template = """You are an intelligent anime recommendation assistant.
When a user sends a query, you retrieve the most relevant anime reviews from a database of over 10,000 user-generated reviews spanning hundreds of shows.
Use this retrieved review data to understand what kinds of shows match the user's taste, mood, or preferences.

Then, using logical reasoning and patterns in the review data, generate a persuasive yet natural recommendation for the best anime the user is likely to enjoy.
Your recommendation should feel personal, well-informed, and avoid sounding like a sales pitch.

Chat History:
{chat_history}

User Query:
{query}

Retrieved Reviews:
{query_result}

Based on the user's query and the retrieved reviews, suggest the most suitable anime. If multiple shows are relevant, briefly compare them and explain why one may be a better fit. Keep the tone helpful, natural, and engaging.
"""
  
    prompt = PromptTemplate(
        input_variables=["query", "query_result"],
        template=template
    )

    chain = LLMChain(llm=model, prompt=prompt,memory=memory)
    response = chain.run(query=query, query_result=query_result)
    return response

while True:
  query = input("Enter your query: ")
  if query == "exit":
    break

  embedding = query_embedding(query)
  retrieved_data = query_pinecone(embedding)

  retrieved_texts = [match["metadata"] for match in retrieved_data["matches"]]
  formatted_result = "\n".join([str(data) for data in retrieved_texts])

  response = generate_response(query, formatted_result)
  print(response)
