from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_google_genai import ChatGoogleGenerativeAI
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

memory = ConversationBufferMemory(memory_key="chat_history", input_key="query")

model = ChatGoogleGenerativeAI(
    api_key=google_api_key,
    model="gemini-1.5-flash",
    temperature=0,
)

# Prompt setup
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

Based on the user's query and the retrieved reviews, suggest the most suitable anime. If multiple shows are relevant, briefly compare them and explain why one may be a better fit. Keep the tone helpful, natural, and engaging."""

prompt = PromptTemplate(
    input_variables=["query", "query_result", "chat_history"],
    template=template
)

chain = LLMChain(llm=model, prompt=prompt, memory=memory)

def query_pinecone(embedding):
    query_result = index.query(
        vector=embedding,
        top_k=20,
        include_metadata=True
    )
    return query_result

class ChatRequest(BaseModel):
    query: str

@app.post("/chatbot")
def chatbot_endpoint(request: ChatRequest):
    query = request.query
    embedding = embeddings.embed_query(query)
    query_result = query_pinecone(embedding)

    # Convert query_result to a string for input into the prompt
    retrieved_texts = [match["metadata"] for match in query_result["matches"]]
    formatted_result = "\n".join([str(data) for data in retrieved_texts])

    response = chain.run(query=query, query_result=formatted_result)
    return {"response": response}
