from insert_data import index
from insert_data import google_api_key
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_google_genai import ChatGoogleGenerativeAI
from insert_data import query_embedding

def query_pinecone(embedding):
    query_result = index.query(
        vector=embedding,
        top_k=20,
        include_metadata=True
    )
    return query_result

model = ChatGoogleGenerativeAI(api_key=google_api_key, model="llama3-8b-8192", temperature=0)

memory = ConversationBufferMemory(memory_key="chat_history",input_key="query")

def generate_response(query, query_result):
    template = """
    You are an FAQ bot that answers queries based on logical reasoning and retrieved data.
    Provide answers in a way that is helpful and persuasive, without making it seem like an obvious sell.

    **Chat History:**
    {chat_history}

    **User Query:** {query}
    **Retrieved Info:** {query_result}

    Answer the query in a natural and engaging way while maintaining context.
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