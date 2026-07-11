from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings=GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview"
)

vector = embeddings.embed_query("What is Artificial Intelligence?")

print(len(vector))
print(vector[:5])