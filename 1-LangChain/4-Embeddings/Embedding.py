import os
from dotenv import dot_env
load_dotenv()

#OPENAI API KEY

OPENAI_API_KEY = "....."

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

from langchain_openai import OPENAIEmbeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
print(embeddings)

text="This is a tutorial on OPENAI embedding"
query_result = embeddings.embed_query(text)
query_result
len(query_result)  

##VECTOR EMBEDDING AND VECTOR STOREDB

from langchain_community.vectorstores import Chroma
db=Chroma.from_documents(final_documents,embeddings)
db
 
## RETRIEVE THE RESULTS FROM QUERY VECTORSTORE DB
query="It will be all the easier for us to conduct ourselves as belligerents"
retrieved_results=db.similarity_search(query)
print(retrieved_results)

## OLLAMA EMBEDDINGS

from langchain_community.embeddings import OllamaEmbeddings
embeddings = (
  OllamaEmbeddings(model="gemma3:1b")
)

embeddings
r1=embeddings.embed_documents(
  [
  "Alpha is first letter of Greek alphabet",
  "Beta is second letter of Greek alphabet",
]
)
len(r1[0])

embeddings.embed_query("What is second letter of Greek alphabet")

## OTHER EMBEDDING MODELS

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
text = "This is a test document."
query_result = embeddings.embed_query(text)
query_result

len(query_result)


#### EMBEDDINGS USING HUGGINGFACE

import os
from dotenv import load_dotenv
load_dotenv()

HF_TOKEN = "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"

os.environ['HF_TOKEN']=os.getenv("HF_TOKEN")

from langchain_huggingface import HuggingFaceEmbeddings
HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

text="this is a test document"
query_result=embeddings.embed_query(text)
query_result
len(query_result)