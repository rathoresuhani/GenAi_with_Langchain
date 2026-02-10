from langchain_community.document_loaders import TextLoader

from langchain_community.vectorstores import FAISS

from langchain_community.embeddings import OllamaEmbeddings

from langchain_text_splitters import CharacterTextSplitter

loader=TextLoader("speech.txt")
documents=loader.load()
text_splitter=CharacterTextSplitter(chunk_size=200,chunk_overlap=30)
docs=text_splitter.split_documents(documents)

embeddings = OllamaEmbeddings()
db=FAISS.from_documents(docs.embeddings)
db

 ### QUERY

query=".."
docs=db.similarity_search(query)
docs[0].page_content

### RETRIEVER

retriever = db.ad_retriever()
docs = retriever.invoke(query)
docs[0].page_content

### SIMILARITY SEARCH

docs_and_score=db.similarity_search_score(query)
docs_and_score

embeddings_vector=embeddings.embed_query(query)
embeddings_vector

docs_score=db.similarity_search_by_vector(embedding_vector)
docs_score

### SAVING AND LOADING

db.save_local("faiss_index")

new_db = FAISS.load_local("faiss_index",embeddings,allow_dangerous_deserialization=True)
docs=new_db.similarity_search(query)