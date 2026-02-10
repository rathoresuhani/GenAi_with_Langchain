## TEXT LOADER
from langchain_community.document_loaders import TextLoader
loader = TextLoader('speech.txt')

text_documents = loader.load()
print(text_documents)
print(type(text_documents))

## READING A PDF FILE

from langchain_community.document_loaders import pyPDFLoader
loader = PyPDFLoader('attention.pdf')
docs = loader.load()
print(docs)

## WEB BASED LOADER

from langchain_community.document_loaders import WebBaseLoader
loader = WebBaseLoader(web_paths=(url),)
loader.load()

## ARXIV

from langchain_community.document_loaders import ArxivLoader
docs = ArxivLoader(query="74834.2",load_max_docs=2).load()
len(docs)

## WIKIPEDIA

from langchain_community.document_loaders import WikipediaLoader
docs = WikipediaLoader(query="Generative Ai",load_max_docs=2).load()
len(docs)
print(docs) 

## DATA SPLITTING

## HOW TO RECURSIVELY SPLIT TEXT BY CHARACTERS 

from lanchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
final_documents = text_splitter.split_documents(docs)
print(final_documents[0])
print(final_documents[1])

## TEXT LOADER
speech=""
with open("speech.txt") as f:
  speech=f.read()
speech


##CHARACTER TEXT SPLITTER

text_splitter=CharacterTextSplitter(chunk_size=100,chunk_overlap=20)
text=text_splitter.create_documents([speech])
print(text) ##  DOCUMENT TYPE

## HTML HEADER TEXT SPLITTER

from langchain_text_splitter import HTMLHeaderTextSplitter

htmlString="""

"""
headers_to_split_on=[
  ("h1","Header 1"),
  ("h2","Header 2"),
  ("h3","Header 3")
]

html_splitter=HTMLHeaderTexxtSplitter(headers_to_split_on=headers_to_split_on)

html_header_splits = html_splitter.split_text(html_string)

print(html_header_splits)

## SPLIT JSON DATA

import json
import requests
json_data = requests.get("url").json()
print(json_data)

from langchain_text_splitters import RecursiveJsonSplitter
json_splitter = RecursiveJsonSplitter(max_chunk_size=300)
json_chunks=json_splitter.split_json(json_data)
print(json_chunks) 

docs = json_splitter.create_documents(texts=[json_data])
for doc in docs[:3]:
  print(doc)

texts=json_splitter.split_text(json_data)
print(texts)