from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader

  
loader=TextLoader("text.txt",encoding='utf-8')

doc=loader.load()

splitter=CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
    separator=''
)

result=splitter.split_documents(doc)


print(result)