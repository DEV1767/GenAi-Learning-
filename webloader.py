from langchain_community.document_loaders import WebBaseLoader

url="https://www.flipkart.com/redmi-watch-move-1-85-premium-amoled-14-day-battery-best-accuracy-dual-core-processor-smartwatch/p/itm8499989bfaa8b?pid=SMWHB4YTMWX3NR99&lid=LSTSMWHB4YTMWX3NR99R7L9Q1&marketplace=FLIPKART"

loader=WebBaseLoader(url)

doc=loader.load()

print(doc)