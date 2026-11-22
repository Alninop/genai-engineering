from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Bull and Bear Markets

Investors use animal metaphors to describe market moods. A bull market is a prolonged period of rising prices, typically marked by optimism and economic growth. A bear market, commonly defined as a decline of twenty percent or more from recent highs, reflects pessimism and often coincides with economic slowdowns. Understanding that markets move in cycles helps investors avoid emotional decisions during extreme swings.

Ways to Invest

Individuals can invest in several ways. Buying individual stocks offers the potential for high returns but carries concentrated risk. Mutual funds and exchange-traded funds (ETFs) pool money from many investors to hold diversified baskets of securities, spreading risk across dozens or hundreds of companies. Index funds, which simply mirror a benchmark, have become especially popular thanks to their low costs and consistent long-term performance.
Many people also invest through systematic investment plans, contributing a fixed amount each month regardless of market conditions. This approach, known as rupee-cost or dollar-cost averaging, reduces the risk of investing a large sum at a market peak.
"""


splitter = RecursiveCharacterTextSplitter(

    chunk_size= 150,
    chunk_overlap= 20
)

chunks = splitter.split_text(text)

print("Number of chunks: ", len(chunks))


for index, chunk in enumerate(chunks, start=1):
    print(f"\n --- Chunk {index} ---")
    print(chunk)
