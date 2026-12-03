import re

from agent_answer import create_client, select_model
from retrival_pipeline import search_documents


def generate_query_variations(query: str, count: int = 3) -> list[str]:
    """Ask the local GPT4All LLM for alternative phrasings of the query."""
    client = create_client()
    response = client.chat.completions.create(
        model=select_model(client),
        messages=[
            {
                "role": "user",
                "content": (
                    f"Generate {count} different variations of this query that would help "
                    f"retrieve relevant documents.\n\nOriginal query: {query}\n\n"
                    f"Return exactly {count} alternative queries, one per line, with no "
                    "numbering or extra text."
                ),
            }
        ],
        temperature=0.2,
        max_tokens=200,
    )
    content = response.choices[0].message.content or ""
    lines = (re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", line).strip() for line in content.splitlines())
    return [line for line in lines if line][:count]


# ──────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ──────────────────────────────────────────────────────────────────

# Original query
original_query = "How does Tesla make money?"
print(f"Original Query: {original_query}\n")

# ──────────────────────────────────────────────────────────────────
# Step 1: Generate Multiple Query Variations
# ──────────────────────────────────────────────────────────────────

query_variations = generate_query_variations(original_query)

print("Generated Query Variations:")
for i, variation in enumerate(query_variations, 1):
    print(f"{i}. {variation}")

print("\n" + "="*60)

# ──────────────────────────────────────────────────────────────────
# Step 2: Search with Each Query Variation & Store Results
# ──────────────────────────────────────────────────────────────────

all_retrieval_results = []  # Store all results for RRF

for i, query in enumerate(query_variations, 1):
    print(f"\n=== RESULTS FOR QUERY {i}: {query} ===")
    
    docs = search_documents(query, k=5)
    all_retrieval_results.append(docs)  # Store for RRF calculation
    
    print(f"Retrieved {len(docs)} documents:\n")
    
    for j, doc in enumerate(docs, 1):
        print(f"Document {j}:")
        print(f"{doc.page_content[:150]}...\n")
    
    print("-" * 50)

print("\n" + "="*60)
print("Multi-Query Retrieval Complete!")


# all_retrieval_results = [
#     [Doc1, Doc2, Doc3, Doc4, Doc5],  ← Query 1 results
#     [Doc2, Doc1, Doc6, Doc7, Doc3],  ← Query 2 results  
#     [Doc8, Doc2, Doc9, Doc10, Doc11] ← Query 3 results
# ]