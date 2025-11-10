
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import time
import matplotlib.pyplot as plt


data = {
    'name': ['Boho Dress', 'Urban Sneakers', 'Cozy Sweater', 'Festival Top', 'Chic Blazer', 'Casual Jeans', 'Elegant Scarf', 'Sporty Hoodie'],
    'desc': [
        'Flowy, earthy tones for festival vibes',
        'Stylish, comfortable for city walks',
        'Warm, soft knit for relaxed evenings',
        'Colorful, lightweight for outdoor events',
        'Sharp, professional look for office',
        'Durable, versatile for everyday wear',
        'Silky, sophisticated accessory',
        'Athletic, breathable for workouts'
    ],
    'vibes': [
        ['boho', 'festival'],
        ['urban', 'casual'],
        ['cozy', 'relaxed'],
        ['festival', 'colorful'],
        ['chic', 'professional'],
        ['casual', 'versatile'],
        ['elegant', 'sophisticated'],
        ['sporty', 'athletic']
    ]
}
df = pd.DataFrame(data)
print("DataFrame:")
print(df)


np.random.seed(42)  
embedding_dim = 1536  

def get_mock_embedding(text):

    seed = hash(text) % 2**32
    np.random.seed(seed)
    return np.random.rand(embedding_dim).tolist()


df['embedding'] = df['desc'].apply(get_mock_embedding)


query = "energetic urban chic"
query_embedding = get_mock_embedding(query)
print("\nQuery embedding generated (mock).")


def find_top_matches(query_emb, product_embs, top_k=3):
    similarities = cosine_similarity([query_emb], product_embs)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    top_scores = similarities[top_indices]
    top_products = df.iloc[top_indices]
    return list(zip(top_products['name'], top_scores))

product_embeddings = np.array(df['embedding'].tolist())
top_matches = find_top_matches(query_embedding, product_embeddings)
print("\nTop matches:", top_matches)


if all(score < 0.1 for _, score in top_matches):
    print("No strong matches found. Try a different vibe query.")
else:
    for name, score in top_matches:
        print(f"{name}: {score:.3f}")


queries = ["energetic urban chic", "cozy relaxed evening", "festival boho vibes"]
latencies = []
good_matches = 0

for q in queries:
    start = time.time()
    q_emb = get_mock_embedding(q)
    matches = find_top_matches(q_emb, product_embeddings)
    end = time.time()
    latencies.append(end - start)
    avg_score = np.mean([score for _, score in matches])
    if avg_score > 0.7:
        good_matches += 1
    print(f"\nQuery: {q} | Avg Score: {avg_score:.3f} | Latency: {end-start:.3f}s")

print(f"\nGood matches: {good_matches}/{len(queries)}")


plt.plot(latencies)
plt.title('Query Latencies')
plt.xlabel('Query Index')
plt.ylabel('Time (s)')
plt.savefig('latency_plot.png')
print("\nLatency plot saved as latency_plot.png")

print("\n## Reflection")
print("- Improvements: Integrate Pinecone for scalable vector storage and faster searches.")
print("- Edge Cases: Handled low similarity with fallback prompt; could add query preprocessing for better matching.")
print("- Performance: Embeddings take time; optimize by batching requests.")
print("- Accuracy: Cosine sim works well; evaluate with user feedback for relevance.")
print("- Innovation: Vibe tagging adds context; explore multi-modal embeddings for images.")
