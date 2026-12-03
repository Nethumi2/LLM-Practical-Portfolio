import chromadb
from collections import Counter

c = chromadb.PersistentClient(path="chroma_db")
col = c.get_collection("university_knowledge")

print("Total chunks:", col.count())

all_meta = col.get(include=["metadatas"])["metadatas"]
print("\nChunks per source file:")
for name, n in Counter(m.get("source") for m in all_meta).items():
    print("  ", name, "->", n)

for phrase in ["Computational Theory", "CS303.3"]:
    r = col.get(where_document={"$contains": phrase})
    print(f"\n'{phrase}' found in {len(r['ids'])} chunk(s)")
    for m in r["metadatas"]:
        print("  ", m.get("source"), "page", m.get("page"))