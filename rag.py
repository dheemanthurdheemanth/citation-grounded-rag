from pypdf import PdfReader 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

documents = []
vectorizer = TfidfVectorizer()
vectors = None

def process_pdf(file):
    global documents, vectors

    reader = PdfReader(file)
    documents = []

    for page_no, page in enumerate(reader.pages):
        text = page.extract_text()

        if text:
            chunks = text.split(". ")

            for chunk in chunks:
                if chunk.strip():
                    documents.append({
                        "text": chunk,
                        "page": page_no + 1
                    })

    if documents:
        vectors = vectorizer.fit_transform(
            [d["text"] for d in documents]
        )

    return len(documents)


def search(question):
    if not documents or vectors is None:
        return []

    query = vectorizer.transform([question])
    scores = cosine_similarity(query, vectors)[0]

    best = scores.argsort()[::-1][:3]

    results = []

    for i in best:
        if scores[i] > 0:
            results.append(documents[i])

    return results