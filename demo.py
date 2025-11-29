from langchain_community.document_loaders import UnstructuredEPubLoader

# Hardcoded path to your EPUB file
epub_path = "/Users/charlesogbogu/Downloads/Alices Adventures in Wonderland.epub"

def main():
    try:
        loader = UnstructuredEPubLoader(epub_path, mode="elements")
        documents = loader.load()
        for i, doc in enumerate(documents):
            print(f"\n--- Document {i + 1} ---")
            print(doc.page_content[:100])  # limit to first 1000 chars
            print(f"Metadata: {doc.metadata}")
    except Exception as e:
        print("Error loading EPUB with UnstructuredLoader:", e)

if __name__ == "__main__":
    main()
