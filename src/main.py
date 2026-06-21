from query import query_rag_pipeline


def main():
    print("=" * 50)
    print("  Document Q&A Bot (RAG + Gemini)")
    print("  Type 'exit' to quit")
    print("=" * 50)

    while True:
        question = input("\nAsk Question: ").strip()

        if not question:
            continue

        if question.lower() == "exit":
            print("Goodbye!")
            break

        try:
            result = query_rag_pipeline(question)

            print("\nAnswer:")
            print(result["answer"])

            if result["citations"]:
                print("\nSources:")
                for citation in result["citations"]:
                    print(f"  - {citation}")

        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()
