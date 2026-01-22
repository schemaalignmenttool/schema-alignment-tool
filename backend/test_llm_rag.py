import pandas as pd

from .llm_pipeline import SimpleDatasetRAG


def test_ingest_text_prefixes_label_in_document():
    rag = SimpleDatasetRAG(chunk_size=1024)

    docs = rag.ingest_text(
        "Source dataset description for flights.csv",
        "  This dataset enumerates flights between airports.  ",
    )

    assert docs
    assert docs[0].text.startswith(
        "Source dataset description for flights.csv"
    )


def test_retrieve_includes_uploaded_supplemental_context():
    rag = SimpleDatasetRAG(chunk_size=2048)

    rag.ingest("customers.csv", pd.DataFrame({"customer_id": [1], "name": ["Alice"]}))
    rag.ingest("orders.csv", pd.DataFrame({"order_id": [1001], "amount": [25.0]}))

    rag.ingest_text(
        "Source dataset description for customers.csv",
        "Customers dataset providing identifiers and display names.",
    )

    docs = rag.retrieve(
        (
            "schema alignment and data integration between uploaded source and target datasets "
            "with supplemental description semantic model context metadata"
        ),
        top_k=6,
    )

    assert docs
    assert any(
        doc.dataset_name.startswith("Source dataset description") for doc in docs
    )
