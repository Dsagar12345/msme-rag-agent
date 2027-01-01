# src/rag_engine/documents.py
"""What each source document is and how old it is.

Tax rules and schemes change, so the agent tells the model the date of every source it uses, and
the dashboard shows it to the reader. When you replace a document, update its entry here.
"""
DOCUMENTS = {
    "gst_concept_guide.pdf": {
        "title": "GST: concept and status",
        "publisher": "CBIC",
        "date": "January 2018",
        "note": "GST rates, registration limits and return forms have changed since then.",
    },
    "income_tax_small_business.pdf": {
        "title": "Income tax help for business owners, AY 2025-26",
        "publisher": "Income Tax Department",
        "date": "November 2025",
        "note": "Covers the 1961 Act. The Income-tax Act, 2025 replaced it from 1 April 2026.",
    },
    "mudra_scheme_guide.pdf": {
        "title": "MUDRA loan scheme: salient features",
        "publisher": "MUDRA",
        "date": "undated",
        "note": "Its ₹10 lakh limit for loans without collateral rose to ₹20 lakh on 1 April 2026.",
    },
    "rbi_msme_resolution.pdf": {
        "title": "Resolution Framework 2.0 for MSMEs",
        "publisher": "RBI",
        "date": "May 2021",
        "note": "Covid-era relief that closed to new requests on 30 September 2021.",
    },
    "rbi_priority_lending.pdf": {
        "title": "FAQs on lending to MSMEs",
        "publisher": "RBI",
        "date": "July 2025",
        "note": "Its ₹10 lakh limit for loans without collateral rose to ₹20 lakh on 1 April 2026.",
    },
    "udyam_registration_guide.pdf": {
        "title": "Udyam registration bulletin",
        "publisher": "Ministry of MSME",
        "date": "October 2020",
        "note": "Its size limits for micro, small and medium were replaced in March 2025.",
    },
}


def describe_source(metadata: dict) -> dict:
    """The title, publisher, date and note for one search result."""
    if metadata.get("data_type") == "figures":  # The business's own, from src/agent/figures.py
        return {"title": metadata["title"], "publisher": "this business", "date": metadata["period"], "note": ""}

    file_name = metadata.get("source_file", "Unknown document")
    return DOCUMENTS.get(file_name, {
        "title": file_name,
        "publisher": "Unknown publisher",
        "date": "undated",
        "note": "",
    })


def searchable_text(passage: dict) -> str:
    """
    What the searches look through: the passage, with its document's title in front. By itself, "7.
    Interest rate: as per the policy decision of the bank" doesn't say that it's about MUDRA loans.
    """
    return f"{describe_source(passage['metadata'])['title']}. {passage['text']}"
