# src/rag_engine/query_classifier.py
import re


class QueryClassifier:
    """
    Labels a question by its keywords as tax, regulatory, scheme or financial, or as general if
    nothing matches or two labels tie.

    The label doesn't limit the search, which always covers every document. What it decides is
    whether the question is about the business's own figures ("financial"). If so, the agent puts
    its latest GST returns first.
    """

    def __init__(self):
        self.keyword_map = {
            "tax": [
                "gst", "income tax", "tds", "advance tax", "itr", "section 44",
                "tax return", "cgst", "sgst", "igst", "input tax credit", "itc",
                "filing", "gstr", "tax rate", "deduction", "exemption", "cess"
            ],
            "regulatory": [
                "loan", "rbi", "npa", "restructure", "bank", "credit", "repay",
                "emi", "interest rate", "working capital", "overdraft", "default",
                "moratorium", "stress", "resolution", "priority sector"
            ],
            "scheme": [
                "mudra", "udyam", "scheme", "subsidy", "register", "registration",
                "certificate", "government scheme", "startup", "shishu", "kishore",
                "tarun", "pmmy", "msme scheme", "benefit", "eligibility"
            ],
            "financial": [
                "my gst", "my revenue", "my business", "my filing", "my bank",
                "my balance", "my expense", "my profit", "how much did i",
                "what did i pay", "my turnover", "last month", "this quarter", "my sales",
                # The same in Hindi, in English letters and in Hindi script
                "meri sale", "meri bikri", "meri kamai", "mera kharcha", "mera munafa",
                "mera turnover", "maine kitna", "pichle mahine",
                "मेरी बिक्री", "मेरी कमाई", "मेरा खर्च", "मेरा मुनाफा", "मेरा टर्नओवर",
                "मैंने कितना", "पिछले महीने"
            ]
        }

    def classify(self, query: str) -> str:
        query_lower = query.lower()
        scores = {
            # Only at the start of a word, so that "cess" (a tax) isn't found in "process"
            category: sum(bool(re.search(rf"\b{re.escape(keyword)}", query_lower)) for keyword in keywords)
            for category, keywords in self.keyword_map.items()
        }
        best_score = max(scores.values())
        top = [category for category, score in scores.items() if score == best_score]
        return top[0] if best_score > 0 and len(top) == 1 else "general"


if __name__ == "__main__":
    classifier = QueryClassifier()
    for question in ("How do I file my GSTR-3B return?",
                     "What is the RBI rule for MSME loan restructuring?",
                     "How to register under Udyam portal?",
                     "What was my revenue last month?",
                     "Can I get a MUDRA loan if I have pending GST dues?"):
        print(f"{classifier.classify(question):10} {question}")
