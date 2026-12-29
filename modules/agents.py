import pandas as pd
from config.llm_client import generate_text
from modules.rag_engine import PolicyRAGEngine


class RetailMultiAgentSystem:
    def __init__(self, orders_df: pd.DataFrame, reviews_df: pd.DataFrame, rag: PolicyRAGEngine):
        self.orders_df = orders_df
        self.reviews_df = reviews_df
        self.rag = rag

    def analyst_agent(self) -> str:
        prod_rev = (
            self.orders_df.groupby("_product_label")["net_revenue_pkr"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
            .round(0)
            .to_dict()
        )
        city_rev = (
            self.orders_df.groupby("_city_label")["net_revenue_pkr"]
            .sum()
            .sort_values(ascending=False)
            .round(0)
            .to_dict()
        )
        total_rev = self.orders_df["net_revenue_pkr"].sum()
        return f"Completed Revenue: PKR {total_rev:,.0f} | Top 5 Products: {prod_rev} | City Sales: {city_rev}"

    def classification_agent(self) -> str:
        label_col = "predicted_label" if "predicted_label" in self.reviews_df.columns else "predicted_category"
        if label_col not in self.reviews_df.columns:
            return "Reviews not yet classified."
        counts = self.reviews_df[label_col].value_counts().to_dict()
        return f"Review Category Counts: {counts}"

    def knowledge_agent(self, query: str, language: str = "English") -> dict:
        return self.rag.answer(query, language=language)

    def recommendation_agent(
        self,
        query: str,
        analyst_out: str,
        class_out: str,
        rag_out: str,
        language: str = "English",
    ) -> str:
        is_roman = language.strip().lower() == "roman urdu"
        system_inst = (
            "You MUST respond strictly in Roman Urdu (Urdu written in Latin script, e.g. 'kul revenue', 'kharab', 'rabta karein'). "
            "Do NOT write full English sentences except exact policy filenames like [Warranty_Policy.txt] and PKR figures."
            if is_roman
            else "Respond strictly in clear, concise executive English."
        )
        prompt = (
            f"User Query: {query}\n"
            f"Data Analyst Findings: {analyst_out}\n"
            f"Classification Findings: {class_out}\n"
            f"Policy RAG Findings: {rag_out}\n\n"
            "Combine all findings into prioritized business recommendations."
        )
        return generate_text(prompt, system_instruction=system_inst, temperature=0.25)

    def run(self, query: str, language: str = "English") -> dict:
        q_low = query.lower()
        need_analyst = any(
            w in q_low
            for w in ["revenue", "sales", "top", "city", "investigate", "summary", "recommend"]
        )
        need_class = any(
            w in q_low
            for w in ["defect", "complaint", "review", "classify", "investigate", "summary", "recommend"]
        )
        need_rag = any(
            w in q_low
            for w in ["policy", "refund", "return", "warranty", "replace", "deliver", "earbuds", "open", "recommend"]
        )
        if not (need_analyst or need_class or need_rag):
            need_analyst = need_class = need_rag = True

        analyst_out = self.analyst_agent() if need_analyst else "Delegation skipped by Manager."
        class_out = self.classification_agent() if need_class else "Delegation skipped by Manager."
        rag_res = (
            self.knowledge_agent(query, language=language)
            if need_rag
            else {"answer": "Delegation skipped by Manager.", "citations": []}
        )
        rec_out = self.recommendation_agent(
            query, analyst_out, class_out, rag_res["answer"], language=language
        )

        return {
            "route": [
                "Manager Agent",
                "Data Analyst Agent",
                "Classification Agent",
                "Knowledge Agent",
                "Recommendation Agent",
            ],
            "analyst": analyst_out,
            "classification": class_out,
            "rag": rag_res,
            "recommendation": rec_out,
        }
