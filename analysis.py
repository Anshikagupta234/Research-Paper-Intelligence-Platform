"""RAG chains: QA, methodology comparison, gap analysis, literature review."""
from langchain_anthropic import ChatAnthropic
# from langchain_openai import ChatOpenAI   # alternative LLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import config
from retrieval import HybridRetriever
import os

# def get_llm():
#     return ChatAnthropic(model=config.LLM_MODEL, temperature=0.2, max_tokens=4096)
# def get_llm():
#     return ChatAnthropic(model=config.LLM_MODEL, max_tokens=4096)

def get_llm():
    p = config.LLM_PROVIDER
    if p == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=config.LLM_MODEL,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.2,
        )
    if p == "groq":  # pip install langchain-groq ; needs GROQ_API_KEY
        from langchain_groq import ChatGroq
        return ChatGroq(model=config.LLM_MODEL, temperature=0.2)
    if p == "ollama":  # pip install langchain-ollama ; needs Ollama installed locally
        from langchain_ollama import ChatOllama
        return ChatOllama(model=config.LLM_MODEL, temperature=0.2)
    return ChatAnthropic(
        model=config.LLM_MODEL,
        api_key=config.ANTHROPIC_API_KEY,
        max_tokens=4096,
    )

CITE_RULE = (
    "CITATION RULES: Every factual claim must end with a citation in EXACTLY the "
    "format [Paper Label, p.N] copied from the context headers. Use ONLY the provided "
    "context. If the context lacks the answer, say so explicitly. Never invent pages."
)


def label(meta) -> str:
    return meta["title"][:60].strip()


def format_context(docs) -> str:
    return "\n\n".join(
        f"[{label(d.metadata)}, p.{d.metadata['page']}]\n{d.page_content}" for d in docs
    )


def dedupe(docs):
    seen, out = set(), []
    for d in docs:
        if d.metadata["chunk_id"] not in seen:
            seen.add(d.metadata["chunk_id"])
            out.append(d)
    return out


def sources_table(docs):
    return [{"paper": label(d.metadata), "page": d.metadata["page"],
             "snippet": d.page_content[:300].replace("\n", " ") + "..."} for d in docs]


class Analyzer:
    def __init__(self, retriever: HybridRetriever):
        self.r = retriever
        self.llm = get_llm()
        self.parse = StrOutputParser()

    def _run(self, system: str, human: str, **kw) -> str:
        prompt = ChatPromptTemplate.from_messages([("system", system + "\n\n" + CITE_RULE),
                                                   ("human", human)])
        return (prompt | self.llm | self.parse).invoke(kw)

    def _gather(self, queries, paper_ids, per_paper=True, top_n=5):
        docs = []
        for pid in (paper_ids if per_paper else [None]):
            for q in queries:
                docs += self.r.search(q, [pid] if pid else paper_ids, top_n=top_n)
        return dedupe(docs)

    # 1. Question answering
    def ask(self, question, paper_ids=None):
        docs = self.r.search(question, paper_ids, top_n=6)
        ans = self._run("You are a careful research assistant answering questions about academic papers.",
                        "Context:\n{context}\n\nQuestion: {q}", context=format_context(docs), q=question)
        return ans, sources_table(docs)

    # 2. Compare methodologies & results
    def compare(self, paper_ids):
        docs = self._gather(
            ["research methodology approach model architecture",
             "dataset experimental setup baselines evaluation metrics",
             "results performance accuracy comparison findings"], paper_ids)
        ans = self._run(
            "You are a research analyst comparing academic papers.",
            "Context:\n{context}\n\nProduce:\n"
            "1. A markdown comparison table (rows = papers; columns = Research Question, Method, "
            "Data/Setup, Metrics, Key Results). Put citations in cells.\n"
            "2. A 'Methodological Differences' section.\n"
            "3. A 'Results Comparison' section noting where results are NOT directly comparable "
            "(different datasets/metrics).\n4. A short verdict.",
            context=format_context(docs))
        return ans, sources_table(docs)

    # 3. Research gaps & limitations
    def gaps(self, paper_ids):
        docs = self._gather(
            ["limitations of our approach", "future work open problems",
             "threats to validity assumptions weaknesses", "failure cases negative results"], paper_ids, top_n=4)
        ans = self._run(
            "You are a critical peer reviewer identifying research gaps.",
            "Context:\n{context}\n\nProduce:\n"
            "## Stated limitations (per paper, cited)\n"
            "## Unstated/inferred weaknesses (clearly label as inference; cite the evidence)\n"
            "## Cross-paper research gaps (what none of the papers address)\n"
            "## Promising future directions (ranked)",
            context=format_context(docs))
        return ans, sources_table(docs)

    # 4. Literature review
    def literature_review(self, paper_ids, topic=""):
        topic = topic or "the shared research topic of these papers"
        docs = self._gather(
            [f"{topic} background motivation problem", "proposed method contributions",
             "experimental results findings", "limitations future work"], paper_ids, top_n=4)
        ans = self._run(
            "You are an academic writer producing a literature review.",
            "Topic: {topic}\n\nContext:\n{context}\n\nWrite a literature review (~800-1200 words) with:\n"
            "Introduction; Thematic synthesis (group papers by theme, don't summarize one-by-one); "
            "Methodological trends; Critical discussion & gaps; Conclusion; and a 'References' list "
            "of the papers used. Use citations [Paper Label, p.N] throughout.",
            context=format_context(docs), topic=topic)
        return ans, sources_table(docs)
