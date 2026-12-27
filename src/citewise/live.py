"""Live search, used when local evidence is weak or the question asks for recent work. Results are
cited as [W] and labelled as not reviewed. PubMed needs no key (set NCBI_API_KEY for higher limits).

To add a provider, write a function ``(question, llm, top_k) -> list[tuple[Unit, float]]`` and add it
to ``PROVIDERS``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from urllib import parse, request
from xml.etree import ElementTree

import numpy as np

from citewise.index import terms
from citewise.ingest import Unit, unit_id
from citewise.llm import LLM

PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
FILLER = {
    "latest",
    "recent",
    "newest",
    "research",
    "study",
    "studies",
    "paper",
    "papers",
    "evidence",
    "say",
    "says",
    "show",
    "current",
    "new",
    "find",
}


def pubmed(question: str, llm: LLM, top_k: int = 2, timeout: int = 12) -> list[tuple[Unit, float]]:
    common = {
        "db": "pubmed",
        "tool": "citewise",
        **({"api_key": os.environ["NCBI_API_KEY"]} if os.environ.get("NCBI_API_KEY") else {}),
    }
    words = [w for w in dict.fromkeys(terms(question)) if w not in FILLER]
    try:
        ids: list[str] = []
        for size in (len(words), 3, 2):  # PubMed ANDs every word: retry broader
            if ids or not words[:size]:
                continue
            query = {
                **common,
                "term": " ".join(words[:size]),
                "retmax": 15,
                "sort": "relevance",
                "retmode": "json",
                "datetype": "pdat",
                "reldate": 3650,
            }
            with request.urlopen(f"{PUBMED}/esearch.fcgi?{parse.urlencode(query)}", timeout=timeout) as response:
                ids = json.loads(response.read())["esearchresult"]["idlist"]
        if not ids:
            return []
        with request.urlopen(
            f"{PUBMED}/efetch.fcgi?{parse.urlencode({**common, 'id': ','.join(ids), 'retmode': 'xml'})}",
            timeout=timeout,
        ) as response:
            root = ElementTree.fromstring(response.read())
    except Exception:  # noqa: BLE001 - live search is a best-effort extra; never break an answer over it
        return []
    papers = []
    for article in root.iter("PubmedArticle"):
        pmid = article.findtext(".//PMID") or ""
        node = article.find(".//ArticleTitle")
        title = "".join(node.itertext()).rstrip(".") if node is not None else ""
        abstract = " ".join("".join(n.itertext()) for n in article.iter("AbstractText")).strip()
        if pmid and title and len(abstract) > 200:
            journal = article.findtext(".//Journal/ISOAbbreviation") or article.findtext(".//Journal/Title") or ""
            year = article.findtext(".//PubDate/Year") or (article.findtext(".//PubDate/MedlineDate") or "")[:4]
            papers.append((pmid, f"{title} ({journal}, {year})", abstract, year))
    if not papers:
        return []
    try:
        vectors = llm.embed([question] + [f"{t}. {a}" for _, t, a, _ in papers])
    except Exception:  # noqa: BLE001
        return []
    scores = vectors[1:] @ vectors[0]
    out = []
    for i in np.argsort(-scores)[:top_k]:
        pmid, title, abstract, year = papers[int(i)]
        unit = Unit(
            id=unit_id("pubmed", pmid),
            collection="live",
            source="",
            title=title,
            text=f"{title}. {abstract}",
            section="PubMed abstract",
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            published=f"{year}-01-01" if year.isdigit() else "",
        )
        out.append((unit, float(scores[int(i)])))
    return out


PROVIDERS: dict[str, Callable[..., list[tuple[Unit, float]]]] = {"pubmed": pubmed}
