#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

try:
    from curl_cffi import requests as curl_requests
except ImportError:  # pragma: no cover - optional runtime dependency
    curl_requests = None


QUERIES = [
    "bubble column OpenFOAM Euler Euler",
    "bubble column CFD gas holdup validation",
    "bubble column turbulent dispersion Euler Euler",
    "bubble column interfacial force validation",
    "bubble column mass transfer CFD",
    "bubble column reduced order model gas holdup",
    "bubble column closure calibration CFD",
    "bubble column oxygen transfer reactor CFD",
]

KEYWORDS = (
    "bubble",
    "column",
    "gas holdup",
    "multiphase",
    "euler",
    "openfoam",
    "mass transfer",
    "dispersion",
    "reactor",
)

PREFERRED_DOMAINS = (
    "mdpi.com",
    "pubs.acs.org",
    "aip.org",
    "frontiersin.org",
    "nature.com",
    "springer.com",
    "onlinelibrary.wiley.com",
)

MANUAL_PAPERS = [
    {
        "doi": "10.3390/app13169250",
        "title": "Current Limitations for Predicting Liquid Dispersion in Bubble Column Reactors Using Computational Fluid Dynamics",
        "year": 2023,
        "journal": "Applied Sciences",
        "url": "https://www.mdpi.com/2076-3417/13/16/9250",
        "pdf_url": "https://www.mdpi.com/2076-3417/13/16/9250/pdf",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "relevance_score": 5,
        "feasibility": "high",
        "topic_tags": ["bubble", "column", "reactor", "dispersion", "cfd"],
    },
    {
        "doi": "10.3390/pr11072107",
        "title": "New Methodology for Benchmarking Hydrodynamics in Bubble Column CFD Simulations",
        "year": 2023,
        "journal": "Processes",
        "url": "https://www.mdpi.com/2227-9717/11/7/2107",
        "pdf_url": "https://www.mdpi.com/2227-9717/11/7/2107/pdf",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "relevance_score": 6,
        "feasibility": "high",
        "topic_tags": ["bubble", "column", "hydrodynamics", "cfd", "benchmark"],
    },
    {
        "doi": "10.3390/fluids8060163",
        "title": "Prediction of Small Bubble Holdups in Three-Phase Bubble Columns Using Population Balance Equations with Reduced Grid Sizes",
        "year": 2023,
        "journal": "Fluids",
        "url": "https://www.mdpi.com/2311-5521/8/6/163",
        "pdf_url": "https://www.mdpi.com/2311-5521/8/6/163/pdf",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "relevance_score": 6,
        "feasibility": "medium",
        "topic_tags": ["bubble", "column", "gas holdup", "population balance", "cfd"],
    },
    {
        "doi": "10.3390/fluids9060126",
        "title": "Statistical Analysis of Bubble Column Reactor Hydrodynamics",
        "year": 2024,
        "journal": "Fluids",
        "url": "https://www.mdpi.com/2311-5521/9/6/126",
        "pdf_url": "https://www.mdpi.com/2311-5521/9/6/126/pdf",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "relevance_score": 6,
        "feasibility": "high",
        "topic_tags": ["bubble", "column", "hydrodynamics", "reactor", "cfd"],
    },
    {
        "doi": "10.3390/chemengineering9060144",
        "title": "Numerical Investigation into Effects of Gas Sparger and Horizontal Baffles on Hydrodynamics of Flat Bubble Column",
        "year": 2025,
        "journal": "ChemEngineering",
        "url": "https://www.mdpi.com/2305-7084/9/6/144",
        "pdf_url": "https://www.mdpi.com/2305-7084/9/6/144/pdf",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "relevance_score": 6,
        "feasibility": "high",
        "topic_tags": ["bubble", "column", "hydrodynamics", "cfd", "sparger"],
    },
    {
        "doi": "10.3390/fluids8120314",
        "title": "Identification of Local Isotropic Turbulence Conditions in Various Bubble Columns Based on Several Reliable Parameters",
        "year": 2023,
        "journal": "Fluids",
        "url": "https://www.mdpi.com/2311-5521/8/12/314",
        "pdf_url": "https://www.mdpi.com/2311-5521/8/12/314/pdf",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "relevance_score": 5,
        "feasibility": "high",
        "topic_tags": ["bubble", "column", "turbulence", "hydrodynamics", "benchmark"],
    },
    {
        "doi": "10.3390/fluids9070163",
        "title": "Air Flow Monitoring in a Bubble Column Using Ultrasonic Spectrometry",
        "year": 2024,
        "journal": "Fluids",
        "url": "https://www.mdpi.com/2311-5521/9/7/163",
        "pdf_url": "https://www.mdpi.com/2311-5521/9/7/163/pdf",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "relevance_score": 4,
        "feasibility": "medium",
        "topic_tags": ["bubble", "column", "monitoring", "hydrodynamics"],
    },
    {
        "doi": "10.3390/fluids10100269",
        "title": "Influence of Bubble Shape on Mass Transfer in Multiphase Media: CFD Analysis of Concentration Gradients",
        "year": 2025,
        "journal": "Fluids",
        "url": "https://www.mdpi.com/2311-5521/10/10/269",
        "pdf_url": "https://www.mdpi.com/2311-5521/10/10/269/pdf",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "relevance_score": 6,
        "feasibility": "high",
        "topic_tags": ["bubble", "shape", "mass transfer", "cfd", "sherwood"],
    },
    {
        "doi": "10.1016/j.cherd.2024.04.026",
        "title": "Revisiting RANS Turbulence Modelling for Bubble-Induced Turbulence: Effects of Surfactants",
        "year": 2024,
        "journal": "Chemical Engineering Research and Design",
        "url": "https://doi.org/10.1016/j.cherd.2024.04.026",
        "pdf_url": "",
        "license": "http://creativecommons.org/licenses/by/4.0/",
        "relevance_score": 6,
        "feasibility": "high",
        "topic_tags": ["bubble", "surfactant", "turbulence", "dispersion", "cfd"],
    },
    {
        "doi": "10.1016/j.ijmultiphaseflow.2025.105173",
        "title": "Drag and Interfacial Vorticity of Spherical Bubble Contaminated with Soluble Surfactant",
        "year": 2025,
        "journal": "International Journal of Multiphase Flow",
        "url": "https://doi.org/10.1016/j.ijmultiphaseflow.2025.105173",
        "pdf_url": "",
        "license": "http://creativecommons.org/licenses/by-nc/4.0/",
        "relevance_score": 6,
        "feasibility": "high",
        "topic_tags": ["bubble", "surfactant", "drag", "multiphase", "cfd"],
    },
    {
        "doi": "10.1016/j.cej.2025.163301",
        "title": "Integrated Numerical Simulation of Reactive Bubble Columns: A Coupled Approach with openFOAM and PhreeqC",
        "year": 2025,
        "journal": "Chemical Engineering Journal",
        "url": "https://doi.org/10.1016/j.cej.2025.163301",
        "pdf_url": "",
        "license": "http://creativecommons.org/licenses/by/4.0/",
        "relevance_score": 5,
        "feasibility": "medium",
        "topic_tags": ["bubble", "reactor", "mass transfer", "openfoam", "cfd"],
    },
]


@dataclass
class Paper:
    doi: str
    title: str
    year: int | None
    journal: str
    url: str
    pdf_url: str
    license: str
    relevance_score: int
    feasibility: str
    topic_tags: list[str]


def score_item(title: str, journal: str) -> int:
    haystack = f"{title} {journal}".lower()
    return sum(1 for word in KEYWORDS if word in haystack)


def normalize_pdf_url(url: str) -> str:
    if "doi/abs/" in url:
        return url.replace("/doi/abs/", "/doi/pdf/")
    if "article-lookup/doi/" in url:
        return url.replace("article-lookup/doi/", "article-pdf/doi/")
    return url


def choose_pdf_url(item: dict[str, Any]) -> str:
    links = item.get("link") or []
    candidates: list[str] = []
    for link in links:
        url = link.get("URL", "")
        content_type = (link.get("content-type") or "").lower()
        if "pdf" in content_type or any(domain in url for domain in PREFERRED_DOMAINS):
            candidates.append(normalize_pdf_url(url))
    if candidates:
        return candidates[0]
    return ""


def extract_year(item: dict[str, Any]) -> int | None:
    for key in ("published-online", "published-print"):
        parts = item.get(key, {}).get("date-parts")
        if parts and parts[0]:
            return parts[0][0]
    return None


def fetch_candidates() -> list[Paper]:
    seen: dict[str, Paper] = {}
    session = requests.Session()
    session.headers.update({"User-Agent": "bubble-column-reactor/1.0"})
    for query in QUERIES:
        params = {
            "query": query,
            "filter": "from-pub-date:2023-01-01,until-pub-date:2026-12-31",
            "rows": 25,
            "select": "DOI,title,container-title,URL,link,license,published-online,published-print,type",
        }
        response = session.get("https://api.crossref.org/works", params=params, timeout=60)
        response.raise_for_status()
        for item in response.json()["message"]["items"]:
            if item.get("type") != "journal-article":
                continue
            doi = item.get("DOI")
            title = (item.get("title") or [""])[0].strip()
            journal = "; ".join(item.get("container-title") or [])
            if not doi or not title:
                continue
            score = score_item(title, journal)
            pdf_url = choose_pdf_url(item)
            if score < 2 or not pdf_url:
                continue
            license_list = item.get("license") or []
            license_url = license_list[0]["URL"] if license_list else "not-reported"
            topic_tags = [word for word in KEYWORDS if word in f"{title} {journal}".lower()]
            feasibility = "high" if score >= 4 else "medium"
            existing = seen.get(doi)
            if existing and existing.relevance_score >= score:
                continue
            seen[doi] = Paper(
                doi=doi,
                title=title,
                year=extract_year(item),
                journal=journal,
                url=item.get("URL", ""),
                pdf_url=pdf_url,
                license=license_url,
                relevance_score=score,
                feasibility=feasibility,
                topic_tags=topic_tags,
            )
    for item in MANUAL_PAPERS:
        seen[item["doi"]] = Paper(
            doi=item["doi"],
            title=item["title"],
            year=item["year"],
            journal=item["journal"],
            url=item["url"],
            pdf_url=item["pdf_url"],
            license=item["license"],
            relevance_score=item["relevance_score"],
            feasibility=item["feasibility"],
            topic_tags=item["topic_tags"],
        )
    papers = sorted(seen.values(), key=lambda p: (-p.relevance_score, p.year or 0, p.title))
    return papers[:24]


def sanitize_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return text[:100] or "paper"


def fetch_pdf_bytes(session: requests.Session, url: str) -> tuple[bytes | None, str]:
    try:
        response = session.get(url, timeout=90)
        if response.ok and response.content.startswith(b"%PDF"):
            return response.content, "downloaded"
        status = f"non_pdf_status_{response.status_code}"
    except requests.RequestException as exc:
        status = f"failed_{type(exc).__name__}"

    if curl_requests is None:
        return None, status

    try:
        response = curl_requests.get(url, impersonate="chrome124", timeout=90)
        content = response.content or b""
        if response.status_code == 200 and content.startswith(b"%PDF"):
            return content, "downloaded"
        return None, f"non_pdf_status_{response.status_code}"
    except Exception as exc:  # pragma: no cover - network fallback
        return None, f"failed_{type(exc).__name__}"


def download_papers(papers: list[Paper], target_dir: Path) -> list[dict[str, Any]]:
    session = requests.Session()
    session.headers.update({"User-Agent": "bubble-column-reactor/1.0"})
    rows: list[dict[str, Any]] = []
    target_dir.mkdir(parents=True, exist_ok=True)
    for paper in papers:
        filename = f"{paper.year or 'unknown'}_{sanitize_name(paper.title)}.pdf"
        pdf_path = target_dir / filename
        download_status = "existing" if pdf_path.exists() else "skipped"
        if not pdf_path.exists():
            content, download_status = fetch_pdf_bytes(session, paper.pdf_url)
            if content:
                pdf_path.write_bytes(content)

        bibtex = subprocess.run(
            [sys.executable, "-c", (
                "import requests,sys;"
                "u='https://api.crossref.org/works/' + sys.argv[1] + '/transform/application/x-bibtex';"
                "r=requests.get(u,timeout=30);"
                "print(r.text if r.ok else '')"
            ), paper.doi],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

        rows.append(
            {
                "title": paper.title,
                "authors": "",
                "year": paper.year or "",
                "journal_source": paper.journal,
                "doi": paper.doi,
                "license": paper.license,
                "url": paper.url,
                "pdf_url": paper.pdf_url,
                "local_pdf_path": str(pdf_path if pdf_path.exists() else ""),
                "topic_tags": ";".join(paper.topic_tags),
                "benchmark_data_availability": "unknown",
                "models_closures_discussed": "",
                "relevance_score": paper.relevance_score,
                "implementation_feasibility": paper.feasibility,
                "cited_in_report": "no",
                "download_status": download_status,
                "bibtex": bibtex,
            }
        )
    return rows


def write_outputs(rows: list[dict[str, Any]], project_root: Path) -> None:
    metadata_dir = project_root / "literature" / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metadata_dir / "literature_catalog.csv"
    json_path = metadata_dir / "literature_catalog.json"
    review_path = project_root / "literature" / "review_matrix.csv"
    bib_path = project_root / "literature" / "bib" / "references.bib"

    fieldnames = [
        "title",
        "authors",
        "year",
        "journal_source",
        "doi",
        "license",
        "url",
        "pdf_url",
        "local_pdf_path",
        "topic_tags",
        "benchmark_data_availability",
        "models_closures_discussed",
        "relevance_score",
        "implementation_feasibility",
        "cited_in_report",
        "download_status",
        "bibtex",
    ]

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with review_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "title",
                "year",
                "journal_source",
                "doi",
                "topic_tags",
                "relevance_score",
                "implementation_feasibility",
                "benchmark_data_availability",
                "cited_in_report",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["title"],
                    row["year"],
                    row["journal_source"],
                    row["doi"],
                    row["topic_tags"],
                    row["relevance_score"],
                    row["implementation_feasibility"],
                    row["benchmark_data_availability"],
                    row["cited_in_report"],
                ]
            )

    bib_entries = [row["bibtex"] for row in rows if row["bibtex"]]
    bib_path.write_text("\n\n".join(bib_entries) + ("\n" if bib_entries else ""))
    json_path.write_text(json.dumps(rows, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()

    project_root = Path(args.project_root)
    papers = fetch_candidates()
    rows = download_papers(papers, project_root / "literature" / "papers")
    write_outputs(rows, project_root)
    print(json.dumps({"papers_considered": len(papers), "records_written": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
