#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PAPERS_DIR = ROOT / "literature" / "papers"
METADATA_DIR = ROOT / "literature" / "metadata"
LITERATURE_DIR = ROOT / "literature"
BIB_PATH = ROOT / "literature" / "bib" / "references.bib"


def strip_html(text: str) -> str:
    text = re.sub(r"(?is)<script.*?>.*?</script>", " ", text)
    text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = (
        text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&#39;", "'")
        .replace("&quot;", '"')
    )
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def pmc_fulltext_to_txt(url: str, destination: Path) -> None:
    import requests

    response = requests.get(url, timeout=90, headers={"User-Agent": "bubble-column-reactor/1.0"})
    response.raise_for_status()
    body = response.text
    text = strip_html(body)
    destination.write_text(text + "\n")


def elsevier_xml_fulltext_to_txt(url: str, destination: Path) -> None:
    import requests

    response = requests.get(url, timeout=90, headers={"User-Agent": "bubble-column-reactor/1.0"})
    response.raise_for_status()
    body = response.text
    root = ET.fromstring(body)
    text_chunks = []
    for element in root.iter():
        if element.text and element.text.strip():
            text_chunks.append(element.text.strip())
    text = re.sub(r"\s+", " ", " ".join(text_chunks)).strip()
    destination.write_text(text + "\n")


def extract_bibtex_field(block: str, field: str) -> str:
    match = re.search(rf"\b{field}\s*=\s*\{{", block, flags=re.IGNORECASE)
    if match is None:
        return ""
    start = match.end()
    depth = 1
    index = start
    while index < len(block) and depth > 0:
        char = block[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        index += 1
    if depth != 0:
        return ""
    return block[start : index - 1].strip()


def parse_bibtex_entries(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    text = path.read_text()
    blocks = re.split(r"\n@", text)
    entries: list[dict[str, str]] = []
    for index, block in enumerate(blocks):
        if not block.strip():
            continue
        body = "@" + block if index > 0 else block
        entries.append(
            {
                "doi": extract_bibtex_field(body, "doi"),
                "title": extract_bibtex_field(body, "title"),
                "authors": extract_bibtex_field(body, "author"),
            }
        )
    return entries


def enrich_with_bibliography(records: list[dict[str, str]]) -> list[dict[str, str]]:
    bib_entries = parse_bibtex_entries(BIB_PATH)
    by_doi = {entry["doi"]: entry for entry in bib_entries if entry.get("doi")}
    by_title = {entry["title"].lower(): entry for entry in bib_entries if entry.get("title")}
    enriched: list[dict[str, str]] = []
    for record in records:
        item = dict(record)
        match = by_doi.get(str(item.get("doi", "")).strip())
        if match is None:
            match = by_title.get(str(item.get("title", "")).strip().lower())
        if match is not None:
            if not str(item.get("authors", "")).strip():
                item["authors"] = match.get("authors", "")
            if not str(item.get("title", "")).strip():
                item["title"] = match.get("title", "")
        enriched.append(item)
    return enriched


CURATED_RECORDS = [
    {
        "title": "New Methodology for Benchmarking Hydrodynamics in Bubble Column CFD Simulations",
        "year": "2023",
        "journal_source": "Processes",
        "doi": "10.3390/pr11072107",
        "source_type": "open-access journal",
        "license": "CC BY 4.0",
        "url": "https://doi.org/10.3390/pr11072107",
        "pdf_url": "https://www.mdpi.com/2227-9717/11/7/2107/pdf",
        "local_artifact_path": "literature/papers/2023_New_Methodology_for_Benchmarking_Hydrodynamics_in_Bubble_Column_CFD_Simulations.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "benchmark foundation",
        "relevance_tags": "benchmarking; experimental basis; profile-led validation",
        "benchmark_data_summary": "direct benchmark methodology paper; local bubble-column observables; no pressure basis",
        "validation_observables": "profile-led hydrodynamic benchmarking; uncertainty-aware validation",
        "model_terms_informed": "validation workflow; audit-first evidence chain",
        "direct_actionability": "directly actionable for the benchmark and validation sections",
        "cited_in_report": "yes",
    },
    {
        "title": "Current Limitations for Predicting Liquid Dispersion in Bubble Column Reactors Using Computational Fluid Dynamics",
        "year": "2023",
        "journal_source": "Applied Sciences",
        "doi": "10.3390/app13169250",
        "source_type": "open-access journal",
        "license": "CC BY 4.0",
        "url": "https://doi.org/10.3390/app13169250",
        "pdf_url": "https://www.mdpi.com/2076-3417/13/16/9250/pdf",
        "local_artifact_path": "literature/papers/2023_Current_Limitations_for_Predicting_Liquid_Dispersion_in_Bubble_Column_Reactors_Using_Computational_F.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "axial dispersion foundation",
        "relevance_tags": "liquid dispersion; CFD limits; bubble column",
        "benchmark_data_summary": "review and diagnostics paper; dispersion focus; no direct pressure basis",
        "validation_observables": "liquid dispersion limits; scale-up caution",
        "model_terms_informed": "axial-dispersion claim boundary; no-convergence caution",
        "direct_actionability": "directly actionable for dispersion and limitation wording",
        "cited_in_report": "yes",
    },
    {
        "title": "Effects of Surfactants on Bubble-Induced Turbulence",
        "year": "2023",
        "journal_source": "Journal of Fluid Mechanics",
        "doi": "10.1017/jfm.2023.614",
        "source_type": "open-access journal",
        "license": "Cambridge open access",
        "url": "https://doi.org/10.1017/jfm.2023.614",
        "pdf_url": "https://www.cambridge.org/core/services/aop-cambridge-core/content/view/DBC2CCE1E393FC0A63D8C5E95CF7B8B8/S0022112023006146a.pdf/effects_of_surfactants_on_bubbleinduced_turbulence.pdf",
        "local_artifact_path": "literature/papers/2023_Effects_of_Surfactants_on_Bubble_Induced_Turbulence.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "surfactant and contamination foundation",
        "relevance_tags": "surfactants; bubble-induced turbulence; contamination; bubbly flow",
        "benchmark_data_summary": "fundamental bubbly-flow turbulence paper; no direct rectangular benchmark",
        "validation_observables": "surfactant-sensitive turbulence production and attenuation",
        "model_terms_informed": "contamination-aware turbulence bounds; BIT caution",
        "direct_actionability": "directly actionable for bounded surfactant and BIT interpretation",
        "cited_in_report": "yes",
    },
    {
        "title": "Statistical Analysis of Bubble Parameters from a Model Bubble Column with and without Counter-Current Flow",
        "year": "2024",
        "journal_source": "Fluids",
        "doi": "10.3390/fluids9060126",
        "source_type": "open-access journal",
        "license": "CC BY 4.0",
        "url": "https://doi.org/10.3390/fluids9060126",
        "pdf_url": "https://www.mdpi.com/2311-5521/9/6/126/pdf",
        "local_artifact_path": "literature/papers/2024_Statistical_Analysis_of_Bubble_Column_Reactor_Hydrodynamics.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "upper-boundary and statistics",
        "relevance_tags": "stationarity; averaging windows; bubble statistics",
        "benchmark_data_summary": "bubble-column statistics paper; no pressure trace",
        "validation_observables": "stationarity and sampling sufficiency",
        "model_terms_informed": "window sufficiency and long-window confirmation",
        "direct_actionability": "directly actionable for sampling discipline and claim limits",
        "cited_in_report": "yes",
    },
    {
        "title": "Euler-Euler Simulation of a Bubble Column Flow up to High Gas Fraction",
        "year": "2024",
        "journal_source": "International Journal of Multiphase Flow",
        "doi": "10.1016/j.ijmultiphaseflow.2024.104969",
        "source_type": "openly accessible journal article",
        "license": "publisher-hosted open access",
        "url": "https://doi.org/10.1016/j.ijmultiphaseflow.2024.104969",
        "pdf_url": "",
        "local_artifact_path": "literature/papers/2024_Euler_Euler_Simulation_of_a_Homogeneous_Bubble_Column_Flow_up_to_High_Gas_Fraction.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "force-package relevance",
        "relevance_tags": "lift; swarm correction; circulation; gas-fraction profiles",
        "benchmark_data_summary": "CFD validation paper; profile sensitivity; no direct rectangular benchmark",
        "validation_observables": "gas-fraction shape; liquid recirculation response",
        "model_terms_informed": "force-package interpretation and circulation protection",
        "direct_actionability": "directly actionable for interpreting lift and swarm-force tradeoffs",
        "cited_in_report": "yes",
    },
    {
        "title": "Bayesian Calibration of Bubble Size Dynamics Applied to CO2 Gas Fermenters",
        "year": "2025",
        "journal_source": "Chemical Engineering Research and Design",
        "doi": "10.1016/j.cherd.2025.01.034",
        "source_type": "open-access repository full text",
        "license": "accepted manuscript",
        "url": "https://www.osti.gov/biblio/2538020",
        "pdf_url": "https://www.osti.gov/servlets/purl/2538020",
        "local_artifact_path": "literature/papers/2025_Bayesian_Calibration_of_Bubble_Size_Dynamics_Applied_to_CO2_Gas_Fermenters.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "ROM and Bayesian calibration",
        "relevance_tags": "Bayesian calibration; PBM; discrepancy-aware calibration",
        "benchmark_data_summary": "inverse calibration paper; no direct Sommer benchmark",
        "validation_observables": "bubble-size dynamics and calibration residuals",
        "model_terms_informed": "prescreener, low-dimensional calibration, and discrepancy-aware screening",
        "direct_actionability": "directly actionable for reduced-order calibration and prescreening",
        "cited_in_report": "yes",
    },
    {
        "title": "Comparison of Upper Boundary Treatments for Bubble Column Simulations with the Two-Fluid Model",
        "year": "2025",
        "journal_source": "Experimental and Computational Multiphase Flow",
        "doi": "10.1007/s42757-025-0241-6",
        "source_type": "open-access journal",
        "license": "CC BY 4.0",
        "url": "https://doi.org/10.1007/s42757-025-0241-6",
        "pdf_url": "https://link.springer.com/content/pdf/10.1007/s42757-025-0241-6.pdf",
        "local_artifact_path": "literature/papers/2025_Comparison_of_Upper_Boundary_Treatments_for_Bubble_Column_Simulations.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "upper-boundary treatment",
        "relevance_tags": "upper boundary; outlet treatment; averaging-window sensitivity",
        "benchmark_data_summary": "bubble-column outlet sensitivity and long-window statistics",
        "validation_observables": "holdup statistics and outlet sensitivity",
        "model_terms_informed": "upper-boundary audit and claim boundary",
        "direct_actionability": "directly actionable for the retained outlet-treatment audit",
        "cited_in_report": "yes",
    },
    {
        "title": "Drag and Interfacial Vorticity of Spherical Bubble Contaminated with Soluble Surfactant",
        "year": "2025",
        "journal_source": "International Journal of Multiphase Flow",
        "doi": "10.1016/j.ijmultiphaseflow.2025.105173",
        "source_type": "open-access repository full text",
        "license": "CC BY-NC 4.0",
        "url": "https://doi.org/10.1016/j.ijmultiphaseflow.2025.105173",
        "pdf_url": "",
        "local_artifact_path": "literature/papers/2025_Drag_and_Interfacial_Vorticity_of_Spherical_Bubble_Contaminated_with_Soluble_Surfactant.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "surfactant and contamination-aware forces",
        "relevance_tags": "surfactant; drag; contaminated bubble; mobility",
        "benchmark_data_summary": "single-bubble fundamental paper; no direct rectangular benchmark",
        "validation_observables": "drag and wake sensitivity under contamination",
        "model_terms_informed": "contamination-aware mobility and drag bounds",
        "direct_actionability": "directly actionable for contamination and mobility limits",
        "cited_in_report": "yes",
    },
    {
        "title": "A Filtering Approach for Applying the Two-Fluid Model to Gas-Liquid Flows on High-Resolution Grids",
        "year": "2024",
        "journal_source": "Chemical Engineering Science",
        "doi": "10.1016/j.ces.2024.119909",
        "source_type": "open-access journal with incomplete local capture",
        "license": "publisher-hosted open access",
        "url": "https://doi.org/10.1016/j.ces.2024.119909",
        "pdf_url": "",
        "local_artifact_path": "literature/papers/2024_A_Filtering_Approach_for_Applying_the_Two_Fluid_Model_to_Gas_Liquid_Flows_on_High_Resolution_Grids.html",
        "artifact_kind": "HTML snapshot",
        "adoption_status": "holding-only",
        "topic_family": "filtered two-fluid regularization",
        "relevance_tags": "filtered two-fluid; high-resolution grids; regularization",
        "benchmark_data_summary": "public theory exists, but the local artifact is only a shell snapshot and is therefore not counted as active full text",
        "validation_observables": "filtered drag and regularization philosophy on refined Euler-Euler meshes",
        "model_terms_informed": "bounded filtered continuation fallback for widened or stressed thin-3D structure",
        "direct_actionability": "theory exists publicly, but this local capture is not yet auditable as a full-text source",
        "cited_in_report": "yes",
    },
    {
        "title": "Influence of Bubble Shape on Mass Transfer in Multiphase Media: CFD Analysis of Concentration Gradients",
        "year": "2025",
        "journal_source": "Fluids",
        "doi": "10.3390/fluids10100269",
        "source_type": "open-access journal",
        "license": "CC BY 4.0",
        "url": "https://doi.org/10.3390/fluids10100269",
        "pdf_url": "https://www.mdpi.com/2311-5521/10/10/269/pdf",
        "local_artifact_path": "literature/papers/2025_Influence_of_Bubble_Shape_on_Mass_Transfer_in_Multiphase_Media_CFD_Analysis_of_Concentration_Gradients.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "shape-aware mass transfer",
        "relevance_tags": "shape-aware transfer; Sherwood; dissolved-gas gradients",
        "benchmark_data_summary": "shape-resolved CFD mass-transfer study; no direct Sommer benchmark",
        "validation_observables": "shape-sensitive transfer gradients and Sherwood trends",
        "model_terms_informed": "shape-aware transfer correction bounds",
        "direct_actionability": "directly actionable for shape-corrected oxygen transfer",
        "cited_in_report": "yes",
    },
    {
        "title": "Two-Group Bubble Size Distribution Evolution in Vertical Two-Phase Flow: Mechanistic Model Development and Evaluation in a Tight-Lattice Rod Bundle",
        "year": "2025",
        "journal_source": "National Science Open",
        "doi": "10.1360/nso/20240045",
        "source_type": "open-access journal",
        "license": "publisher open access",
        "url": "https://doi.org/10.1360/nso/20240045",
        "pdf_url": "",
        "local_artifact_path": "literature/papers/2025_Two_Group_Bubble_Size_Distribution_Evolution_in_Vertical_Two_Phase_Flow_Mechanistic_Model_Development_and_Evaluation_in_a_Tight_Lattice_Rod_Bundle.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "deferred",
        "topic_family": "transport-capable grouped successor",
        "relevance_tags": "two-group BSD; mechanistic transport; grouped population balance",
        "benchmark_data_summary": "transport-capable grouped theory is public and locally readable, but its published benchmark is not the present rectangular Sommer column",
        "validation_observables": "grouped bubble-size transport and mechanistic source-term evolution",
        "model_terms_informed": "Option 1 public-theory availability and grouped-successor audit boundary",
        "direct_actionability": "public and locally auditable as theory, but not yet cleanly benchmark-mappable in this project",
        "cited_in_report": "yes",
    },
    {
        "title": "Numerical Investigation into Effects of Gas Sparger and Horizontal Baffles on Hydrodynamics of Flat Bubble Column",
        "year": "2025",
        "journal_source": "ChemEngineering",
        "doi": "10.3390/chemengineering9060144",
        "source_type": "open-access journal",
        "license": "CC BY 4.0",
        "url": "https://doi.org/10.3390/chemengineering9060144",
        "pdf_url": "https://www.mdpi.com/2305-7084/9/6/144/pdf",
        "local_artifact_path": "literature/papers/2025_Numerical_Investigation_into_Effects_of_Gas_Sparger_and_Horizontal_Baffles_on_Hydrodynamics_of_Flat_.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "low-Ug rectangular comparator",
        "relevance_tags": "flat column; low gas flow; sparger effects; distributor sensitivity",
        "benchmark_data_summary": "flat-column CFD comparator; no direct Sommer experiment",
        "validation_observables": "gas-fraction distribution and circulation under flat-column confinement",
        "model_terms_informed": "low-Ug force-package relevance and distributor caution",
        "direct_actionability": "directly actionable for the low-Ug flat-column audit",
        "cited_in_report": "yes",
    },
    {
        "title": "The Influence of the Geometric Properties on the Gas Holdup and Phase Surface Area for Single-Orifice Gas Distributors in a Bubble Column",
        "year": "2025",
        "journal_source": "Chemical Engineering and Processing - Process Intensification",
        "doi": "10.1016/j.cep.2025.110182",
        "source_type": "open-access repository full text",
        "license": "accepted manuscript",
        "url": "https://doi.org/10.1016/j.cep.2025.110182",
        "pdf_url": "",
        "local_artifact_path": "literature/papers/2025_The_Influence_of_the_Geometric_Properties_on_the_Gas_Holdup_and_Phase_Surface_Area_for_Single_Orific.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "low-Ug rectangular comparator",
        "relevance_tags": "single-orifice distributor; gas holdup; interfacial area; distributor geometry",
        "benchmark_data_summary": "open full-text distributor-geometry study; no direct Sommer validation plane",
        "validation_observables": "gas holdup and phase surface area sensitivity to distributor geometry",
        "model_terms_informed": "early case-taxonomy context and distributor-geometry caution",
        "direct_actionability": "directly actionable for low-Ug distributor context and report taxonomy",
        "cited_in_report": "yes",
    },
    {
        "title": "Taylor Dispersion of Bubble Swarms Rising in Quiescent Liquid",
        "year": "2025",
        "journal_source": "Journal of Fluid Mechanics",
        "doi": "10.1017/jfm.2025.103169",
        "source_type": "open-access journal",
        "license": "Cambridge open access",
        "url": "https://doi.org/10.1017/jfm.2025.103169",
        "pdf_url": "https://www.cambridge.org/core/services/aop-cambridge-core/content/view/B6FBEFAED08B2ED13E3AEA30E249808F/S0022112025103169a.pdf/taylor_dispersion_of_bubble_swarms_rising_in_quiescent_liquid.pdf",
        "local_artifact_path": "literature/papers/2025_Taylor_Dispersion_of_Bubble_Swarms_Rising_in_Quiescent_Liquid.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "axial dispersion",
        "relevance_tags": "Taylor dispersion; bubble swarms; axial spreading",
        "benchmark_data_summary": "fundamental bubble-swarm dispersion paper; no direct rectangular benchmark",
        "validation_observables": "bubble-induced dispersion scaling and axial spreading",
        "model_terms_informed": "axial-dispersion-aware transport field bounds",
        "direct_actionability": "directly actionable for sectionwise or fieldwise axial-dispersion treatment",
        "cited_in_report": "yes",
    },
    {
        "title": "Updated Review on the Available Methods for Measurement and Prediction of the Mass Transfer Coefficients in Bubble Columns",
        "year": "2025",
        "journal_source": "Fluids",
        "doi": "10.3390/fluids10020029",
        "source_type": "open-access journal",
        "license": "CC BY 4.0",
        "url": "https://doi.org/10.3390/fluids10020029",
        "pdf_url": "https://www.mdpi.com/2311-5521/10/2/29/pdf",
        "local_artifact_path": "literature/papers/2025_Updated_Review_Mass_Transfer_Coefficients_in_Bubble_Columns.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "mass-transfer review",
        "relevance_tags": "kLa review; bubble columns; oxygen transfer; axial dispersion",
        "benchmark_data_summary": "review paper; no direct benchmark data of current geometry",
        "validation_observables": "mass-transfer correlations, transfer-ratio interpretation, and dispersion caution",
        "model_terms_informed": "global kLa and transfer-ratio comparator bands",
        "direct_actionability": "directly actionable for oxygen-transfer validation bands",
        "cited_in_report": "yes",
    },
    {
        "title": "A Physics-Based Reduced-Order Model to Predict Gas Holdup in Bubble Columns",
        "year": "2026",
        "journal_source": "ACS Engineering Au",
        "doi": "10.1021/acsengineeringau.5c00101",
        "source_type": "open-access journal",
        "license": "gold open access",
        "url": "https://doi.org/10.1021/acsengineeringau.5c00101",
        "pdf_url": "",
        "local_artifact_path": "literature/papers/2026_A_Physics_Based_Reduced_Order_Model_to_Predict_Gas_Holdup_in_Bubble_Columns.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "ROM and Bayesian calibration",
        "relevance_tags": "reduced-order model; gas holdup; prescreener",
        "benchmark_data_summary": "ROM paper spanning multiple bubble columns",
        "validation_observables": "bulk holdup and reduced-order screening accuracy",
        "model_terms_informed": "cheap prescreener design before expensive CFD",
        "direct_actionability": "directly actionable for the surrogate prescreener logic",
        "cited_in_report": "yes",
    },
    {
        "title": "Anchoring CFD Models to Real-World Bubble Columns Using Wall Pressure Fluctuations",
        "year": "2026",
        "journal_source": "ACS Engineering Au",
        "doi": "10.1021/acsengineeringau.5c00090",
        "source_type": "open-access journal",
        "license": "gold open access",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12921693/",
        "pdf_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12921693/pdf/eg5c00090.pdf",
        "fulltext_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12921693/",
        "local_artifact_path": "literature/papers/2026_Anchoring_CFD_Models_to_Real_World_Bubble_Columns_Using_Wall_Pressure_Fluctuations_fulltext.txt",
        "artifact_kind": "TXT full text",
        "adoption_status": "adopted",
        "topic_family": "pressure fluctuation anchoring",
        "relevance_tags": "wall pressure; model discrimination; real-world anchoring",
        "benchmark_data_summary": "pressure-fluctuation anchoring paper; no Sommer pressure trace",
        "validation_observables": "pressure fluctuation features and model discrimination",
        "model_terms_informed": "pressure retained as capped secondary health signal",
        "direct_actionability": "directly actionable for the pressure claim boundary and wording",
        "cited_in_report": "yes",
    },
    {
        "title": "Investigation of the Mass Transfer Ratio in a Bubble Column Operated with Various Organic Liquids and Mixtures Under Ambient Conditions",
        "year": "2026",
        "journal_source": "Fluids",
        "doi": "10.3390/fluids11020044",
        "source_type": "open-access journal",
        "license": "CC BY 4.0",
        "url": "https://doi.org/10.3390/fluids11020044",
        "pdf_url": "https://www.mdpi.com/2311-5521/11/2/44/pdf",
        "local_artifact_path": "literature/papers/2026_Investigation_of_the_Mass_Transfer_Ratio_in_a_Bubble_Column_Operated_with_Various_Organic_Liquids_an.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "adopted",
        "topic_family": "mass-transfer ratio comparator",
        "relevance_tags": "transfer ratio; oxygen electrode; bubble column",
        "benchmark_data_summary": "mass-transfer ratio paper in bubble columns; different liquids and geometry",
        "validation_observables": "kLa-to-holdup ratio trends",
        "model_terms_informed": "broad comparator band for fitted effective oxygen transfer",
        "direct_actionability": "directly actionable for transfer-ratio comparator bounds",
        "cited_in_report": "yes",
    },
    {
        "title": "Three-Dimensional CFD Simulations for Characterization of a Rectangular Bubble Column with a Unique Gas Distributor Operating at Extremely Low Superficial Gas Velocities",
        "year": "2026",
        "journal_source": "Micromachines",
        "doi": "10.3390/mi17020191",
        "source_type": "open-access journal",
        "license": "CC BY 4.0",
        "url": "https://doi.org/10.3390/mi17020191",
        "pdf_url": "https://www.mdpi.com/2072-666X/17/2/191/pdf",
        "local_artifact_path": "literature/papers/2026_Three_Dimensional_CFD_Simulations_for_Characterization_of_a_Rectangular_Bubble_Column_with_a_Unique_.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "comparator-only",
        "topic_family": "low-Ug rectangular comparator",
        "relevance_tags": "rectangular column; low Ug; full 3D comparator",
        "benchmark_data_summary": "CFD comparator paper; not direct experimental validation for this study",
        "validation_observables": "local profiles and correlation-style bulk holdup",
        "model_terms_informed": "structural comparator and low-Ug rectangular context",
        "direct_actionability": "comparator-only context and claim boundary",
        "cited_in_report": "yes",
    },
    {
        "title": "A Two-Equation Subgrid-Scale Model for Euler-Euler Large Eddy Simulation of Two-Phase Flows in Bubble Column Reactors",
        "year": "2026",
        "journal_source": "Chemical Engineering Science",
        "doi": "10.1016/j.ces.2025.122847",
        "source_type": "open-access repository full text",
        "license": "accepted manuscript",
        "url": "https://doi.org/10.1016/j.ces.2025.122847",
        "pdf_url": "",
        "local_artifact_path": "literature/papers/2026_A_Two_Equation_Subgrid_Scale_Model_for_Euler_Euler_LES_of_Two_Phase_Flows_in_Bubble_Column_Reactors.pdf",
        "artifact_kind": "PDF",
        "adoption_status": "deferred",
        "topic_family": "filtered two-fluid and LES successor",
        "relevance_tags": "LES; SGS; Euler-Euler; bubble column",
        "benchmark_data_summary": "LES/SGS methodology with bubble-column validation",
        "validation_observables": "velocity and turbulence structure under LES",
        "model_terms_informed": "deferred successor route beyond the current thin-3D RANS/PBM workflow",
        "direct_actionability": "deferred successor theory only",
        "cited_in_report": "yes",
    },
    {
        "title": "Integrated Numerical Simulation of Reactive Bubble Columns: A Coupled Approach with OpenFOAM and PhreeqC",
        "year": "2025",
        "journal_source": "Chemical Engineering Journal",
        "doi": "10.1016/j.cej.2025.163301",
        "source_type": "hybrid open-access journal with lawful local full text",
        "license": "CC BY publisher-hosted open access",
        "url": "https://doi.org/10.1016/j.cej.2025.163301",
        "pdf_url": "",
        "fulltext_url": "https://api.elsevier.com/content/article/PII:S138589472504135X?httpAccept=text/xml",
        "local_artifact_path": "literature/papers/2025_Integrated_Numerical_Simulation_of_Reactive_Bubble_Columns_A_Coupled_Approach_with_openFOAM_and_PhreeqC_fulltext.txt",
        "artifact_kind": "TXT full text",
        "adoption_status": "deferred",
        "topic_family": "reactive and dissolved-species coupling",
        "relevance_tags": "reactive transport; OpenFOAM; PhreeqC",
        "benchmark_data_summary": "lawful publisher XML full text stored locally; coupling framework paper rather than direct Sommer validation",
        "validation_observables": "coupled gas-liquid species transport and reactive-source workflow structure",
        "model_terms_informed": "near-coupled species framing and deferred fully coupled successor route",
        "direct_actionability": "active for theory framing; still deferred as a full reactive implementation",
        "cited_in_report": "yes",
    },
]


def main() -> None:
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)

    for record in CURATED_RECORDS:
        if record.get("artifact_kind") == "TXT full text":
            path = ROOT / record["local_artifact_path"]
            if "pmc.ncbi.nlm.nih.gov" in str(record.get("fulltext_url", "")):
                pmc_fulltext_to_txt(record["fulltext_url"], path)
            else:
                elsevier_xml_fulltext_to_txt(record["fulltext_url"], path)

    enriched_records = enrich_with_bibliography(CURATED_RECORDS)

    active_records = [
        record
        for record in enriched_records
        if record["artifact_kind"] in {"PDF", "TXT full text"}
    ]
    metadata_payload = []
    for record in enriched_records:
        path = ROOT / record["local_artifact_path"]
        metadata_payload.append(
            {
                **record,
                "local_pdf_path": record["local_artifact_path"],
                "fulltext_available_locally": path.exists(),
                "active_full_text_corpus": record["artifact_kind"] in {"PDF", "TXT full text"},
            }
        )

    (METADATA_DIR / "literature_catalog.json").write_text(json.dumps(metadata_payload, indent=2))

    csv_fields = [
        "title",
        "authors",
        "year",
        "journal_source",
        "doi",
        "source_type",
        "license",
        "artifact_kind",
        "adoption_status",
        "topic_family",
        "relevance_tags",
        "benchmark_data_summary",
        "validation_observables",
        "model_terms_informed",
        "direct_actionability",
        "cited_in_report",
    ]
    with (METADATA_DIR / "literature_catalog.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for record in metadata_payload:
            writer.writerow({field: record.get(field, "") for field in csv_fields})

    review_fields = [
        "title",
        "authors",
        "year",
        "journal_source",
        "doi",
        "topic_family",
        "adoption_status",
        "artifact_kind",
        "active_full_text_corpus",
        "benchmark_data_summary",
        "model_terms_informed",
        "direct_actionability",
    ]
    with (LITERATURE_DIR / "review_matrix.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=review_fields)
        writer.writeheader()
        for record in metadata_payload:
            writer.writerow(
                {
                    "title": record["title"],
                    "authors": record.get("authors", ""),
                    "year": record["year"],
                    "journal_source": record["journal_source"],
                    "doi": record["doi"],
                    "topic_family": record["topic_family"],
                    "adoption_status": record["adoption_status"],
                    "artifact_kind": record["artifact_kind"],
                    "active_full_text_corpus": "yes" if record["active_full_text_corpus"] else "no",
                    "benchmark_data_summary": record["benchmark_data_summary"],
                    "model_terms_informed": record["model_terms_informed"],
                    "direct_actionability": record["direct_actionability"],
                }
            )

    active_count = len(active_records)
    deferred_holding = [
        record
        for record in CURATED_RECORDS
        if record["artifact_kind"] not in {"PDF", "TXT full text"}
    ]
    provenance_lines = [
        "Active cited full-text corpus refresh",
        "==================================",
        f"Active local full-text records: {active_count}",
        f"Holding-only records not counted in the active corpus: {len(deferred_holding)}",
        "",
        "Adopted theory families in the active full-text corpus:",
    ]
    for record in active_records:
        provenance_lines.append(
            f"- {record['topic_family']}: {record['title']} ({record['year']}, {record['artifact_kind']})"
        )
    provenance_lines.extend(
        [
            "",
            "Holding-only records excluded from the active full-text corpus:",
        ]
    )
    for record in deferred_holding:
        provenance_lines.append(
            f"- {record['title']} ({record['year']}): {record['artifact_kind']} only; not counted as active full text."
        )
    (LITERATURE_DIR / "source_provenance_notes.txt").write_text("\n".join(provenance_lines) + "\n")


if __name__ == "__main__":
    main()
