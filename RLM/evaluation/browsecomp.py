"""
BrowseComp-Plus style benchmark for RLM evaluation.

Creates large curated corpora with questions that require deep navigation
and cross-referencing across multiple scattered references to answer.
Much harder than needle-in-haystack: answers require synthesis across
multiple articles with distractor information designed to mislead.

Inspired by OpenAI's BrowseComp benchmark for evaluating AI research
capabilities on questions requiring deep browsing.
"""

import random
import string
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Filler article content pool -- organized by topic
# ---------------------------------------------------------------------------

_SCIENCE_ARTICLES = [
    {
        "title": "Advances in Superconducting Materials",
        "body": (
            "Recent breakthroughs in high-temperature superconductors have "
            "pushed the critical temperature boundary to new heights. Researchers "
            "at the Zurich Institute demonstrated a lanthanum hydride compound "
            "achieving superconductivity at 250 Kelvin under extreme pressure. "
            "The practical applications of room-temperature superconductors would "
            "revolutionize power transmission, magnetic levitation transport, and "
            "quantum computing hardware. Current challenges include reducing the "
            "required pressure from hundreds of gigapascals to ambient conditions. "
            "Several competing groups have published claims of near-ambient "
            "superconductivity, though replication has proven difficult. The "
            "theoretical framework based on BCS theory suggests that hydrogen-rich "
            "metallic compounds offer the most promising pathway."
        ),
    },
    {
        "title": "Deep Ocean Microbiology",
        "body": (
            "The discovery of extremophile bacteria near hydrothermal vents at "
            "depths exceeding 4,000 meters has transformed our understanding of "
            "life's adaptability. These chemosynthetic organisms derive energy "
            "from hydrogen sulfide rather than sunlight, supporting entire "
            "ecosystems independent of photosynthesis. Recent DNA sequencing "
            "efforts have catalogued over 3,200 unique microbial species in "
            "the Mariana Trench alone. Studies suggest that the total biomass "
            "of subsurface microorganisms may rival that of all surface life. "
            "Enzymes from these organisms show remarkable thermal stability, "
            "making them valuable for industrial biotechnology applications "
            "including waste treatment and pharmaceutical synthesis."
        ),
    },
    {
        "title": "Neutrino Astronomy Breakthroughs",
        "body": (
            "The IceCube Neutrino Observatory in Antarctica has detected high-energy "
            "neutrinos from a blazar galaxy 3.7 billion light-years away, opening "
            "a new window into cosmic phenomena. Unlike photons, neutrinos travel "
            "through matter virtually unimpeded, carrying information about violent "
            "processes at the hearts of active galactic nuclei. The observatory "
            "consists of 5,160 optical sensors buried in a cubic kilometre of "
            "Antarctic ice. Future upgrades planned for the IceCube-Gen2 project "
            "will increase the detector volume tenfold, dramatically improving "
            "sensitivity to astrophysical neutrino sources."
        ),
    },
    {
        "title": "CRISPR Gene Therapy Trials",
        "body": (
            "Clinical trials using CRISPR-Cas9 gene editing have shown promising "
            "results for treating sickle cell disease and beta-thalassemia. The "
            "therapy involves extracting a patient's bone marrow stem cells, editing "
            "the BCL11A gene to reactivate fetal hemoglobin production, and "
            "reinfusing the modified cells. In a landmark trial, 45 out of 47 "
            "patients with sickle cell disease were free of vaso-occlusive crises "
            "for at least 12 months post-treatment. However, concerns remain about "
            "off-target editing effects and the long-term durability of the genetic "
            "modifications. The treatment currently costs approximately 2.2 million "
            "dollars per patient, raising significant questions about equitable access."
        ),
    },
    {
        "title": "Exoplanet Atmospheric Analysis",
        "body": (
            "The James Webb Space Telescope has provided the first detailed "
            "atmospheric spectra of several rocky exoplanets in habitable zones. "
            "Observations of TRAPPIST-1e revealed traces of carbon dioxide and "
            "ozone, though the significance for potential biosignatures remains "
            "debated. The telescope's Mid-Infrared Instrument can detect thermal "
            "emissions from planets as small as Earth at distances up to 40 "
            "light-years. A systematic survey of 22 nearby systems is underway, "
            "with preliminary results expected to refine the Drake equation's "
            "estimates for habitable worlds in the galaxy."
        ),
    },
]

_HISTORY_ARTICLES = [
    {
        "title": "The Forgotten Expedition of 1897",
        "body": (
            "Swedish engineer Salomon August Andree's attempt to reach the North "
            "Pole by hydrogen balloon in 1897 ended in disaster when the balloon "
            "lost buoyancy after just 65 hours of flight. The three-man crew "
            "survived on the ice for nearly three months before perishing on "
            "Kvitoya island. Their remains and remarkably well-preserved diaries "
            "were not discovered until 1930 by a Norwegian expedition. The diaries "
            "revealed detailed meteorological observations and a gradual "
            "deterioration in morale as their situation became dire. The expedition "
            "is considered one of the most ambitious and ill-fated ventures of "
            "the heroic age of polar exploration."
        ),
    },
    {
        "title": "Medieval Cartography and Trade Routes",
        "body": (
            "The Tabula Rogeriana, created by Muhammad al-Idrisi for King Roger II "
            "of Sicily in 1154, remained the most accurate world map for nearly "
            "three centuries. Al-Idrisi compiled information from Norman explorers, "
            "Arab merchants, and classical Greek sources to produce 70 detailed "
            "sectional maps. The map revealed trade networks stretching from "
            "Scandinavia to Southeast Asia, including previously undocumented routes "
            "through Central Africa. Modern historians use the Tabula Rogeriana to "
            "trace the flow of commodities like silk, spices, gold, and salt across "
            "medieval commercial networks."
        ),
    },
    {
        "title": "The Voynich Manuscript Debate",
        "body": (
            "The Voynich Manuscript, a 240-page illustrated codex written in an "
            "unknown script and language, has baffled cryptographers since its "
            "rediscovery in 1912. Radiocarbon dating places its creation between "
            "1404 and 1438. Proposed explanations range from an elaborate hoax to "
            "an encoded pharmacopoeia to a constructed language. In 2019, a "
            "researcher at the University of Bristol claimed to have partially "
            "decoded the text as proto-Romance language written in a novel script, "
            "though this interpretation was disputed by other scholars. The "
            "manuscript currently resides in Yale University's Beinecke Rare Book "
            "and Manuscript Library."
        ),
    },
    {
        "title": "Ancient Polynesian Navigation",
        "body": (
            "Polynesian navigators crossed thousands of kilometres of open Pacific "
            "Ocean using techniques refined over millennia. They read ocean swells, "
            "star positions, cloud formations, and the behaviour of seabirds to "
            "determine direction and proximity to land. The star compass system "
            "divided the horizon into 32 points based on rising and setting "
            "positions of key stars. Modern reconstructions using traditional "
            "double-hulled canoes have successfully replicated voyages from Hawaii "
            "to Tahiti and from New Zealand to Rapa Nui, validating the "
            "sophistication of pre-instrument navigation."
        ),
    },
    {
        "title": "The Library of Ashurbanipal",
        "body": (
            "Discovered in the ruins of Nineveh in the 1850s, the Library of "
            "Ashurbanipal contained over 30,000 cuneiform tablets assembled by the "
            "last great Assyrian king around 668-627 BCE. The collection included "
            "literary works, scientific texts, medical treatises, and administrative "
            "records. Among its treasures was the most complete version of the "
            "Epic of Gilgamesh, predating Homer's Odyssey by at least a millennium. "
            "The tablets are now housed primarily in the British Museum, where "
            "ongoing digitization projects make them accessible to researchers "
            "worldwide."
        ),
    },
]

_TECHNOLOGY_ARTICLES = [
    {
        "title": "Photonic Computing Architectures",
        "body": (
            "Photonic processors use light instead of electrons to perform "
            "computations, offering potential speedups of 100x for matrix "
            "multiplication operations central to machine learning. A startup "
            "founded in 2017 by MIT researchers demonstrated a photonic chip "
            "performing inference on neural networks with 95 percent less energy "
            "than equivalent electronic processors. The key innovation involves "
            "Mach-Zehnder interferometers arranged in mesh configurations that "
            "implement unitary matrix transformations optically. Challenges include "
            "maintaining phase coherence across large optical circuits and "
            "integrating with existing electronic memory systems."
        ),
    },
    {
        "title": "Solid-State Battery Development",
        "body": (
            "Solid-state batteries replace the liquid electrolyte in conventional "
            "lithium-ion cells with a solid ceramic or glass material, potentially "
            "doubling energy density while eliminating fire risk. Toyota announced "
            "plans to commercialize solid-state batteries by 2027, claiming a range "
            "of 1,200 kilometres for electric vehicles with a 10-minute charge time. "
            "The primary technical challenge is achieving sufficient ionic "
            "conductivity at the solid-solid interface between electrolyte and "
            "electrodes. Samsung SDI, QuantumScape, and several Chinese manufacturers "
            "are also pursuing aggressive development timelines, creating a highly "
            "competitive landscape."
        ),
    },
    {
        "title": "Autonomous Drone Swarm Systems",
        "body": (
            "Research in autonomous drone swarms has advanced rapidly, with "
            "demonstrations of 1,000-unit formations performing coordinated tasks "
            "without centralized control. Each drone uses local sensing and "
            "communication with nearby units to achieve emergent collective "
            "behaviour similar to bird flocking or fish schooling. Applications "
            "range from agricultural monitoring and disaster response to "
            "entertainment light shows. A key breakthrough was the development "
            "of consensus algorithms that allow swarms to dynamically reassign "
            "tasks when individual units fail, maintaining mission capability "
            "even with 30 percent attrition."
        ),
    },
    {
        "title": "Neuromorphic Chip Design",
        "body": (
            "Neuromorphic processors mimic the structure of biological neural "
            "networks, using spiking neurons and synaptic plasticity to process "
            "information with extreme energy efficiency. Intel's Loihi 2 chip "
            "contains 1 million artificial neurons and 120 million synaptic "
            "connections, consuming less than 1 watt during pattern recognition "
            "tasks. IBM's NorthPole architecture takes a different approach, "
            "integrating compute and memory on a single chip to eliminate the "
            "von Neumann bottleneck. Both designs show particular promise for "
            "edge computing applications where power budgets are severely "
            "constrained."
        ),
    },
    {
        "title": "Quantum Error Correction Milestones",
        "body": (
            "Achieving fault-tolerant quantum computing requires effective error "
            "correction codes that can detect and fix qubit errors faster than "
            "they accumulate. Google's quantum AI team demonstrated a surface code "
            "operating below the error threshold using 72 physical qubits to encode "
            "a single logical qubit. The breakthrough showed that adding more "
            "physical qubits actually reduced the logical error rate, a crucial "
            "milestone toward scalable quantum computation. Competing approaches "
            "using topological qubits, pursued by Microsoft, aim to achieve "
            "inherent error protection through the physics of the qubit itself."
        ),
    },
]

_MIXED_ARTICLES = _SCIENCE_ARTICLES + _HISTORY_ARTICLES + _TECHNOLOGY_ARTICLES


# ---------------------------------------------------------------------------
# Question templates -- each defines how to scatter facts and build a question
# ---------------------------------------------------------------------------

def _make_person_invention_award(rng: random.Random, difficulty: str):
    """Template: 'What year did the inventor of X also receive award Y?'"""
    people = [
        {"name": "Dr. Elena Vasquez", "invention": "the resonant cavity magnetron amplifier",
         "award": "the Marconi Prize", "award_year": "1987",
         "field": "electromagnetic engineering", "birth_year": "1941",
         "nationality": "Spanish-American"},
        {"name": "Prof. Hiroshi Tanaka", "invention": "the carbon nanotube transistor gate",
         "award": "the Kyoto Prize", "award_year": "2003",
         "field": "nanotechnology", "birth_year": "1955",
         "nationality": "Japanese"},
        {"name": "Dr. Amara Okafor", "invention": "the photocatalytic water splitting cell",
         "award": "the Wolf Prize in Chemistry", "award_year": "2011",
         "field": "green chemistry", "birth_year": "1963",
         "nationality": "Nigerian-British"},
    ]

    person = rng.choice(people)

    # Distractors: similar-sounding awards or inventions for other people
    distractors = [p for p in people if p["name"] != person["name"]]

    # Scattered fact articles
    articles = []

    # Article mentioning the invention
    articles.append({
        "title": f"Innovations in {person['field'].title()}",
        "body": (
            f"The field of {person['field']} saw a major breakthrough when "
            f"{person['name']} developed {person['invention']} in the early stages "
            f"of their career. Born in {person['birth_year']}, {person['name']} "
            f"studied at multiple institutions across Europe before settling into "
            f"research. The invention transformed industrial applications and "
            f"opened new avenues for further development in related disciplines."
        ),
    })

    # Article mentioning the award (separately)
    articles.append({
        "title": f"Annual Science Awards Ceremony Highlights",
        "body": (
            f"The annual international science awards recognized outstanding "
            f"contributions across multiple fields. In {person['award_year']}, "
            f"{person['name']} received {person['award']} for lifetime contributions "
            f"to {person['field']}. The ceremony also honored achievements in "
            f"mathematics, literature, and peace. Previous recipients of the award "
            f"include several Nobel laureates."
        ),
    })

    # Distractor articles
    for d in distractors:
        articles.append({
            "title": f"Profiles in {d['field'].title()}",
            "body": (
                f"{d['name']}, a renowned {d['nationality']} researcher in "
                f"{d['field']}, has made significant contributions throughout a "
                f"career spanning several decades. Born in {d['birth_year']}, "
                f"their work on various projects drew international attention. "
                f"Some have speculated that {d['name']} may be considered for "
                f"{person['award']} in the future, though no official nomination "
                f"has been confirmed."
            ),
        })

    question = (
        f"In what year did the person who invented {person['invention']} "
        f"receive {person['award']}?"
    )
    answer = person["award_year"]

    return articles, question, answer


def _make_institution_founding_merger(rng: random.Random, difficulty: str):
    """Template: 'What city hosted the merger of the org founded in year X?'"""
    orgs = [
        {"name": "The Albion Institute of Applied Sciences",
         "founded_year": "1923", "founder": "Sir Marcus Whitfield",
         "city_founded": "Manchester", "merged_with": "Northern Polytechnic Union",
         "merger_city": "Edinburgh", "merger_year": "1978"},
        {"name": "Pacific Renewable Energy Consortium",
         "founded_year": "1961", "founder": "Dr. Lian Wei",
         "city_founded": "San Francisco", "merged_with": "Global Green Technologies Ltd.",
         "merger_city": "Singapore", "merger_year": "2005"},
        {"name": "Andes Geological Survey Authority",
         "founded_year": "1949", "founder": "Prof. Carlos Mendez",
         "city_founded": "Santiago", "merged_with": "South American Earth Sciences Network",
         "merger_city": "Buenos Aires", "merger_year": "1992"},
    ]

    org = rng.choice(orgs)
    distractors = [o for o in orgs if o["name"] != org["name"]]

    articles = []

    articles.append({
        "title": f"Historical Institutions of the Early 20th Century",
        "body": (
            f"Among the many research institutions founded during this period, "
            f"{org['name']} stands out for its ambitious mission. Established in "
            f"{org['founded_year']} in {org['city_founded']} by {org['founder']}, "
            f"the organization quickly grew to become a leader in its field. "
            f"Funding came from a combination of government grants and private "
            f"philanthropy, allowing rapid expansion in the first decade."
        ),
    })

    articles.append({
        "title": f"Institutional Mergers and Consolidations",
        "body": (
            f"The trend toward consolidation in research organizations accelerated "
            f"in the latter half of the 20th century. A notable example was the "
            f"merger of {org['name']} with {org['merged_with']}, which took place "
            f"in {org['merger_city']} in {org['merger_year']}. The combined entity "
            f"pooled resources and personnel, creating one of the largest research "
            f"bodies in its domain. Negotiations had been ongoing for several years "
            f"before the final agreement was signed."
        ),
    })

    for d in distractors:
        articles.append({
            "title": f"Research Organizations in {d['city_founded']}",
            "body": (
                f"{d['name']}, founded by {d['founder']} in {d['founded_year']}, "
                f"operated out of {d['city_founded']} for many years. There were "
                f"discussions about potential mergers with several organizations, "
                f"including possible negotiations in {org['merger_city']} during "
                f"the {org['merger_year'][:3]}0s, though these talks ultimately "
                f"concerned different entities."
            ),
        })

    question = (
        f"In what city did the organization founded in {org['founded_year']} by "
        f"{org['founder']} merge with another institution?"
    )
    answer = org["merger_city"]

    return articles, question, answer


def _make_publication_citation_chain(rng: random.Random, difficulty: str):
    """Template: multi-hop through publication references."""
    chains = [
        {"paper_a": "On the Stability of Laminar Flows",
         "author_a": "Dr. Yuki Saito", "year_a": "1978",
         "journal_a": "Journal of Fluid Dynamics",
         "paper_b": "Turbulence Models for Industrial Pipes",
         "author_b": "Prof. Richard Hale", "year_b": "1992",
         "cited_result": "the Reynolds threshold of 4,720",
         "final_application": "offshore pipeline design"},
        {"paper_a": "Spectral Analysis of Binary Pulsars",
         "author_a": "Dr. Fatima Al-Rashid", "year_a": "1985",
         "journal_a": "Astrophysical Review Letters",
         "paper_b": "Gravitational Wave Predictions from Compact Objects",
         "author_b": "Dr. Stefan Koenig", "year_b": "2001",
         "cited_result": "the orbital decay rate of 3.1 mm/year",
         "final_application": "LIGO detector calibration"},
        {"paper_a": "Protein Folding Pathways in Extreme Environments",
         "author_a": "Dr. Priya Nair", "year_a": "1999",
         "journal_a": "Molecular Biology Quarterly",
         "paper_b": "Thermostable Enzymes for Green Manufacturing",
         "author_b": "Dr. Jean-Luc Moreau", "year_b": "2015",
         "cited_result": "the optimal folding temperature of 94 degrees Celsius",
         "final_application": "biofuel catalyst production"},
    ]

    chain = rng.choice(chains)

    articles = []

    articles.append({
        "title": f"Landmark Papers in {chain['journal_a']}",
        "body": (
            f"Among the most cited works published in {chain['journal_a']} is "
            f'"{chain["paper_a"]}" by {chain["author_a"]} ({chain["year_a"]}). '
            f"The paper introduced a novel methodology and reported "
            f"{chain['cited_result']}, which became a standard reference value "
            f"in subsequent research. The work has been cited over 2,000 times "
            f"and influenced multiple subfields."
        ),
    })

    articles.append({
        "title": f"Applied Research Developments",
        "body": (
            f'In {chain["year_b"]}, {chain["author_b"]} published '
            f'"{chain["paper_b"]}", which directly built on the findings of '
            f"{chain['author_a']}'s earlier work. The paper demonstrated how "
            f"{chain['cited_result']} could be leveraged for practical use in "
            f"{chain['final_application']}. This represented a bridge between "
            f"theoretical discovery and industrial application."
        ),
    })

    articles.append({
        "title": f"Open Questions in Related Fields",
        "body": (
            f"Several researchers have attempted to extend the findings of "
            f"{chain['author_a']} in new directions. Competing results published "
            f"in adjacent journals reported slightly different threshold values, "
            f"leading to ongoing debate about experimental methodology. "
            f"Nonetheless, {chain['cited_result']} remains the most widely "
            f"accepted benchmark in the field."
        ),
    })

    question = (
        f"What specific numerical result from {chain['author_a']}'s paper "
        f'"{chain["paper_a"]}" was later applied to {chain["final_application"]}?'
    )
    answer = chain["cited_result"]

    return articles, question, answer


def _make_location_event_sequence(rng: random.Random, difficulty: str):
    """Template: sequence of events across locations."""
    sequences = [
        {"event1": "the signing of the Thornfield Accord",
         "location1": "Geneva", "year1": "1952",
         "event2": "the first test of the Thornfield Protocol",
         "location2": "Reykjavik", "year2": "1958",
         "event3": "the dissolution of the Thornfield Commission",
         "location3": "Vienna", "year3": "1971",
         "person": "Ambassador Henrik Lund"},
        {"event1": "the founding of the Meridian Observatory Network",
         "location1": "Cape Town", "year1": "1934",
         "event2": "the first synchronized global observation",
         "location2": "Quito", "year2": "1947",
         "event3": "the handover to the United Nations Science Council",
         "location3": "New York", "year3": "1963",
         "person": "Dr. Beatrice Okello"},
        {"event1": "the establishment of the Silk Road Archaeological Trust",
         "location1": "Samarkand", "year1": "1911",
         "event2": "the major excavation of the Kushan treasury",
         "location2": "Peshawar", "year2": "1929",
         "event3": "the international exhibition of recovered artefacts",
         "location3": "Paris", "year3": "1937",
         "person": "Prof. Sergei Volkov"},
    ]

    seq = rng.choice(sequences)

    articles = []

    articles.append({
        "title": f"Diplomatic History: {seq['year1']}-{seq['year2']}",
        "body": (
            f"The decade saw several significant international agreements. "
            f"In {seq['year1']}, {seq['event1']} was held in {seq['location1']}, "
            f"presided over by {seq['person']}. Delegates from 23 nations attended "
            f"the proceedings, which lasted for three weeks. The resulting framework "
            f"established protocols that would govern international cooperation "
            f"for the following two decades."
        ),
    })

    articles.append({
        "title": f"Mid-Century Institutional Developments",
        "body": (
            f"Following the agreements made in {seq['location1']}, the next major "
            f"milestone was {seq['event2']} in {seq['location2']} ({seq['year2']}). "
            f"{seq['person']} again played a central role, overseeing the "
            f"implementation of the original protocols. The success of this phase "
            f"led to expanded international participation."
        ),
    })

    articles.append({
        "title": f"Institutional Transitions of the {seq['year3'][:3]}0s",
        "body": (
            f"By {seq['year3']}, the original framework had run its course. "
            f"{seq['event3']} took place in {seq['location3']}, marking the end "
            f"of an era. {seq['person']}, by then retired, attended the ceremony "
            f"as an honoured guest. The legacy of the original initiative "
            f"continued through successor organizations."
        ),
    })

    # Distractor
    other = [s for s in sequences if s is not seq]
    if other:
        d = rng.choice(other)
        articles.append({
            "title": f"Parallel Developments in {d['location1']}",
            "body": (
                f"Around the same period, similar efforts were underway in "
                f"{d['location1']}. {d['person']} led a parallel initiative "
                f"beginning in {d['year1']}. Some historians have confused the "
                f"two efforts, particularly since both involved activities in "
                f"{seq['location3']} during the {seq['year3'][:3]}0s."
            ),
        })

    question = (
        f"In which city did {seq['event3']} occur, following the events initiated "
        f"by {seq['person']} in {seq['location1']}?"
    )
    answer = seq["location3"]

    return articles, question, answer


def _make_compound_statistic(rng: random.Random, difficulty: str):
    """Template: combine statistics from different articles."""
    datasets_pool = [
        {"study_name": "the Global Oceanic Temperature Survey",
         "org": "Marine Research Collective",
         "stat1_desc": "average sea surface temperature increase",
         "stat1_val": "1.8", "stat1_unit": "degrees Celsius",
         "stat2_desc": "coral reef coverage decline",
         "stat2_val": "34", "stat2_unit": "percent",
         "year": "2019", "region": "Indo-Pacific"},
        {"study_name": "the Urban Air Quality Index Report",
         "org": "Environmental Health Foundation",
         "stat1_desc": "particulate matter reduction in city centres",
         "stat1_val": "22", "stat1_unit": "percent",
         "stat2_desc": "respiratory hospital admissions decline",
         "stat2_val": "15", "stat2_unit": "percent",
         "year": "2021", "region": "Northern Europe"},
        {"study_name": "the Agricultural Productivity Assessment",
         "org": "International Crop Science Institute",
         "stat1_desc": "wheat yield increase through gene editing",
         "stat1_val": "41", "stat1_unit": "percent",
         "stat2_desc": "water usage reduction per hectare",
         "stat2_val": "27", "stat2_unit": "percent",
         "year": "2023", "region": "Sub-Saharan Africa"},
    ]

    dataset = rng.choice(datasets_pool)

    articles = []

    articles.append({
        "title": f"{dataset['org']} Annual Report {dataset['year']}",
        "body": (
            f"The {dataset['org']} released its comprehensive findings from "
            f"{dataset['study_name']} covering the {dataset['region']} region. "
            f"The report documented a {dataset['stat1_desc']} of "
            f"{dataset['stat1_val']} {dataset['stat1_unit']} over the study "
            f"period. Data was collected from 147 monitoring stations across "
            f"12 countries, making it the largest study of its kind."
        ),
    })

    articles.append({
        "title": f"Secondary Findings from {dataset['region']} Studies",
        "body": (
            f"In a companion paper based on the same data from "
            f"{dataset['study_name']}, researchers also found a "
            f"{dataset['stat2_desc']} of {dataset['stat2_val']} "
            f"{dataset['stat2_unit']}. This secondary finding was described as "
            f"'the most significant practical outcome' by the lead researcher. "
            f"The {dataset['org']} noted that the two findings were closely "
            f"correlated, suggesting a causal relationship."
        ),
    })

    # Distractor with different numbers
    articles.append({
        "title": f"Conflicting Reports from Adjacent Regions",
        "body": (
            f"A separate study covering regions adjacent to the "
            f"{dataset['region']} area reported different figures. Their "
            f"{dataset['stat1_desc']} was measured at "
            f"{int(dataset['stat1_val']) + rng.randint(3, 8)} "
            f"{dataset['stat1_unit']}, while the {dataset['stat2_desc']} was "
            f"only {int(dataset['stat2_val']) - rng.randint(5, 12)} "
            f"{dataset['stat2_unit']}. Methodological differences may account "
            f"for the discrepancy."
        ),
    })

    question = (
        f"According to {dataset['study_name']} conducted by the "
        f"{dataset['org']}, what was the {dataset['stat2_desc']} "
        f"in the {dataset['region']} region?"
    )
    answer = f"{dataset['stat2_val']} {dataset['stat2_unit']}"

    return articles, question, answer


def _make_biographical_crossref(rng: random.Random, difficulty: str):
    """Template: cross-reference biographical details across articles."""
    bios = [
        {"name": "Dr. Ingrid Solberg", "birth": "1932", "birth_place": "Bergen",
         "university": "Lund University", "degree_year": "1957",
         "achievement": "the first synthesis of a stable metallofullerene",
         "achievement_year": "1974", "mentor": "Prof. Karl-Erik Nilsson",
         "death": "2018", "death_place": "Stockholm"},
        {"name": "Prof. Kwame Asante", "birth": "1948", "birth_place": "Accra",
         "university": "Imperial College London", "degree_year": "1973",
         "achievement": "the development of drought-resistant cassava strains",
         "achievement_year": "1991", "mentor": "Dr. Margaret Thornton",
         "death": "2022", "death_place": "Nairobi"},
        {"name": "Dr. Mei-Ling Chen", "birth": "1960", "birth_place": "Taipei",
         "university": "Caltech", "degree_year": "1986",
         "achievement": "the first demonstration of quantum teleportation over 100km",
         "achievement_year": "2004", "mentor": "Prof. David Wineland",
         "death": "2020", "death_place": "Pasadena"},
    ]

    bio = rng.choice(bios)

    articles = []

    articles.append({
        "title": f"Pioneers of Modern Research",
        "body": (
            f"Born in {bio['birth_place']} in {bio['birth']}, {bio['name']} "
            f"showed early aptitude for science. They completed their doctorate "
            f"at {bio['university']} in {bio['degree_year']} under the supervision "
            f"of {bio['mentor']}, who would later describe them as 'the most "
            f"talented student I ever had the privilege of guiding.' After "
            f"graduation, {bio['name']} held positions at several major research "
            f"institutions before making their landmark contribution."
        ),
    })

    articles.append({
        "title": f"Breakthrough Achievements in the {bio['achievement_year'][:3]}0s",
        "body": (
            f"The decade saw remarkable advances across scientific disciplines. "
            f"In {bio['achievement_year']}, {bio['name']} accomplished "
            f"{bio['achievement']}, a feat that had eluded researchers for decades. "
            f"The work built on fundamental insights from {bio['name']}'s doctoral "
            f"research at {bio['university']} and drew on techniques developed "
            f"by {bio['mentor']}'s research group."
        ),
    })

    articles.append({
        "title": f"Obituaries: Notable Scientists of Recent Years",
        "body": (
            f"The scientific community mourned the loss of several distinguished "
            f"researchers in recent years. {bio['name']}, who passed away in "
            f"{bio['death_place']} in {bio['death']}, was remembered for "
            f"{bio['achievement']}. Colleagues described them as a tireless "
            f"advocate for international scientific collaboration."
        ),
    })

    # Distractor
    others = [b for b in bios if b is not bio]
    if others:
        d = rng.choice(others)
        articles.append({
            "title": f"Researchers from {d['birth_place']}",
            "body": (
                f"The city of {d['birth_place']} has produced many notable "
                f"scientists. {d['name']}, born in {d['birth']}, went on to "
                f"study at {d['university']}. Some sources have incorrectly "
                f"attributed {bio['achievement']} to {d['name']}, likely due "
                f"to the overlapping research areas and similar time periods."
            ),
        })

    question = (
        f"At which university did the scientist who accomplished "
        f"{bio['achievement']} earn their doctorate?"
    )
    answer = bio["university"]

    return articles, question, answer


def _make_technical_specification_hunt(rng: random.Random, difficulty: str):
    """Template: find specific technical specs buried in documentation."""
    specs = [
        {"system": "the Helios-7 satellite communication array",
         "manufacturer": "Orbital Dynamics Corporation",
         "launch_year": "2018",
         "spec_name": "maximum data throughput",
         "spec_value": "48.6 Gbps",
         "operating_param": "Ka-band frequency range",
         "orbit": "geostationary orbit at 35,786 km altitude"},
        {"system": "the DeepCore autonomous mining platform",
         "manufacturer": "Subsurface Robotics Inc.",
         "launch_year": "2020",
         "spec_name": "maximum operational depth",
         "spec_value": "3,400 metres",
         "operating_param": "pressurized titanium hull rated to 380 atmospheres",
         "orbit": "continental shelf deployments"},
        {"system": "the ArcticWatch environmental monitoring buoy network",
         "manufacturer": "Nordic Sensing Technologies",
         "launch_year": "2016",
         "spec_name": "battery endurance without solar recharge",
         "spec_value": "14 months",
         "operating_param": "polar winter conditions at -45 degrees Celsius",
         "orbit": "distributed across 200 locations in the Arctic Ocean"},
    ]

    spec = rng.choice(specs)

    articles = []

    articles.append({
        "title": f"{spec['manufacturer']} Product Catalogue",
        "body": (
            f"{spec['manufacturer']} has developed several advanced systems "
            f"for challenging operational environments. Their flagship product, "
            f"{spec['system']}, was first deployed in {spec['launch_year']}. "
            f"The system features {spec['operating_param']} and is designed for "
            f"{spec['orbit']}. Full technical specifications are available in "
            f"the engineering reference manual."
        ),
    })

    articles.append({
        "title": f"Technical Review: {spec['system'].replace('the ', '').title()}",
        "body": (
            f"An independent review of {spec['system']} confirmed a "
            f"{spec['spec_name']} of {spec['spec_value']} under standard "
            f"operating conditions. The review noted that this figure represents "
            f"a significant improvement over the previous generation. Testing was "
            f"conducted over a six-month period at three separate facilities. "
            f"The {spec['operating_param']} proved particularly effective in "
            f"the tested scenarios."
        ),
    })

    # Distractor with wrong spec
    articles.append({
        "title": f"Industry Comparisons: Next-Generation Systems",
        "body": (
            f"Competing manufacturers have released systems with varying "
            f"capabilities. One rival system claims a {spec['spec_name']} of "
            f"{spec['spec_value'].split()[0]}{'0' if spec['spec_value'][-1].isalpha() else '5'}"
            f" {spec['spec_value'].split()[-1] if len(spec['spec_value'].split()) > 1 else ''}, "
            f"though independent verification is pending. Industry analysts "
            f"note that direct comparisons are complicated by different testing "
            f"methodologies and operating conditions."
        ),
    })

    question = (
        f"What is the {spec['spec_name']} of {spec['system']} manufactured by "
        f"{spec['manufacturer']}?"
    )
    answer = spec["spec_value"]

    return articles, question, answer


def _make_causal_chain(rng: random.Random, difficulty: str):
    """Template: trace cause-and-effect through multiple articles."""
    chains = [
        {"cause": "the eruption of Mount Kelara in 1815",
         "effect1": "widespread crop failures across Southeast Asia in 1816",
         "effect1_detail": "rice yields dropped by 60 percent in the affected provinces",
         "effect2": "mass migration of farming communities to coastal regions",
         "effect2_detail": "an estimated 200,000 people relocated within two years",
         "effect3": "the development of terraced aquaculture systems",
         "effect3_detail": "fish production increased by 340 percent by 1825",
         "region": "the Indonesian archipelago"},
        {"cause": "the collapse of the Meridian Bank in 1929",
         "effect1": "withdrawal of funding from 12 polar research stations",
         "effect1_detail": "total defunding amounted to 4.2 million pounds sterling",
         "effect2": "abandonment of the Trans-Arctic Cable Project",
         "effect2_detail": "750 kilometres of cable had already been laid before cancellation",
         "effect3": "the formation of the International Polar Funding Cooperative",
         "effect3_detail": "18 nations contributed to a shared endowment of 12 million pounds",
         "region": "the Arctic and North Atlantic"},
        {"cause": "the accidental discovery of high-yield phosphor compounds in 1953",
         "effect1": "rapid commercialization of fluorescent lighting",
         "effect1_detail": "market adoption reached 40 percent of commercial buildings by 1960",
         "effect2": "significant reduction in industrial energy consumption",
         "effect2_detail": "energy savings estimated at 8.7 billion kilowatt-hours annually",
         "effect3": "the founding of the National Energy Efficiency Bureau",
         "effect3_detail": "established by executive order in 1962 with an initial budget of 50 million dollars",
         "region": "the United States"},
    ]

    chain = rng.choice(chains)

    articles = []

    articles.append({
        "title": f"Natural Disasters and Their Aftermath",
        "body": (
            f"The consequences of {chain['cause']} rippled across "
            f"{chain['region']} for decades. The immediate aftermath included "
            f"{chain['effect1']}: {chain['effect1_detail']}. Contemporary "
            f"accounts describe widespread hardship, though the long-term "
            f"adaptations proved remarkably innovative."
        ),
    })

    articles.append({
        "title": f"Population Movements and Economic Adaptation",
        "body": (
            f"As a direct consequence of the agricultural disruption in "
            f"{chain['region']}, {chain['effect2']} became inevitable. "
            f"Specifically, {chain['effect2_detail']}. Historians note that "
            f"this displacement, while traumatic, ultimately led to economic "
            f"diversification in the receiving communities."
        ),
    })

    articles.append({
        "title": f"Innovation Born from Crisis",
        "body": (
            f"The most lasting legacy of the upheaval in {chain['region']} was "
            f"{chain['effect3']}. {chain['effect3_detail'].capitalize()}. This "
            f"adaptive response demonstrated how communities can transform "
            f"catastrophic disruption into long-term opportunity. The innovation "
            f"ultimately spread beyond {chain['region']} and influenced similar "
            f"developments worldwide."
        ),
    })

    if difficulty in ("medium", "hard"):
        question = (
            f"What was the specific quantitative outcome of {chain['effect3']} "
            f"that resulted from the chain of events beginning with {chain['cause']}?"
        )
        answer = chain["effect3_detail"]
    else:
        question = (
            f"What was the direct consequence of {chain['cause']} on agriculture "
            f"in {chain['region']}?"
        )
        answer = chain["effect1_detail"]

    return articles, question, answer


# All template functions
_QUESTION_TEMPLATES = [
    _make_person_invention_award,
    _make_institution_founding_merger,
    _make_publication_citation_chain,
    _make_location_event_sequence,
    _make_compound_statistic,
    _make_biographical_crossref,
    _make_technical_specification_hunt,
    _make_causal_chain,
]


# ---------------------------------------------------------------------------
# Difficulty configuration
# ---------------------------------------------------------------------------

_DIFFICULTY_CONFIG = {
    "easy": {
        "target_corpus_chars": 30000,
        "num_filler_articles": 8,
        "num_distractor_copies": 0,
        "shuffle_aggressiveness": 0.3,
    },
    "medium": {
        "target_corpus_chars": 60000,
        "num_filler_articles": 18,
        "num_distractor_copies": 2,
        "shuffle_aggressiveness": 0.7,
    },
    "hard": {
        "target_corpus_chars": 100000,
        "num_filler_articles": 35,
        "num_distractor_copies": 4,
        "shuffle_aggressiveness": 1.0,
    },
}

_TOPIC_TO_POOL = {
    "science": _SCIENCE_ARTICLES,
    "history": _HISTORY_ARTICLES,
    "technology": _TECHNOLOGY_ARTICLES,
    "mixed": _MIXED_ARTICLES,
}


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class BrowseCompPlus:
    """BrowseComp-Plus style benchmark.

    Creates a large curated corpus (simulating web/research content) with
    questions that require deep navigation and cross-referencing to answer.
    Much harder than needle-in-haystack: answers require synthesis across
    multiple scattered references.

    The corpus is organized as multiple 'articles' with headers like
    ``=== Article: <title> ===``. Factual claims needed to answer the
    question are scattered across different articles, and distractor
    information (similar-sounding but incorrect facts) is included to
    make retrieval harder.
    """

    @classmethod
    def generate(
        cls,
        difficulty: str = "medium",
        topic: str = "science",
        seed: int = 42,
        template_index: int = -1,
    ) -> Tuple[str, str, str]:
        """Generate a BrowseComp-Plus instance.

        Args:
            difficulty: "easy", "medium", or "hard".
                - easy: answer in one place, moderate context (~30K chars).
                - medium: answer requires 2-3 references, large context (~60K chars).
                - hard: answer requires 4+ references, very large context (~100K chars)
                        with misleading distractor information.
            topic: "science", "history", "technology", or "mixed".
            seed: Random seed for reproducibility.
            template_index: Specific template to use (0-7). -1 for random.

        Returns:
            Tuple of (document, question, ground_truth).
        """
        if difficulty not in _DIFFICULTY_CONFIG:
            raise ValueError(
                f"Unknown difficulty '{difficulty}'. "
                f"Choose from: {list(_DIFFICULTY_CONFIG.keys())}"
            )
        if topic not in _TOPIC_TO_POOL:
            raise ValueError(
                f"Unknown topic '{topic}'. "
                f"Choose from: {list(_TOPIC_TO_POOL.keys())}"
            )

        rng = random.Random(seed)
        config = _DIFFICULTY_CONFIG[difficulty]
        filler_pool = _TOPIC_TO_POOL[topic]

        # Select question template
        if 0 <= template_index < len(_QUESTION_TEMPLATES):
            template_fn = _QUESTION_TEMPLATES[template_index]
        else:
            template_fn = rng.choice(_QUESTION_TEMPLATES)

        # Generate the question-specific articles and the question/answer
        question_articles, question, answer = template_fn(rng, difficulty)

        # Generate filler articles from the topic pool
        filler_articles = []
        pool = list(filler_pool)
        rng.shuffle(pool)
        for i in range(config["num_filler_articles"]):
            article = pool[i % len(pool)]
            # Slightly vary titles to avoid exact duplicates
            suffix = f" (Part {i // len(pool) + 1})" if i >= len(pool) else ""
            filler_articles.append({
                "title": article["title"] + suffix,
                "body": article["body"],
            })

        # Add extra distractor copies (for harder difficulties)
        distractor_articles = []
        for _ in range(config["num_distractor_copies"]):
            for qa in question_articles:
                # Create slightly modified versions of question articles
                distractor_articles.append({
                    "title": qa["title"] + " - Addendum",
                    "body": _add_noise(qa["body"], rng),
                })

        # Combine all articles
        all_articles = question_articles + filler_articles + distractor_articles

        # Shuffle based on aggressiveness
        if config["shuffle_aggressiveness"] >= 0.9:
            rng.shuffle(all_articles)
        elif config["shuffle_aggressiveness"] >= 0.5:
            # Partial shuffle: move question articles to random positions
            # but keep some locality
            non_q = [a for a in all_articles if a not in question_articles]
            rng.shuffle(non_q)
            merged = []
            q_positions = sorted(rng.sample(
                range(len(all_articles)),
                min(len(question_articles), len(all_articles))
            ))
            q_idx = 0
            n_idx = 0
            for i in range(len(all_articles)):
                if q_idx < len(q_positions) and i == q_positions[q_idx]:
                    merged.append(question_articles[q_idx])
                    q_idx += 1
                elif n_idx < len(non_q):
                    merged.append(non_q[n_idx])
                    n_idx += 1
            # Append any remaining
            while q_idx < len(question_articles):
                merged.append(question_articles[q_idx])
                q_idx += 1
            while n_idx < len(non_q):
                merged.append(non_q[n_idx])
                n_idx += 1
            all_articles = merged
        else:
            # Light shuffle: just interleave fillers between question articles
            rng.shuffle(filler_articles)
            merged = []
            fillers_per_gap = max(1, len(filler_articles) // (len(question_articles) + 1))
            fi = 0
            for qa in question_articles:
                for _ in range(fillers_per_gap):
                    if fi < len(filler_articles):
                        merged.append(filler_articles[fi])
                        fi += 1
                merged.append(qa)
            while fi < len(filler_articles):
                merged.append(filler_articles[fi])
                fi += 1
            merged.extend(distractor_articles)
            all_articles = merged

        # Build the corpus document
        corpus_parts = []
        for article in all_articles:
            corpus_parts.append(f"=== Article: {article['title']} ===\n\n{article['body']}")

        corpus = "\n\n" + "\n\n---\n\n".join(corpus_parts) + "\n"

        # Pad to target size if needed
        target_size = config["target_corpus_chars"]
        while len(corpus) < target_size:
            padding_article = rng.choice(filler_pool)
            pad_num = rng.randint(1, 999)
            pad_text = (
                f"\n\n---\n\n=== Article: {padding_article['title']} "
                f"(Supplementary Note {pad_num}) ===\n\n{padding_article['body']}"
            )
            corpus += pad_text

        return corpus, question, answer


def _add_noise(text: str, rng: random.Random) -> str:
    """Add minor modifications to text to create distractor variants."""
    sentences = text.split(". ")
    if len(sentences) > 2:
        # Remove a random sentence and add a disclaimer
        idx = rng.randint(0, len(sentences) - 1)
        sentences[idx] = (
            "Note: some details in this section have been updated from "
            "the original publication and may differ from earlier reports"
        )
    return ". ".join(sentences)
