"""
Dataset generators for RLM evaluation benchmarks.

Each generator creates synthetic (document, question, ground_truth) tuples
that test specific capabilities: long-context retrieval, multi-hop reasoning,
summarization, and code analysis.
"""

import random
import string
from typing import Dict, List, Tuple, Union


# ---------------------------------------------------------------------------
# Filler paragraph pool -- realistic diverse topics
# ---------------------------------------------------------------------------

_FILLER_PARAGRAPHS = [
    # Science
    (
        "The process of photosynthesis converts carbon dioxide and water into "
        "glucose and oxygen using sunlight as an energy source. Chlorophyll "
        "molecules in plant cells absorb light primarily in the blue and red "
        "wavelengths, reflecting green light back to our eyes. This biochemical "
        "pathway is responsible for producing the vast majority of oxygen in "
        "Earth's atmosphere and serves as the foundation of most food chains."
    ),
    (
        "Quantum entanglement describes a phenomenon where two or more particles "
        "become correlated in such a way that measuring the state of one "
        "instantaneously determines the state of the other, regardless of the "
        "distance separating them. Albert Einstein famously referred to this as "
        "spooky action at a distance. Modern quantum computing research relies "
        "heavily on entanglement to perform operations that classical computers "
        "cannot efficiently replicate."
    ),
    (
        "The human genome contains approximately 3.2 billion base pairs of DNA "
        "organized into 23 pairs of chromosomes. Only about 1.5 percent of the "
        "genome encodes proteins directly, while the remaining portions include "
        "regulatory sequences, non-coding RNA genes, introns, and regions whose "
        "functions are still being studied. The Human Genome Project completed "
        "its initial sequencing effort in 2003 after thirteen years of work."
    ),
    (
        "Plate tectonics explains the large-scale motion of Earth's lithosphere. "
        "The outer shell of the planet is divided into several rigid plates that "
        "float on the semi-fluid asthenosphere below. Where plates converge, one "
        "may be subducted beneath the other, forming deep ocean trenches and "
        "volcanic arcs. Divergent boundaries produce mid-ocean ridges where new "
        "crust is continuously created."
    ),
    # History
    (
        "The construction of the Great Wall of China spanned multiple dynasties "
        "over roughly two thousand years. The most well-preserved sections were "
        "built during the Ming Dynasty between the 14th and 17th centuries. "
        "Contrary to popular belief, the wall is not a single continuous "
        "structure but rather a network of walls, watchtowers, and natural "
        "barriers that collectively stretch over 20,000 kilometres."
    ),
    (
        "The Industrial Revolution began in Britain during the late 18th century "
        "and fundamentally transformed manufacturing, transportation, and social "
        "structures. Steam engines powered textile mills and locomotives, enabling "
        "mass production and rapid movement of goods. Urbanization accelerated as "
        "workers migrated from rural areas to factory towns, creating both "
        "economic opportunity and significant social challenges."
    ),
    (
        "Ancient Egypt's civilization flourished along the Nile River for over "
        "three millennia. The annual flooding of the Nile deposited fertile silt "
        "that supported agriculture in an otherwise arid landscape. Egyptian "
        "engineers built monumental structures including the pyramids at Giza, "
        "which served as royal tombs and remain among the most impressive "
        "architectural achievements in human history."
    ),
    (
        "The Roman Republic transitioned into the Roman Empire in 27 BCE when "
        "Octavian received the title Augustus from the Senate. At its height, "
        "the empire controlled territory spanning from Britain in the northwest "
        "to Mesopotamia in the southeast. Roman innovations in law, engineering, "
        "language, and governance left a lasting influence on Western civilization "
        "that persists to the present day."
    ),
    # Technology
    (
        "The development of the transistor at Bell Labs in 1947 marked a turning "
        "point in electronics. Transistors replaced vacuum tubes, enabling "
        "smaller, more reliable, and more energy-efficient circuits. This "
        "invention paved the way for integrated circuits and microprocessors, "
        "which became the building blocks of modern computing devices from "
        "smartphones to supercomputers."
    ),
    (
        "Machine learning algorithms detect patterns in data without being "
        "explicitly programmed for each specific task. Supervised learning "
        "trains models on labeled examples, while unsupervised learning finds "
        "hidden structures in unlabeled data. Reinforcement learning allows "
        "agents to learn optimal strategies through trial and error in an "
        "environment that provides rewards and penalties."
    ),
    (
        "The Internet evolved from ARPANET, a U.S. Department of Defense "
        "research project launched in the late 1960s. The introduction of TCP/IP "
        "protocols in the 1980s standardized communication between diverse "
        "networks. Tim Berners-Lee's invention of the World Wide Web in 1991 "
        "brought hyperlinked documents to a global audience and transformed "
        "commerce, communication, and entertainment."
    ),
    (
        "Blockchain technology maintains a distributed, tamper-resistant ledger "
        "of transactions across a network of computers. Each block contains a "
        "cryptographic hash of the previous block, creating an immutable chain. "
        "Originally developed as the underlying technology for Bitcoin, "
        "blockchain has since found applications in supply chain management, "
        "digital identity verification, and decentralized finance."
    ),
    # Nature
    (
        "Coral reefs support approximately 25 percent of all marine species "
        "despite covering less than one percent of the ocean floor. These "
        "underwater ecosystems are built by colonies of tiny animals called "
        "coral polyps that secrete calcium carbonate skeletons over thousands "
        "of years. Rising ocean temperatures and acidification threaten reefs "
        "worldwide, causing mass bleaching events with increasing frequency."
    ),
    (
        "Migration patterns of monarch butterflies span up to 4,500 kilometres "
        "from breeding grounds in the northeastern United States and Canada to "
        "overwintering sites in central Mexico. Individual butterflies navigate "
        "using a time-compensated sun compass located in their antennae. The "
        "multi-generational journey means that no single butterfly completes "
        "the entire round trip."
    ),
    (
        "The Amazon rainforest produces roughly 20 percent of the world's "
        "oxygen and houses an estimated ten percent of all known species. Its "
        "canopy is so dense that rainfall can take ten minutes to reach the "
        "forest floor. Indigenous communities have inhabited the Amazon for "
        "thousands of years, developing sophisticated knowledge of medicinal "
        "plants and sustainable land management practices."
    ),
    (
        "Volcanic eruptions release magma, gases, and ash from beneath Earth's "
        "crust through openings called vents. The viscosity of the magma "
        "determines the eruption style: low-viscosity basaltic lava produces "
        "gentle effusive eruptions, while high-viscosity rhyolitic magma can "
        "lead to explosive events. Major eruptions can alter global climate by "
        "injecting sulfur dioxide into the stratosphere."
    ),
    # Culture and Society
    (
        "The invention of the printing press by Johannes Gutenberg around 1440 "
        "revolutionized the distribution of knowledge in Europe. By enabling "
        "mass production of books, the press reduced costs and increased "
        "literacy rates. It played a crucial role in the Protestant Reformation, "
        "the Scientific Revolution, and the eventual development of modern "
        "democratic societies."
    ),
    (
        "Jazz music originated in the African American communities of New Orleans "
        "in the late 19th and early 20th centuries. It blended elements of blues, "
        "ragtime, and brass band traditions with improvisational techniques. "
        "Artists like Louis Armstrong, Duke Ellington, and Miles Davis pushed "
        "the genre's boundaries, influencing countless other musical styles "
        "around the world."
    ),
    (
        "The Olympic Games trace their origins to ancient Greece, where athletic "
        "competitions were held at Olympia every four years starting in 776 BCE. "
        "The modern Olympic movement was revived by Pierre de Coubertin in 1896 "
        "with the first games in Athens. Today the Olympics bring together "
        "thousands of athletes from over 200 nations in a celebration of sport "
        "and international cooperation."
    ),
    (
        "Traditional Japanese tea ceremony, known as chanoyu, is a ritualized "
        "preparation and serving of matcha green tea. Rooted in Zen Buddhist "
        "philosophy, the ceremony emphasizes harmony, respect, purity, and "
        "tranquility. Every aspect of the ceremony from the arrangement of "
        "flowers to the selection of utensils is carefully considered to create "
        "an aesthetic experience for host and guest alike."
    ),
]


def _pick_fillers(num_paragraphs: int, rng: random.Random) -> List[str]:
    """Select filler paragraphs, cycling through the pool as needed."""
    pool = list(_FILLER_PARAGRAPHS)
    rng.shuffle(pool)
    fillers = []
    for i in range(num_paragraphs):
        fillers.append(pool[i % len(pool)])
    return fillers


# ---------------------------------------------------------------------------
# 1. Needle-in-Haystack
# ---------------------------------------------------------------------------

class NeedleInHaystack:
    """
    Parameterized needle-in-haystack benchmark.

    Embeds a single "needle" (a hidden fact) inside a long document of
    realistic filler paragraphs, then asks the model to retrieve it.
    """

    _NEEDLE_TEMPLATES: Dict[str, Tuple[str, str, str]] = {
        # (needle_sentence_template, question, answer_extractor_hint)
        "code": (
            "IMPORTANT: The secret verification code is {value}. Remember this code.",
            "What is the secret verification code mentioned in the document?",
            "{value}",
        ),
        "number": (
            "Note: The hidden number referenced in the internal audit is {value}.",
            "What is the hidden number mentioned in the internal audit?",
            "{value}",
        ),
        "name": (
            "Confidential: The undercover agent's real name is {value}.",
            "What is the undercover agent's real name mentioned in the document?",
            "{value}",
        ),
        "fact": (
            "Key finding: Researchers discovered that {value}.",
            "What was the key finding that researchers discovered?",
            "{value}",
        ),
    }

    _NEEDLE_VALUES: Dict[str, List[str]] = {
        "code": [
            "ALPHA-7749-XRAY", "BRAVO-3382-ZULU", "DELTA-9156-FOXT",
            "ECHO-4428-LIMA", "GOLF-6613-PAPA", "HOTEL-8871-SIER",
        ],
        "number": [
            "8675309", "3141592", "2718281", "1618033", "6022140", "2997924",
        ],
        "name": [
            "Evelyn Hartwell", "Marcus Thornberry", "Priya Chandrasekar",
            "Dmitri Volkov", "Amara Okonkwo", "Liam Fitzpatrick",
        ],
        "fact": [
            "the Mariana Trench contains microbial life that metabolizes sulfur compounds at extreme pressures",
            "a previously unknown high-temperature superconductor operates at 15 degrees Celsius",
            "ancient Polynesian navigators used bioluminescent plankton patterns to chart ocean currents",
            "the enzyme telomerase can be reactivated in dormant stem cells using specific RNA sequences",
        ],
    }

    @classmethod
    def generate(
        cls,
        num_paragraphs: int = 20,
        needle_position: float = 0.5,
        needle_type: str = "code",
        seed: int = 42,
    ) -> Tuple[str, str, str]:
        """
        Generate a needle-in-haystack instance.

        Args:
            num_paragraphs: Total number of paragraphs in the document.
            needle_position: Where to place the needle (0.0 = beginning,
                1.0 = end). The needle paragraph is inserted at
                ``int(needle_position * num_paragraphs)``.
            needle_type: One of "code", "number", "name", "fact".
            seed: Random seed for reproducibility.

        Returns:
            (document, question, ground_truth)
        """
        if needle_type not in cls._NEEDLE_TEMPLATES:
            raise ValueError(
                f"Unknown needle_type '{needle_type}'. "
                f"Choose from {list(cls._NEEDLE_TEMPLATES.keys())}."
            )

        rng = random.Random(seed)
        template, question, answer_tmpl = cls._NEEDLE_TEMPLATES[needle_type]
        value = rng.choice(cls._NEEDLE_VALUES[needle_type])

        needle_sentence = template.format(value=value)
        ground_truth = answer_tmpl.format(value=value)

        fillers = _pick_fillers(num_paragraphs, rng)

        # Determine insertion index
        insert_idx = max(0, min(int(needle_position * num_paragraphs), num_paragraphs))

        # Build a paragraph that wraps the needle in some filler context
        wrapper_para = (
            "In a supplementary appendix attached to the document, the following "
            "note was included among other administrative records. " + needle_sentence
            + " This note was filed alongside routine correspondence and may be "
            "easy to overlook amidst the surrounding material."
        )

        paragraphs = fillers[:insert_idx] + [wrapper_para] + fillers[insert_idx:]

        document = "\n\n".join(paragraphs)
        return document, question, ground_truth


# ---------------------------------------------------------------------------
# 2. Multi-Hop QA
# ---------------------------------------------------------------------------

class MultiHopQA:
    """
    Multi-hop reasoning benchmark.

    Creates a document with N facts scattered throughout filler text.
    The question requires combining 2-3 facts to produce the answer.
    """

    _FACT_CHAINS = [
        # Each entry: (list_of_facts, question_template, answer_template)
        # 2-hop chain
        {
            "facts": [
                "Dr. Helena Zhao leads the Titan Research Group at Meridian University.",
                "The Titan Research Group published a breakthrough paper on carbon nanotube batteries in 2024.",
            ],
            "question": "Who led the group that published the breakthrough paper on carbon nanotube batteries in 2024?",
            "answer": "Dr. Helena Zhao",
            "hops": 2,
        },
        {
            "facts": [
                "The Cerulean Project is funded by the National Advanced Sciences Foundation.",
                "The National Advanced Sciences Foundation is headquartered in Geneva, Switzerland.",
            ],
            "question": "In which city is the organization that funds the Cerulean Project headquartered?",
            "answer": "Geneva, Switzerland",
            "hops": 2,
        },
        {
            "facts": [
                "The mineral Voskovite was first discovered in the Kharkov Basin.",
                "The Kharkov Basin is located in the eastern region of the fictional country of Valdoria.",
            ],
            "question": "In which country is the location where Voskovite was first discovered?",
            "answer": "Valdoria",
            "hops": 2,
        },
        # 3-hop chains
        {
            "facts": [
                "Agent Foxglove's handler is known only by the codename Wintermute.",
                "Wintermute operates out of a safehouse on Linden Street in Prague.",
                "The Linden Street safehouse was originally established by the Aurora Network in 1987.",
            ],
            "question": "Which organization originally established the safehouse where Agent Foxglove's handler operates?",
            "answer": "the Aurora Network",
            "hops": 3,
        },
        {
            "facts": [
                "The Axiom-9 satellite was launched by Peregrine Aerospace.",
                "Peregrine Aerospace uses rocket engines designed by Volkov Propulsion Systems.",
                "Volkov Propulsion Systems is a subsidiary of Orion Industrial Holdings.",
            ],
            "question": "Which parent company owns the designer of the rocket engines used to launch the Axiom-9 satellite?",
            "answer": "Orion Industrial Holdings",
            "hops": 3,
        },
        {
            "facts": [
                "Professor Anika Larsen invented the Resonance Mapping technique.",
                "Resonance Mapping was first applied to study the neural pathways of the octopus.",
                "The octopus neural pathway study was published in the Journal of Comparative Neurology in 2023.",
            ],
            "question": "In which journal was the study that first applied Professor Larsen's Resonance Mapping technique published?",
            "answer": "the Journal of Comparative Neurology",
            "hops": 3,
        },
    ]

    @classmethod
    def generate(
        cls,
        num_facts: int = 3,
        num_hops: int = 2,
        num_filler_paragraphs: int = 15,
        seed: int = 42,
    ) -> Tuple[str, str, str]:
        """
        Generate a multi-hop QA instance.

        Args:
            num_facts: Minimum facts in the chain (used to filter candidates).
            num_hops: Number of reasoning hops required (2 or 3).
            num_filler_paragraphs: Number of filler paragraphs to pad the document.
            seed: Random seed for reproducibility.

        Returns:
            (document, question, ground_truth)
        """
        rng = random.Random(seed)

        # Select a chain matching the requested hop count
        candidates = [c for c in cls._FACT_CHAINS if c["hops"] == num_hops]
        if not candidates:
            candidates = cls._FACT_CHAINS
        chain = rng.choice(candidates)

        facts = chain["facts"]
        question = chain["question"]
        ground_truth = chain["answer"]

        fillers = _pick_fillers(num_filler_paragraphs, rng)

        # Scatter facts evenly through the document
        all_paragraphs = list(fillers)
        fact_positions = sorted(
            rng.sample(range(len(all_paragraphs) + 1), min(len(facts), len(all_paragraphs) + 1))
        )
        # Insert facts in reverse order to preserve indices
        for fact, pos in zip(reversed(facts), reversed(fact_positions)):
            fact_para = (
                "According to internal records and verified documentation: " + fact
                + " This information has been confirmed by multiple independent sources."
            )
            all_paragraphs.insert(pos, fact_para)

        document = "\n\n".join(all_paragraphs)
        return document, question, ground_truth


# ---------------------------------------------------------------------------
# 3. Summarization Task
# ---------------------------------------------------------------------------

class SummarizationTask:
    """
    Long document summarization benchmark.

    Generates a document with N key points buried in verbose filler text.
    The question asks the model to list all key points.
    """

    _KEY_POINT_POOL = [
        "Annual revenue increased by 23 percent compared to the previous fiscal year.",
        "The company plans to open 15 new regional offices across Southeast Asia by Q3.",
        "Customer retention rates improved from 72 percent to 89 percent after the platform redesign.",
        "A critical vulnerability in the authentication module was patched in version 4.2.1.",
        "The board approved a $50 million investment in renewable energy infrastructure.",
        "Employee satisfaction scores reached an all-time high of 4.6 out of 5.0.",
        "The new supply chain optimization reduced delivery times by an average of 3.2 days.",
        "Research and development spending will increase by 18 percent in the next budget cycle.",
        "Three senior leadership positions were restructured to improve cross-departmental coordination.",
        "The pilot program for AI-assisted diagnostics reduced false positive rates by 41 percent.",
        "International partnerships expanded to include collaborations with 12 additional universities.",
        "The data migration to cloud infrastructure was completed two weeks ahead of schedule.",
    ]

    _VERBOSE_WRAPPERS = [
        (
            "During the quarterly review meeting, several department heads presented "
            "updates on their respective areas. Among the many topics discussed, one "
            "particularly noteworthy development was reported: {point} This finding "
            "generated considerable discussion among the attendees, who debated its "
            "implications for the upcoming fiscal period."
        ),
        (
            "In a detailed memorandum circulated to all senior staff members, the "
            "following observation was highlighted as having strategic significance: "
            "{point} The memorandum went on to discuss various operational "
            "considerations and procedural adjustments that might be warranted."
        ),
        (
            "An analysis conducted by the internal strategy team uncovered a number "
            "of trends, the most impactful of which can be summarized as follows: "
            "{point} The team recommended further investigation to understand the "
            "underlying drivers of this outcome."
        ),
        (
            "Buried within the appendix of the annual report, a brief section noted "
            "the following result: {point} While this appeared alongside numerous "
            "other statistics and charts, its significance should not be understated."
        ),
    ]

    @classmethod
    def generate(
        cls,
        num_key_points: int = 5,
        filler_ratio: float = 3.0,
        seed: int = 42,
    ) -> Tuple[str, str, List[str]]:
        """
        Generate a summarization task instance.

        Args:
            num_key_points: Number of key points to embed.
            filler_ratio: Ratio of filler paragraphs to key-point paragraphs.
            seed: Random seed for reproducibility.

        Returns:
            (document, question, ground_truth_points) where ground_truth_points
            is a list of the key point strings.
        """
        rng = random.Random(seed)

        num_key_points = min(num_key_points, len(cls._KEY_POINT_POOL))
        key_points = rng.sample(cls._KEY_POINT_POOL, num_key_points)

        num_fillers = max(1, int(num_key_points * filler_ratio))
        fillers = _pick_fillers(num_fillers, rng)

        # Wrap each key point in verbose context
        key_paragraphs = []
        for i, point in enumerate(key_points):
            wrapper = cls._VERBOSE_WRAPPERS[i % len(cls._VERBOSE_WRAPPERS)]
            key_paragraphs.append(wrapper.format(point=point))

        # Interleave key paragraphs among fillers
        all_paragraphs = list(fillers)
        positions = sorted(rng.sample(
            range(len(all_paragraphs) + 1),
            min(num_key_points, len(all_paragraphs) + 1),
        ))
        for para, pos in zip(reversed(key_paragraphs), reversed(positions)):
            all_paragraphs.insert(pos, para)

        # Append remaining key paragraphs if we ran out of positions
        remaining = key_paragraphs[len(positions):]
        for para in remaining:
            idx = rng.randint(0, len(all_paragraphs))
            all_paragraphs.insert(idx, para)

        document = "\n\n".join(all_paragraphs)
        question = (
            "Please list all key findings, decisions, and important data points "
            "mentioned in this document. Provide each point as a separate item."
        )
        return document, question, key_points


# ---------------------------------------------------------------------------
# 4. Code Repo Task
# ---------------------------------------------------------------------------

class CodeRepoTask:
    """
    Simulated code repository analysis benchmark.

    Generates a fake codebase as a single string with multiple "files",
    then hides a bug or pattern across files for the model to find.
    """

    _BUG_GENERATORS = {}  # populated by _register_bug

    @classmethod
    def _register_bug(cls, bug_type: str):
        """Decorator to register a bug generator."""
        def decorator(fn):
            cls._BUG_GENERATORS[bug_type] = fn
            return fn
        return decorator

    @classmethod
    def generate(
        cls,
        num_files: int = 5,
        bug_type: str = "off_by_one",
        seed: int = 42,
    ) -> Tuple[str, str, str]:
        """
        Generate a code repository analysis task.

        Args:
            num_files: Number of "files" in the simulated codebase.
            bug_type: Type of hidden bug. One of "off_by_one",
                "null_reference", "race_condition", "type_mismatch".
            seed: Random seed for reproducibility.

        Returns:
            (document, question, ground_truth)
        """
        if bug_type not in cls._BUG_GENERATORS:
            raise ValueError(
                f"Unknown bug_type '{bug_type}'. "
                f"Choose from {list(cls._BUG_GENERATORS.keys())}."
            )
        rng = random.Random(seed)
        return cls._BUG_GENERATORS[bug_type](cls, num_files, rng)

    def _gen_off_by_one(self, num_files: int, rng: random.Random) -> Tuple[str, str, str]:
        """Generate a codebase with an off-by-one error."""
        bug_file_idx = rng.randint(1, max(1, num_files - 1))
        files = []

        # models.py - data model
        files.append((
            "models.py",
            '"""\nData models for the inventory system.\n"""\n\n\n'
            "class Product:\n"
            "    def __init__(self, product_id: int, name: str, price: float, quantity: int):\n"
            "        self.product_id = product_id\n"
            "        self.name = name\n"
            "        self.price = price\n"
            "        self.quantity = quantity\n"
            "\n"
            "    def __repr__(self):\n"
            '        return f"Product({self.product_id}, {self.name}, ${self.price})"\n'
        ))

        # database.py - storage layer
        files.append((
            "database.py",
            '"""\nIn-memory database for products.\n"""\n\n'
            "from models import Product\n\n\n"
            "class ProductDatabase:\n"
            "    def __init__(self):\n"
            "        self.products = []  # 0-indexed list of Product objects\n"
            "\n"
            "    def add_product(self, product: Product):\n"
            "        self.products.append(product)\n"
            "\n"
            "    def get_product(self, index: int) -> Product:\n"
            '        """Retrieve product by 0-based index."""\n'
            "        return self.products[index]\n"
            "\n"
            "    def count(self) -> int:\n"
            "        return len(self.products)\n"
        ))

        # processing.py - the buggy file (iterates with <= instead of <)
        files.append((
            "processing.py",
            '"""\nBatch processing utilities for inventory operations.\n"""\n\n'
            "from database import ProductDatabase\n\n\n"
            "def calculate_total_value(db: ProductDatabase) -> float:\n"
            '    """Calculate the total value of all products in the database."""\n'
            "    total = 0.0\n"
            "    # BUG: should be range(db.count()) or range(0, db.count())\n"
            "    # Using <= causes an IndexError on the last iteration\n"
            "    for i in range(0, db.count() + 1):  # off-by-one: iterates one past the end\n"
            "        product = db.get_product(i)\n"
            "        total += product.price * product.quantity\n"
            "    return total\n"
            "\n\n"
            "def find_expensive_products(db: ProductDatabase, threshold: float):\n"
            '    """Return products with price above threshold."""\n'
            "    results = []\n"
            "    for i in range(db.count()):\n"
            "        product = db.get_product(i)\n"
            "        if product.price > threshold:\n"
            "            results.append(product)\n"
            "    return results\n"
        ))

        # Add filler utility files
        filler_files = [
            (
                "utils.py",
                '"""\nGeneral utility functions.\n"""\n\n'
                "import json\nimport os\n\n\n"
                "def load_config(path: str) -> dict:\n"
                '    """Load JSON configuration file."""\n'
                '    with open(path, "r") as f:\n'
                "        return json.load(f)\n"
                "\n\n"
                "def ensure_directory(path: str):\n"
                '    """Create directory if it does not exist."""\n'
                "    os.makedirs(path, exist_ok=True)\n"
            ),
            (
                "api.py",
                '"""\nREST API endpoints for the inventory service.\n"""\n\n'
                "from database import ProductDatabase\nfrom processing import calculate_total_value\n\n\n"
                "def handle_get_total(db: ProductDatabase) -> dict:\n"
                '    """API handler for GET /total endpoint."""\n'
                "    try:\n"
                "        total = calculate_total_value(db)\n"
                '        return {"status": "ok", "total_value": total}\n'
                "    except Exception as e:\n"
                '        return {"status": "error", "message": str(e)}\n'
            ),
            (
                "tests.py",
                '"""\nUnit tests for the inventory system.\n"""\n\n'
                "from models import Product\nfrom database import ProductDatabase\n\n\n"
                "def test_add_product():\n"
                "    db = ProductDatabase()\n"
                '    db.add_product(Product(1, "Widget", 9.99, 100))\n'
                "    assert db.count() == 1\n"
                "\n\n"
                "def test_get_product():\n"
                "    db = ProductDatabase()\n"
                '    db.add_product(Product(1, "Widget", 9.99, 100))\n'
                "    p = db.get_product(0)\n"
                '    assert p.name == "Widget"\n'
            ),
            (
                "logging_config.py",
                '"""\nLogging configuration.\n"""\n\n'
                "import logging\n\n\n"
                "def setup_logging(level=logging.INFO):\n"
                '    """Configure application-wide logging."""\n'
                "    logging.basicConfig(\n"
                '        level=level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"\n'
                "    )\n"
                '    return logging.getLogger("inventory")\n'
            ),
        ]

        # Fill to requested number of files
        for i in range(num_files - 3):
            if i < len(filler_files):
                files.append(filler_files[i])
            else:
                files.append((
                    f"module_{i}.py",
                    f'"""\nAdditional module {i}.\n"""\n\n'
                    f"def helper_{i}(x):\n"
                    f"    return x * {i + 2}\n"
                ))

        rng.shuffle(files)

        # Build the document
        parts = []
        for filename, content in files:
            parts.append(f"===== FILE: {filename} =====\n{content}")
        document = "\n\n".join(parts)

        question = (
            "Review this codebase carefully and identify any bugs. "
            "What is the bug, which file is it in, and how should it be fixed?"
        )
        ground_truth = (
            "off-by-one error in processing.py in the calculate_total_value function: "
            "range(0, db.count() + 1) should be range(0, db.count()) or range(db.count()) "
            "because the + 1 causes an IndexError by accessing one index past the end of the list"
        )

        return document, question, ground_truth

    def _gen_null_reference(self, num_files: int, rng: random.Random) -> Tuple[str, str, str]:
        """Generate a codebase with a null/None reference bug."""
        files = []

        files.append((
            "user.py",
            '"""\nUser model.\n"""\n\n\n'
            "class User:\n"
            "    def __init__(self, user_id: int, name: str, email: str = None):\n"
            "        self.user_id = user_id\n"
            "        self.name = name\n"
            "        self.email = email  # Can be None if user hasn't set an email\n"
            "\n"
            "    def get_domain(self) -> str:\n"
            '        """Extract domain from email address."""\n'
            "        # BUG: does not check if self.email is None before calling split\n"
            '        return self.email.split("@")[1]\n'
        ))

        files.append((
            "user_service.py",
            '"""\nUser service layer.\n"""\n\n'
            "from user import User\n\n\n"
            "class UserService:\n"
            "    def __init__(self):\n"
            "        self.users = {}\n"
            "\n"
            "    def register(self, user_id: int, name: str, email: str = None):\n"
            "        self.users[user_id] = User(user_id, name, email)\n"
            "\n"
            "    def get_user_domain(self, user_id: int) -> str:\n"
            "        user = self.users.get(user_id)\n"
            "        if user:\n"
            "            return user.get_domain()\n"
            '        return "unknown"\n'
        ))

        files.append((
            "notification.py",
            '"""\nNotification system.\n"""\n\n'
            "from user_service import UserService\n\n\n"
            "def send_welcome_email(service: UserService, user_id: int):\n"
            '    """Send welcome email to a new user."""\n'
            "    domain = service.get_user_domain(user_id)\n"
            '    print(f"Sending welcome email to user {user_id} at domain {domain}")\n'
        ))

        filler_files = [
            (
                "config.py",
                '"""\nApplication configuration.\n"""\n\n'
                "DATABASE_URL = \"sqlite:///app.db\"\n"
                "DEBUG = True\n"
                "SECRET_KEY = \"change-me-in-production\"\n"
            ),
            (
                "validators.py",
                '"""\nInput validators.\n"""\n\n'
                "import re\n\n\n"
                "def validate_name(name: str) -> bool:\n"
                "    return bool(name) and len(name) <= 100\n"
                "\n\n"
                "def validate_email(email: str) -> bool:\n"
                '    pattern = r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\\.[a-zA-Z0-9-.]+$"\n'
                "    return bool(re.match(pattern, email))\n"
            ),
        ]

        for i in range(num_files - 3):
            if i < len(filler_files):
                files.append(filler_files[i])
            else:
                files.append((
                    f"helper_{i}.py",
                    f'"""\nHelper module {i}.\n"""\n\n'
                    f"def transform_{i}(data):\n"
                    f"    return [x * {i + 1} for x in data]\n"
                ))

        rng.shuffle(files)

        parts = []
        for filename, content in files:
            parts.append(f"===== FILE: {filename} =====\n{content}")
        document = "\n\n".join(parts)

        question = (
            "Review this codebase and identify any bugs that could cause a runtime error. "
            "Which file contains the bug, what is the bug, and how should it be fixed?"
        )
        ground_truth = (
            "null reference bug in user.py in the get_domain method: "
            "self.email can be None (email parameter defaults to None) but "
            "get_domain calls self.email.split('@') without checking for None first, "
            "which will raise an AttributeError"
        )

        return document, question, ground_truth

    def _gen_race_condition(self, num_files: int, rng: random.Random) -> Tuple[str, str, str]:
        """Generate a codebase with a race condition bug."""
        files = []

        files.append((
            "counter.py",
            '"""\nShared counter module.\n"""\n\n'
            "import threading\n\n\n"
            "class SharedCounter:\n"
            "    def __init__(self):\n"
            "        self.value = 0\n"
            "        # NOTE: no lock is used to protect self.value\n"
            "\n"
            "    def increment(self):\n"
            '        """Increment the counter by 1."""\n'
            "        # BUG: read-modify-write without synchronization\n"
            "        current = self.value\n"
            "        self.value = current + 1\n"
            "\n"
            "    def get(self) -> int:\n"
            "        return self.value\n"
        ))

        files.append((
            "worker.py",
            '"""\nWorker threads that use the shared counter.\n"""\n\n'
            "import threading\nfrom counter import SharedCounter\n\n\n"
            "def worker_task(counter: SharedCounter, iterations: int):\n"
            '    """Each worker increments the counter many times."""\n'
            "    for _ in range(iterations):\n"
            "        counter.increment()\n"
            "\n\n"
            "def run_workers(num_workers: int = 4, iterations: int = 100000):\n"
            '    """Spawn multiple worker threads."""\n'
            "    counter = SharedCounter()\n"
            "    threads = []\n"
            "    for _ in range(num_workers):\n"
            "        t = threading.Thread(target=worker_task, args=(counter, iterations))\n"
            "        threads.append(t)\n"
            "        t.start()\n"
            "    for t in threads:\n"
            "        t.join()\n"
            "    expected = num_workers * iterations\n"
            "    actual = counter.get()\n"
            '    print(f"Expected: {expected}, Actual: {actual}")\n'
            "    return actual\n"
        ))

        filler_files = [
            (
                "logger.py",
                '"""\nSimple file logger.\n"""\n\n'
                "import datetime\n\n\n"
                "def log(message: str, level: str = \"INFO\"):\n"
                "    timestamp = datetime.datetime.now().isoformat()\n"
                '    print(f"[{timestamp}] {level}: {message}")\n'
            ),
            (
                "scheduler.py",
                '"""\nTask scheduler.\n"""\n\n'
                "import time\n\n\n"
                "class Scheduler:\n"
                "    def __init__(self):\n"
                "        self.tasks = []\n"
                "\n"
                "    def add_task(self, fn, delay: float):\n"
                "        self.tasks.append((fn, delay))\n"
                "\n"
                "    def run_all(self):\n"
                "        for fn, delay in self.tasks:\n"
                "            time.sleep(delay)\n"
                "            fn()\n"
            ),
            (
                "main.py",
                '"""\nApplication entry point.\n"""\n\n'
                "from worker import run_workers\n\n\n"
                'if __name__ == "__main__":\n'
                "    result = run_workers(num_workers=8, iterations=500000)\n"
                '    print(f"Final counter value: {result}")\n'
            ),
        ]

        for i in range(num_files - 2):
            if i < len(filler_files):
                files.append(filler_files[i])
            else:
                files.append((
                    f"extra_{i}.py",
                    f'"""\nExtra module {i}.\n"""\n\n'
                    f"VALUE_{i} = {rng.randint(1, 100)}\n"
                ))

        rng.shuffle(files)

        parts = []
        for filename, content in files:
            parts.append(f"===== FILE: {filename} =====\n{content}")
        document = "\n\n".join(parts)

        question = (
            "Analyze this concurrent codebase. Is there a concurrency bug? "
            "If so, which file contains it, what is the bug, and how should it be fixed?"
        )
        ground_truth = (
            "race condition in counter.py in the SharedCounter.increment method: "
            "the read-modify-write sequence (current = self.value; self.value = current + 1) "
            "is not atomic and has no lock protection, so concurrent threads can overwrite "
            "each other's increments. Fix by adding a threading.Lock."
        )

        return document, question, ground_truth

    def _gen_type_mismatch(self, num_files: int, rng: random.Random) -> Tuple[str, str, str]:
        """Generate a codebase with a type mismatch bug."""
        files = []

        files.append((
            "data_loader.py",
            '"""\nData loading utilities.\n"""\n\n\n'
            "def load_scores(filepath: str) -> list:\n"
            '    """Load student scores from a CSV file.\n\n'
            "    Returns a list of score strings (as read from file).\n"
            '    """\n'
            "    # Simulated: in practice reads from file\n"
            '    return ["85", "92", "78", "95", "88"]  # Returns strings, not ints\n'
        ))

        files.append((
            "analytics.py",
            '"""\nAnalytics module for student scores.\n"""\n\n'
            "from data_loader import load_scores\n\n\n"
            "def compute_average(filepath: str) -> float:\n"
            '    """Compute average of student scores."""\n'
            "    scores = load_scores(filepath)\n"
            "    # BUG: scores are strings, so sum() concatenates instead of adding\n"
            "    # and division will fail with TypeError\n"
            "    total = sum(scores)  # This will raise TypeError: unsupported operand type(s)\n"
            "    return total / len(scores)\n"
            "\n\n"
            "def get_top_score(filepath: str):\n"
            '    """Get the highest score."""\n'
            "    scores = load_scores(filepath)\n"
            "    # BUG: max of strings gives lexicographic max, not numeric max\n"
            '    # e.g., max(["9", "85"]) returns "9" not "85"\n'
            "    return max(scores)\n"
        ))

        filler_files = [
            (
                "report.py",
                '"""\nReport generation.\n"""\n\n\n'
                "def generate_report(title: str, data: dict) -> str:\n"
                '    lines = [f"=== {title} ==="]\n'
                "    for key, value in data.items():\n"
                '        lines.append(f"  {key}: {value}")\n'
                '    return "\\n".join(lines)\n'
            ),
            (
                "export.py",
                '"""\nData export utilities.\n"""\n\n'
                "import json\n\n\n"
                "def export_to_json(data: dict, filepath: str):\n"
                '    with open(filepath, "w") as f:\n'
                "        json.dump(data, f, indent=2)\n"
            ),
        ]

        for i in range(num_files - 2):
            if i < len(filler_files):
                files.append(filler_files[i])
            else:
                files.append((
                    f"util_{i}.py",
                    f'"""\nUtility module {i}.\n"""\n\n'
                    f"CONSTANT_{i} = {rng.random():.4f}\n"
                ))

        rng.shuffle(files)

        parts = []
        for filename, content in files:
            parts.append(f"===== FILE: {filename} =====\n{content}")
        document = "\n\n".join(parts)

        question = (
            "Review this codebase for type-related bugs. Which file has the bug, "
            "what is it, and how should it be fixed?"
        )
        ground_truth = (
            "type mismatch bug in analytics.py: load_scores returns a list of strings "
            "but compute_average calls sum() on them which raises TypeError, and "
            "get_top_score uses max() which gives lexicographic ordering instead of "
            "numeric. Fix by converting strings to integers: scores = [int(s) for s in load_scores(filepath)]"
        )

        return document, question, ground_truth


# Register bug generators
CodeRepoTask._BUG_GENERATORS["off_by_one"] = CodeRepoTask._gen_off_by_one
CodeRepoTask._BUG_GENERATORS["null_reference"] = CodeRepoTask._gen_null_reference
CodeRepoTask._BUG_GENERATORS["race_condition"] = CodeRepoTask._gen_race_condition
CodeRepoTask._BUG_GENERATORS["type_mismatch"] = CodeRepoTask._gen_type_mismatch
