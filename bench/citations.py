"""Prior art, as verified: the only source of a number on a generated page that is not ours.

Every entry was checked on 2026-12-05 against the paper's arXiv abstract page, and every quoted
figure against its HTML full text (the section is named). A generated page cites with
``[cited: arXiv <id>]``; ``scripts/check_numbers.py`` accepts a number in a cited sentence only if
it is one of that citation's ``figures``, so a figure cannot drift from its source unnoticed.

Two corrections to BUILD_SPEC §3 came out of the check. The stratification preprint's "~8%" is
a bound it derives from prevalence (§4), not a measurement. ToolChain-CRC weights its calibration
trajectories by kernel similarity (§6); Clearance's shift monitor is an unweighted per-role KS
heuristic and borrows nothing from it. The pages say so.
"""

from __future__ import annotations

from dataclasses import dataclass

VERIFIED_ON = "2026-12-05"


@dataclass(frozen=True, slots=True)
class Citation:
    key: str
    arxiv: str
    version: str
    title: str
    authors: tuple[str, ...]
    year: int
    figures: tuple[str, ...] = ()
    """Numbers quoted from the paper, exactly as a generated page writes them."""
    source: str = ""
    """Where the quoted figures are in the paper."""
    code: str | None = None
    """A code link the paper itself gives."""

    @property
    def url(self) -> str:
        return f"https://arxiv.org/abs/{self.arxiv}"

    @property
    def cite(self) -> str:
        """The inline marker a generated page uses."""
        return f"[cited: arXiv {self.arxiv}]"

    @property
    def byline(self) -> str:
        """Surname of the first author, with "et al." past two authors."""
        surnames = [name.split()[-1] for name in self.authors]
        if len(surnames) == 1:
            return surnames[0]
        if len(surnames) == 2:
            return f"{surnames[0]} and {surnames[1]}"
        return f"{surnames[0]} et al."


PREPRINT = Citation(
    key="preprint",
    arxiv="2607.24343",
    version="v2",
    title="Beyond Aggregate Risk: Role-Stratified Conformal Risk Control for LLM Tool Calls",
    authors=(
        "Md Ashikur Rahman",
        "Md Arifur Rahman",
        "Niamul Hassan Samin",
        "Khandaker Rifah Tasnia",
        "Md Hasibul Amin",
        "Sifat Rahman Ahona",
        "Juena Ahmed Noshin",
    ),
    year=2026,
    # §4 "The Aggregate-Budget Failure": "a 1% aggregate budget can permit roughly 1%/0.12≈8%
    # target violations" with target prevalence ≈0.12; "On AgentDojo with GPT-4o, a 10%
    # aggregate budget allows 10.5% target violations, whereas per-field CRC allows 0%."
    figures=("1%", "8%", "12%", "10%", "10.5%", "0%"),
    source="§4, The Aggregate-Budget Failure",
)
"""Refers to "the code archive" for splits, seeds and scripts; the paper gives no link to it."""

VERIFYDOC = Citation(
    key="verifydoc",
    arxiv="2608.14639",
    version="v1",
    title=(
        "Valid Per-Field Selective Risk Control for Document Extraction: Three Failure Modes, a "
        "Validity Ladder, and When Conditioning Pays"
    ),
    authors=("Bhaskar Gurram",),
    year=2026,
    # Abstract: the doc-iid tier is "honestly near-vacuous today".
    source="abstract",
    code="https://github.com/bhaskargurram-ai/verifydoc",
)

FRONTIER = Citation(
    key="frontier",
    arxiv="2606.29054",
    version="v2",
    title=(
        "When Can Conformal Risk Control Certify LLM Outputs? Bounds, Impossibility, and "
        "Adaptation for Structured Generation"
    ),
    authors=("Varun Kotte",),
    year=2026,
    source="abstract: abstain on at least (μ−α)/(M−α) of inputs when μ > α",
)

TOOLCHAIN_CRC = Citation(
    key="toolchain-crc",
    arxiv="2606.18467",
    version="v1",
    title="ToolChain-CRC: Conformal Risk Control for Agentic AI Under Retrieval and Tool-Use Drift",
    authors=("Jeffery Opoku", "David Banahene"),
    year=2026,
    source="§6, Weighted Tool-Use Drift: calibration weights from a trajectory-similarity kernel",
)

CHANNELS = Citation(
    key="channels",
    arxiv="2609.20110",
    version="v1",
    title=(
        "Perception, Layout, and Validation: Calibrated Confidence for Reliable Straight-Through "
        "Processing of Financial Documents"
    ),
    authors=(
        "Yichao Jin",
        "Yushuo Wang",
        "Yuxuan Han",
        "Kwan Ching Yee Sonia",
        "Weiyang Song",
        "Chiu Jin-Chun Kent",
        "Wong Chong Hwee",
        "Wong Tiong Kiat",
        "Kenneth Zhu Ke",
        "Jingyuan Zhao",
    ),
    year=2026,
    # Abstract: native confidence clears "only 0.1%-7.0% of fields" at a target error below 10%;
    # the decomposed channels auto-approve 49-72%.
    figures=("0.1%", "7.0%", "10%", "49%", "72%"),
    source="abstract",
)

LTT = Citation(
    key="ltt",
    arxiv="2110.01052",
    version="",
    title="Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control",
    authors=(
        "Anastasios N. Angelopoulos",
        "Stephen Bates",
        "Emmanuel J. Candès",
        "Michael I. Jordan",
        "Lihua Lei",
    ),
    year=2021,
)

CRC = Citation(
    key="crc",
    arxiv="2208.02814",
    version="",
    title="Conformal Risk Control",
    authors=(
        "Anastasios N. Angelopoulos",
        "Stephen Bates",
        "Adam Fisch",
        "Lihua Lei",
        "Tal Schuster",
    ),
    year=2022,
)

ALL: tuple[Citation, ...] = (PREPRINT, VERIFYDOC, FRONTIER, TOOLCHAIN_CRC, CHANNELS, LTT, CRC)
BY_ARXIV: dict[str, Citation] = {c.arxiv: c for c in ALL}
