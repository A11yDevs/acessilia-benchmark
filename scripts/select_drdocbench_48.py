#!/usr/bin/env python3
"""Build or verify the deterministic DrDocBench-48 split."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "drdocbench-dev"
REVISION = "7a2bc3882dff68e883fb55d10d4df22865ce2b07"
SEED = 42
WINDOW_COUNT = 48
SUBJECT_LIMIT = 38
POLICY = "drdocbench-48"
MANIFEST = ROOT / "selections" / "drdocbench-48.json"

PAGE_PATH = re.compile(r"dev/([^/\\]+)/([^/\\]+)/images/page_(\d+)\.jpg")
FOLIO_BLOCKS = {"header", "footer", "page_number"}
BOUNDARY_BLOCKS = {"text_block", "title", "table", "figure", "equation_isolated", "reference"}
LAYOUT_COMPLEXITY = {
    "single_column": 0,
    "double_column": 1,
    "three_column": 2,
    "1andmore_column": 2,
    "other_layout": 1,
}
PAGE_ATTRIBUTES = ("data_source", "language", "layout", "challenge_type", "special_issue")
DIFFICULTY_WEIGHTS = {
    ("special_issue", "fuzzy_scan"): 2,
    ("special_issue", "colorful_backgroud"): 1,
    ("visual", "rotated_text"): 1,
    ("structure", "table"): 1,
    ("structure", "table_with_merged_cells"): 1,
    ("structure", "table_with_few_or_no_lines"): 1,
    ("structure", "equation_isolated"): 1,
}


@dataclass(frozen=True)
class Review:
    kind: str
    source: int | None
    target: int | None
    evidence: str
    reserve_for_coverage: bool = False


# Apply these after the original selection and reviews to preserve every other slot.
REPLACEMENTS = {
    "PETS/a3a38c7e-0fab-4ef9-960c-cd51b31f684d_page_62-63": (
        "PETS/a3a38c7e-0fab-4ef9-960c-cd51b31f684d_page_66-67",
        Review(
            "none",
            5,
            4,
            "The account of the first show ends, and a new paragraph introduces breed classes.",
        ),
    ),
    "HOUSE&HOME/a5cc5b38-7122-404b-93e7-1472fb3e8e74_page_140-141": (
        "HOUSE&HOME/a5cc5b38-7122-404b-93e7-1472fb3e8e74_page_142-143",
        Review(
            "none",
            8,
            2,
            "The introductory prose ends before a new heading and separate design examples.",
        ),
    ),
    "JUVENILENONFICTION/547e2947-5211-4ccf-83ae-f9dbf47a491f_page_18-19": (
        "JUVENILENONFICTION/547e2947-5211-4ccf-83ae-f9dbf47a491f_page_11-12",
        Review(
            "none",
            12,
            3,
            "Separate sets of object labels share the green theme; no text block crosses the break.",
        ),
    ),
}


# These windows were checked against the page annotations; the two images were
# also reviewed for the table, the list, and the three contrasts.
REVIEWED_WINDOWS = {
    "ARCHITECTURE/adf0ea9c-f744-4f64-9f74-66a9d276f371_page_32-33": Review(
        "paragraph",
        7,
        3,
        "The last sentence on page 32 completes in the first block on page 33.",
        reserve_for_coverage=True,
    ),
    "EDUCATION/a8727f40-f59f-4e0d-be5b-4104252375b2_page_258-259": Review(
        "table",
        2,
        2,
        "Table 20.1 repeats its heading and continues from row 16 to row 17.",
        reserve_for_coverage=True,
    ),
    "COMPUTERS/16345dc6-3a20-40ce-bc4c-7527a00d0696_page_65-66": Review(
        "list",
        18,
        3,
        "The chapter's review questions continue from item 6 to item 7.",
        reserve_for_coverage=True,
    ),
    "COOKING/761bb2e8-33b2-4180-a4ad-7e858ce797cb_page_15-16": Review(
        "none",
        21,
        4,
        "The salmon preparation ends; a new conversion section starts.",
        reserve_for_coverage=True,
    ),
    "DESIGN/08b746e9-cf3d-4882-8acb-d4fd3a73c5f5_page_186-187": Review(
        "none",
        13,
        2,
        "A list of reasons to use infographics ends; a new illustrated section starts.",
        reserve_for_coverage=True,
    ),
    "FICTION/15efdcba-79f5-4b47-bc06-32228b66ae49_page_196-197": Review(
        "none",
        7,
        2,
        "The narrative scene ends and the following page opens a new chapter.",
        reserve_for_coverage=True,
    ),
    "LITERARYCRITICISM/e7c60908-97d6-4106-829d-84dcaad1a030_page_2160-2161": Review(
        "paragraph",
        12,
        15,
        "A word split at the page break joins the two blocks in the Hawthorne biography.",
    ),
    "FAMILY&RELATIONSHIPS/61150fdd-6325-4f0c-a856-bc8c96754456_page_63-64": Review(
        "paragraph",
        9,
        4,
        "The claim about child care by relatives completes in the opening block.",
    ),
    "SELF-HELP/11fb213b-fe17-4bde-9f32-85010907118d_page_73-74": Review(
        "table",
        2,
        10,
        "Figure 2-3 continues in the same four columns with additional mineral rows.",
    ),
    "BODY,MIND&SPIRIT/b12b3030-857b-4807-9336-b4d320347a61_page_91-92": Review(
        "paragraph",
        11,
        9,
        "The phrase about a later knee injury begins on the first page and ends on the second.",
    ),
    "COMICS&GRAPHICNOVELS/0fbef2f7-00b4-45dc-940b-5b901bbaedc5_page_71-72": Review(
        "unknown",
        None,
        None,
        "The same action continues in distinct panels, without an identifiable split panel or "
        "balloon.",
    ),
    "MEDICAL/72acc541-4c13-4571-8649-88c759be551d_page_218-219": Review(
        "paragraph",
        8,
        4,
        "The opening block completes the sentence comparing utricular and brainstem involvement.",
    ),
    "YOUNGADULTNONFICTION/fc89edfc-0ff6-45ad-84f3-4b605854d4c7_page_138-139": Review(
        "none",
        6,
        6,
        "Both lined writing pages repeat the heading and have separate empty writing areas.",
    ),
    "ART/38a7285c-90bf-4e41-b1cc-4cb277f2bea4_page_214-215": Review(
        "paragraph",
        6,
        4,
        "The noun phrase about the control room crosses the page break.",
    ),
    "LAW/b1506fb9-9ff4-44c3-86e9-3c7aec33d58c_page_17-18": Review(
        "section",
        3,
        6,
        "The explanation of the Constitution moves from Article III to Articles IV through VII.",
    ),
    "HUMOR/3c0aee4c-96d4-4b5f-b707-a8a2f3e62421_page_24-25": Review(
        "none",
        5,
        4,
        "The repeated heading introduces a fresh set of self-contained cartoons.",
    ),
    "LANGUAGEARTS&DISCIPLINES/2369105a-d419-47d9-97ea-6d273246cfae_page_39-40": Review(
        "none",
        11,
        4,
        "The exercise about O. Henry ends; a separate reading organizer for Carl Sandburg begins.",
    ),
    "TECHNOLOGY&ENGINEERING/a32cf9aa-5b2b-4c06-bd44-1dcb4af4c488_page_155-156": Review(
        "paragraph",
        14,
        3,
        "The unindented opening sentence closes the paragraph before the heading for section 5.4.",
    ),
    "BIOGRAPHY&AUTOBIOGRAPHY/a38f2d0b-1636-487d-b457-e2ab3812cbb1_page_89-90": Review(
        "paragraph",
        7,
        4,
        "The opening block completes the sentence about the police search in the afternoon.",
    ),
    "PERFORMINGARTS/329d5c09-e3d2-497c-9008-55fc337447ed_page_147-148": Review(
        "none",
        27,
        4,
        "The interview note is complete; the next page begins a separate indented film example.",
    ),
    "PETS/a3a38c7e-0fab-4ef9-960c-cd51b31f684d_page_62-63": Review(
        "none",
        2,
        2,
        "The cat portrait and the photograph of a child holding a cat are independent figures.",
    ),
    "PSYCHOLOGY/6acfa608-ec6d-4d31-87ad-39fa965d3b11_page_72-73": Review(
        "paragraph",
        20,
        6,
        "The noun phrase about immortality as a natural gift spans both blocks.",
    ),
    "HISTORY/47c01c0e-add9-468d-9989-cd4ebe68d46e_page_108-109": Review(
        "paragraph",
        10,
        4,
        "The bailout narrative crosses the break within the sentence about surviving in the sea.",
    ),
    "TRUECRIME/7e85a621-9d3d-4e41-9c4d-d2127cb267b3_page_82-83": Review(
        "paragraph",
        5,
        3,
        "The sentence specifying when mill workers received rum continues at the start of the "
        "next page.",
    ),
    "POETRY/7f1cdfe4-7a6b-47c6-84c6-5674ee0916cd_page_175-176": Review(
        "verse",
        27,
        16,
        "Erec's line-numbered speech continues across the page break before the next speaker.",
    ),
    "TRANSPORTATION/c18d05a4-c866-44a2-a85a-a75a724a0ca8_page_130-131": Review(
        "section",
        22,
        6,
        "The same CBM4 station is identified again with a continued heading and new subordinate "
        "tables.",
    ),
    "STUDYAIDS/67587089-8e39-4a10-812a-e98077ce8fad_page_96-97": Review(
        "none",
        16,
        7,
        "The ordering information ends; a separate order form opens with its own tables.",
    ),
    "POLITICALSCIENCE/7294c8d5-3807-4e0f-9267-f198f5195540_page_85-86": Review(
        "paragraph",
        11,
        4,
        "The sentence giving the sample percentages spans the boundary.",
    ),
    "BUSINESS&ECONOMICS/5cc23bd7-2945-4968-9ea3-b0267fafe7b0_page_88-89": Review(
        "paragraph",
        6,
        2,
        "The quoted statement about oil investment completes in the opening text block.",
    ),
    "PHILOSOPHY/3186be77-05e2-44bf-b164-bce16e5fa193_page_297-298": Review(
        "paragraph",
        19,
        4,
        "The first block completes the mathematical comparison started in the preceding sentence.",
    ),
    "GARDENING/7f7da473-ffd0-4ab5-af59-19d31f208558_page_145-146": Review(
        "paragraph",
        8,
        17,
        "The temperature and duration statement about honey continues within the same sentence.",
    ),
    "CRAFTS&HOBBIES/90bcb46a-bcb9-421c-9b4f-7889fdf7d186_page_86-87": Review(
        "none",
        11,
        3,
        "The stitch diagrams and the next project's separately titled photograph are "
        "self-contained.",
    ),
    "JUVENILENONFICTION/591d786d-d49c-44eb-bf58-d8973d7deff3_page_11-12": Review(
        "table",
        2,
        6,
        "The activity table repeats its five headers and continues from page references 104–105 "
        "to 106.",
    ),
    "GAMES&ACTIVITIES/f2c2393d-0ac6-4e5b-9531-695a7614f28e_page_11-12": Review(
        "table_explanation",
        24,
        3,
        "The five player-stat headings in the table region captioned by block 12 match "
        "the measures introduced by the following page's player guide.",
    ),
    "SOCIALSCIENCE/17b97659-ec5e-4b19-9d4d-a246651c74d6_page_695-696": Review(
        "index_entry",
        17,
        6,
        "The same index entry crosses the boundary before the next heading.",
    ),
    "SPORTS&RECREATION/f8438f43-c0d7-4dae-8497-16f1d222e9b2_page_226-227": Review(
        "none",
        68,
        4,
        "One boxer biography closes with a death entry; a new boxer biography begins.",
    ),
    "YOUNGADULTFICTION/52814035-bd9f-4b43-9eaa-31aa0c6449f3_page_12-13": Review(
        "paragraph",
        24,
        4,
        "The opening block completes the narrative sentence by giving the object of the action.",
    ),
    "HOUSE&HOME/a5cc5b38-7122-404b-93e7-1472fb3e8e74_page_140-141": Review(
        "none",
        2,
        3,
        "One page is a bookshelf photograph and the next is a separate decorative pattern.",
    ),
    "STUDYAIDS/67587089-8e39-4a10-812a-e98077ce8fad_page_85-86": Review(
        "list",
        45,
        3,
        "The numbered answer sequence advances from item 10(b) to item 11.",
    ),
    "EDUCATION/1f54a901-d870-43fc-8d6e-87c1e88fdc4e_page_145-146": Review(
        "paragraph",
        9,
        3,
        "The same quotation continues inside a parenthetical phrase and then closes.",
    ),
    "JUVENILENONFICTION/547e2947-5211-4ccf-83ae-f9dbf47a491f_page_18-19": Review(
        "none",
        2,
        9,
        "A full-page flower photograph is followed by a separate illustrated page of yellow "
        "objects.",
    ),
    "DESIGN/bf710e01-f324-4b46-b06b-948ec1ba1e3f_page_41-42": Review(
        "figure_caption",
        10,
        None,
        "The Chill Out caption describes the facing photograph of the ice-covered couple. "
        "The image page has an empty block list.",
    ),
    "DESIGN/4d5947df-6197-462e-a183-4e8fca579008_page_114-115": Review(
        "none",
        4,
        2,
        "The constructed numeral one closes the first page. The next page starts a separate "
        "construction for numeral two.",
    ),
    "SOCIALSCIENCE/4df2a4de-5131-4d7d-b5af-c9cf61bd2d4a_page_59-60": Review(
        "unknown",
        11,
        None,
        "A marked paragraph on page 59 resumes in block 7 on page 61. Page 60 contains "
        "Table 3.3, so the destination is outside the pair.",
    ),
    "GARDENING/205bf9ce-2a22-48ed-a015-a14b2597a70c_page_36-37": Review(
        "none",
        42,
        8,
        "The entry and photograph for Andre Le Notre finish on the first page. The next "
        "page starts the distinct Angela entry.",
    ),
    "TRANSPORTATION/9fe258d4-0d47-4090-96ee-0c89b7a7de78_page_11-12": Review(
        "paragraph",
        8,
        4,
        "The sentence about controlling the glider continues. Figure block 5 on each page "
        "also depicts part of the same photograph.",
    ),
    "HOUSE&HOME/8bf018f6-d95b-43a3-b5ac-11a3a8230858_page_161-162": Review(
        "none",
        24,
        4,
        "The hard-boiled egg instructions end. The next page starts separate poaching and "
        "scrambling instructions.",
    ),
    "YOUNGADULTFICTION/d824013e-80a3-4149-877e-a60274be2fc7_page_34-35": Review(
        "none",
        11,
        2,
        "The dialogue scene closes, and the next page starts a separate, wordless sequence "
        "of panels.",
    ),
}


@dataclass(frozen=True)
class Page:
    subject: str
    document_id: str
    number: int
    paths: dict[str, str]
    attributes: dict
    blocks: tuple[dict, ...]
    relations: tuple[dict, ...]
    blank: bool

    @property
    def id(self):
        return f"{self.subject}/{self.document_id}/page_{self.number}"

    @property
    def content(self):
        return [
            block
            for block in self.blocks
            if not block.get("ignore") and block["category_type"] not in FOLIO_BLOCKS
        ]


@dataclass(frozen=True)
class Window:
    id: str
    pages: tuple[Page, Page]
    features: frozenset[tuple[str, str]]
    difficulty_score: int
    difficulty_band: str
    continuity: dict

    @property
    def subject(self):
        return self.pages[0].subject

    @property
    def document_id(self):
        return self.pages[0].document_id

    @property
    def page_ids(self):
        return tuple(page.id for page in self.pages)

    @property
    def fully_annotated(self):
        return not any(page.blank for page in self.pages)


def verify_input(snapshot, path, inventory, digest, local_path):
    entry = inventory[path]
    source = local_path(snapshot, path)
    if not source.is_file() or source.stat().st_size != entry["bytes"]:
        raise ValueError(f"Arquivo ausente ou com tamanho incorreto: {path}.")
    if digest(source) != entry["sha256"]:
        raise ValueError(f"SHA-256 divergente para {path}.")
    return source


def load_pages(snapshot, inventory, read, digest, local_path):
    pages = {}
    for image in sorted(inventory):
        match = PAGE_PATH.fullmatch(image)
        if not match:
            continue
        subject, doc, number = match.groups()
        number = int(number)
        document_dir = f"dev/{subject}/{doc}"
        paths = {
            "image": image,
            "annotation": f"{document_dir}/json/{doc}_page_{number}.json",
            "markdown": f"{document_dir}/mds/{doc}_{number}.md",
        }
        for path in paths.values():
            if path not in inventory:
                raise ValueError(f"A referência não foi registrada: {path}.")
        annotation = verify_input(snapshot, paths["annotation"], inventory, digest, local_path)
        data = read(annotation)
        if not isinstance(data, list) or len(data) > 1:
            raise ValueError(f"Formato de anotação inesperado em {paths['annotation']}.")
        payload = data[0] if data else {}
        attrs = {}
        if data:
            info = payload["page_info"]
            attrs = info["page_attribute"]
            if info["page_no"] != number or attrs["subject"] != subject:
                raise ValueError(f"A identidade da página diverge em {paths['annotation']}.")
        key = subject, doc, number
        if key in pages:
            raise ValueError(f"Página duplicada no inventário: {key}.")
        pages[key] = Page(
            subject,
            doc,
            number,
            paths,
            attrs,
            tuple(payload.get("layout_dets", ())),
            tuple(payload.get("extra", {}).get("relation", ())),
            not data,
        )
    return pages


def page_values(page):
    values = set()
    for attribute in PAGE_ATTRIBUTES:
        value = page.attributes.get(attribute, [])
        items = value if isinstance(value, list) else [value]
        values.update((attribute, item) for item in items if item)
    return values


def page_features(page):
    values = page_values(page)
    blocks = page.content
    kinds = {block["category_type"] for block in blocks}
    values.update(("structure", kind) for kind in kinds & {"figure", "table", "equation_isolated"})
    for block in blocks:
        attributes = block.get("attribute", {})
        if attributes.get("text_rotate") in {"rotate90", "rotate270", "other"}:
            values.add(("visual", "rotated_text"))
        if block["category_type"] == "table":
            if attributes.get("with_span") == "true":
                values.add(("structure", "table_with_merged_cells"))
            if attributes.get("line") in {"fewer_line", "wireless_line"}:
                values.add(("structure", "table_with_few_or_no_lines"))
    return values


def difficulty(first, second, features):
    layout = max(
        LAYOUT_COMPLEXITY.get(page.attributes.get("layout"), 0) for page in (first, second)
    )
    block_count = len(first.content) + len(second.content)
    content_points = sum(weight for key, weight in DIFFICULTY_WEIGHTS.items() if key in features)
    return min(4, block_count // 12) + layout + content_points


def ordered_boundary(page):
    return sorted(
        (
            block
            for block in page.content
            if block.get("order") is not None and block["category_type"] in BOUNDARY_BLOCKS
        ),
        key=lambda block: (block["order"], block["anno_id"]),
    )


def continuity(window_id, first, second, *, final_review=False, review=None):
    marks = [
        relation
        for relation in first.relations
        if relation["relation_type"] == "truncated" and relation["target_anno_id"] == -1
    ]
    review = review or REVIEWED_WINDOWS.get(window_id)
    if review and (final_review or review.reserve_for_coverage):
        status = {
            "none": "reviewed_no_continuation",
            "table_explanation": "related",
            "figure_caption": "related",
            "unknown": "unverified",
        }.get(review.kind, "confirmed")
        for page, anno_id in ((first, review.source), (second, review.target)):
            if anno_id is None:
                if status == "unverified" or (status == "related" and not page.blocks):
                    continue
            if anno_id not in {block["anno_id"] for block in page.blocks}:
                raise ValueError(f"Bloco revisado ausente em {window_id}: {anno_id}.")
        return {
            "type": review.kind,
            "status": status,
            "method": "manual_review",
            "reviewed": True,
            "source_anno_id": review.source,
            "target_anno_id": review.target,
            "official_relations": marks,
            "evidence": review.evidence,
        }
    if marks:
        leading, following = ordered_boundary(first), ordered_boundary(second)
        source_ids = {relation["source_anno_id"] for relation in marks}
        proposed = bool(
            leading
            and following
            and leading[-1]["anno_id"] in source_ids
            and following[0]["category_type"] == "text_block"
            and following[0].get("text", "").strip()
        )
        return {
            "type": "text",
            "status": "annotated" if proposed else "unverified",
            "method": "source_annotation_and_reading_order",
            "source_anno_ids": sorted(source_ids),
            "candidate_target_anno_id": following[0]["anno_id"] if proposed else None,
            "official_relations": marks,
            "evidence": (
                "A marked trailing block precedes the first text block of the next page."
                if proposed
                else "A source marker is present; the adjacent target is unresolved."
            ),
        }
    return {
        "type": "unknown",
        "status": "unverified",
        "method": "no_reviewed_boundary_evidence",
        "evidence": "There is no reviewed evidence identifying either outcome for this boundary.",
    }


def load_windows(native_cases, pages):
    pending = []
    for case in sorted(native_cases, key=lambda item: item["id"]):
        first, second = (
            pages[(case["subject"], case["document_id"], number)] for number in case["page_numbers"]
        )
        features = page_features(first) | page_features(second)
        evidence = continuity(case["id"], first, second)
        if evidence["status"] != "unverified":
            features.add(("continuity", evidence["type"]))
        pending.append(
            (case["id"], first, second, features, difficulty(first, second, features), evidence)
        )
    scores = sorted(
        score for _, first, second, _, score, _ in pending if not first.blank and not second.blank
    )
    if not scores:
        raise ValueError("Nenhuma janela tem as duas páginas anotadas.")
    cuts = scores[(len(scores) - 1) // 3], scores[2 * (len(scores) - 1) // 3]
    windows = []
    for window_id, first, second, features, score, evidence in pending:
        band = "easy" if score <= cuts[0] else "medium" if score <= cuts[1] else "hard"
        features.add(("difficulty", band))
        windows.append(
            Window(window_id, (first, second), frozenset(features), score, band, evidence)
        )
    if len({window.id for window in windows}) != len(windows):
        raise ValueError("A população contém janelas com ID duplicado.")
    return windows, cuts


def seed_key(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def choose_windows(windows):
    by_subject = defaultdict(list)
    for window in windows:
        by_subject[window.subject].append(window)
    frequencies = Counter(feature for window in windows for feature in window.features)
    weights = {key: (len(windows) // count).bit_length() for key, count in frequencies.items()}
    represented = Counter()
    used_pages, used_docs, covered_subjects = set(), set(), set()
    selected = []

    def add(window, phase):
        if not used_pages.isdisjoint(window.page_ids):
            raise ValueError(f"A janela repete uma página já escolhida: {window.id}.")
        used_pages.update(window.page_ids)
        used_docs.add(window.document_id)
        covered_subjects.add(window.subject)
        represented.update(window.features)
        selected.append((window, phase))

    def rank(window, phase):
        novelty = sum(weights[key] for key in window.features if not represented[key])
        rarity = sum(weights[key] // (1 + represented[key]) for key in window.features)
        evidence_priority = {"confirmed": 3, "annotated": 2, "reviewed_no_continuation": 1}
        relation = evidence_priority.get(window.continuity["status"], 0)
        distinct_doc = int(window.document_id not in used_docs)
        if phase == "subject_coverage":
            priorities = (distinct_doc, relation, novelty, rarity)
        else:
            priorities = (novelty, distinct_doc, rarity, relation)
        return (
            -int(window.fully_annotated),
            *(-value for value in priorities),
            seed_key(window.id),
        )

    by_id = {window.id: window for window in windows}
    for window_id, review in sorted(REVIEWED_WINDOWS.items()):
        if not review.reserve_for_coverage:
            continue
        if window_id not in by_id:
            raise ValueError(f"Janela revisada ausente: {window_id}.")
        window = by_id[window_id]
        if window.subject in covered_subjects:
            raise ValueError(f"Mais de uma reserva de cobertura para {window.subject}.")
        add(window, "subject_coverage")

    subjects = sorted(by_subject, key=lambda name: (len(by_subject[name]), seed_key(name)))
    for subject in subjects:
        if len(covered_subjects) >= SUBJECT_LIMIT:
            break
        if subject in covered_subjects:
            continue
        pool = [window for window in by_subject[subject] if used_pages.isdisjoint(window.page_ids)]
        if pool:
            add(min(pool, key=lambda window: rank(window, "subject_coverage")), "subject_coverage")

    while len(selected) < WINDOW_COUNT:
        pool = [window for window in windows if used_pages.isdisjoint(window.page_ids)]
        if not pool:
            raise ValueError(
                f"A seleção só encontrou {len(selected)} janelas sem páginas repetidas."
            )
        add(min(pool, key=lambda window: rank(window, "reinforcement")), "reinforcement")
    return selected


def reviewed_window(window, review=None):
    evidence = continuity(window.id, *window.pages, final_review=True, review=review)
    features = {item for item in window.features if item[0] != "continuity"}
    if evidence["status"] != "unverified":
        features.add(("continuity", evidence["type"]))
    return replace(window, features=frozenset(features), continuity=evidence)


def apply_boundary_reviews(selected):
    selected_ids = {window.id for window, _ in selected}
    if selected_ids != set(REVIEWED_WINDOWS):
        missing = sorted(selected_ids - REVIEWED_WINDOWS.keys())
        stale = sorted(REVIEWED_WINDOWS.keys() - selected_ids)
        raise ValueError(
            f"As revisões não correspondem à seleção. Ausentes {missing}. Extras {stale}."
        )
    return [(reviewed_window(window), phase) for window, phase in selected]


def replace_visual_windows(selected, windows, reference_applicability):
    selected_by_id = {window.id: window for window, _ in selected}
    if not REPLACEMENTS.keys() <= selected_by_id.keys():
        raise ValueError("As janelas previstas para substituição não estão na seleção original.")
    by_id = {window.id: window for window in windows}
    replacements = {}
    for old_id, (new_id, review) in REPLACEMENTS.items():
        old = selected_by_id[old_id]
        new = by_id.get(new_id)
        if new is None or (new.subject, new.document_id) != (old.subject, old.document_id):
            raise ValueError(f"Janela substituta fora do assunto ou documento original: {new_id}.")
        for page in new.pages:
            applicable = reference_applicability([{"layout_dets": list(page.blocks)}], DATASET)
            if not any(applicable.values()):
                raise ValueError(f"Página sem métricas aplicáveis na janela substituta: {page.id}.")
        replacements[old_id] = reviewed_window(new, review)
    return [(replacements.get(window.id, window), phase) for window, phase in selected]


def feature_summary(rows):
    out = defaultdict(dict)
    counts = Counter(feature for row in rows for feature in row)
    for (field, value), count in sorted(counts.items()):
        out[field][value] = count
    return dict(out)


def window_summary(windows, *, final_reviews=False):
    summary = {
        "count": len(windows),
        "documents": len({window.document_id for window in windows}),
        "by_subject": dict(sorted(Counter(window.subject for window in windows).items())),
        "by_difficulty": dict(
            sorted(Counter(window.difficulty_band for window in windows).items())
        ),
        "windows_with_official_source_marker": sum(
            bool(window.continuity.get("official_relations")) for window in windows
        ),
        "attribute_counts": feature_summary(
            (feature for feature in window.features if final_reviews or feature[0] != "continuity")
            for window in windows
        ),
    }
    if final_reviews:
        for field in ("type", "status"):
            summary[f"by_continuity_{field}"] = dict(
                sorted(Counter(window.continuity[field] for window in windows).items())
            )
    return summary


def selected_rows(selected, snapshot, inventory, digest, local_path):
    seen_ids, seen_pages, seen_image_hashes = set(), set(), set()
    rows = []
    for window, phase in selected:
        first, second = window.pages
        if (
            window.id in seen_ids
            or first.document_id != second.document_id
            or first.subject != second.subject
            or second.number != first.number + 1
        ):
            raise ValueError(f"Identidade ou consecutividade inválida para {window.id}.")
        seen_ids.add(window.id)
        pages = []
        for page in window.pages:
            if page.id in seen_pages:
                raise ValueError(f"Página duplicada: {page.id}.")
            image_hash = inventory[page.paths["image"]]["sha256"]
            if image_hash in seen_image_hashes:
                raise ValueError(f"Imagem duplicada: {page.id}.")
            seen_pages.add(page.id)
            seen_image_hashes.add(image_hash)
            files = {}
            for kind, path in sorted(page.paths.items()):
                verify_input(snapshot, path, inventory, digest, local_path)
                files[kind] = {
                    "path": path,
                    "bytes": inventory[path]["bytes"],
                    "sha256": inventory[path]["sha256"],
                }
            pages.append(
                {
                    "id": page.id,
                    "page_number": page.number,
                    "blank": page.blank,
                    "attributes": page.attributes,
                    "files": files,
                }
            )
        rows.append(
            {
                "id": window.id,
                "subject": window.subject,
                "document_id": window.document_id,
                "selection_phase": phase,
                "difficulty": {"band": window.difficulty_band, "score": window.difficulty_score},
                "continuity": window.continuity,
                "features": sorted(window.features),
                "pages": pages,
            }
        )
    if len(rows) != WINDOW_COUNT or len(seen_pages) != 2 * WINDOW_COUNT:
        raise ValueError("A seleção deve ter 48 janelas e 96 páginas únicas.")
    return rows


def make_manifest(pages, windows, selected, rows, spec, cuts, inventory_sha256):
    ids = [row["id"] for row in rows]
    original_subjects = {page.subject for page in pages.values()}
    eligible_subjects = {window.subject for window in windows}
    covered = {window.subject for window, phase in selected if phase == "subject_coverage"}
    if len(covered) != min(SUBJECT_LIMIT, len(eligible_subjects)):
        raise ValueError("A primeira fase não cobriu os assuntos elegíveis esperados.")
    return {
        "schema_version": 1,
        "selection_policy": POLICY,
        "selection_status": "final",
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "dataset_source": spec["source"],
        "snapshot_inventory_sha256": inventory_sha256,
        "seed": SEED,
        "window_size": 2,
        "count": len(rows),
        "unique_pages": 2 * len(rows),
        "case_ids": ids,
        "selection_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "criteria": {
            "subject_coverage_limit": SUBJECT_LIMIT,
            "eligibility": "The benchmark's native two-page dev windows.",
            "priorities_for_subject_coverage": [
                "fully_annotated",
                "unused_document",
                "continuity",
                "new_features",
                "rare_features",
            ],
            "priorities_for_reinforcement": [
                "fully_annotated",
                "new_features",
                "unused_document",
                "rare_features",
                "continuity",
            ],
            "feature_weight": "bit_length(eligible_window_count // feature_count)",
            "rarity_score": "Sum of feature_weight // (1 + selected_count) over window features.",
            "tie_break": "SHA-256 of the seed and the case or subject ID",
            "continuity_review": (
                "Six reserved reviews are policy inputs before ranking. The original selection "
                "and reviews are reproduced before three visual-only windows are replaced in "
                "their original positions. Each replacement has scorable references on both pages."
            ),
            "replaced_windows": {old: new for old, (new, _) in REPLACEMENTS.items()},
            "reserved_reviewed_cases": sorted(
                key for key, review in REVIEWED_WINDOWS.items() if review.reserve_for_coverage
            ),
            "difficulty": {
                "scoring": "Capped block density + strongest page layout + feature weights.",
                "density": {"blocks_per_point": 12, "max_points": 4},
                "layout_weights": LAYOUT_COMPLEXITY,
                "feature_weights": {
                    f"{field}:{value}": weight
                    for (field, value), weight in DIFFICULTY_WEIGHTS.items()
                },
                "band_population": "Eligible windows with two annotated pages; empirical terciles.",
                "easy_max": cuts[0],
                "medium_max": cuts[1],
            },
        },
        "population": {
            "pages": len(pages),
            "blank_pages": sum(page.blank for page in pages.values()),
            "documents": len({page.document_id for page in pages.values()}),
            "pages_by_subject": dict(
                sorted(Counter(page.subject for page in pages.values()).items())
            ),
            "page_attribute_counts": feature_summary(page_values(page) for page in pages.values()),
            "eligible_windows": window_summary(windows),
            "subjects_without_eligible_pairs": sorted(original_subjects - eligible_subjects),
        },
        "sample": {
            **window_summary([window for window, _ in selected], final_reviews=True),
            "by_phase": dict(sorted(Counter(phase for _, phase in selected).items())),
        },
        "windows": rows,
    }


def write_manifest(path, content):
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=MANIFEST)
    parser.add_argument(
        "--verify", action="store_true", help="Compare the reproduced bytes without writing."
    )
    args = parser.parse_args()

    # Allow the script to run directly in a fresh checkout, without package installation.
    sys.path.insert(0, str(ROOT / "src"))
    from acessilia_benchmark.core.dr_selection import read_inventory, validate_manifest
    from acessilia_benchmark.core.sampling import ordered_cases
    from acessilia_benchmark.core.workspace import Workspace
    from acessilia_benchmark.io import digest, local_path, read
    from acessilia_benchmark.reporting import _reference_applicability

    try:
        data_dir = args.data_dir.expanduser().resolve()
        snapshot = data_dir / DATASET / REVISION
        spec = read(ROOT / "datasets" / "registry.json")["datasets"][DATASET]
        if spec["revision"] != REVISION:
            raise ValueError("O catálogo mudou de revisão; revise os critérios antes de gerar.")
        inventory, inventory_sha256 = read_inventory(snapshot, spec)
        pages = load_pages(snapshot, inventory, read, digest, local_path)
        windows, cuts = load_windows(ordered_cases(Workspace(ROOT), DATASET, data_dir, SEED), pages)
        selected = replace_visual_windows(
            apply_boundary_reviews(choose_windows(windows)), windows, _reference_applicability
        )
        rows = selected_rows(selected, snapshot, inventory, digest, local_path)
        manifest = make_manifest(pages, windows, selected, rows, spec, cuts, inventory_sha256)
        validate_manifest(manifest, snapshot, spec)
        body = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
        content = (body + "\n").encode("utf-8")
        output = args.output.expanduser().resolve()
        if args.verify:
            if output.read_bytes() != content:
                raise ValueError("O arquivo não corresponde à seleção reproduzida.")
            print("Manifesto reproduzido byte a byte.")
        else:
            write_manifest(output, content)
            print(f"Manifesto gravado em {output}")
        subject_count = len(manifest["sample"]["by_subject"])
        print(f"{len(rows)} janelas, {2 * len(rows)} páginas únicas e {subject_count} assuntos.")
        print(f"SHA-256 dos IDs ordenados: {manifest['selection_sha256']}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
