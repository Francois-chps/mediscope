from datetime import date

import pytest

from mediscope_ml.ingestion.adapters.bdpm.html import (
    ANCHOR_TO_SECTION,
    fix_mojibake,
    parse_drug_name,
    parse_revision_date,
    split_sections,
)
from mediscope_ml.ingestion.domain.model import SectionCode


def _heading(anchor: str, title: str, body: str = "") -> str:
    return f'<p class="AmmAnnexeTitre2"><a name="{anchor}"></a>{title}</p><p>{body}</p>'


def test_fix_mojibake_restores_typographic_apostrophe() -> None:
    assert fix_mojibake("L\x92AUTORISATION") == "L\u2019AUTORISATION"


def test_fix_mojibake_keeps_bytes_undefined_in_cp1252() -> None:
    assert fix_mojibake("a\x81b") == "a\x81b"


def test_parse_revision_date() -> None:
    html = '<p class="DateNotif">ANSM - Mis à jour le : 17/08/2009</p>'
    assert parse_revision_date(html) == date(2009, 8, 17)


def test_parse_revision_date_returns_none_when_missing() -> None:
    assert parse_revision_date("<p>no date</p>") is None


@pytest.mark.parametrize(
    ("modern", "legacy"),
    [
        ("RcpContreindications", "RcpContreIndic"),
        ("RcpInteractionsMed", "RcpInteractions"),
        ("RcpFertGrossAllait", "RcpGrossAllait"),
    ],
)
def test_legacy_anchors_map_to_same_section(modern: str, legacy: str) -> None:
    assert ANCHOR_TO_SECTION[modern] == ANCHOR_TO_SECTION[legacy]


def test_split_sections_extracts_text_per_section() -> None:
    html = _heading("RcpIndicTherap", "4.1. Indications thérapeutiques", "Pain.") + (
        _heading("RcpContreIndic", "4.3. Contre-indications", "Allergy.")
    )

    assert split_sections(html) == {
        SectionCode.INDICATIONS: "Pain.",
        SectionCode.CONTRAINDICATIONS: "Allergy.",
    }


def test_sub_anchors_stay_inside_their_section() -> None:
    html = _heading(
        "RcpPosoAdmin", "4.2. Posologie et mode d'administration", "Intro."
    ) + _heading("Rcp_4_2_PosoAdmin_1", "Adultes", "1 g.")

    assert split_sections(html)[SectionCode.POSOLOGY] == "Intro. Adultes 1 g."


def test_unmapped_main_anchor_bounds_previous_section() -> None:
    html = _heading("RcpSurdosage", "4.9. Surdosage", "Rare.") + _heading(
        "RcpPropPharmacologiques", "5. PROPRIETES", "Out of scope."
    )

    assert split_sections(html)[SectionCode.OVERDOSE] == "Rare."


@pytest.mark.parametrize(
    ("anchor", "title", "code"),
    [
        # Regression (#24): chunks already get the heading from Chunk.text_to_embed
        ("RcpIndicTherap", "4.1. Indications thérapeutiques", SectionCode.INDICATIONS),
        ("RcpSurdosage", "4.9. SURDOSAGE", SectionCode.OVERDOSE),
        ("RcpSurdosage", "4.9. Surdosage :", SectionCode.OVERDOSE),
        (
            "RcpPosoAdmin",
            "4.2. Posologie et mode d’administration",
            SectionCode.POSOLOGY,
        ),
        ("RcpGrossAllait", "4.6. Grossesse et allaitement", SectionCode.PREGNANCY),
        (
            "RcpFertGrossAllait",
            "4.6. Fertilité, grossesse et allaitement",
            SectionCode.PREGNANCY,
        ),
    ],
)
def test_section_number_and_heading_are_removed(
    anchor: str, title: str, code: SectionCode
) -> None:
    assert split_sections(_heading(anchor, title, "Content."))[code] == "Content."


def test_unknown_heading_is_kept_without_the_number() -> None:
    html = _heading("RcpSurdosage", "4.9. Surdosage et intoxication", "Rare.")

    assert split_sections(html)[SectionCode.OVERDOSE] == "et intoxication Rare."


def test_heading_is_only_removed_as_whole_words() -> None:
    html = _heading("RcpSurdosage", "4.9. Surdosages", "Rare.")

    assert split_sections(html)[SectionCode.OVERDOSE] == "Surdosages Rare."


def test_section_with_only_its_heading_is_dropped() -> None:
    html = _heading("RcpSurdosage", "4.9. Surdosage")

    assert split_sections(html) == {}


_NAME_HEADING = '<p class="AmmAnnexeTitre1">{anchor}1. DENOMINATION DU MEDICAMENT</p>'
_COMPOSITION = (
    '<p class="AmmAnnexeTitre1"><a name="RcpCompoQualiQuanti"></a>'
    "2. COMPOSITION QUALITATIVE ET QUANTITATIVE</p><p>Paracetamol 500 mg</p>"
)


def _name_section(body: str, anchor: str = '<a name="RcpDenomination"></a>') -> str:
    return _NAME_HEADING.format(anchor=anchor) + body + _COMPOSITION


def test_parse_drug_name() -> None:
    html = _name_section('<p class="AmmDenomination">DOLIPRANE 500 mg, comprimé</p>')

    assert parse_drug_name(html) == "DOLIPRANE 500 mg, comprimé"


def test_parse_drug_name_ignores_boxed_warning_after_name() -> None:
    # Regression: some generics put a boxed warning inside section 1
    html = _name_section(
        "<p>ALLOPURINOL 100 mg, comprimé</p><p>L’allopurinol peut…</p>"
    )

    assert parse_drug_name(html) == "ALLOPURINOL 100 mg, comprimé"


def test_parse_drug_name_without_anchor() -> None:
    # Regression: ~30 documents have no RcpDenomination anchor
    html = _name_section("<p>ALDACTONE 25 mg, comprimé</p>", anchor="")

    assert parse_drug_name(html) == "ALDACTONE 25 mg, comprimé"


def test_parse_drug_name_in_heading_block() -> None:
    # Regression: one document stores the name in an <h6>
    html = _name_section("<h6><span>VENTOLINE\n100 microgrammes/dose</span></h6>")

    assert parse_drug_name(html) == "VENTOLINE 100 microgrammes/dose"


def test_parse_drug_name_keeps_document_order_across_block_types() -> None:
    html = _name_section("<h6>VENTOLINE 100 microgrammes/dose</h6><p>Encadré.</p>")

    assert parse_drug_name(html) == "VENTOLINE 100 microgrammes/dose"


def test_parse_drug_name_returns_none_when_missing() -> None:
    assert parse_drug_name(_name_section("")) is None
    assert parse_drug_name("<p>no name</p>") is None


def test_misplaced_anchor_is_ignored() -> None:
    html = _heading("RcpPosoAdmin", "Adulte", "1 g.")

    assert SectionCode.POSOLOGY not in split_sections(html)
