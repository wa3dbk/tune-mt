"""Language names <-> FLORES-200 codes.

LLMs receive a *name* in the prompt (any free text works); NLLB needs a FLORES-200 *code*.
`resolve()` turns whatever the user passed (a name, an alias, or a code) into both.
"""

from __future__ import annotations

import difflib

from .errors import ConfigError

# The 202 language codes of NLLB-200 with an English name.
FLORES200 = {
    "ace_Arab": "Acehnese (Arabic script)", "ace_Latn": "Acehnese (Latin script)",
    "acm_Arab": "Mesopotamian Arabic", "acq_Arab": "Ta'izzi-Adeni Arabic", "aeb_Arab": "Tunisian Arabic",
    "afr_Latn": "Afrikaans", "ajp_Arab": "South Levantine Arabic", "aka_Latn": "Akan", "amh_Ethi": "Amharic",
    "apc_Arab": "North Levantine Arabic", "arb_Arab": "Modern Standard Arabic", "ars_Arab": "Najdi Arabic",
    "ary_Arab": "Moroccan Arabic", "arz_Arab": "Egyptian Arabic", "asm_Beng": "Assamese", "ast_Latn": "Asturian",
    "awa_Deva": "Awadhi", "ayr_Latn": "Central Aymara", "azb_Arab": "South Azerbaijani",
    "azj_Latn": "North Azerbaijani", "bak_Cyrl": "Bashkir", "bam_Latn": "Bambara", "ban_Latn": "Balinese",
    "bel_Cyrl": "Belarusian", "bem_Latn": "Bemba", "ben_Beng": "Bengali", "bho_Deva": "Bhojpuri",
    "bjn_Arab": "Banjar (Arabic script)", "bjn_Latn": "Banjar (Latin script)", "bod_Tibt": "Standard Tibetan",
    "bos_Latn": "Bosnian", "bug_Latn": "Buginese", "bul_Cyrl": "Bulgarian", "cat_Latn": "Catalan",
    "ceb_Latn": "Cebuano", "ces_Latn": "Czech", "cjk_Latn": "Chokwe", "ckb_Arab": "Central Kurdish",
    "crh_Latn": "Crimean Tatar", "cym_Latn": "Welsh", "dan_Latn": "Danish", "deu_Latn": "German",
    "dik_Latn": "Southwestern Dinka", "dyu_Latn": "Dyula", "dzo_Tibt": "Dzongkha", "ell_Grek": "Greek",
    "eng_Latn": "English", "epo_Latn": "Esperanto", "est_Latn": "Estonian", "eus_Latn": "Basque",
    "ewe_Latn": "Ewe", "fao_Latn": "Faroese", "pes_Arab": "Western Persian", "fij_Latn": "Fijian",
    "fin_Latn": "Finnish", "fon_Latn": "Fon", "fra_Latn": "French", "fur_Latn": "Friulian",
    "fuv_Latn": "Nigerian Fulfulde", "gla_Latn": "Scottish Gaelic", "gle_Latn": "Irish", "glg_Latn": "Galician",
    "grn_Latn": "Guarani", "guj_Gujr": "Gujarati", "hat_Latn": "Haitian Creole", "hau_Latn": "Hausa",
    "heb_Hebr": "Hebrew", "hin_Deva": "Hindi", "hne_Deva": "Chhattisgarhi", "hrv_Latn": "Croatian",
    "hun_Latn": "Hungarian", "hye_Armn": "Armenian", "ibo_Latn": "Igbo", "ilo_Latn": "Ilocano",
    "ind_Latn": "Indonesian", "isl_Latn": "Icelandic", "ita_Latn": "Italian", "jav_Latn": "Javanese",
    "jpn_Jpan": "Japanese", "kab_Latn": "Kabyle", "kac_Latn": "Jingpho", "kam_Latn": "Kamba",
    "kan_Knda": "Kannada", "kas_Arab": "Kashmiri (Arabic script)", "kas_Deva": "Kashmiri (Devanagari script)",
    "kat_Geor": "Georgian", "knc_Arab": "Central Kanuri (Arabic script)", "knc_Latn": "Central Kanuri (Latin script)",
    "kaz_Cyrl": "Kazakh", "kbp_Latn": "Kabiye", "kea_Latn": "Kabuverdianu", "khm_Khmr": "Khmer",
    "kik_Latn": "Kikuyu", "kin_Latn": "Kinyarwanda", "kir_Cyrl": "Kyrgyz", "kmb_Latn": "Kimbundu",
    "kon_Latn": "Kikongo", "kor_Hang": "Korean", "kmr_Latn": "Northern Kurdish", "lao_Laoo": "Lao",
    "lvs_Latn": "Standard Latvian", "lij_Latn": "Ligurian", "lim_Latn": "Limburgish", "lin_Latn": "Lingala",
    "lit_Latn": "Lithuanian", "lmo_Latn": "Lombard", "ltg_Latn": "Latgalian", "ltz_Latn": "Luxembourgish",
    "lua_Latn": "Luba-Kasai", "lug_Latn": "Ganda", "luo_Latn": "Luo", "lus_Latn": "Mizo", "mag_Deva": "Magahi",
    "mai_Deva": "Maithili", "mal_Mlym": "Malayalam", "mar_Deva": "Marathi", "min_Latn": "Minangkabau",
    "mkd_Cyrl": "Macedonian", "plt_Latn": "Plateau Malagasy", "mlt_Latn": "Maltese", "mni_Beng": "Meitei",
    "khk_Cyrl": "Halh Mongolian", "mos_Latn": "Mossi", "mri_Latn": "Maori", "zsm_Latn": "Standard Malay",
    "mya_Mymr": "Burmese", "nld_Latn": "Dutch", "nno_Latn": "Norwegian Nynorsk", "nob_Latn": "Norwegian Bokmal",
    "npi_Deva": "Nepali", "nso_Latn": "Northern Sotho", "nus_Latn": "Nuer", "nya_Latn": "Nyanja",
    "oci_Latn": "Occitan", "gaz_Latn": "West Central Oromo", "ory_Orya": "Odia", "pag_Latn": "Pangasinan",
    "pan_Guru": "Eastern Panjabi", "pap_Latn": "Papiamento", "pol_Latn": "Polish", "por_Latn": "Portuguese",
    "prs_Arab": "Dari", "pbt_Arab": "Southern Pashto", "quy_Latn": "Ayacucho Quechua", "ron_Latn": "Romanian",
    "run_Latn": "Rundi", "rus_Cyrl": "Russian", "sag_Latn": "Sango", "san_Deva": "Sanskrit",
    "sat_Beng": "Santali", "scn_Latn": "Sicilian", "shn_Mymr": "Shan", "sin_Sinh": "Sinhala",
    "slk_Latn": "Slovak", "slv_Latn": "Slovenian", "smo_Latn": "Samoan", "sna_Latn": "Shona",
    "snd_Arab": "Sindhi", "som_Latn": "Somali", "sot_Latn": "Southern Sotho", "spa_Latn": "Spanish",
    "als_Latn": "Tosk Albanian", "srd_Latn": "Sardinian", "srp_Cyrl": "Serbian", "ssw_Latn": "Swati",
    "sun_Latn": "Sundanese", "swe_Latn": "Swedish", "swh_Latn": "Swahili", "szl_Latn": "Silesian",
    "tam_Taml": "Tamil", "tat_Cyrl": "Tatar", "tel_Telu": "Telugu", "tgk_Cyrl": "Tajik", "tgl_Latn": "Tagalog",
    "tha_Thai": "Thai", "tir_Ethi": "Tigrinya", "taq_Latn": "Tamasheq (Latin script)",
    "taq_Tfng": "Tamasheq (Tifinagh script)", "tpi_Latn": "Tok Pisin", "tsn_Latn": "Tswana", "tso_Latn": "Tsonga",
    "tuk_Latn": "Turkmen", "tum_Latn": "Tumbuka", "tur_Latn": "Turkish", "twi_Latn": "Twi",
    "tzm_Tfng": "Central Atlas Tamazight", "uig_Arab": "Uyghur", "ukr_Cyrl": "Ukrainian", "umb_Latn": "Umbundu",
    "urd_Arab": "Urdu", "uzn_Latn": "Northern Uzbek", "vec_Latn": "Venetian", "vie_Latn": "Vietnamese",
    "war_Latn": "Waray", "wol_Latn": "Wolof", "xho_Latn": "Xhosa", "ydd_Hebr": "Eastern Yiddish",
    "yor_Latn": "Yoruba", "yue_Hant": "Yue Chinese", "zho_Hans": "Chinese (Simplified)",
    "zho_Hant": "Chinese (Traditional)", "zul_Latn": "Zulu",
}

# Common names -> code. The *name* shown to an LLM is the alias the user typed (or, for a code,
# the preferred display name below), so "Iraqi Arabic" stays "Iraqi Arabic" in the prompt.
ALIASES = {
    "arabic": "arb_Arab", "standard arabic": "arb_Arab", "msa": "arb_Arab",
    "iraqi arabic": "acm_Arab", "iraqi": "acm_Arab", "mesopotamian arabic": "acm_Arab",
    "tunisian arabic": "aeb_Arab", "tunisian": "aeb_Arab",
    "egyptian arabic": "arz_Arab", "egyptian": "arz_Arab",
    "moroccan arabic": "ary_Arab", "moroccan": "ary_Arab", "darija": "ary_Arab",
    "levantine arabic": "apc_Arab", "syrian arabic": "apc_Arab", "lebanese arabic": "apc_Arab",
    "palestinian arabic": "ajp_Arab", "jordanian arabic": "ajp_Arab",
    "saudi arabic": "ars_Arab", "najdi arabic": "ars_Arab", "yemeni arabic": "acq_Arab",
    "english": "eng_Latn", "french": "fra_Latn", "german": "deu_Latn", "spanish": "spa_Latn",
    "persian": "pes_Arab", "farsi": "pes_Arab", "kurdish": "ckb_Arab", "sorani": "ckb_Arab",
    "chinese": "zho_Hans", "mandarin": "zho_Hans", "portuguese": "por_Latn", "italian": "ita_Latn",
    "russian": "rus_Cyrl", "turkish": "tur_Latn", "hebrew": "heb_Hebr", "hindi": "hin_Deva", "urdu": "urd_Arab",
    "swahili": "swh_Latn", "malay": "zsm_Latn", "latvian": "lvs_Latn", "pashto": "pbt_Arab",
    "albanian": "als_Latn", "norwegian": "nob_Latn", "mongolian": "khk_Cyrl", "oromo": "gaz_Latn",
    "malagasy": "plt_Latn", "uzbek": "uzn_Latn", "nepali": "npi_Deva", "yiddish": "ydd_Hebr",
}

# Display name used in LLM prompts when the user passes a bare code.
DISPLAY = {"arb_Arab": "Arabic", "eng_Latn": "English", "acm_Arab": "Iraqi Arabic",
           "zho_Hans": "Chinese", "zho_Hant": "Traditional Chinese"}

_BY_NAME = {v.lower(): k for k, v in FLORES200.items()}


def is_code(s: str) -> bool:
    return s in FLORES200


def lookup_code(name: str) -> str | None:
    """Name / alias / code -> FLORES code, or None when unknown."""
    if name in FLORES200:
        return name
    key = " ".join(name.lower().split())
    return ALIASES.get(key) or _BY_NAME.get(key)


def display_name(lang: str) -> str:
    if lang in FLORES200:
        return DISPLAY.get(lang, FLORES200[lang])
    return lang


def suggest(name: str, n: int = 5) -> list[str]:
    pool = {**{k.lower(): k for k in FLORES200}, **_BY_NAME, **ALIASES}
    hits = difflib.get_close_matches(name.lower(), list(pool), n=n, cutoff=0.5)
    out = []
    for h in hits:
        code = pool[h] if pool[h] in FLORES200 else h
        label = f"{code} ({FLORES200.get(code, '')})"
        if label not in out:
            out.append(label)
    return out


def resolve(lang: str, arch: str, code: str | None = None) -> tuple[str, str | None]:
    """Return (prompt_label, flores_code).

    causal: the label is what the LLM sees; the code is informative only (None if unknown).
    seq2seq: a code is mandatory; unknown names raise ConfigError with suggestions.
    """
    if code is not None and code not in FLORES200:
        raise ConfigError(f"unknown FLORES-200 code {code!r}; close matches: {', '.join(suggest(code)) or '-'}")
    label = display_name(lang)
    c = code or lookup_code(lang)
    if arch == "seq2seq" and c is None:
        sugg = ", ".join(suggest(lang)) or "see `tune-mt infer --list-languages`"
        raise ConfigError(
            f"NLLB needs a FLORES-200 code and {lang!r} is not in the language table. "
            f"Pass a code (e.g. --src-lang acm_Arab) or keep the name and add --src-code/--tgt-code. "
            f"Close matches: {sugg}")
    return label, c


def table(query: str | None = None) -> list[tuple[str, str]]:
    rows = sorted(FLORES200.items(), key=lambda kv: kv[1])
    if query:
        q = query.lower()
        alias_codes = {c for a, c in ALIASES.items() if q in a}
        rows = [(c, n) for c, n in rows if q in c.lower() or q in n.lower() or c in alias_codes]
    return rows
