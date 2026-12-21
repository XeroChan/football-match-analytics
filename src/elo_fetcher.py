"""Fetch and match leak-free pre-match ClubElo ratings from ``clubelo.com``."""

from __future__ import annotations

import argparse
import difflib
import html as html_lib
import logging
import re
import time
import unicodedata
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import requests
from rich.progress import Progress

from src.logging_utils import (
    add_logging_args,
    create_progress,
    ensure_logging,
    progress_task,
    setup_logging,
)
from src.lstm_config import load_lstm_config, resolve_project_path

logger = logging.getLogger(__name__)
_PROGRESS_BATCH_SIZE = 32


@contextmanager
def _maybe_progress(
    progress: Progress | None,
    show_progress: bool,
) -> Generator[Progress | None]:
    """Yield an existing progress bar, create a scoped one, or yield ``None``."""
    if progress is not None:
        yield progress
        return
    if not show_progress:
        yield None
        return
    with create_progress() as scoped:
        yield scoped


CLUBELO_BASE_URL = "https://clubelo.com"
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
}
METADATA_COLS = (
    "match_id",
    "start_date",
    "home_team_id",
    "away_team_id",
    "home_team_name",
    "away_team_name",
    "home_country_name",
    "away_country_name",
)

# Maps WhoScored country_name -> ClubElo 3-letter country code(s) from clubelo.com/Ranking.
COUNTRY_NAME_TO_CLUBELO_CODES: dict[str, tuple[str, ...]] = {
    "Austria": ("AUT",),
    "Belgium": ("BEL",),
    "Bosnia-Herzegovina": ("BIH",),
    "Brazil": ("BRA",),
    "Canada": ("USA", "CAN"),
    "Colombia": ("COL",),
    "Croatia": ("CRO",),
    "Cyprus": ("CYP",),
    "Czech Republic": ("CZE",),
    "Denmark": ("DEN",),
    "England": ("ENG",),
    "France": ("FRA",),
    "Germany": ("GER",),
    "Greece": ("GRE",),
    "Hungary": ("HUN",),
    "Israel": ("ISR",),
    "Italy": ("ITA",),
    "Latvia": ("LVA",),
    "Netherlands": ("NED",),
    "Norway": ("NOR",),
    "Poland": ("POL",),
    "Portugal": ("POR",),
    "Russia": ("RUS",),
    "Scotland": ("SCO",),
    "Serbia": ("SRB",),
    "Spain": ("ESP",),
    "Spagna": ("ESP",),
    "Switzerland": ("SUI",),
    "Turkey": ("TUR",),
    "İngiltere": ("ENG",),
    "USA": ("USA",),
    "Ukraine": ("UKR",),
    "Wales": ("ENG", "WAL"),
}

NATIONAL_TEAM_KEYS: frozenset[str] = frozenset(
    {
        "austria",
        "belgium",
        "bosniaandherzegovina",
        "bosniaherzegovina",
        "brazil",
        "canada",
        "colombia",
        "croatia",
        "cyprus",
        "czechia",
        "czechrepublic",
        "denmark",
        "england",
        "france",
        "germany",
        "greece",
        "hungary",
        "israel",
        "italy",
        "latvia",
        "netherlands",
        "norway",
        "poland",
        "portugal",
        "russia",
        "scotland",
        "serbia",
        "spain",
        "switzerland",
        "turkey",
        "turkiye",
        "ukraine",
        "usa",
        "wales",
    },
)

# Normalized WhoScored team name -> normalized ClubElo club name.
TEAM_NAME_ALIASES: dict[str, str] = {
    # England / Wales
    "manutd": "manunited",
    "manchesterutd": "manunited",
    "manchesterunited": "manunited",
    "wolves": "wolves",
    "wolverhamptonwanderers": "wolves",
    "nottinghamforest": "forest",
    "sheffieldutd": "sheffieldunited",
    "sheffieldwed": "sheffieldwednesday",
    "wba": "westbrom",
    "westbrom": "westbrom",
    "westbromwich": "westbrom",
    "spurs": "tottenham",
    "tottenhamhotspur": "tottenham",
    "qpr": "queensparkrangers",
    "hull": "hullcity",
    "afcwimbledon": "afcwimbledon",
    "miltonkeynesdons": "mkdons",
    "notts": "nottscounty",
    "nottsco": "nottscounty",
    "exeter": "exetercity",
    "stockportcounty": "stockport",
    "york": "yorkcity",
    "newport": "newportcounty",
    # Germany
    "bayernmunich": "bayernmunchen",
    "borussiadortmund": "dortmund",
    "bayerleverkusen": "leverkusen",
    "eintrachtfrankfurt": "frankfurt",
    "borussiamgladbach": "gladbach",
    "borussiamonchengladbach": "gladbach",
    "rbl": "rbleipzig",
    "tsghoffenheim": "hoffenheim",
    "vfbstuttgart": "stuttgart",
    "vflwolfsburg": "wolfsburg",
    "vflbochum": "bochum",
    "werderbremen": "werder",
    "mainz": "mainz05",
    "scfreiburg": "freiburg",
    "fckoln": "koln",
    "hamburgersv": "hsv",
    "arminiabielefeld": "bielefeld",
    "dynamodresden": "dresden",
    "eintrachtbraunschweig": "braunschweig",
    "fortunaduesseldorf": "duesseldorf",
    "greutherfuerth": "fuerth",
    "hansarostock": "rostock",
    "herthaberlin": "hertha",
    "kaiserslautern": "lautern",
    "preussenmuenster": "muenster",
    # Spain
    "athleticclub": "bilbao",
    "athleticbilbao": "bilbao",
    "atleticomadrid": "atletico",
    "realbetis": "betis",
    "realsociedad": "sociedad",
    "celtavigo": "celta",
    "deportivoalaves": "alaves",
    "deportivo": "depor",
    "racingsantander": "santander",
    "realoviedo": "oviedo",
    "realvalladolid": "valladolid",
    # Italy
    "acmilan": "milan",
    "inter": "internazionale",
    "intermilan": "internazionale",
    "asroma": "roma",
    "sslazio": "lazio",
    "hellasverona": "verona",
    # France
    "parissaintgermain": "parissg",
    "psg": "parissg",
    "olympiquelyonnais": "lyon",
    "olympiquedemarseille": "marseille",
    "asmonaco": "monaco",
    "staderennais": "rennes",
    "stadebrestois": "brest",
    "rcstrasbourg": "strasbourg",
    "rclens": "lens",
    "losc": "lille",
    "losclille": "lille",
    # Netherlands / Portugal / Belgium / Czech / Russia / Turkey / Scotland / Greece / Cyprus
    "psveindhoven": "psv",
    "fctwente": "twente",
    "fcutrecht": "utrecht",
    "fortunasittard": "sittard",
    "nacbreda": "breda",
    "rkcwaalwijk": "rkc",
    "almerecityfc": "almere",
    "fcporto": "porto",
    "sportingcp": "sporting",
    "slbenfica": "benfica",
    "vitoriaguimaraes": "guimaraes",
    "vitoriadeguimaraes": "guimaraes",
    "avsfutebolsad": "avs",
    "estreladaamadora": "estrela",
    "fcvdendereh": "dender",
    "royalantwerp": "antwerp",
    "sportingcharleroi": "charleroi",
    "standardliege": "standard",
    "clubbrugge": "brugge",
    "unionsg": "stgillis",
    "unionstgilloise": "stgillis",
    "slaviaprague": "slaviapraha",
    "spartaprague": "spartapraha",
    "zenitstpetersburg": "zenit",
    "cskamoscow": "cskamoskva",
    "spartakmoscow": "spartakmoskva",
    "lokomotivmoscow": "lokmoskva",
    "dynamomoscow": "dynamomoskva",
    "krylyasovetovsamara": "kryliasovetov",
    "akhmatgrozny": "terekgrozny",
    "fkakhmat": "terekgrozny",
    "fakel": "fakelvoronezh",
    "rodina": "rodinamoskva",
    "heartofmidlothian": "hearts",
    "aekathens": "aek",
    "pafosfc": "paphos",
    "kayserispor": "kayseri",
    "fckobenhavn": "kobenhavn",
    "redstarbelgrade": "crvenazvezda",
    "legiowarsaw": "legiawarszawa",
    "legiawarsaw": "legiawarszawa",
    "lechpoznan": "lechpoznan",
    "rakowczestochowa": "rakowczestochowa",
    # Americas (Brazil / USA / Canada)
    "americamg": "americamineiro",
    "atleticogo": "atleticogoianiense",
    "atleticomg": "atleticomineiro",
    "botafogorj": "botafogo",
    "redbullbragantino": "bragantino",
    "newengland": "newenglandrevolution",
    "newyork": "newyorkredbulls",
    "kansascity": "sportingkc",
    "chicago": "chicagofire",
    "colorado": "coloradorapids",
    "columbus": "columbuscrew",
    "houston": "houstondynamo",
    "orlando": "orlandocity",
    "philadelphia": "philadelphiaunion",
    "portland": "portlandtimbers",
    "saltlake": "realsaltlake",
    "sanjose": "sanjoseearthquakes",
    "stlouiscity": "stlouiscity",
    "lagalaxy": "lagalaxy",
    "montreal": "montreal",
    "toronto": "torontofc",
    "vancouver": "vancouver",
}

_CLUB_AFFIXES = frozenset(
    {
        "ac",
        "afc",
        "as",
        "bk",
        "ca",
        "cd",
        "cf",
        "club",
        "de",
        "fc",
        "fk",
        "futebol",
        "if",
        "ik",
        "kfc",
        "krc",
        "kv",
        "losc",
        "ogc",
        "osc",
        "rc",
        "rb",
        "rsc",
        "sad",
        "sc",
        "sd",
        "sk",
        "ss",
        "sv",
        "tsg",
        "ud",
        "us",
        "vfb",
        "vfl",
    },
)

_TR_BLOCK_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL)
_RANKING_ROW_RE = re.compile(
    r'<a href="/([A-Z]{3})".*?<a href="/([^"]+)"><span class="NonAst">([^<]*)</span>\s*'
    r'<span class="Ast">([^<]+)</span></a>.*?<td class="r">([^<]+)</td>',
    re.DOTALL,
)
_HISTORY_OBJ_RE = re.compile(r'\{[^{}]*"Date"\s*:\s*"(\d{4}-\d{2}-\d{2})[^"]*"[^{}]*\}')
_ELO_FIELD_RE = re.compile(r'"Elo"\s*:\s*(-?\d+(?:\.\d+)?)')
_GOLO_FIELD_RE = re.compile(r'"Golo"\s*:\s*(-?\d+(?:\.\d+)?)')


def _normalize_key(text: str) -> str:
    """Fold Unicode accents to ASCII and keep only lowercase alphanumeric characters."""
    ascii_text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", ascii_text.lower())


def _strip_club_affixes(text: str) -> str:
    """Normalize a club name after removing common club prefixes/suffixes."""
    ascii_text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    tokens = re.findall(r"[a-z0-9]+", ascii_text.lower())
    cleaned = ["united" if tok == "utd" else tok for tok in tokens if tok not in _CLUB_AFFIXES]
    return "".join(cleaned) if cleaned else "".join(tokens)


def _safe_slug_filename(slug: str) -> str:
    """Convert a ClubElo URL slug into a filesystem-safe stem."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", slug)


def expected_home_win_prob(home_elo: float, away_elo: float) -> float:
    """Compute baseline expected win probability from an Elo difference (400-point scale)."""
    return 1.0 / (1.0 + 10.0 ** ((away_elo - home_elo) / 400.0))


def load_match_metadata(
    data_dir: Path | str = "output",
    *,
    show_progress: bool = False,
    progress: Progress | None = None,
) -> pd.DataFrame:
    """Load unique match metadata rows and derive leak-free ``elo_date = start_date - 1d``.

    Args:
        data_dir: Directory containing ``match_*_metadata.csv`` or ``combined/``.
        show_progress: Display a progress bar when loading multiple per-match CSV files.
        progress: Optional caller-managed Rich ``Progress`` instance.

    Returns:
        DataFrame sorted by ``match_id`` with parsed ``start_date`` and ``elo_date``.
    """
    root = Path(data_dir)
    per_match = sorted(root.glob("match_*_metadata.csv"))
    if per_match:
        with _maybe_progress(progress, show_progress) as active_progress:
            if active_progress is not None:
                with progress_task(
                    active_progress,
                    "Loading match metadata",
                    total=len(per_match),
                ) as task_id:
                    frames = []
                    for path in per_match:
                        frames.append(pd.read_csv(path, usecols=list(METADATA_COLS)))
                        active_progress.advance(task_id, 1)
            else:
                frames = [pd.read_csv(path, usecols=list(METADATA_COLS)) for path in per_match]
        meta = pd.concat(frames, ignore_index=True)
    else:
        combined = root / "combined" / "combined_metadata.csv"
        if not combined.exists():
            raise FileNotFoundError(
                f"No match_*_metadata.csv or '{combined}' found in '{root}'.",
            )
        meta = pd.read_csv(combined, usecols=list(METADATA_COLS))

    meta = meta.drop_duplicates(subset=["match_id"]).sort_values("match_id").reset_index(drop=True)
    parsed_start = pd.to_datetime(meta["start_date"], errors="coerce")
    if parsed_start.isna().any():
        bad_ids = meta.loc[parsed_start.isna(), "match_id"].tolist()[:5]
        raise ValueError(f"Unparseable start_date for match_id(s): {bad_ids}")

    meta["start_date"] = parsed_start.dt.strftime("%Y-%m-%d")
    meta["elo_date"] = (parsed_start - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    return meta


def parse_ranking_html(html_text: str) -> pd.DataFrame:
    """Parse club directory rows from ``https://clubelo.com/Ranking`` HTML.

    Returns:
        DataFrame with columns ``country_code``, ``slug``, ``tlc``, ``club_name``, ``current_elo``.
    """
    seen_slugs: set[str] = set()
    rows: list[dict[str, object]] = []
    for tr_body in _TR_BLOCK_RE.findall(html_text):
        match = _RANKING_ROW_RE.search(tr_body)
        if match is None:
            continue
        fed, slug, tlc, raw_name, raw_elo = match.groups()
        clean_slug = html_lib.unescape(slug.strip())
        if not clean_slug or clean_slug in seen_slugs:
            continue
        elo_num = pd.to_numeric(raw_elo.strip(), errors="coerce")
        if pd.isna(elo_num):
            continue
        seen_slugs.add(clean_slug)
        rows.append(
            {
                "country_code": fed.strip(),
                "slug": clean_slug,
                "tlc": tlc.strip(),
                "club_name": html_lib.unescape(raw_name.strip()),
                "current_elo": float(elo_num),
            },
        )
    if not rows:
        raise ValueError("No club rows parsed from ClubElo /Ranking HTML.")
    return pd.DataFrame(rows)


def parse_club_history_html(html_text: str) -> pd.DataFrame:
    """Parse historical daily ``date``, ``elo``, ``golo`` points from a ClubElo club page."""
    records_by_date: dict[str, tuple[float, float | None]] = {}
    for match in _HISTORY_OBJ_RE.finditer(html_text):
        obj_text = match.group(0)
        elo_match = _ELO_FIELD_RE.search(obj_text)
        if elo_match is None:
            continue
        date_str = match.group(1)
        elo_val = float(elo_match.group(1))
        golo_match = _GOLO_FIELD_RE.search(obj_text)
        golo_val = float(golo_match.group(1)) if golo_match is not None else None
        prev = records_by_date.get(date_str)
        # Prefer the point carrying Golo if duplicate segment entries appear for the same date.
        if prev is None or (prev[1] is None and golo_val is not None):
            records_by_date[date_str] = (elo_val, golo_val)

    if not records_by_date:
        return pd.DataFrame(columns=["date", "elo", "golo"])

    rows = [
        {"date": date_str, "elo": vals[0], "golo": vals[1]}
        for date_str, vals in sorted(records_by_date.items())
    ]
    return pd.DataFrame(rows)


def _http_get_text(
    url: str,
    session: requests.Session,
    delay_seconds: float,
) -> str:
    """Fetch UTF-8 text from ``url`` with retries and polite rate limiting."""
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(url, headers=REQUEST_HEADERS, timeout=20)
            if response.status_code in {429, 500, 502, 503, 504}:
                time.sleep(delay_seconds * (2**attempt) + 0.5)
                continue
            response.raise_for_status()
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            return response.text
        except requests.RequestException as exc:
            last_exc = exc
            time.sleep(delay_seconds * (2**attempt) + 0.25)
    raise RuntimeError(f"Failed to fetch '{url}': {last_exc}")


def fetch_club_directory(
    cache_dir: Path | str,
    session: requests.Session | None = None,
    delay_seconds: float = 0.05,
    allow_network: bool = True,
) -> pd.DataFrame:
    """Load (or download and cache) the global club directory from ``clubelo.com/Ranking``."""
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    dir_csv = cache_root / "club_directory.csv"
    ranking_html = cache_root / "ranking.html"

    if dir_csv.exists() and dir_csv.stat().st_size > 0:
        return pd.read_csv(dir_csv)

    if ranking_html.exists() and ranking_html.stat().st_size > 0:
        directory_df = parse_ranking_html(ranking_html.read_text(encoding="utf-8"))
        directory_df.to_csv(dir_csv, index=False, encoding="utf-8")
        return directory_df

    if not allow_network:
        raise FileNotFoundError(
            f"Missing '{dir_csv}' and '{ranking_html}' while allow_network=False.",
        )

    own_session = session is None
    client = session or requests.Session()
    try:
        html_text = _http_get_text(f"{CLUBELO_BASE_URL}/Ranking", client, delay_seconds)
    finally:
        if own_session:
            client.close()

    ranking_html.write_text(html_text, encoding="utf-8")
    directory_df = parse_ranking_html(html_text)
    directory_df.to_csv(dir_csv, index=False, encoding="utf-8")
    return directory_df


def fetch_club_history(
    slug: str,
    cache_dir: Path | str,
    session: requests.Session | None = None,
    delay_seconds: float = 0.05,
    allow_network: bool = True,
) -> pd.DataFrame:
    """Load (or fetch and cache) historical daily Elo ratings for one ClubElo slug."""
    clubs_dir = Path(cache_dir) / "clubs"
    clubs_dir.mkdir(parents=True, exist_ok=True)
    csv_path = clubs_dir / f"{_safe_slug_filename(slug)}.csv"

    if csv_path.exists() and csv_path.stat().st_size > 0:
        df = pd.read_csv(csv_path)
        if not df.empty and {"date", "elo"}.issubset(df.columns):
            return df.sort_values("date").reset_index(drop=True)

    if not allow_network:
        return pd.DataFrame(columns=["date", "elo", "golo"])

    own_session = session is None
    client = session or requests.Session()
    try:
        html_text = _http_get_text(f"{CLUBELO_BASE_URL}/{slug}", client, delay_seconds)
    finally:
        if own_session:
            client.close()

    hist_df = parse_club_history_html(html_text)
    hist_df.to_csv(csv_path, index=False, encoding="utf-8")
    return hist_df


def lookup_rating_asof(
    history_df: pd.DataFrame,
    elo_date: str,
) -> tuple[float | None, float | None, str | None]:
    """Return latest ``(elo, golo, asof_date)`` with ``date <= elo_date`` (strictly causal)."""
    if history_df.empty:
        return None, None, None
    eligible = history_df[history_df["date"].astype(str) <= elo_date]
    if eligible.empty:
        return None, None, None
    latest = eligible.iloc[-1]
    elo_val = float(latest["elo"])
    raw_golo = latest.get("golo")
    golo_val = float(raw_golo) if raw_golo is not None and pd.notna(raw_golo) else None
    return elo_val, golo_val, str(latest["date"])


def _build_country_index(
    directory_df: pd.DataFrame,
    country_codes: tuple[str, ...],
) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Index club names for ``country_codes`` into exact and affix-stripped lookup dicts."""
    subset = directory_df[directory_df["country_code"].isin(country_codes)]
    exact_map: dict[str, tuple[str, str]] = {}
    stripped_map: dict[str, tuple[str, str]] = {}
    for row in subset.itertuples(index=False):
        club_name = str(row.club_name)
        slug = str(row.slug)
        exact_key = _normalize_key(club_name)
        stripped_key = _strip_club_affixes(club_name)
        slug_key = _normalize_key(slug)
        exact_map.setdefault(exact_key, (club_name, slug))
        exact_map.setdefault(slug_key, (club_name, slug))
        stripped_map.setdefault(stripped_key, (club_name, slug))
    return exact_map, stripped_map


def _find_best_fuzzy(
    target_key: str,
    candidates: Mapping[str, tuple[str, str]],
    cutoff: float = 0.78,
) -> tuple[str, str] | None:
    """Find best fuzzy club match inside a country candidate dict."""
    if not target_key or not candidates:
        return None
    matches = difflib.get_close_matches(target_key, list(candidates.keys()), n=1, cutoff=cutoff)
    if not matches:
        return None
    return candidates[matches[0]]


def match_club_in_directory(
    team_name: str,
    country_name: str,
    directory_df: pd.DataFrame,
) -> tuple[str | None, str | None, str]:
    """Match a WhoScored team to a ``clubelo.com`` club strictly within its country.

    Returns:
        Tuple ``(clubelo_name, slug, match_method)``.
    """
    norm_key = _normalize_key(team_name)
    if norm_key in NATIONAL_TEAM_KEYS or norm_key == _normalize_key(country_name):
        return None, None, "national_team"

    country_codes = COUNTRY_NAME_TO_CLUBELO_CODES.get(str(country_name).strip())
    if not country_codes:
        return None, None, "unknown_country"

    exact_map, stripped_map = _build_country_index(directory_df, country_codes)
    if not exact_map:
        return None, None, "country_empty"

    alias_key = TEAM_NAME_ALIASES.get(norm_key)
    if alias_key is not None and alias_key in exact_map:
        club, slug = exact_map[alias_key]
        return club, slug, "alias"

    if norm_key in exact_map:
        club, slug = exact_map[norm_key]
        return club, slug, "exact"

    stripped_key = _strip_club_affixes(team_name)
    if stripped_key in stripped_map:
        club, slug = stripped_map[stripped_key]
        return club, slug, "stripped"

    fuzzy = _find_best_fuzzy(stripped_key, stripped_map) or _find_best_fuzzy(norm_key, exact_map)
    if fuzzy is not None:
        return fuzzy[0], fuzzy[1], "fuzzy"

    return None, None, "unmatched"


def _round_or_none(value: float | None, ndigits: int = 2) -> float | None:
    return round(value, ndigits) if value is not None else None


def build_match_elo_table(
    data_dir: Path | str = "output",
    output_path: Path | str = "output/match_elo.csv",
    cache_dir: Path | str = "output/elo_cache",
    delay_seconds: float = 0.05,
    allow_network: bool = True,
    *,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Build and save leak-free pre-match ClubElo ratings for every scraped match.

    Args:
        data_dir: Directory containing match metadata CSVs.
        output_path: Destination CSV path (default: ``output/match_elo.csv``).
        cache_dir: Cache root storing ``club_directory.csv`` and ``clubs/<slug>.csv``.
        delay_seconds: Pause in seconds between HTTP requests for uncached pages.
        allow_network: When ``False``, relies exclusively on cached local files.
        show_progress: Display Rich progress bars across loading, fetching, and matching.

    Returns:
        DataFrame with pre-kickoff Elo/Golo ratings and matching diagnostics per match.
    """
    ensure_logging()
    rows: list[dict[str, object]] = []
    with create_progress(disable=not show_progress) as progress:
        meta = load_match_metadata(data_dir, progress=progress)
        session = requests.Session()
        try:
            with progress_task(progress, "Loading ClubElo directory"):
                directory_df = fetch_club_directory(
                    cache_dir=cache_dir,
                    session=session,
                    delay_seconds=delay_seconds,
                    allow_network=allow_network,
                )

            team_pairs = sorted(
                {
                    (str(r.home_country_name), str(r.home_team_name))
                    for r in meta.itertuples(index=False)
                }
                | {
                    (str(r.away_country_name), str(r.away_team_name))
                    for r in meta.itertuples(index=False)
                },
            )
            team_matches = {
                pair: match_club_in_directory(pair[1], pair[0], directory_df) for pair in team_pairs
            }

            unique_slugs = sorted({val[1] for val in team_matches.values() if val[1] is not None})
            logger.info(
                "Matched %d unique ClubElo clubs across %d scraped teams; loading histories...",
                len(unique_slugs),
                len(team_pairs),
            )
            histories: dict[str, pd.DataFrame] = {}
            hist_task = progress.add_task(
                "Fetching ClubElo histories",
                total=len(unique_slugs),
                status="",
            )
            for slug in unique_slugs:
                progress.update(hist_task, status=slug)
                histories[slug] = fetch_club_history(
                    slug=slug,
                    cache_dir=cache_dir,
                    session=session,
                    delay_seconds=delay_seconds,
                    allow_network=allow_network,
                )
                progress.advance(hist_task, 1)
            progress.update(hist_task, status="")
        finally:
            session.close()

        resolve_task = progress.add_task(
            "Resolving match Elo ratings",
            total=len(meta),
            status="",
        )
        pending = 0
        for row in meta.itertuples(index=False):
            elo_date = str(row.elo_date)
            h_name = str(row.home_team_name)
            h_country = str(row.home_country_name)
            a_name = str(row.away_team_name)
            a_country = str(row.away_country_name)

            h_club, h_slug, h_method = team_matches[(h_country, h_name)]
            a_club, a_slug, a_method = team_matches[(a_country, a_name)]

            h_elo, h_golo, h_asof = (
                lookup_rating_asof(histories[h_slug], elo_date)
                if h_slug is not None
                else (None, None, None)
            )
            a_elo, a_golo, a_asof = (
                lookup_rating_asof(histories[a_slug], elo_date)
                if a_slug is not None
                else (None, None, None)
            )

            has_both = h_elo is not None and a_elo is not None
            elo_diff = round(h_elo - a_elo, 2) if has_both else None
            golo_diff = (
                round(h_golo - a_golo, 4) if (h_golo is not None and a_golo is not None) else None
            )
            exp_home = round(expected_home_win_prob(h_elo, a_elo), 4) if has_both else None

            rows.append(
                {
                    "match_id": int(row.match_id),
                    "start_date": str(row.start_date),
                    "elo_date": elo_date,
                    "home_team_name": h_name,
                    "home_country": h_country,
                    "home_clubelo_name": h_club,
                    "home_clubelo_slug": h_slug,
                    "home_elo": _round_or_none(h_elo, 2),
                    "home_golo": _round_or_none(h_golo, 4),
                    "home_elo_asof_date": h_asof,
                    "home_match_method": h_method,
                    "away_team_name": a_name,
                    "away_country": a_country,
                    "away_clubelo_name": a_club,
                    "away_clubelo_slug": a_slug,
                    "away_elo": _round_or_none(a_elo, 2),
                    "away_golo": _round_or_none(a_golo, 4),
                    "away_elo_asof_date": a_asof,
                    "away_match_method": a_method,
                    "elo_diff": elo_diff,
                    "golo_diff": golo_diff,
                    "home_expected_win": exp_home,
                    "has_both_elo": has_both,
                },
            )
            pending += 1
            if pending >= _PROGRESS_BATCH_SIZE:
                progress.advance(resolve_task, pending)
                pending = 0
        if pending > 0:
            progress.advance(resolve_task, pending)

    out_df = pd.DataFrame(rows)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_file, index=False, encoding="utf-8")
    _log_coverage_report(out_df, out_file)
    return out_df


def _log_coverage_report(out_df: pd.DataFrame, out_file: Path) -> None:
    """Log coverage statistics and any unmatched club names."""
    total = len(out_df)
    both_ok = int(out_df["has_both_elo"].sum())
    pct_all = (100.0 * both_ok / total) if total else 0.0

    club_matches = (out_df["home_match_method"] != "national_team") & (
        out_df["away_match_method"] != "national_team"
    )
    club_total = int(club_matches.sum())
    club_ok = int((club_matches & out_df["has_both_elo"]).sum())
    pct_clubs = (100.0 * club_ok / club_total) if club_total else 0.0

    logger.info(
        "Saved '%s': %d/%d matches with both Elo (%.1f%%) | Club matches: %d/%d (%.1f%%)",
        out_file,
        both_ok,
        total,
        pct_all,
        club_ok,
        club_total,
        pct_clubs,
    )

    unmatched_teams: set[tuple[str, str, str]] = set()
    no_history_teams: set[tuple[str, str, str]] = set()
    for side in ("home", "away"):
        bad = out_df[
            out_df[f"{side}_match_method"].isin(["unmatched", "unknown_country", "country_empty"])
        ]
        unmatched_teams.update(
            (
                str(getattr(r, f"{side}_country")),
                str(getattr(r, f"{side}_team_name")),
                str(getattr(r, f"{side}_match_method")),
            )
            for r in bad.itertuples(index=False)
        )
        missing_hist = out_df[
            out_df[f"{side}_elo"].isna()
            & ~out_df[f"{side}_match_method"].isin(
                ["national_team", "unmatched", "unknown_country", "country_empty"],
            )
        ]
        no_history_teams.update(
            (
                str(getattr(r, f"{side}_country")),
                str(getattr(r, f"{side}_team_name")),
                str(getattr(r, f"{side}_clubelo_slug")),
            )
            for r in missing_hist.itertuples(index=False)
        )

    if unmatched_teams:
        logger.warning("Unmatched teams (%d):", len(unmatched_teams))
        for country, team, method in sorted(unmatched_teams):
            logger.warning("  - [%s] %s (%s)", country, team, method)
    if no_history_teams:
        logger.warning(
            "Matched teams missing pre-match history (%d):",
            len(no_history_teams),
        )
        for country, team, slug in sorted(no_history_teams):
            logger.warning("  - [%s] %s (slug=%s)", country, team, slug)


def _parse_cli_args() -> argparse.Namespace:
    """Parse CLI arguments for building ``output/match_elo.csv``."""
    parser = argparse.ArgumentParser(
        description="Fetch leak-free pre-match ClubElo ratings into output/match_elo.csv.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Metadata CSV directory (default: config).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (default: config elo_path).",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Cache directory for ranking HTML and club CSVs (default: <data_dir>/elo_cache).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.05,
        help="Pause in seconds between HTTP calls for uncached pages (default: 0.05).",
    )
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="Use only locally cached HTML/CSV files without HTTP requests.",
    )
    add_logging_args(parser)
    return parser.parse_args()


def main() -> None:
    """CLI entry point for generating ``output/match_elo.csv``."""
    args = _parse_cli_args()
    setup_logging(verbose=args.verbose, quiet=args.quiet)
    cfg = load_lstm_config()
    data_dir = (
        Path(args.data_dir) if args.data_dir is not None else resolve_project_path(cfg.data_dir)
    )
    output_path = (
        Path(args.output) if args.output is not None else resolve_project_path(cfg.elo_path)
    )
    cache_dir = Path(args.cache_dir) if args.cache_dir is not None else data_dir / "elo_cache"
    build_match_elo_table(
        data_dir=data_dir,
        output_path=output_path,
        cache_dir=cache_dir,
        delay_seconds=args.delay,
        allow_network=not args.no_network,
        show_progress=not args.quiet,
    )


__all__ = [
    "CLUBELO_BASE_URL",
    "COUNTRY_NAME_TO_CLUBELO_CODES",
    "TEAM_NAME_ALIASES",
    "build_match_elo_table",
    "expected_home_win_prob",
    "fetch_club_directory",
    "fetch_club_history",
    "load_match_metadata",
    "lookup_rating_asof",
    "match_club_in_directory",
    "parse_club_history_html",
    "parse_ranking_html",
]


if __name__ == "__main__":
    main()
