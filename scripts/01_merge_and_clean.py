"""
scripts/01_merge_and_clean.py
==============================
Merges Transfermarkt player metadata (market values, positions) with FBref
2024-25 season performance statistics via fuzzy name+club matching.

=============================================================================
PRE-CODE DATA INSPECTION FINDINGS (2026-03-30)
=============================================================================

--- data/transfer_mkt/players.csv  (33,789 rows, 23 cols) ---
Key columns used:
  player_id                         — unique TM player id
  name                              — full player name (e.g. "Miroslav Klose")
  current_club_name                 — official club long name (e.g. "Arsenal Football Club")
  current_club_domestic_competition_id — league code: GB1, ES1, L1, IT1, FR1 (top 5)
  market_value_in_eur               — current market value in euros (float, many nulls)
  highest_market_value_in_eur       — career peak value
  position                          — broad position: Attack / Midfield / Defender / Goalkeeper
  sub_position                      — fine-grained (Centre-Forward, Left-Back, etc.)
  date_of_birth                     — format "1978-06-09 00:00:00"
  country_of_citizenship            — nationality
  last_season                       — most recent season year (int)
  foot, height_in_cm                — physical attributes

  NOTE: Club names are full legal names, very different from FBref short names.
        Requires an alias dictionary.

--- data/transfer_mkt/player_valuations.csv  (507,815 rows, 6 cols) ---
  player_id, date, market_value_in_eur, current_club_name, current_club_id,
  player_club_domestic_competition_id
  NOT USED directly — we use market_value_in_eur from players.csv instead,
  which reflects the most current TM valuation.

--- data/player_stats/players_data-2024_2025.csv  (2,854 rows, 267 cols) ---
  This is a wide FBref-style table merging standard, shooting, passing, defense,
  possession, playing time, GK, and GK-advanced tables.
  Key columns:
    Player   — player name (e.g. "Max Aarons")
    Nation   — nationality code (e.g. "eng ENG")
    Pos      — position code, can be composite e.g. "DF,MF", "FW,MF"
    Squad    — short club name (e.g. "Arsenal", "Bayern Munich", "Dortmund")
    Comp     — competition name: one of "eng Premier League", "es La Liga",
               "de Bundesliga", "it Serie A", "fr Ligue 1"
    Age      — float age (e.g. 24.0)
    Born     — birth year (int)
    Min      — total minutes played
    90s      — matches played in 90-min equivalents
    Gls, Ast, xG, xAG — goals, assists, expected goals, expected assists
    PrgC, PrgP, PrgR  — progressive carries, passes, runs received
    Tkl, TklW, Int    — tackles, tackles won, interceptions
    SCA, GCA          — shot-creating actions, goal-creating actions
    SCA90, GCA90      — per-90 rates
    Touches, Carries  — possession
    Saves, Save%, GA, GA90, PSxG, PSxG+/- — GK columns
    #OPA, AvgDist, Stp, Stp%  — GK advanced cols
  Some players appear TWICE if they played for two clubs mid-season.
  Stats are CUMULATIVE per club stint, not aggregated.

--- data/player_stats/players_data_light-2024_2025.csv  (2,854 rows, 165 cols) ---
  Subset of columns from the full dataset — NOT USED here.
  All relevant stats are in players_data-2024_2025.csv.

=============================================================================
MATCHING STRATEGY
=============================================================================
  - Base: FBref rows (each row = player + club stint in 2024-25)
  - Look up: TM player via fuzzy match on normalized_name + normalized_club
  - Club normalization: map TM long names → FBref short names via CLUB_ALIASES
  - Fuzzy scoring: rapidfuzz token_sort_ratio on "{name}|{club}" composite key
  - Threshold: 85 (matches below are discarded as unmatched)
  - Low-confidence band: 85–92 → saved to low_confidence_matches.csv for review

NULL STRATEGY:
  - market_value_in_eur: nulls are retained in merged_raw/merged_clean BUT
    rows with null market value are excluded downstream in regression only.
    Null values likely reflect players with very low TM coverage.
  - Performance stats (xG, xAG, etc.): FBref uses NaN for players who had
    zero opportunity (e.g. a GK in the xG column). These are filled with 0.
  - Age/Born: derived from TM date_of_birth; if missing, use FBref Age column.
=============================================================================
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from rapidfuzz import fuzz, process

# ---------------------------------------------------------------------------
# Paths — all relative to project root
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
TM_PLAYERS     = ROOT / "data/transfer_mkt/players.csv"
FBREF_STATS    = ROOT / "data/player_stats/players_data-2024_2025.csv"
OUT_DIR        = ROOT / "data/processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Club alias dictionary: TM official name → FBref short name
# Covers all 96 clubs in top-5 leagues for season 2024-25.
# Mapping was manually verified against actual data inspection above.
# ---------------------------------------------------------------------------
CLUB_ALIASES = {
    # Premier League (GB1)
    "arsenal football club": "arsenal",
    "association football club bournemouth": "bournemouth",
    "aston villa football club": "aston villa",
    "brentford football club": "brentford",
    "brighton and hove albion football club": "brighton",
    "chelsea football club": "chelsea",
    "crystal palace football club": "crystal palace",
    "everton football club": "everton",
    "fulham football club": "fulham",
    "ipswich town": "ipswich town",
    "leicester city": "leicester city",
    "liverpool football club": "liverpool",
    "manchester city football club": "manchester city",
    "manchester united football club": "manchester utd",
    "newcastle united football club": "newcastle utd",
    "nottingham forest football club": "nott'ham forest",
    "southampton fc": "southampton",
    "tottenham hotspur football club": "tottenham",
    "west ham united football club": "west ham",
    "wolverhampton wanderers football club": "wolves",
    "holstein kiel": "holstein kiel",
    # La Liga (ES1)
    "futbol club barcelona": "barcelona",
    "real madrid club de fútbol": "real madrid",
    "club atlético de madrid s.a.d.": "atlético madrid",
    "athletic club bilbao": "athletic club",
    "real sociedad de fútbol s.a.d.": "real sociedad",
    "real betis balompié s.a.d.": "betis",
    "villarreal club de fútbol s.a.d.": "villarreal",
    "sevilla fútbol club s.a.d.": "sevilla",
    "reial club deportiu espanyol de barcelona s.a.d.": "espanyol",
    "girona fútbol club s. a. d.": "girona",
    "deportivo alavés s. a. d.": "alavés",
    "rayo vallecano de madrid s. a. d.": "rayo vallecano",
    "real club celta de vigo s. a. d.": "celta vigo",
    "club atlético osasuna": "osasuna",
    "getafe club de fútbol s. a. d. team dubai": "getafe",
    "real club deportivo mallorca s.a.d.": "mallorca",
    "real valladolid cf": "valladolid",
    "cd leganés": "leganés",
    "ud las palmas": "las palmas",
    "valencia club de fútbol s. a. d.": "valencia",
    # Bundesliga (L1)
    "fc bayern münchen": "bayern munich",
    "borussia dortmund": "dortmund",
    "bayer 04 leverkusen fußball": "leverkusen",
    "rasenballsport leipzig": "rb leipzig",
    "borussia verein für leibesübungen 1900 mönchengladbach": "gladbach",
    "eintracht frankfurt fußball ag": "eint frankfurt",
    "sport-club freiburg": "freiburg",
    "fußball-club augsburg 1907": "augsburg",
    "verein für bewegungsspiele stuttgart 1893": "stuttgart",
    "sportverein werder bremen von 1899": "werder bremen",
    "turn- und sportgemeinschaft 1899 hoffenheim fußball-spielbetriebs": "hoffenheim",
    "verein für leibesübungen wolfsburg": "wolfsburg",
    "1. fußballclub union berlin": "union berlin",
    "1. fußball- und sportverein mainz 05": "mainz 05",
    "1. fußballclub heidenheim 1846": "heidenheim",
    "vfl bochum": "bochum",
    "fußball-club st. pauli von 1910": "st. pauli",
    # Serie A (IT1)
    "football club internazionale milano s.p.a.": "inter",
    "juventus football club": "juventus",
    "associazione calcio milan": "milan",
    "associazione sportiva roma": "roma",
    "società sportiva lazio s.p.a.": "lazio",
    "atalanta bergamasca calcio s.p.a.": "atalanta",
    "società sportiva calcio napoli": "napoli",
    "fiorentina": "fiorentina",
    "associazione calcio fiorentina": "fiorentina",
    "bologna football club 1909": "bologna",
    "torino calcio": "torino",
    "udinese calcio": "udinese",
    "genoa cricket and football club": "genoa",
    "unione sportiva lecce": "lecce",
    "cagliari calcio": "cagliari",
    "hellas verona football club": "hellas verona",  # TM uses "Verona Hellas Football Club"
    "verona hellas football club": "hellas verona",
    "fc empoli": "empoli",
    "ac monza": "monza",
    "parma calcio 1913": "parma",
    "venezia fc": "venezia",
    "calcio como": "como",
    # Ligue 1 (FR1)
    "paris saint-germain football club": "paris s-g",
    "olympique de marseille": "marseille",
    "olympique lyonnais": "lyon",
    "lille olympique sporting club": "lille",
    "stade rennais football club": "rennes",
    "association sportive de monaco football club": "monaco",
    "olympique gymnaste club nice côte d'azur": "nice",
    "association de la jeunesse auxerroise": "auxerre",
    "stade brestois 29": "brest",
    "racing club de lens": "lens",
    "stade reims": "reims",
    "racing club de strasbourg alsace": "strasbourg",
    "montpellier hsc": "montpellier",
    "angers sporting club de l'ouest": "angers",
    "football club de nantes": "nantes",
    "toulouse football club": "toulouse",
    "le havre athletic club": "le havre",
    "as saint-étienne": "saint-étienne",
    "saint-etienne": "saint-étienne",
    "as saint-etienne": "saint-étienne",
}

# Reverse map (fbref short → fbref short) to allow passthrough if already short
for v in list(CLUB_ALIASES.values()):
    CLUB_ALIASES.setdefault(v, v)


def normalize_name(s: str) -> str:
    """Lowercase, strip whitespace, normalize unicode for fuzzy matching."""
    if not isinstance(s, str):
        return ""
    return s.lower().strip()


def normalize_club(s: str) -> str:
    """Map a club name (either TM official or FBref short) to canonical FBref short name."""
    key = normalize_name(s)
    return CLUB_ALIASES.get(key, key)


def make_composite_key(name: str, club: str) -> str:
    """Create a '{name}|{club}' key for fuzzy matching."""
    return f"{normalize_name(name)}|{normalize_club(club)}"


def load_transfermarkt(path: Path) -> pd.DataFrame:
    """
    Load and filter TM players.csv to top-5 league players with market values.
    Returns DataFrame with columns: tm_player_id, tm_name, tm_club_normalized,
    market_value_in_eur, highest_market_value_in_eur, position, sub_position,
    date_of_birth, country_of_citizenship, foot, height_in_cm
    """
    print("  Loading Transfermarkt players.csv ...")
    df = pd.read_csv(path, low_memory=False)
    print(f"  Raw rows: {len(df)}")

    # Filter to top-5 leagues
    top5_codes = {"GB1", "ES1", "L1", "IT1", "FR1"}
    df = df[df["current_club_domestic_competition_id"].isin(top5_codes)].copy()
    print(f"  After top-5 league filter: {len(df)} rows")

    # Normalize club names
    df["tm_club_normalized"] = df["current_club_name"].apply(normalize_club)

    # Build composite key
    df["composite_key"] = df.apply(
        lambda r: make_composite_key(r["name"], r["current_club_name"]), axis=1
    )

    # Parse age from date_of_birth
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
    today = pd.Timestamp("2025-06-01")  # reference: end of 2024-25 season
    df["tm_age"] = ((today - df["date_of_birth"]).dt.days / 365.25).round(1)

    rename = {
        "player_id": "tm_player_id",
        "name": "tm_name",
        "market_value_in_eur": "market_value_in_eur",
        "highest_market_value_in_eur": "highest_market_value_in_eur",
        "position": "tm_position_broad",
        "sub_position": "tm_sub_position",
        "country_of_citizenship": "nationality",
        "foot": "foot",
        "height_in_cm": "height_in_cm",
        "current_club_domestic_competition_id": "league_code",
    }
    df = df.rename(columns=rename)
    keep = list(rename.values()) + ["tm_club_normalized", "composite_key", "tm_age",
                                     "date_of_birth"]
    return df[keep]


def load_fbref(path: Path) -> pd.DataFrame:
    """
    Load FBref 2024-25 stats.
    Returns DataFrame with relevant columns and normalized composite key.
    """
    print("  Loading FBref players_data-2024_2025.csv ...")
    df = pd.read_csv(path, low_memory=False)
    print(f"  Raw rows: {len(df)}")

    # Drop duplicate header rows that FBref sometimes inserts (Rk == 'Rk')
    df = df[df["Rk"] != "Rk"].copy()

    # Build composite key
    df["composite_key"] = df.apply(
        lambda r: make_composite_key(r["Player"], r["Squad"]), axis=1
    )

    # Normalize club name (FBref Squad → canonical)
    df["squad_normalized"] = df["Squad"].apply(normalize_club)

    # Coerce numeric columns
    num_cols = [
        "Age", "Min", "90s", "Gls", "Ast", "xG", "xAG", "npxG", "PrgC", "PrgP",
        "PrgR", "Tkl", "TklW", "Int", "SCA", "GCA", "SCA90", "GCA90", "KP",
        "Touches", "Carries", "Sh", "SoT", "Cmp", "Att", "Cmp%",
        # GK columns
        "GA", "GA90", "SoTA", "Saves", "Save%", "CS", "CS%", "PSxG", "PSxG+/-",
        "#OPA", "#OPA/90", "AvgDist", "Stp", "Stp%",
        # Misc
        "Won%", "Fls", "Fld_stats_misc", "CrdY", "CrdR",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def fuzzy_match(fbref_df: pd.DataFrame, tm_df: pd.DataFrame,
                threshold: int = 85) -> pd.DataFrame:
    """
    Fuzzy-match each FBref row to a TM player using token_sort_ratio on composite keys.
    Returns merged DataFrame with match_score column.
    Only matches at or above `threshold` are included.
    """
    print("  Building TM composite key lookup ...")
    tm_keys = tm_df["composite_key"].tolist()
    tm_index = {key: i for i, key in enumerate(tm_keys)}

    print(f"  Fuzzy-matching {len(fbref_df)} FBref rows against "
          f"{len(tm_keys)} TM keys (threshold={threshold}) ...")

    results = []
    for idx, row in fbref_df.iterrows():
        query = row["composite_key"]
        # Try exact match first (fast path)
        if query in tm_index:
            best_match = query
            score = 100
        else:
            match = process.extractOne(
                query, tm_keys,
                scorer=fuzz.token_sort_ratio,
                score_cutoff=threshold,
            )
            if match is None:
                continue
            best_match, score, _ = match

        tm_row = tm_df.iloc[tm_index[best_match]]
        combined = {**row.to_dict(), **tm_row.to_dict(),
                    "match_score": score}
        results.append(combined)

    print(f"  Matched {len(results)} rows at threshold >= {threshold}")
    return pd.DataFrame(results)


def resolve_duplicate_keys(df: pd.DataFrame) -> pd.DataFrame:
    """
    When both FBref and TM have a 'composite_key' column after merge,
    keep only the FBref version (named composite_key_x) and drop _y.
    Applies to all _x / _y suffixed duplicates from the merge.
    """
    # Drop _y duplicates; rename _x → original
    drop_cols = [c for c in df.columns if c.endswith("_y")]
    rename_map = {c: c[:-2] for c in df.columns if c.endswith("_x")}
    df = df.drop(columns=drop_cols, errors="ignore")
    df = df.rename(columns=rename_map)
    return df


def main():
    print("=" * 60)
    print("SCRIPT 01 — Merge and Clean")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load sources
    # ------------------------------------------------------------------
    print("\n[1/6] Loading source data ...")
    tm_df    = load_transfermarkt(TM_PLAYERS)
    fbref_df = load_fbref(FBREF_STATS)

    total_tm    = len(tm_df)
    total_fbref = len(fbref_df)
    print(f"\n  TM top-5 league players: {total_tm}")
    print(f"  FBref player-club rows:  {total_fbref}")

    # ------------------------------------------------------------------
    # 2. Fuzzy match
    # ------------------------------------------------------------------
    print("\n[2/6] Fuzzy matching ...")
    merged = fuzzy_match(fbref_df, tm_df, threshold=85)

    # Resolve duplicate column names from pd.concat of dicts
    merged = resolve_duplicate_keys(merged)

    # ------------------------------------------------------------------
    # 3. Save merged_raw.csv (all matches >= 85)
    # ------------------------------------------------------------------
    print("\n[3/6] Saving merged_raw.csv ...")
    merged.to_csv(OUT_DIR / "merged_raw.csv", index=False)
    print(f"  merged_raw.csv: {len(merged)} rows")

    # ------------------------------------------------------------------
    # 4. Flag low-confidence matches (85–92) for review
    # ------------------------------------------------------------------
    low_conf = merged[(merged["match_score"] >= 85) & (merged["match_score"] < 92)].copy()
    low_conf = low_conf[["Player", "Squad", "tm_name", "tm_club_normalized",
                          "match_score"]].sort_values("match_score")
    low_conf.to_csv(OUT_DIR / "low_confidence_matches.csv", index=False)
    print(f"  low_confidence_matches.csv: {len(low_conf)} rows (scores 85–91)")

    # ------------------------------------------------------------------
    # 5. Clean merged dataset
    # ------------------------------------------------------------------
    print("\n[4/6] Cleaning merged dataset ...")
    df = merged.copy()

    # Drop duplicate players (same player matched to multiple TM records)
    # Keep the highest match_score per (Player, Squad) pair
    df = df.sort_values("match_score", ascending=False)
    df = df.drop_duplicates(subset=["Player", "Squad"], keep="first")
    print(f"  After dedup (Player+Squad): {len(df)} rows")

    # Derive age: prefer TM-derived tm_age; fall back to FBref Age column
    df["age"] = df["tm_age"].fillna(df["Age"])
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    # Fill numeric performance stat nulls with 0
    # Rationale: FBref fills non-applicable stats (e.g. GK xG) with NaN;
    # 0 is semantically correct for these cases.
    stat_fill_cols = [
        "Gls", "Ast", "xG", "xAG", "npxG", "PrgC", "PrgP", "PrgR",
        "Tkl", "TklW", "Int", "SCA", "GCA", "SCA90", "GCA90", "KP",
        "Touches", "Carries", "Sh", "SoT", "Cmp", "Att",
        "GA", "GA90", "SoTA", "Saves", "CS", "PSxG", "PSxG+/-",
        "#OPA", "Stp", "Fls",
    ]
    for col in stat_fill_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # market_value_in_eur: keep nulls; downstream regression will filter them
    mv_null_count = df["market_value_in_eur"].isna().sum()
    print(f"  Players with null market_value_in_eur: {mv_null_count} "
          f"(retained, excluded in regression only)")

    # Drop rows with no minutes played (can't compute per-90s)
    before = len(df)
    df = df[pd.to_numeric(df["Min"], errors="coerce").fillna(0) > 0].copy()
    print(f"  Dropped {before - len(df)} rows with 0 minutes played")

    # Derive primary position group (first token of composite Pos e.g. "DF,MF" → "DF")
    df["position_group"] = df["Pos"].apply(
        lambda x: str(x).split(",")[0].strip() if isinstance(x, str) else "Unknown"
    )

    # Standardize competition name → league_name
    comp_map = {
        "eng Premier League": "Premier League",
        "es La Liga": "La Liga",
        "de Bundesliga": "Bundesliga",
        "it Serie A": "Serie A",
        "fr Ligue 1": "Ligue 1",
    }
    df["league_name"] = df["Comp"].map(comp_map).fillna(df["Comp"])

    # Final column selection — keep all useful columns
    final_cols = [
        # Identity
        "tm_player_id", "Player", "tm_name", "Squad", "squad_normalized",
        "Comp", "league_name", "league_code",
        # Bio
        "age", "tm_age", "date_of_birth", "nationality",
        "foot", "height_in_cm",
        # Position
        "Pos", "position_group", "tm_position_broad", "tm_sub_position",
        # Market value (TARGET — never use in clustering/similarity features)
        "market_value_in_eur", "highest_market_value_in_eur",
        # Playing time
        "Min", "90s", "MP", "Starts",
        # Goals / Shooting
        "Gls", "xG", "npxG", "Sh", "SoT",
        # Assists / Creativity
        "Ast", "xAG", "KP", "SCA", "GCA", "SCA90", "GCA90",
        # Passing
        "PrgP", "Cmp", "Att", "Cmp%",
        # Carries / Progression
        "PrgC", "PrgR", "Touches", "Carries",
        # Defense
        "Tkl", "TklW", "Int",
        # GK specific
        "GA", "GA90", "SoTA", "Saves", "Save%", "CS", "CS%",
        "PSxG", "PSxG+/-", "#OPA", "#OPA/90", "AvgDist", "Stp", "Stp%",
        # Discipline
        "CrdY", "CrdR", "Fls",
        # Misc
        "match_score",
    ]
    available = [c for c in final_cols if c in df.columns]
    df = df[available].copy()

    # ------------------------------------------------------------------
    # 6. Save merged_clean.csv
    # ------------------------------------------------------------------
    print("\n[5/6] Saving merged_clean.csv ...")
    df.to_csv(OUT_DIR / "merged_clean.csv", index=False)

    # ------------------------------------------------------------------
    # 7. Report
    # ------------------------------------------------------------------
    matched_count = len(merged)
    match_rate    = matched_count / total_fbref * 100
    unmatched     = total_fbref - matched_count

    print("\n" + "=" * 60)
    print("REPORT")
    print("=" * 60)
    print(f"  FBref player-club rows (source):   {total_fbref}")
    print(f"  TM top-5 league players (source):  {total_tm}")
    print(f"  Matched rows (>= 85 score):        {matched_count}")
    print(f"  Match rate:                        {match_rate:.1f}%")
    print(f"  Unmatched FBref rows:              {unmatched}")
    print(f"  Low-confidence (85–91):            {len(low_conf)}")
    print(f"  Final cleaned rows (merged_clean): {len(df)}")
    print(f"  Players with market value:         {df['market_value_in_eur'].notna().sum()}")
    print(f"  Players WITHOUT market value:      {df['market_value_in_eur'].isna().sum()}")
    print(f"\n  Position group breakdown:")
    print(df["position_group"].value_counts().to_string())
    print(f"\n  League breakdown:")
    print(df["league_name"].value_counts().to_string())


if __name__ == "__main__":
    main()
