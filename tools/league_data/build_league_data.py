#!/usr/bin/env python3
"""生成五大联赛俱乐部/赛程/积分榜种子数据（Rust）。

数据来源（均固化在 tools/league_data/clubs.json 或运行时缓存里）：
  1. clubs.json：2026-27 赛季五大联赛积分榜快照（截至 2026-12-23）+ 俱乐部中文名、球衣配色、默认阵型、战术流派；
  2. openfootball/football.json 2026-27 真实赛程（en.1 / es.1 / it.1 / de.1 / fr.1），用于生成「接手后剩余轮次」的真实对阵与日期；
  3. EA FC 26 球员数据（ismailoksuz/EAFC26-DataHub players.csv，18,405 名球员）：
     按俱乐部挑选与现实积分榜排名/阵型匹配的 11 人首发，属性直接映射到 PlayerTemplate；
  4. scorers.json：2026-12-23 现实射手榜/助攻榜种子，按姓名匹配到 11 人首发（未匹配者 slot=255）；
  5. 每队另从 FC26 剩余球员按「1 门将 + 2 后卫 + 2 中场 + 1 边翼 + 1 前锋」生成 7 人替补席（共 18 人比赛名单）。

输出：crates/football-core/src/league_data.rs（AUTO-GENERATED，不手改）。

用法：
  python tools/league_data/build_league_data.py [--cache training/out/league_cache] [--check]
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import sys
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "clubs.json"
SCORERS = Path(__file__).resolve().parent / "scorers.json"
OUT = ROOT / "crates" / "football-core" / "src" / "league_data.rs"
DEFAULT_CACHE = ROOT / "training" / "out" / "league_cache"

OPENFOOTBALL_URL = "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/{file}"
FC26_URL = "https://raw.githubusercontent.com/ismailoksuz/EAFC26-DataHub/main/data/players.csv"

# openfootball 队名 -> FC26 俱乐部名（clubs.json 的 fc 字段）
OF_ALIASES = {
    # 英超
    "Arsenal FC": "Arsenal",
    "Coventry City FC": "Coventry City",
    "Hull City AFC": "Hull City",
    "Manchester United FC": "Manchester United",
    "Ipswich Town FC": "Ipswich Town",
    "Sunderland AFC": "Sunderland",
    "Nottingham Forest FC": "Nottingham Forest",
    "Leeds United FC": "Leeds United",
    "Everton FC": "Everton",
    "Crystal Palace FC": "Crystal Palace",
    "Brentford FC": "Brentford",
    "Tottenham Hotspur FC": "Tottenham Hotspur",
    "Manchester City FC": "Manchester City",
    "AFC Bournemouth": "AFC Bournemouth",
    "Brighton & Hove Albion FC": "Brighton & Hove Albion",
    "Aston Villa FC": "Aston Villa",
    "Newcastle United FC": "Newcastle United",
    "Liverpool FC": "Liverpool",
    "Fulham FC": "Fulham FC",
    "Chelsea FC": "Chelsea",
    # 西甲
    "Deportivo Alavés": "Deportivo Alavés",
    "Getafe CF": "Getafe CF",
    "Sevilla FC": "Sevilla FC",
    "Rayo Vallecano de Madrid": "Rayo Vallecano",
    "Real Racing Club de Santander": "Racing Santander",
    "Villarreal CF": "Villarreal CF",
    "RCD Espanyol de Barcelona": "RCD Espanyol",
    "Levante UD": "Levante UD",
    "RC Deportivo La Coruña": "RC Deportivo de La Coruña",
    "Elche CF": "Elche CF",
    "Club Atlético de Madrid": "Atlético Madrid",
    "Málaga CF": "Málaga CF",
    "Real Betis Balompié": "Real Betis Balompié",
    "Real Sociedad de Fútbol": "Real Sociedad",
    "Athletic Club": "Athletic Club",
    "Valencia CF": "Valencia CF",
    "RC Celta de Vigo": "RC Celta",
    "Real Madrid CF": "Real Madrid",
    "FC Barcelona": "FC Barcelona",
    "CA Osasuna": "CA Osasuna",
    # 意甲
    "Udinese Calcio": "Udinese",
    "Como 1907": "Como",
    "FC Internazionale Milano": "Inter",
    "AC Monza": "Monza",
    "Genoa CFC": "Genoa",
    "SSC Napoli": "Napoli",
    "Parma Calcio 1913": "Parma",
    "Cagliari Calcio": "Cagliari",
    "Frosinone Calcio": "Frosinone",
    "Juventus FC": "Juventus",
    "Venezia FC": "Venezia",
    "US Lecce": "Lecce",
    "Atalanta BC": "Atalanta",
    "US Sassuolo Calcio": "Sassuolo",
    "Torino FC": "Torino",
    "AC Milan": "AC Milan",
    "Bologna FC 1909": "Bologna",
    "SS Lazio": "Lazio",
    "AS Roma": "Roma",
    "ACF Fiorentina": "Fiorentina",
    # 德甲
    "FC Bayern München": "FC Bayern München",
    "VfB Stuttgart": "VfB Stuttgart",
    "RB Leipzig": "RB Leipzig",
    "Borussia Mönchengladbach": "Borussia Mönchengladbach",
    "1. FSV Mainz 05": "1. FSV Mainz 05",
    "SC Paderborn 07": "SC Paderborn 07",
    "1. FC Union Berlin": "1. FC Union Berlin",
    "Eintracht Frankfurt": "Eintracht Frankfurt",
    "SV 07 Elversberg": "SV Elversberg",
    "Bayer 04 Leverkusen": "Bayer 04 Leverkusen",
    "1. FC Köln": "1. FC Köln",
    "TSG 1899 Hoffenheim": "TSG 1899 Hoffenheim",
    "Borussia Dortmund": "Borussia Dortmund",
    "Hamburger SV": "Hamburger SV",
    "SC Freiburg": "SC Freiburg",
    "SV Werder Bremen": "SV Werder Bremen",
    "FC Augsburg": "FC Augsburg",
    "FC Schalke 04": "FC Schalke 04",
    # 法甲
    "Olympique de Marseille": "Olympique de Marseille",
    "RC Strasbourg Alsace": "RC Strasbourg Alsace",
    "Racing Club de Lens": "RC Lens",
    "AJ Auxerre": "AJ Auxerre",
    "Le Mans FC": "Le Mans FC",
    "Stade Brestois 29": "Stade Brestois 29",
    "ES Troyes AC": "ESTAC Troyes",
    "Paris FC": "Paris FC",
    "OGC Nice": "OGC Nice",
    "FC Lorient": "FC Lorient",
    "Toulouse FC": "Toulouse FC",
    "Olympique Lyonnais": "Olympique Lyonnais",
    "Angers SCO": "Angers SCO",
    "Lille OSC": "Lille OSC",
    "Le Havre AC": "Le Havre AC",
    "AS Monaco FC": "AS Monaco",
    "Stade Rennais FC 1901": "Stade Rennais FC",
    "Paris Saint-Germain FC": "Paris Saint-Germain",
}

# 默认阵型对应的 11 个槽位角色（顺序与 football-core teams.rs Formation::anchors 一致）
FORMATION_ROLES = {
    "F442": ["GK", "DEF", "DEF", "DEF", "DEF", "WING", "MID", "MID", "WING", "FWD", "FWD"],
    "F433": ["GK", "DEF", "DEF", "DEF", "DEF", "MID", "MID", "MID", "WING", "FWD", "WING"],
    "F352": ["GK", "DEF", "DEF", "DEF", "WING", "MID", "MID", "MID", "WING", "FWD", "FWD"],
    "F451": ["GK", "DEF", "DEF", "DEF", "DEF", "MID", "MID", "WING", "MID", "WING", "FWD"],
    "F4231": ["GK", "DEF", "DEF", "DEF", "DEF", "MID", "MID", "WING", "MID", "WING", "FWD"],
    "F532": ["GK", "DEF", "DEF", "DEF", "DEF", "DEF", "MID", "MID", "MID", "FWD", "FWD"],
}

PATTERN_MAP = {
    "solid": "Solid",
    "stripes": "VerticalStripes",
    "hoops": "Hoops",
    "band": "ChestBand",
    "sleeves": "Sleeves",
}

# AiStyle 枚举数值（football-ai-runtime roster.rs：Rookie=0, Balanced=1, Possession=2, HighPress=3, Counter=4）
STYLE_CODE = {"Rookie": 0, "Balanced": 1, "Possession": 2, "HighPress": 3, "Counter": 4}

SKIN_LIGHT = [0.92, 0.74, 0.60]
SKIN_TAN = [0.80, 0.60, 0.44]
SKIN_ASIA = [0.90, 0.74, 0.56]
SKIN_BROWN = [0.58, 0.39, 0.27]
SKIN_DARK = [0.34, 0.22, 0.15]
HAIR_BLACK = [0.09, 0.08, 0.08]
HAIR_BROWN = [0.28, 0.18, 0.10]
HAIR_BLOND = [0.78, 0.64, 0.32]
HAIR_GINGER = [0.64, 0.30, 0.14]
HAIR_BALD = [0.46, 0.34, 0.26]

DARK_NATIONS = {
    "Senegal", "Ivory Coast", "Ghana", "Nigeria", "Cameroon", "Mali", "Guinea", "Congo", "DR Congo",
    "Angola", "Gabon", "Burkina Faso", "Togo", "Benin", "Zambia", "Zimbabwe", "Kenya", "South Africa",
    "Jamaica", "Haiti", "Guinea-Bissau", "Sierra Leone", "Liberia", "Uganda", "Tanzania", "Mozambique",
    "Cape Verde Islands", "Curaçao", "Suriname", "Trinidad & Tobago", "Gambia", "Mauritania", "Comoros",
}
ASIA_NATIONS = {"Japan", "South Korea", "China PR", "China", "North Korea", "Thailand", "Vietnam"}
LATIN_NATIONS = {
    "Brazil", "Argentina", "Colombia", "Uruguay", "Chile", "Mexico", "Peru", "Ecuador", "Paraguay",
    "Venezuela", "Bolivia", "Costa Rica", "Panama", "Honduras", "Guatemala", "El Salvador", "Cuba",
    "Dominican Republic", "Puerto Rico",
}
TAN_NATIONS = {"Morocco", "Algeria", "Tunisia", "Egypt", "Turkey", "Türkiye", "Iran", "Iraq", "Saudi Arabia", "Israel", "Lebanon", "Syria"}


def hex_rgb(h: str) -> list[float]:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def rgb_u8(h: str) -> list[int]:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def lum(rgb: list[float]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def f32(rgb: list[float]) -> str:
    return "[" + ", ".join(f"{v:.2f}" for v in rgb) + "]"


def ascii_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.encode("ascii", "ignore").decode("ascii")
    s = s.replace(". ", ".").replace("-", " ").strip().upper()
    return s or "PLAYER"


def rust_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def download_if_missing(path: Path, url: str) -> None:
    if path.is_file() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] {url} -> {path}", file=sys.stderr)
    urllib.request.urlretrieve(url, path)


def num(v: str, default: float = 60.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except ValueError:
        return default


def position_category(pos: str) -> str:
    p = (pos or "").upper().strip()
    if not p:
        return "MID"
    if p == "GK":
        return "GK"
    if p in ("CB", "LB", "RB", "LWB", "RWB"):
        return "DEF"
    if p in ("LW", "RW", "LM", "RM"):
        return "WING"
    if p in ("ST", "CF"):
        return "FWD"
    return "MID"  # CM, CDM, CAM, DM, AM


def player_positions(row: dict) -> list[str]:
    return [p.strip().upper() for p in (row.get("player_positions") or "").split(",") if p.strip()]


def primary_category(row: dict) -> str:
    club_pos = (row.get("club_position") or "").strip().upper()
    if club_pos:
        c = position_category(club_pos)
        if c != "MID" or club_pos in ("CM", "CDM", "CAM", "DM", "AM"):
            return c
    ps = player_positions(row)
    return position_category(ps[0] if ps else "")


def player_skin_hair(row: dict) -> tuple[list[float], list[float]]:
    nation = row.get("nationality_name") or ""
    h = int(row.get("player_id") or 0) * 2654435761 % 1000 / 1000.0
    if nation in DARK_NATIONS:
        skin = SKIN_DARK if h < 0.8 else SKIN_BROWN
    elif nation in ASIA_NATIONS:
        skin = SKIN_ASIA
    elif nation in TAN_NATIONS:
        skin = SKIN_BROWN if h < 0.45 else SKIN_TAN
    elif nation in LATIN_NATIONS:
        if nation in ("Argentina", "Uruguay"):
            skin = SKIN_LIGHT if h < 0.55 else SKIN_TAN
        else:
            skin = SKIN_TAN if h < 0.5 else SKIN_BROWN
    else:
        skin = SKIN_LIGHT if h < 0.78 else SKIN_TAN
    hh = (h * 7919.0) % 1.0
    if skin == SKIN_DARK:
        hair = HAIR_BLACK if hh < 0.9 else HAIR_BALD
    elif hh < 0.50:
        hair = HAIR_BLACK
    elif hh < 0.74:
        hair = HAIR_BROWN
    elif hh < 0.84 and skin in (SKIN_LIGHT, SKIN_TAN):
        hair = HAIR_BLOND
    elif hh < 0.90:
        hair = HAIR_BALD
    elif hh < 0.94:
        hair = HAIR_GINGER
    else:
        hair = HAIR_BLACK
    return skin, hair


def select_xi(rows: list[dict], formation: str) -> list[dict]:
    """按阵型角色挑选 11 人首发。"""
    roles = FORMATION_ROLES[formation]
    need = {r: roles.count(r) for r in set(roles) if r != "GK"}
    def tie_key(r: dict) -> tuple:
        # 稳定排序：能力降序 → 潜力降序 → 球员 ID 升序（避免并列时受输入顺序/哈希随机化影响）
        return (-num(r.get("overall"), 50), -num(r.get("potential"), 50), int(num(r.get("player_id"), 0)))

    gks = sorted([r for r in rows if primary_category(r) == "GK"], key=tie_key)
    if gks:
        gk = gks[0]
    else:
        gk = max(rows, key=lambda r: (num(r.get("goalkeeping_diving"), 0) + num(r.get("goalkeeping_reflexes"), 0), -num(r.get("player_id"), 0)))
    used = {id(gk)}
    pools = {cat: sorted([r for r in rows if id(r) not in used and primary_category(r) == cat], key=tie_key)
             for cat in ("DEF", "MID", "WING", "FWD")}
    picked: dict[str, list[dict]] = {c: [] for c in ("DEF", "MID", "WING", "FWD")}

    # 1) 各位置先满足数量（固定位置顺序，保证可复现）；缺口按临近位置补齐
    fill_order = {
        "DEF": ["DEF", "MID"],
        "MID": ["MID", "WING", "DEF", "FWD"],
        "WING": ["WING", "MID", "FWD"],
        "FWD": ["FWD", "WING"],
    }
    for cat in ("DEF", "MID", "WING", "FWD"):
        n = need.get(cat, 0)
        for _ in range(n):
            for src in fill_order[cat]:
                cand = next((r for r in pools[src] if r not in picked[src] and id(r) not in used), None)
                if cand is not None:
                    picked[cat].append(cand)
                    used.add(id(cand))
                    break
    # 2) 仍不足 10 人（极小球队数据缺失）：用任意未选外场球员补齐
    all_out = sorted([r for r in rows if id(r) not in used and primary_category(r) != "GK"], key=tie_key)
    for r in all_out:
        total = sum(len(v) for v in picked.values())
        if total >= 10:
            break
        for cat in ("MID", "DEF", "FWD", "WING"):
            if len(picked[cat]) < need.get(cat, 0):
                picked[cat].append(r)
                used.add(id(r))
                break
        else:
            picked["MID"].append(r)
            used.add(id(r))
    # 3) 按槽位顺序展开；若某组超额则截断
    out = [gk]
    for slot_role in roles[1:]:
        if picked[slot_role]:
            out.append(picked[slot_role].pop(0))
        else:
            # 极端兜底：从其它组借人
            for other in ("MID", "FWD", "WING", "DEF"):
                if picked[other]:
                    out.append(picked[other].pop(0))
                    break
    assert len(out) == 11, f"首发不足 11 人: {len(out)}"
    # 去重（防止极端兜底重复）
    ids = [id(r) for r in out]
    if len(set(ids)) != 11:
        raise RuntimeError("首发出现重复球员")
    return out


BENCH_ROLES = ["GK", "DEF", "DEF", "MID", "MID", "WING", "FWD"]


def select_bench(rows: list[dict], xi: list[dict]) -> list[dict]:
    """按 1 门将 + 2 后卫 + 2 中场 + 1 边翼 + 1 前锋 从剩余球员中挑选 7 人替补席。"""
    used = {id(r) for r in xi}

    def tie_key(r: dict) -> tuple:
        return (-num(r.get("overall"), 50), -num(r.get("potential"), 50), int(num(r.get("player_id"), 0)))

    pools = {
        cat: sorted([r for r in rows if id(r) not in used and primary_category(r) == cat], key=tie_key)
        for cat in ("GK", "DEF", "MID", "WING", "FWD")
    }
    fill_order = {
        "GK": ["GK"],
        "DEF": ["DEF", "MID"],
        "MID": ["MID", "WING", "DEF"],
        "WING": ["WING", "MID", "FWD"],
        "FWD": ["FWD", "WING"],
    }
    out: list[dict] = []
    for role in BENCH_ROLES:
        for src in fill_order[role]:
            if pools[src]:
                out.append(pools[src].pop(0))
                break
    # 极端数据缺失：从任意未选外场球员补齐
    if len(out) < 7:
        out_ids = {id(r) for r in out}
        rest = sorted([r for r in rows if id(r) not in used and id(r) not in out_ids], key=tie_key)
        for r in rest:
            if len(out) >= 7:
                break
            out.append(r)
    assert len(out) == 7, f"替补不足 7 人: {len(out)}"
    assert len({id(r) for r in xi} | {id(r) for r in out}) == 18, "首发与替补出现重复球员"
    return out


def player_template(row: dict, slot_role: str) -> dict:
    overall = num(row.get("overall"), 62)

    def attr(key: str, fb: float) -> int:
        v = num(row.get(key), fb)
        if v <= 0:
            v = fb
        return int(round(max(35.0, min(99.0, v))))

    is_gk = slot_role == "GK"
    pace = attr("movement_sprint_speed", attr("pace", overall))
    accel = attr("movement_acceleration", attr("pace", overall))
    shoot_power = attr("power_shot_power", attr("shooting", overall))
    shoot_acc = attr("attacking_finishing", attr("shooting", overall) if slot_role in ("FWD", "WING") else overall - 15)
    passing = attr("attacking_short_passing", attr("passing", overall))
    dribble = attr("skill_dribbling", attr("dribbling", overall))
    defense = attr("defending_standing_tackle", attr("defending", overall))
    header = attr("attacking_heading_accuracy", overall - 10 if not is_gk else 40)
    stamina = attr("power_stamina", overall)
    if is_gk:
        gk_stats = [num(row.get(k), 0) for k in (
            "goalkeeping_diving", "goalkeeping_handling", "goalkeeping_positioning", "goalkeeping_reflexes")]
        gk_stats = [v for v in gk_stats if v > 0]
        gk = int(round(sum(gk_stats) / len(gk_stats))) if gk_stats else int(round(overall))
        gk = max(45, min(96, gk))
        if len(gk_stats) == 0:
            gk = max(45, min(96, int(round(overall * 0.85))))
        shoot_acc = min(shoot_acc, 60)
        dribble = min(dribble, 65)
    else:
        gk = 50
    # 门将属性映射到与现有联赛门将相近的区间
    if is_gk:
        pace = min(pace, 72)
        accel = min(accel, 74)
        shoot_power = min(shoot_power, 78)
        passing = max(passing, 55)
        defense = min(defense, 65)
        stamina = max(stamina, 70)
    skin, hair = player_skin_hair(row)
    jersey = num(row.get("club_jersey_number"), 0)
    number = int(jersey) if 1 <= int(jersey) <= 99 else 0
    return {
        "name": ascii_name(row.get("short_name") or row.get("long_name") or "PLAYER"),
        "number": number,
        "role": slot_role,
        "speed": pace, "accel": accel, "shoot_power": shoot_power, "shoot_acc": shoot_acc,
        "pass": passing, "dribble": dribble, "defense": defense, "header": header,
        "gk": gk, "stamina": stamina, "skin": skin, "hair": hair,
    }


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).upper()
    s = s.replace(".", " ").replace("-", " ").replace("'", " ")
    return " ".join(s.split())


def match_slot(seed_name: str, names: list[str]) -> int | None:
    """把现实榜单球员名匹配到俱乐部 11 人首发（先精确、再唯一姓氏、再模糊 >= 0.82）。"""
    nn = norm_name(seed_name)
    for i, n in enumerate(names):
        if norm_name(n) == nn:
            return i
    sur = nn.split()[-1]
    cands = [i for i, n in enumerate(names) if norm_name(n).split()[-1] == sur]
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        return max(cands, key=lambda i: difflib.SequenceMatcher(None, norm_name(names[i]), nn).ratio())
    best = max(range(len(names)), key=lambda i: difflib.SequenceMatcher(None, norm_name(names[i]), nn).ratio())
    if difflib.SequenceMatcher(None, norm_name(names[best]), nn).ratio() >= 0.82:
        return best
    return None


def team_ratings(c: dict) -> tuple[int, int, int, int]:
    """由现实积分榜数据推导 综合/攻/中/防 评分（与真实表现一致，区间 63-95）。"""
    pld = max(1, c["pld"])
    ppg = c["pts"] / pld
    gpg = c["gf"] / pld
    cpg = c["ga"] / pld
    rating = round(70 + ppg * 9.5)
    attack = round(66 + gpg * 7.5)
    midfield = round(66 + ppg * 9.0)
    defense = round(96 - cpg * 10.0)
    clamp = lambda v: int(max(63, min(95, v)))
    return clamp(rating), clamp(attack), clamp(midfield), clamp(defense)


def build(cache: Path) -> str:
    meta = json.loads(DATA.read_text(encoding="utf-8"))
    season = meta["season"]
    snap = meta["snapshot_date"]

    fc_path = cache / "players_fc26.csv"
    download_if_missing(fc_path, FC26_URL)
    fc_rows = list(csv.DictReader(fc_path.open(encoding="utf-8-sig")))
    fc_by_club: dict[str, list[dict]] = {}
    for r in fc_rows:
        fc_by_club.setdefault((r.get("club_name") or "").strip(), []).append(r)

    scorers_meta = json.loads(SCORERS.read_text(encoding="utf-8"))["leagues"]
    league_defs = []
    all_teams = []
    all_seeds = []
    all_fixtures = []
    fixtures_by_league = []
    code_index: dict[str, tuple[int, int]] = {}
    club_names_by_code: dict[str, list[str]] = {}
    offset = 0
    global_codes = set()

    for lg in meta["leagues"]:
        clubs = lg["clubs"]
        file_name = lg["file"]
        of_path = cache / file_name
        download_if_missing(of_path, OPENFOOTBALL_URL.format(file=file_name))
        of = json.loads(of_path.read_text(encoding="utf-8"))
        matches = of.get("matches", [])
        assert matches, f"{file_name} 没有比赛"

        # --- 校验积分榜 ---
        assert len(clubs) == lg["club_count"] if "club_count" in lg else True
        prev_key = None
        for i, c in enumerate(clubs):
            assert c["w"] + c["d"] + c["l"] == c["pld"], f"{c['zh']} 场次不符"
            assert c["w"] * 3 + c["d"] == c["pts"], f"{c['zh']} 积分不符"
            assert c["code"] not in global_codes, f"code 重复: {c['code']}"
            global_codes.add(c["code"])
            key = (c["pts"], c["gf"] - c["ga"], c["gf"])
            if prev_key is not None:
                assert key <= prev_key, f"{lg['id']} 排名未按 积分/净胜球/进球 降序: {c['zh']} 第 {i + 1}"
            prev_key = key
            assert c["fc"] in fc_by_club, f"FC26 数据缺少俱乐部: {c['fc']} ({c['zh']})"
            assert len(fc_by_club[c["fc"]]) >= 11, f"{c['fc']} 球员不足 11 人"

        # --- 赛程：接手轮次 = 各队已赛场次最大值 + 1，剩余 = 真实轮次 >= 接手轮次 ---
        max_pld = max(c["pld"] for c in clubs)
        first_round = max_pld + 1
        fc_to_idx = {c["fc"]: i for i, c in enumerate(clubs)}
        for m in matches:
            for k in ("team1", "team2"):
                assert m[k] in OF_ALIASES, f"缺少 openfootball 队名别名: {m[k]} ({file_name})"
                assert OF_ALIASES[m[k]] in fc_to_idx, f"别名映射不在本联赛: {m[k]} -> {OF_ALIASES[m[k]]}"
        rem_rounds = {}
        for m in matches:
            rd = int(str(m["round"]).split()[-1])
            if rd >= first_round:
                rem_rounds.setdefault(rd, []).append(m)
        expected_rounds = list(range(first_round, lg["total_rounds"] + 1))
        assert sorted(rem_rounds) == expected_rounds, f"{lg['id']} 剩余轮次不连续: {sorted(rem_rounds)[:5]}..{sorted(rem_rounds)[-5:]} vs {expected_rounds[0]}..{expected_rounds[-1]}"
        fixtures = []
        for rd in expected_rounds:
            ms = rem_rounds[rd]
            assert len(ms) == len(clubs) // 2, f"{lg['id']} 第 {rd} 轮场次 {len(ms)} != {len(clubs) // 2}"
            seen = set()
            for m in ms:
                h = fc_to_idx[OF_ALIASES[m["team1"]]]
                a = fc_to_idx[OF_ALIASES[m["team2"]]]
                assert h != a and h not in seen and a not in seen, f"{lg['id']} 第 {rd} 轮球队重复"
                seen.add(h)
                seen.add(a)
                fixtures.append((rd, h, a, m.get("date", "")))
            assert len(seen) == len(clubs), f"{lg['id']} 第 {rd} 轮未覆盖全部球队"
        fixture_base = len(all_fixtures)
        all_fixtures.extend(fixtures)
        fixtures_by_league.append(list(fixtures))

        # --- 生成俱乐部 TeamDef ---
        for i, c in enumerate(clubs):
            formation = c["fm"]
            assert formation in FORMATION_ROLES, formation
            xi = select_xi(fc_by_club[c["fc"]], formation)
            bench_rows = select_bench(fc_by_club[c["fc"]], xi)
            roles = FORMATION_ROLES[formation]
            players = [player_template(r, roles[slot]) for slot, r in enumerate(xi)]
            bench_players = [player_template(r, primary_category(r)) for r in bench_rows]
            # 球衣号码补全：18 人名单内唯一（缺失/重复时按位置给常用号）
            fallback = [1, 2, 4, 5, 3, 7, 8, 6, 11, 10, 9, 12, 13, 14, 15, 16, 17, 18]
            used_nums = set()
            for slot, pl in enumerate(players + bench_players):
                if pl["number"] == 0 or pl["number"] in used_nums:
                    cand = fallback[slot]
                    while cand in used_nums and cand < 99:
                        cand += 1
                    if cand in used_nums:
                        cand = next(n for n in range(1, 100) if n not in used_nums)
                    pl["number"] = cand
                used_nums.add(pl["number"])

            p_rgb = hex_rgb(c["p"])
            s_rgb = hex_rgb(c["s"])
            sh_rgb = hex_rgb(c["sh"])
            so_rgb = hex_rgb(c["so"])
            pat = PATTERN_MAP[c.get("pat", "solid")]
            light_home = lum(p_rgb) > 0.62
            if light_home:
                away_p, away_s = s_rgb, [0.95, 0.95, 0.97]
                away_sh, away_so = s_rgb, s_rgb
            else:
                away_p, away_s = [0.94, 0.95, 0.97], p_rgb
                away_sh, away_so = sh_rgb, [0.94, 0.95, 0.97]
            if offset % 2 == 0:
                gk_p, gk_s = [0.92, 0.44, 0.10], [0.10, 0.12, 0.16]
            else:
                gk_p, gk_s = [0.10, 0.55, 0.40], [0.95, 0.90, 0.30]
            flag3 = [0.94, 0.95, 0.97] if lum(p_rgb) < 0.72 else [0.11, 0.14, 0.19]
            rating, attack, midfield, defense = team_ratings(c)

            lines = []
            lines.append(f"    // {offset + i}: {c['code']} {c['zh']} / {c['en']}（联赛 {lg['name_zh']}，现实第 {i + 1} 名）")
            lines.append("    TeamDef {")
            lines.append(f"        code: {rust_str(c['code'])}, name_zh: {rust_str(c['zh'])}, name_en: {rust_str(c['en'].upper())},")
            lines.append(f"        rating: {rating}, attack: {attack}, midfield: {midfield}, defense: {defense},")
            lines.append(f"        default_formation: Formation::{formation},")
            lines.append(f"        home_kit: Kit {{ primary: {f32(p_rgb)}, secondary: {f32(s_rgb)}, shorts: {f32(sh_rgb)}, socks: {f32(so_rgb)}, pattern: KitPattern::{pat} }},")
            lines.append(f"        away_kit: Kit {{ primary: {f32(away_p)}, secondary: {f32(away_s)}, shorts: {f32(away_sh)}, socks: {f32(away_so)}, pattern: KitPattern::Solid }},")
            lines.append(f"        gk_kit: Kit {{ primary: {f32(gk_p)}, secondary: {f32(gk_s)}, shorts: [0.11, 0.11, 0.13], socks: {f32(gk_p)}, pattern: KitPattern::Solid }},")
            lines.append(f"        flag_colors: [{rgb_u8(c['p'])}, {rgb_u8(c['s'])}, [{int(flag3[0]*255)}, {int(flag3[1]*255)}, {int(flag3[2]*255)}]],")
            lines.append("        players: [")
            for pl in players:
                pat_code = pl["name"] == "PLAYER"
                _ = pat_code
                lines.append(
                    f"            p({rust_str(pl['name'])}, {pl['number']}, PlayerRole::{ {'GK': 'Gk', 'DEF': 'Def', 'MID': 'Mid', 'WING': 'Wing', 'FWD': 'Fwd'}[pl['role']] }, "
                    f"{pl['speed']}, {pl['accel']}, {pl['shoot_power']}, {pl['shoot_acc']}, {pl['pass']}, {pl['dribble']}, "
                    f"{pl['defense']}, {pl['header']}, {pl['gk']}, {pl['stamina']}, "
                    f"[{pl['skin'][0]:.2f}, {pl['skin'][1]:.2f}, {pl['skin'][2]:.2f}], [{pl['hair'][0]:.2f}, {pl['hair'][1]:.2f}, {pl['hair'][2]:.2f}]),"
                )
            lines.append("        ],")
            lines.append("        bench: [")
            for pl in bench_players:
                lines.append(
                    f"            p({rust_str(pl['name'])}, {pl['number']}, PlayerRole::{ {'GK': 'Gk', 'DEF': 'Def', 'MID': 'Mid', 'WING': 'Wing', 'FWD': 'Fwd'}[pl['role']] }, "
                    f"{pl['speed']}, {pl['accel']}, {pl['shoot_power']}, {pl['shoot_acc']}, {pl['pass']}, {pl['dribble']}, "
                    f"{pl['defense']}, {pl['header']}, {pl['gk']}, {pl['stamina']}, "
                    f"[{pl['skin'][0]:.2f}, {pl['skin'][1]:.2f}, {pl['skin'][2]:.2f}], [{pl['hair'][0]:.2f}, {pl['hair'][1]:.2f}, {pl['hair'][2]:.2f}]),"
                )
            lines.append("        ],")
            lines.append("    },")
            all_teams.append("\n".join(lines))
            all_seeds.append(
                f"    ClubSeed {{ league: {len(league_defs)}, club: {i}, played: {c['pld']}, won: {c['w']}, drawn: {c['d']}, "
                f"lost: {c['l']}, gf: {c['gf']}, ga: {c['ga']}, points: {c['pts']}, style: {STYLE_CODE[c['st']]}, "
                f"rating: {rating} }},"
            )
            code_index[c["code"]] = (len(league_defs), i)
            club_names_by_code[c["code"]] = [pl["name"] for pl in players]

        league_defs.append({
            "id": lg["id"], "name_zh": lg["name_zh"], "name_en": lg["name_en"], "full_zh": lg["full_zh"],
            "country_zh": lg["country_zh"], "flag": lg["flag"], "sources": lg["sources"],
            "club_offset": offset, "club_count": len(clubs), "total_rounds": lg["total_rounds"],
            "first_round": first_round, "relegation": lg["relegation"], "europe": lg["europe"],
            "fixture_base": fixture_base, "fixture_len": len(fixtures), "snapshot": f"{season} · 截至 {snap}",
            "rounds_left": len(expected_rounds),
        })
        print(
            f"[league] {lg['name_zh']}: {len(clubs)} 队, 已赛至第 {max_pld} 轮, 剩余 {len(expected_rounds)} 轮 / {len(fixtures)} 场; "
            f"首场 {fixtures[0] if fixtures else None}", file=sys.stderr)
        offset += len(clubs)

    total_clubs = offset
    assert total_clubs == 96, total_clubs

    # --- 现实射手榜/助攻榜种子：按俱乐部代码与姓名匹配到 11 人首发 ---
    scorer_seeds_by_league: list[list[tuple[str, int, int, int, int]]] = [[] for _ in range(len(league_defs))]
    for li, ld in enumerate(league_defs):
        raw = scorers_meta.get(ld["id"], [])
        seen_slots: dict[tuple[int, int], int] = {}
        matched = 0
        for row in raw:
            code = row["club"]
            assert code in code_index, f"射手榜球队代码不存在: {code}"
            cli, club = code_index[code]
            assert cli == li, f"射手榜球员 {row['name']} 的球队 {code} 不属于联赛 {ld['id']}"
            names = club_names_by_code[code]
            slot = match_slot(row["name"], names)
            if slot is not None:
                key = (club, slot)
                if key in seen_slots:
                    # 同一首发球员被多条种子命中：合并到已有行
                    prev = scorer_seeds_by_league[li][seen_slots[key]]
                    scorer_seeds_by_league[li][seen_slots[key]] = (
                        prev[0], prev[1], prev[2], prev[3] + row["goals"], prev[4] + row["assists"]
                    )
                    continue
                name = names[slot]
                slot_u8 = slot
                matched += 1
            else:
                name = ascii_name(row["name"])
                slot_u8 = 255
            key = (club, slot_u8)
            if slot_u8 != 255 and key in seen_slots:
                prev = scorer_seeds_by_league[li][seen_slots[key]]
                scorer_seeds_by_league[li][seen_slots[key]] = (prev[0], prev[1], prev[2], prev[3] + row["goals"], prev[4] + row["assists"])
                continue
            seen_slots[key] = len(scorer_seeds_by_league[li])
            scorer_seeds_by_league[li].append((name, club, slot_u8, int(row["goals"]), int(row["assists"])))
        print(f"[scorers] {ld['name_zh']}: {len(raw)} 条种子，其中 {matched} 条匹配到首发球员（可继续累加）", file=sys.stderr)

    out = []
    out.append("//! AUTO-GENERATED by `tools/league_data/build_league_data.py` — 请勿手工修改本文件。")
    out.append("//!")
    out.append("//! 五大联赛 2026-27 俱乐部数据库：96 家俱乐部（真实积分榜种子 + EA FC26 球员属性）与真实剩余赛程。")
    out.append(f"//! 积分榜快照：{snap}；赛季：{season}。联赛顺序：英超 / 西甲 / 意甲 / 德甲 / 法甲。")
    out.append("")
    out.append("use crate::teams::{Formation, Kit, KitPattern, PlayerRole, PlayerTemplate, TeamDef};")
    out.append("")
    out.append("/// 俱乐部球队在全局球队编号中的起始下标（0..16 为 `TEAMS` 中的国家队/明星队）。")
    out.append("pub const CLUB_TEAM_BASE: usize = 16;")
    out.append(f"/// 俱乐部总数。")
    out.append(f"pub const CLUB_COUNT: usize = {total_clubs};")
    out.append("")
    out.append("/// 单场剩余赛程定义（`home`/`away` 为联赛内俱乐部下标 0..club_count）。")
    out.append("#[derive(Clone, Copy, Debug)]")
    out.append("pub struct FixtureDef {")
    out.append("    /// 真实轮次（1-based，对应 2026-27 赛季 Matchday）。")
    out.append("    pub round: u16,")
    out.append("    pub home: u8,")
    out.append("    pub away: u8,")
    out.append("    /// 真实比赛日期（YYYY-MM-DD）。")
    out.append("    pub date: &'static str,")
    out.append("}")
    out.append("")
    out.append("/// 联赛元数据。")
    out.append("#[derive(Clone, Copy, Debug)]")
    out.append("pub struct LeagueDef {")
    out.append("    pub id: &'static str,")
    out.append("    pub name_zh: &'static str,")
    out.append("    pub name_en: &'static str,")
    out.append("    pub full_zh: &'static str,")
    out.append("    pub country_zh: &'static str,")
    out.append("    /// 联赛所属国家/地区旗帜三色（UI 色条）。")
    out.append("    pub flag: [[u8; 3]; 3],")
    out.append("    /// 赛季与快照说明文本。")
    out.append("    pub snapshot: &'static str,")
    out.append("    /// 本联赛俱乐部在 `CLUB_TEAMS` 中的起始下标。")
    out.append("    pub club_offset: usize,")
    out.append("    pub club_count: usize,")
    out.append("    /// 赛季总轮次（38 或 34）。")
    out.append("    pub total_rounds: u16,")
    out.append("    /// 接手后的首个比赛轮次（1-based）。")
    out.append("    pub first_round: u16,")
    out.append("    /// 降级名额（积分榜末尾标红）。")
    out.append("    pub relegation: u8,")
    out.append("    /// 欧冠区名额（积分榜头部标绿）。")
    out.append("    pub europe: u8,")
    out.append("    pub sources: &'static [&'static str],")
    out.append("    /// 接手后剩余的真实赛程（按轮次升序）。")
    out.append("    pub fixtures: &'static [FixtureDef],")
    out.append("    /// 现实射手榜/助攻榜种子（截至 2026-12-23）。")
    out.append("    pub scorer_seeds: &'static [ScorerSeedDef],")
    out.append("}")
    out.append("")
    out.append("/// 现实射手榜/助攻榜种子条目。`slot` 为俱乐部 11 人首发下标；`255` 表示现实榜单球员不在本游戏首发 11 人中（只展示种子数据，不参与 CPU 模拟进球归属）。")
    out.append("#[derive(Clone, Copy, Debug)]")
    out.append("pub struct ScorerSeedDef {")
    out.append("    pub name: &'static str,")
    out.append("    pub club: u8,")
    out.append("    pub slot: u8,")
    out.append("    pub goals: u16,")
    out.append("    pub assists: u16,")
    out.append("}")
    out.append("")
    out.append("/// 俱乐部现实积分榜种子（用于联赛模式开局的真实积分榜）。")
    out.append("#[derive(Clone, Copy, Debug)]")
    out.append("pub struct ClubSeed {")
    out.append("    pub league: u8,")
    out.append("    /// 联赛内下标 0..club_count。")
    out.append("    pub club: u8,")
    out.append("    pub played: u16,")
    out.append("    pub won: u16,")
    out.append("    pub drawn: u16,")
    out.append("    pub lost: u16,")
    out.append("    pub gf: u16,")
    out.append("    pub ga: u16,")
    out.append("    pub points: u16,")
    out.append("    /// 战术流派码：0 新秀 / 1 均衡 / 2 控球 / 3 高位逼抢 / 4 防守反击。")
    out.append("    pub style: u8,")
    out.append("    /// 由现实积分榜推导的综合评分（展示用）。")
    out.append("    pub rating: u8,")
    out.append("}")
    out.append("")
    out.append("/// 五大联赛定义：英超、西甲、意甲、德甲、法甲。")
    out.append("pub static LEAGUES: [LeagueDef; 5] = [")
    for li, ld in enumerate(league_defs):
        fl = ", ".join("[" + ", ".join(str(v) for v in rgb_u8(h)) + "]" for h in ld["flag"])
        src = ", ".join(rust_str(s) for s in ld["sources"])
        out.append("    LeagueDef {")
        out.append(f"        id: {rust_str(ld['id'])}, name_zh: {rust_str(ld['name_zh'])}, name_en: {rust_str(ld['name_en'])}, full_zh: {rust_str(ld['full_zh'])}, country_zh: {rust_str(ld['country_zh'])}, ")
        out.append(f"        flag: [{fl}], snapshot: {rust_str(ld['snapshot'])}, ")
        out.append(f"        club_offset: {ld['club_offset']}, club_count: {ld['club_count']}, total_rounds: {ld['total_rounds']}, first_round: {ld['first_round']}, relegation: {ld['relegation']}, europe: {ld['europe']}, ")
        out.append(f"        sources: &[{src}],")
        out.append(f"        fixtures: LEAGUE_FIXTURES_{li},")
        out.append(f"        scorer_seeds: SCORER_SEEDS_{li},")
        out.append("    },")
    out.append("];")
    out.append("")
    for li, seeds in enumerate(scorer_seeds_by_league):
        out.append(f"static SCORER_SEEDS_{li}: &[ScorerSeedDef] = &[")
        for name, club, slot, goals, assists in seeds:
            out.append(f"    ScorerSeedDef {{ name: {rust_str(name)}, club: {club}, slot: {slot}, goals: {goals}, assists: {assists} }},")
        out.append("];")
        out.append("")
    for li, fixtures in enumerate(fixtures_by_league):
        out.append(f"static LEAGUE_FIXTURES_{li}: &[FixtureDef] = &[")
        for rd, h, a, date in fixtures:
            out.append(f"    FixtureDef {{ round: {rd}, home: {h}, away: {a}, date: {rust_str(date)} }},")
        out.append("];")
        out.append("")
    out.append("")
    out.append("/// 俱乐部积分榜种子（与 `CLUB_TEAMS` 一一对应，按联赛顺序、联赛内排名顺序）。")
    out.append(f"pub static CLUB_SEEDS: [ClubSeed; {total_clubs}] = [")
    out.extend(all_seeds)
    out.append("];")
    out.append("")
    out.append("#[allow(clippy::too_many_arguments)]")
    out.append("const fn p(")
    out.append("    name: &'static str, number: u8, role: PlayerRole, speed: u8, accel: u8, shoot_power: u8, shoot_acc: u8,")
    out.append("    pass: u8, dribble: u8, defense: u8, header: u8, gk: u8, stamina: u8, skin: [f32; 3], hair: [f32; 3],")
    out.append(") -> PlayerTemplate {")
    out.append("    PlayerTemplate { name, number, role, speed, accel, shoot_power, shoot_acc, pass, dribble, defense, header, gk, stamina, skin, hair }")
    out.append("}")
    out.append("")
    out.append("/// 96 家五大联赛俱乐部（真实球员姓名/号码/属性来自 EA FC 26 数据）。")
    out.append(f"pub static CLUB_TEAMS: [TeamDef; {total_clubs}] = [")
    out.extend(all_teams)
    out.append("];")
    out.append("")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--check", action="store_true", help="只校验生成内容与现有文件一致，不写入")
    args = ap.parse_args()
    src = build(args.cache)
    if args.check:
        cur = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if cur != src:
            print("league_data.rs 与数据源不一致，请重新生成。", file=sys.stderr)
            sys.exit(1)
        print("league_data.rs 已是最新。", file=sys.stderr)
        return
    OUT.write_text(src, encoding="utf-8", newline="\n")
    print(f"[ok] wrote {OUT} ({len(src)} bytes, {src.count(chr(10))} lines)", file=sys.stderr)


if __name__ == "__main__":
    main()
