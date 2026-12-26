#!/usr/bin/env bash
# Fetch a fish farm site from Fiskeridirektoratet into a farm site file
# (`dgcom::io::read_farm_site_file`, TODO F.1):
#
# - the site's register entry (Akvakulturregisteret: name, position,
#   capacity), from the public pub-aqua API;
# - the installation's certified geometry (NYTEK, the installation
#   certificate of an accredited inspection body): the site boundary polygon
#   of the mooring frame and the mooring lines, from Fiskeridirektoratet's
#   NYTEK feature service. NYTEK's coordinates are not quality controlled by
#   Fiskeridirektoratet. A certificate in its current format (637 of the
#   1,090 sites with lines in 2026-12) has every line, with its bottom
#   depth, anchor or bolt, id and the unit's mooring system; an older one
#   only the main lines' ends.
#
# Of the certificate's slips it puts three right, each with a comment in the
# file: lines whose top and bottom are swapped (about 50 sites), the feed
# barge's lines filed under the farm (they leave something beside the frame, at
# 68 sites), and fewer lines than the certificate counts (50 sites:
# `missing_lines`).
#
# Neither source gives the cages themselves: the reader lays them out on the
# frame (`FarmSite::cage_layout`), or the file can be given `cage` lines by
# hand.
#
#   ./scripts/fiskeridir_site.sh 14042                  # → data/sites/14042.txt
#   ./scripts/fiskeridir_site.sh 14042 out/kattholmen.txt
#
# Needs curl and uv (Python for the JSON).
set -euo pipefail

site="${1:?usage: fiskeridir_site.sh <site number> [output file]}"
out="${2:-data/sites/${site}.txt}"
mkdir -p "$(dirname "$out")"

nytek="https://gis.fiskeridir.no/server/rest/services/NYTEK_FEATURE_API_OGC/FeatureServer"
query="query?where=loknr%3D${site}&outFields=*&outSR=4326&returnGeometry=true&f=json"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

curl -sf "https://api.fiskeridir.no/pub-aqua/api/v1/sites?nr=${site}" \
    -H "accept: application/json" >"$tmp/register.json"
curl -sf "$nytek/8/$query" >"$tmp/boundary.json"
curl -sf "$nytek/7/$query" >"$tmp/moorings.json"

uv run python - "$site" "$tmp" "$out" <<'PY'
import json
import sys

site, tmp, out = sys.argv[1], sys.argv[2], sys.argv[3]
register = [s for s in json.load(open(f"{tmp}/register.json", encoding="utf-8"))
            if str(s.get("siteNr")) == site]
if not register:
    sys.exit(f"site {site} is not in the register")
entry = register[0]
boundary = json.load(open(f"{tmp}/boundary.json", encoding="utf-8")).get("features", [])
moorings = json.load(open(f"{tmp}/moorings.json", encoding="utf-8")).get("features", [])

lines = [
    f"# Fiskeridirektoratet site {site}: Akvakulturregisteret (pub-aqua API) and the",
    "# NYTEK installation certificate (not quality controlled by Fiskeridirektoratet).",
    "# Coordinates are longitude latitude (WGS84, degrees).",
    f"site {site} {entry['name']}",
    f"position {entry['longitude']} {entry['latitude']}",
]
if entry.get("capacity") is not None:
    lines.append(f"capacity {entry['capacity']} {entry.get('capacityUnitType') or ''}".rstrip())
species = ", ".join(s["latinName"] for s in entry.get("speciesLimitations") or [])
if species:
    lines.append(f"# species: {species}")
import math

def ring_of(feature):
    ring = feature["geometry"]["rings"][0]
    return ring[:-1] if ring[0] == ring[-1] else ring

def metres(lon, lat, lat0=entry["latitude"]):
    return (lon * 111320.0 * math.cos(math.radians(lat0)), lat * 110574.0)

def distance(point, ring):
    """Metres from `point` to the polygon `ring` (0 inside)."""
    x, y = metres(*point)
    pts = [metres(*q) for q in ring]
    inside, best = False, math.inf
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
        dx, dy = x1 - x0, y1 - y0
        t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy or 1.0)))
        best = min(best, math.hypot(x - x0 - t * dx, y - y0 - t * dy))
    return 0.0 if inside else best

# An older certificate has one area, the frame; a current one an area per
# unit (`areatype`): production units (frames) and rafts. The file holds one
# frame: the production unit nearest the register position.
frames = [f for f in boundary if f["attributes"].get("areatype") in (None, "PRODUCTION_UNIT")]
rafts = [f for f in boundary if f["attributes"].get("areatype") == "RAFT"]
frame = None
if frames:
    here = (entry["longitude"], entry["latitude"])
    frames.sort(key=lambda f: distance(here, ring_of(f)))
    frame = frames[0]
    attributes = frame["attributes"]
    lines.append(
        f"# NYTEK certificate from {attributes.get('sertif_fra_dato')} by "
        f"{attributes.get('inspeksjonsorgan')}"
    )
    if len(frames) > 1:
        lines.append(
            f"# the site has {len(frames)} production units: this file holds the one nearest the "
            "register position, and the lines of it and its raft"
        )
        print(f"warning: site {site} has {len(frames)} production units; kept the nearest", file=sys.stderr)
    ring = ring_of(frame)
    lines += [f"boundary {lon:.7f} {lat:.7f}" for lon, lat in ring]
else:
    print(f"warning: no NYTEK boundary for site {site}", file=sys.stderr)

def unit_of(top, raft):
    """The frame a line's top belongs to: its own frame, or for a raft's
    line the frame nearest the raft area it leaves."""
    if len(frames) < 2:
        return frame
    if raft and rafts:
        pad = min(rafts, key=lambda r: distance(top, ring_of(r)))
        top = ring_of(pad)[0]
    return min(frames, key=lambda f: distance(top, ring_of(f)))
SYSTEMS = {
    "FRAME_MOORING": "frame",
    "CATENARY": "catenary",
    "TAUT_MOORING": "taut",
    "SINGLE_POINT_MOORING": "single_point",
    "DYNAMIC_POSITIONING": "dynamic_positioning",
    "OTHER": "other",
}
seen, reported = set(), []
for feature in moorings:
    a = feature["attributes"]
    if None in (a["top_lng"], a["top_lat"], a["bottom_lng"], a["bottom_lat"]):
        continue
    line_id = "_".join((a.get("lineid") or "").split())
    key = (a["top_lng"], a["top_lat"], a["bottom_lng"], a["bottom_lat"], line_id)
    if key in seen:  # the older format lists every line twice
        continue
    seen.add(key)
    raft = a.get("moring_mooredunittype") == "RAFT" or "Raft" in (a.get("koord_besk") or "")
    reported.append({
        "a": a, "id": line_id, "raft": raft,
        "top": (a["top_lng"], a["top_lat"]), "bottom": (a["bottom_lng"], a["bottom_lat"]),
    })

def off(point, areas):
    return min(distance(point, ring_of(f)) for f in areas)

# A certificate with the lines' ends swapped: their bottoms at the unit
for raft, areas, what in ((False, frames, "farm"), (True, rafts or frames, "raft")):
    own = [m for m in reported if m["raft"] == raft]
    turned = sum(off(m["bottom"], areas) < off(m["top"], areas) for m in own) if areas else 0
    if 2 * turned > len(own):
        lines.append(f"# the certificate has the tops and bottoms of the {what}'s lines swapped: turned here")
        for m in own:
            m["top"], m["bottom"] = m["bottom"], m["top"]
# The barge's lines, filed under the farm
BESIDE_M = 30.0
beside = [m for m in reported if not m["raft"] and frames and off(m["top"], frames) > BESIDE_M]
for m in beside:
    m["raft"] = True
rows, listed = [], {}
for m in reported:
    a, line_id, raft = m["a"], m["id"], m["raft"]
    if unit_of(m["top"], raft) is not frame:
        continue
    declared = a.get("moring_numberoflines")
    if declared and (not raft or m in beside):  # as the certificate files them
        listed[declared] = listed.get(declared, 0) + 1
    extra = []
    if a.get("bottom_depth") is not None:
        depth = float(a["bottom_depth"])
        extra.append(f"depth={depth:g}")
    if a.get("bottom_attachmenttype") in ("ANCHOR", "BOLT"):
        extra.append(f"end={a['bottom_attachmenttype'].lower()}")
    if line_id:
        extra.append(f"id={line_id}")
    if a.get("moring_type") in SYSTEMS:
        extra.append(f"system={SYSTEMS[a['moring_type']]}")
    rows.append((raft, line_id, (
        "mooring " + " ".join(f"{x:.7f}" for x in (*m["top"], *m["bottom"]))
        + (" raft " if raft else " farm ") + " ".join(extra)
    ).rstrip()))
if rows:
    n_raft = sum(r[0] for r in rows)
    current = any("depth=" in r[2] for r in rows)
    lines.append(
        f"# moorings: {len(rows) - n_raft} lines on the farm, {n_raft} on the raft"
        + ("" if current else " (an older certificate: its main lines only, ends without depths)")
    )
    if beside:
        lines.append(
            f"# {len(beside)} lines filed under the farm leave something more than {BESIDE_M:g} m beside "
            "its frame: taken as the raft's"
        )
    # Lines share their unit's declared number, so each number is a unit's
    missing = sum(max(0, declared - n) for declared, n in listed.items())
    if current and missing:
        lines.append("# the certificate declares more lines on the farm than it lists")
        lines.append(f"missing_lines {missing}")
        print(f"warning: site {site}'s certificate leaves out {missing} of the farm's lines", file=sys.stderr)
lines += [r[2] for r in sorted(rows, key=lambda r: (r[0], r[1]))]
open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(f"{out}: {entry['name']}, {len(boundary and ring)} boundary points, {len(rows)} mooring lines")
PY
