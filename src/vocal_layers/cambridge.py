"""Cambridge-MT ('Mixing Secrets' free multitrack library) helpers.

classify_track guesses stem group / vocal role / layer hint from a track's file name. Cambridge-MT has no
per-track metadata, but its file names follow a convention: LeadVox, BackingVox3, LeadVoxDT (DT = double-track).
Multitracks are downloaded by hand from https://cambridge-mt.com/ms/mtk/ into cambridge_root (one folder per song).
"""

import re
from pathlib import Path

LICENSE = (
    "Cambridge-MT Mixing Secrets library: free for educational use; research use is "
    "'within the spirit of educational use' but not agreed with contributors "
    "(cambridge-mt.com/ms/mtk-faq). Non-commercial, never redistribute audio."
)

AUDIO_EXTENSIONS = {".wav", ".flac", ".aif", ".aiff"}

_VOCAL_RE = re.compile(
    r"vox|vocal|voice|choir|singer|adlib|\bbv|bgv|rap(?!id)|soprano|alto|tenor|baritone|lead ?(dt|dbl|double)",
    re.IGNORECASE,
)
_BACKING_RE = re.compile(r"back|\bbv|bgv|choir|gang|harm(?!onica)", re.IGNORECASE)
_LEAD_RE = re.compile(r"lead|main", re.IGNORECASE)
# case-sensitive on purpose: DT / Hi / Lo are capitalised suffixes in Cambridge-MT names
_DOUBLE_RE = re.compile(r"(DT|[Dd]bl|[Dd]ouble)\d*$")  # LeadVoxDT, BackingVox2DT, LeadVoxDouble1
_HARMONY_RE = re.compile(r"[Hh]arm(?!onica)|(Hi|Lo|High|Low)\d*$")  # LeadVoxHarm, BackingVoxLo
# scratch/raw/uncomped takes, and the 'wet' print of a track that also exists dry (Vox_Wet + Vox_Dry)
_ALT_TAKE_RE = re.compile(r"scratch|raw ?take|uncomped|alt ?take|guide|[_ -]wet$", re.IGNORECASE)
_MIX_RE = re.compile(r"\b(mix|master|preview|reference)\b|_mix$", re.IGNORECASE)

_STEM_RULES = [  # first match wins; vocals are checked before these
    (
        "drums",
        re.compile(
            r"kick|snare|tom|hat|cymbal|overhead|\boh\b|ride|crash|drum|room|perc|tamb|shaker|clap|loop", re.IGNORECASE
        ),
    ),
    ("bass", re.compile(r"bass", re.IGNORECASE)),
    ("guitar", re.compile(r"gtr|guitar|banjo|mandolin|ukulele", re.IGNORECASE)),
    ("keys", re.compile(r"piano|keys|organ|rhodes|wurli|synth|pad|clav", re.IGNORECASE)),
]


def classify_track(file_name: str) -> dict:
    """File name -> stem group, vocal role and layer hints. Heuristic: check by listening."""
    name = re.sub(r"^\d+[_ -]*", "", Path(file_name).stem)  # drop the '18_' track number

    if _MIX_RE.search(name):
        stem, track_type = "mix_reference", ""
    elif _VOCAL_RE.search(name):
        stem = "vocals"
        if _BACKING_RE.search(name):
            track_type = "backing_vocal"
        elif _LEAD_RE.search(name):
            track_type = "lead_vocal"
        else:
            track_type = "vocal_unspecified"  # e.g. Vox1..Vox5
    else:
        stem = next((s for s, rx in _STEM_RULES if rx.search(name)), "other")
        track_type = ""

    is_vocal = stem == "vocals"
    if is_vocal and _DOUBLE_RE.search(name):
        hint = "double"
    elif is_vocal and _HARMONY_RE.search(name):
        hint = "harmony"
    else:
        hint = ""
    return {
        "track_name": name,
        "stem": stem,
        "track_type": track_type,
        "layer_hint": hint,
        # alternative takes/prints are not part of the arrangement:
        # summing them with the real take would create fake layers
        "is_alt_take": bool(_ALT_TAKE_RE.search(name)),
    }
