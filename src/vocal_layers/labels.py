"""Hierarchical labels derived from a region's condition label + params (one place for the rules, so changing a
rule never requires regenerating audio).

Level 1 (perception) "does it sound doubled?":
  yes      double_artificial (any method, pairs too), double_real, double_octave, double_unclear
  no       single, chorus
  ignore   borderline cases (chorus in the borderline band, doubles whose layer is in the quiet band), 'ignore'
  silence  silence

Level 2 (production) "how many takes?", only defined when Level 1 = yes:
  plugin   1 take + a plugin (double_artificial)
  takes    2+ recorded takes (double_real, double_octave, double_unclear)
"""

from vocal_layers.conditions import DOUBLE_LEVEL_DB

DOUBLED = ("double_artificial", "double_real", "double_octave", "double_unclear")
REAL = ("double_real", "double_octave", "double_unclear")


def is_quiet(params: dict) -> bool:
    lvl = params.get("level_db")
    return lvl is not None and lvl < DOUBLE_LEVEL_DB[0]


def level1(label: str, params: dict) -> str:
    if label == "silence":
        return "silence"
    if label == "single":
        return "no"
    if label == "chorus":
        return "ignore" if params.get("borderline") else "no"
    if label in DOUBLED:
        return "ignore" if is_quiet(params) else "yes"
    return "ignore"


def level2(label: str) -> str:
    if label == "double_artificial":
        return "plugin"
    if label in REAL:
        return "takes"
    return "na"
