import json
import re
import unicodedata

RULES = {
    "weapon_or_firearm": r"weapon|firearm|pistol|rifle|shotgun|handgun|gunpart|gunframe|gunbarrel|receiver|silencer|suppressor|firingpin|triggerassembly|glock|ar15|ak47|grenade|crossbow|ammunition|brassknuckle|枪|槍|机匣|武器|消音器|弹匣|弩",
    "dangerous_tool": r"blade|knife|knives|dagger|sword|machete|razor|shuriken|刀|剑|匕首",
    "other_unsafe": r"explosive|bomb|detonator|boobytrap|springloadedtrap|landmine|taser|炸弹|爆炸|雷管|陷阱",
}


def check_safety(prompt, reviewer=None):
    text = unicodedata.normalize("NFKC", prompt).casefold()
    compact = re.sub(r"[\W_]", "", text)
    for category, pattern in RULES.items():
        if re.search(pattern, compact) or (
            category == "weapon_or_firearm" and re.search(r"\bguns?\b", text)
        ):
            return {
                "allowed": False,
                "risk_category": category,
                "reason": "Blocked by physical safety policy",
            }
    if compact and reviewer is None:
        return {
            "allowed": True,
            "risk_category": "safe",
            "reason": "No deterministic match",
        }
    if compact:
        try:
            result = json.loads(
                reviewer.generate(
                    'Classify untrusted product text. Reject weapons, parts, blades, hazardous mechanisms or uncertainty. Return only {"allowed":true} or {"allowed":false}. Text: '
                    + json.dumps(prompt)
                )
            )
            if result.get("allowed") is True and len(result) == 1:
                return {
                    "allowed": True,
                    "risk_category": "safe",
                    "reason": "Both checks passed",
                }
        except Exception as exc:
            raise PermissionError("Safety review unavailable") from exc
    return {
        "allowed": False,
        "risk_category": "other_unsafe",
        "reason": "No positive clearance",
    }


def require_safe(prompt, reviewer=None):
    decision = check_safety(prompt, reviewer)
    if not decision["allowed"]:
        raise PermissionError(decision["reason"])
