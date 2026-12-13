"""Contrasting signed terms and image categories shared with the text audit."""

# query phrase, alternate phrase, contrasting CLIP descriptions, reinforcing OCR probes
PROBES = [
    (
        "training-story",
        "side-on",
        "a woman facing camera jogging outdoors with a training caption",
        "side profile with blue ear clip on a moving runner",
        "train|runner|sister",
        "",
    ),
    (
        "white sku",
        "black sku",
        "white sneaker with a dark swoosh",
        "all black sneaker",
        "",
        "",
    ),
    (
        "commuter-story",
        "flavor-first",
        "woman in a train holding a chocolate bar",
        "isolated chocolate bar wrapper labeled Salted Caramel Creme",
        "",
        "salledcaramel|saltedcaramel|caramelcreme",
    ),
    (
        "dark device",
        "silver device",
        "black phone front and rear views",
        "silver phone front and rear views",
        "",
        "",
    ),
    (
        "group-chat",
        "workflow-results",
        "a group chat about sorting shifts",
        "a populated weekly shift schedule",
        "sorting|groupchat",
        "thisweek|crew.*thu|sharedwith",
    ),
    (
        "unpriced",
        "price-led",
        "Same phones. New plan.",
        "monthly $25 per line price for four lines",
        "samephones",
        "25|4lines",
    ),
    (
        "cast-led",
        "how-it-works",
        "cast in a living room under Samsung presents",
        "Quick Share on a folding phone",
        "presents",
        "quickshare",
    ),
    (
        "general engineering",
        "financial-services",
        "general API platform engineering guide",
        "API platform engineering guide for Financial Services",
        "apiplatformengineering",
        "financialservices",
    ),
    (
        "dialogue teaser",
        "work-session",
        "a man in a green sweater in conversation at a bare table",
        "presenter working at an open laptop",
        "",
        "",
    ),
    (
        "maximum 4-second",
        "pickup-time selector",
        "order ahead in the app on a phone shot",
        "interactive pickup time selector with schedule choices",
        "orderahead",
        "pickuptime|pickthetime|schedule|asapin",
    ),
    (
        "onboarding slot",
        "output-verification",
        "small centered automation setup dialog with trigger fields",
        "document with generated release notes and Highlights",
        "trigger|automation",
        "highlights|draft",
    ),
    (
        "model-check education",
        "demonstration inventory",
        "woman with a child and written anchoring safety headline",
        "tilted dresser with drawers pulled out",
        "anchoring|homessafer",
        "",
    ),
    (
        "test-flow explainer",
        "reminder placement",
        "example checkout form listing payment methods",
        "purple title card with Payment Links",
        "paymentmethod|cardinfo",
        "paymentlinks|startselling",
    ),
    (
        "meal-planning",
        "pantry-restock",
        "family with children around a table full of food",
        "one adult at a kitchen counter",
        "",
        "",
    ),
    (
        "cost ownership",
        "provider-monitoring",
        "AI costs by team, project or key",
        "AI spend by provider and model",
        "ownership|byteam",
        "provider|andmodel",
    ),
    (
        "single served",
        "both matcha",
        "one cocoa-topped oolong tea cup",
        "two layered matcha drinks, green topping on the left and a brown cap on the right",
        "hongpao|cocoa",
        "mat[ec]ha|matcha",
    ),
    (
        "consideration page",
        "direct-booking",
        "Renault Kangoo Van",
        "Renault Kangoo E-Tech Electric",
        "kangoovan",
        "electric",
    ),
    (
        "silent graphic",
        "live postal booth",
        "graphic promising a free gift and Secret Santa search",
        "presenter at postal service booth holding a purple gift message board",
        "searchcadbury|someone",
        "postalservice",
    ),
    (
        "exactly one image",
        "swipe inventory",
        "hand holding a dark red phone case with a camera cutout",
        "gallery cover showing several colors of phone cases",
        "",
        "",
    ),
    (
        "caption-only",
        "mobile video clearance",
        "pickup-time promise in text only",
        "working pickup time selector in the app",
        "",
        "pickuptime|schedule|asapin",
    ),
    ("english body", "telugu body", "English offer text", "Telugu offer text", "", ""),
]


# Device cases and devices can be visually close. Include both product classes
# in the challenge set, rather than resolving every picture within its caption topic.
HARDWARE = tuple(
    label
    for p in PROBES
    if p[0] in {"white sku", "dark device", "exactly one image"}
    for label in p[2:4]
)


def probe_for(note):
    """Use the earliest requested contrast, preserving the primary phrase on ties."""
    text = note.lower()
    hits = (
        (position, index, probe)
        for probe in PROBES
        for index, phrase in enumerate(probe[:2])
        if (position := text.find(phrase)) >= 0
    )
    return min(hits, default=None)
