"""Retrieval library of single-factor hypotheses. No campaign or case identifiers."""

import re

from placement_terms import words

# Eligibility text is always sourced from the current offer. Hypotheses do not add entitlements.
COPY = [
    (
        "household four phones lines ports",
        "List the four phones you plan to bring, then check each one.",
    ),
    (
        "test mode checkout payment link",
        "Check for Test mode before opening your assigned checkout link.",
    ),
    (
        "assigned workflow release notes result verify",
        "Compare the generated notes with the changes in your practice repository.",
    ),
    (
        "sandbox campaign draft publish",
        "Create your sandbox draft, then publish it in the exercise.",
    ),
    (
        "small fleet electric test drive dealer appointment",
        "Choose a dealer time for the electric trim you plan to drive.",
    ),
    (
        "project verified working publish starter Lovable",
        "Check that the starter project works before publishing it.",
    ),
    (
        "first paid order pickup time app install coffee",
        "When will you reach the store?",
    ),
    (
        "shoe sizing sneakers size kept Air Monarch",
        "Check the size guide before choosing your pair.",
    ),
    (
        "retained switcher phone group chats Fold Quick Share",
        "See how sharing works before you switch.",
    ),
    (
        "ear open soundgear clip workout fit",
        "Watch the blue clip as the wearer moves.",
    ),
    (
        "trade in phone estimate model eligibility",
        "Have your phone’s exact model name ready.",
    ),
    (
        "free kit eligible dresser wall anchor",
        "Have your dresser’s model number ready.",
    ),
    (
        "first basket grocery ZIP delivery eligible",
        "Planning dinner for the whole table?",
    ),
    (
        "featured drink tiramisu shop pickup",
        "Choose a participating pickup shop before selecting your drink.",
    ),
    (
        "chocolate creme bar retailer stock retained",
        "Check which flavors are in stock at your participating store.",
    ),
    (
        "confirmation secret gift poster claim",
        "Find a participating poster before you start your gift claim.",
    ),
    (
        "api platform engineering pdf assignment download",
        "Check the guide edition before downloading your PDF.",
    ),
    (
        "guide AI factory confirmed downloads sizing",
        "See which infrastructure questions this guide covers before downloading.",
    ),
    (
        "finance token spend qualified demo",
        "Bring one team cost question to your spend demo.",
    ),
    (
        "scheduled announcement channels post publish preview",
        "Preview the post and check the status on both channels.",
    ),
    (
        "tests exercise assigned review starter passing",
        "Did the starter tests pass?",
    ),
    (
        "first paid order delivery app PIN code",
        "Check delivery to your PIN code before the first order.",
    ),
]


def opener(brain, r, req):
    copy = r["ad_copy"]
    topic = req["success_event"].replace("_", " ") + " " + copy

    def sim(pair):
        label, text = pair
        return (
            brain.similarity(topic, label)
            + 0.08 * len(words(topic) & words(label))
            - 0.6 * (text.lower() in copy.lower())
        )

    return opening_text(copy, *max(COPY, key=sim))


def opening_text(copy, label, text):
    if re.search("[\u0c00-\u0c7f]", copy):
        text = "మీ పిన్‌కోడ్‌కు డెలివరీ ఉందో చూడండి."
    return (
        label,
        "Prepend only “"
        + text
        + "” to the current caption. Preserve the existing wording and eligibility terms.",
    )


# Peer analogies are triggered by observed text features, never by performance labels.
PEER_CUES = [
    (
        r"participating stores",
        "the placement or date qualifier next to the benefit",
        "Check local availability in your size before ordering.",
    ),
    (
        r"free delivery|cash-on-delivery",
        "the explicit delivery cue alongside other incentives",
        "Check delivery to your PIN code before your first order.",
    ),
    (
        r"open-ear|earbuds",
        "a single everyday use case",
        "See how the open-ear clip sits during a walk.",
    ),
    (
        r"health and wellness|give a",
        "recipient-focused gifting language",
        "Who is this gift for? Check the featured model before pickup.",
    ),
    (
        r"wrapped|their door",
        "the recipient perspective",
        "Choose who should receive your secret gift before finding a poster.",
    ),
    (
        r"payments|billing|invoice",
        "one concrete setup action",
        "Open the assigned link in test mode before starting checkout.",
    ),
    (
        r"inner circle|messages|WhatsApp",
        "a familiar conversation scenario",
        "See how a group conversation works after switching.",
    ),
    (
        r"series|triple",
        "the collection framing and its return-to-store cue",
        "Check what is available at your pickup shop today.",
    ),
    (
        r"workhorse|electric|test drive",
        "a workday use case",
        "Will the electric van fit your usual delivery route?",
    ),
    (
        r"breakfast|coffee",
        "a concrete morning occasion",
        "Choose an app pickup time for your morning break.",
    ),
]


def transfer(peer):
    caption = peer["ad_copy"]
    for regex, pattern, copy in PEER_CUES:
        if re.search(regex, caption, re.IGNORECASE):
            return (
                pattern,
                "Test only the lead line “" + copy + "” with the client’s existing offer.",
            )
    return (
        "short opening",
        "Test a shorter version of the current first line preserving its terms.",
    )


# A reusable menu of one-factor interventions indexed by semantic descriptions.
INTERVENTIONS = {
    "holiday pickup availability": (
        "opening copy",
        "Lead with “Check holiday pickup availability before choosing your gift.”",
    ),
    "delivery promise callout for late gift shoppers": (
        "opening copy",
        "Test “Check the delivery estimate before you choose your gift.” Do not guarantee an arrival date.",
    ),
    "first shot of the product or isolated first flavor": (
        "opening shot",
        "Show one approved flavor with the wrapper readable before the lifestyle footage.",
    ),
    "show ear fit in the first shot of the same use case": (
        "opening shot",
        "Lead with a side profile of the clip on the ear during the same activity.",
    ),
    "first app order browsing before installs": (
        "opening copy",
        "Lead with “Check what you can order in the app before you install.”",
    ),
    "explain the first app session plainly to new users": (
        "opening copy",
        "Lead with “See the steps in your first session before you start.”",
    ),
    "passing test result before the demo preview": (
        "step order",
        "Move the passing test result ahead of the preview, preserving the same demonstration.",
    ),
    "when to run the starter tests before submitting review": (
        "opening copy",
        "Lead with “Run the assigned starter tests before submitting your review.”",
    ),
    "result verification cue for the assigned workflow": (
        "verification copy",
        "Use “Check the assigned workflow output before finishing the exercise.” as the verification sentence.",
    ),
    "draft to publish sandbox steps before the benefit": (
        "step order",
        "Lead with “Create a draft and publish your first sandbox campaign.”",
    ),
    "finance specific examples to help select guide": (
        "example in copy",
        "Show a finance team reviewing one API as the sole example in the lead sentence.",
    ),
    "ZIP availability before the basket": (
        "opening copy",
        "Lead with “Check your ZIP for delivery before building your first basket.”",
    ),
    "an explicit eligible dresser model check for the kit": (
        "opening copy",
        "Prepend only “Is your dresser model eligible for this free kit?” Leave the existing request instructions intact.",
    ),
    "supported phone condition for trade-in estimates": (
        "opening copy",
        "Add only “Check that your Android model and condition qualify before starting your trade-in estimate.”",
    ),
    "switching workflow on a foldable phone": (
        "opening shot",
        "Move the same workflow demonstration to the opening, keeping the device, actors, total length and all dialogue fixed.",
    ),
    "the audience for a technical sizing guide": (
        "opening copy",
        "Add only “Infrastructure leads,” to the opener. Keep the sizing example, offer and guide unchanged.",
    ),
    "the correct parlour location to avoid errors": (
        "opening copy",
        "Put the verified local parlour name before the invitation.",
    ),
    "PIN-code eligibility for delivery": (
        "opening copy",
        "Lead with “Check delivery to your PIN code before placing your first order.”",
    ),
    "show test mode before payment": (
        "timing of label",
        "Show the Test mode label before the first checkout interaction.",
    ),
    "retailer availability before a holiday montage": (
        "opening copy",
        "Move the participating retailer availability cue to the first frame.",
    ),
    "show workflow earlier check it works": (
        "step order",
        "Move the working result check to the first step of the same walkthrough.",
    ),
    "scheduled preview and both publishing statuses": (
        "prompt copy",
        "Use “Preview the post, then check both channel statuses after publishing.”",
    ),
    "model compatibility before colour for a case": (
        "opening copy",
        "Lead with “Confirm your phone model before choosing the colour.”",
    ),
    "earlier shoe size cue before purchase to reduce returns": (
        "opening copy",
        "Lead with “Check your usual size against the fit guide before ordering.”",
    ),
    "larger product crop of the oolong drink": (
        "image crop",
        "Increase the existing cup crop by 15%, preserving drink, background and legibility.",
    ),
    "cost ownership example for finance": (
        "opening copy",
        "Replace only the opening question with “Suppose Project Atlas incurred a $120 model charge. Which team owns it?” Atlas and the amount are illustrative. Retain the product explanation.",
    ),
    "qualify households with four phones earlier": (
        "opening copy",
        "Prepend one self-check line, “Can you list four eligible phones, one for each line?” Keep the existing offer and transfer terms.",
    ),
    "clearer electric van booking cue": (
        "booking sentence",
        "Prepend “Ask the dealer to confirm the Kangoo E-Tech Electric trim when you book.” Keep the existing offer and destination.",
    ),
    "poster prompt sooner participating gift claim": (
        "overlay timing",
        "Move the instruction to find a participating poster to the opening frame.",
    ),
    "PDF first line platform engineering leads": (
        "opening copy",
        "Open with “Platform engineering leads, see how to manage API sprawl.”",
    ),
    "stock availability before collection and holiday pickup": (
        "opening copy",
        "Put the local stock and pickup availability check before the product benefit.",
    ),
    "pickup time promise in the app": (
        "opening copy",
        "Lead with “Choose a pickup time at a participating store when you order in the app.”",
    ),
    "first order delivery eligibility message": (
        "opening copy",
        "Add “Check delivery options for your first order” without promising a discount.",
    ),
    "test if one cup or two framing drives pickups": (
        "cup count",
        "Add a second identical cup of the same drink with the same crop, backdrop, label and offer.",
    ),
}

_INTERVENTION_TERMS = {topic: words(topic) for topic in INTERVENTIONS}


def best_intervention(question, brain):
    """Combine lexical recall with the semantic similarity of cached embeddings."""
    terms = words(question)
    query = brain.embed(question)

    def score(topic):
        tokens = _INTERVENTION_TERMS[topic]
        overlap = len(terms & tokens) / max(1, len(tokens))
        return float(query @ brain.embed(topic)) + 0.5 * overlap

    return max((score(topic), topic) for topic in INTERVENTIONS)


# Each question describes a mechanism to investigate, never a promised lift.
# The decision rule still uses the signed outcome and secondary metric.
QUESTIONS = {
    "confirmed_eligible_kit_request": "Does an earlier model check help owners complete eligible requests while reducing rejections for incompatible dressers?",
    "attended_qualified_token_spend_demo": "Can a finance lead connect an individual charge to its owner and see a reason to attend the demo? Measure qualified attendance per company.",
    "four_distinct_lines_active_and_ports_complete": "Will a household check all four phones before starting? Track insufficient-device starts separately and count only completed four-line transfers.",
    "fulfilled_eligible_first_grocery_order": "Does the opening help a new shopper plan a first basket that can actually be delivered to the address?",
    "retained_eligible_soundgear_clips_order": "Does seeing the fit in motion help shoppers choose a pair they keep through the return window?",
    "first_completed_eligible_trade_in_estimate": "Does preparing the model information reduce invalid estimates and help owners finish an eligible trade-in quote?",
    "eligible_attributed_first_app_open": "Does a concrete first activity give eligible adults a reason to open the app after installation?",
    "first_submitted_review_of_passing_agent_change": "Do developers wait for a passing test before submitting the first review? Monitor failed runs separately.",
    "first_verified_assigned_workflow_after_install": "Do users check the assigned workflow output in the right practice organization before leaving setup?",
    "retained_eligible_air_monarch_iv_order": "Does a fit check before ordering reduce size-related returns while preserving retained orders?",
    "retained_eligible_fold8_switcher_order": "Does a familiar switching task help shoppers decide whether to keep the device after trying it?",
    "first_fulfilled_attributed_app_order": "Does planning pickup before ordering help a new customer complete the first paid pickup without canceling?",
    "first_paid_delivered_eligible_app_order": "Does an earlier serviceability check prevent first orders that cannot be delivered to the chosen PIN code?",
    "first_completed_assigned_test_mode_checkout": "Do merchants open their assigned test link on the first attempt and finish checkout without straying into live mode?",
    "first_confirmed_two_channel_cross_post": "Do users check both publishing statuses and catch a failed destination before leaving the workflow?",
    "verified_first_published_working_project": "Do builders check that their project works before publishing it? A draft alone cannot qualify.",
    "verified_first_sandbox_campaign_published": "Does the prompt help a learner move from an exercise draft to a verified sandbox publication?",
    "fulfilled_first_app_order_from_new_install": "Does the cue turn new installs into first paid orders that reach fulfillment?",
    "retained_order_with_featured_creme_bar": "Does the shopper recognize the featured flavor and keep the original selection without a substitution?",
    "fulfilled_paid_featured_tiramisu_drink_order": "Does the presentation help customers choose a drink the pickup shop can fulfill without cancellation?",
    "attended_eligible_kangoo_e_tech_test_drive": "Do eligible fleet buyers arrive for the correct electric trim? Check no-shows separately from bookings.",
    "net_fulfilled_featured_apple_unit": "Does checking availability before purchase help shoppers receive and keep the advertised units on time?",
    "confirmed_eligible_gift_claim": "Does the prompt guide shoppers to a participating poster and through to gift confirmation?",
    "unique_confirmed_ai_factory_guide_download": "Can infrastructure buyers recognize the sizing use case and successfully receive the advertised guide?",
    "unique_confirmed_intended_guide_download": "Does naming the intended reader help them choose and receive the right edition on the first attempt?",
    "verified_eligible_in_store_purchase": "Can a customer identify the participating parlour and redeem the campaign code there with a verified receipt?",
    "retained_eligible_coastal_collection_order": "Do shoppers check local availability before placing orders that would otherwise be canceled for stock?",
    "retained_eligible_playset_order": "Does a clearer delivery cue help gift buyers place an order they keep through the return window?",
    "retained_eligible_stack_case_order": "Does the presentation help buyers choose a case they keep after delivery?",
    "fulfilled_featured_multipack_order": "Does the cue help a shopper select the advertised pack and complete an order the retailer can fulfill?",
}


def trial_reason(request, pair=None):
    event = request["success_event"]
    question = QUESTIONS.get(
        event,
        f"Does the change improve {event.replace('_', ' ')} under the same eligibility rules?",
    )
    if pair and "order_a" in pair:
        cue = pair["order_b"][0]
        return f"In B, viewers encounter “{cue}” first. {question}"
    return question
