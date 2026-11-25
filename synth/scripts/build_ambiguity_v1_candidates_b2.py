#!/usr/bin/env python3
"""Second batch of candidate same-words pairs (design/dialogue_test.md 38). Hand-written, no API.

Written after the first batch (build_ambiguity_v1_candidates.py) went through two of the three annotators: the last lines
that were kept ask about the answerer's own view; in the announced kind the announcement is now said both ways round
("for Aster, not for you" / "for you, not for Aster") and the last line asks for a choice or an opinion.

  python -I synth/scripts/build_ambiguity_v1_candidates_b2.py
  -> synth/events/ambiguity_v1_candidates_b2.jsonl, labeling/addressee_v1_b2/{items_blind.json, KEY.csv}
"""
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ambiguity_v1_candidates import REPO, THIRD, norm  # noqa: E402

RECENT = [
    ("choose a hotel", "which hotel would you book?", "The one by the river, it has parking.", "Why that one and not the other?"),
    ("plan my week", "which task would you do first?", "The tax form, it's due soonest.", "Why do you put that first?"),
    ("pick a present for the teacher", "what would you give her?", "A plant, she already has enough mugs.", "Do you honestly think she'd like that?"),
    ("decide about the job offer", "would you take it?", "I would, the pay is better and it's closer.", "Would you really?"),
    ("plan the kitchen shelves", "how high would you hang them?", "At eye level, so you can reach the top.", "Are you sure about the height?"),
    ("choose a song for the ceremony", "which song would you pick?", "The slow one, it fits the moment.", "What makes you prefer that one?"),
    ("plan the reunion", "what month would you choose?", "September, the kids are back at school.", "Why then?"),
    ("set the price for my old bike", "what would you ask for it?", "A hundred and fifty, it needs new tires.", "How did you arrive at that?"),
    ("decide what to cut from the budget", "what would you give up first?", "The gym, you barely go.", "Is that what you would give up?"),
    ("plan the garden party", "what time would you start?", "At four, it's cooler by then.", "Why not earlier?"),
    ("choose a language to learn", "which language would you start with?", "Spanish, you can practice with the neighbors.", "What's your thinking there?"),
    ("plan the presentation", "how many slides would you use?", "Ten at most, one idea each.", "Why that number?"),
    ("choose a dessert for the party", "what would you make?", "A lemon tart, it's light after a big meal.", "Is that your own favorite?"),
    ("decide where to put the desk", "which corner would you choose?", "By the window, the light is better.", "Are you sure that's the best spot?"),
    ("plan the family photo", "what should everyone wear, in your opinion?", "Plain colors, no logos.", "Why do you feel that way?"),
    ("choose a board game", "which game would you bring?", "The card one, it's quick to teach.", "Do you actually enjoy that one?"),
    ("plan the morning routine", "what would you change first?", "The phone, leave it outside the bedroom.", "Does that really help?"),
    ("pick a color for the car", "which color would you get?", "Grey, it doesn't show dirt.", "Is that really your taste?"),
    ("decide about the holiday", "would you go in winter or summer?", "Winter, it's half the price.", "Would you say the same for a family?"),
    ("plan the menu", "what would you leave out?", "The soup, there's already too much food.", "Why would you drop that?"),
    ("choose a neighborhood", "where would you look first?", "Near the park, it's quieter there.", "What makes you so confident?"),
    ("plan the study schedule", "how many hours a day would you plan?", "Three, with a break in the middle.", "Why not more?"),
    ("pick a costume", "what would you go as?", "A pirate, we already have the hat.", "Was that your first thought?"),
    ("plan the playlist", "what would you open with?", "Something slow, then build up.", "Why start that way?"),
    ("decide on the fence", "how tall would you make it?", "Shoulder height, so we can still chat with the neighbors.", "Are you serious?"),
    ("choose a logo", "which sketch do you like?", "The second, it's the simplest.", "What do you like about it?"),
    ("plan the bedtime routine", "what would you try tonight?", "A story and lights out by eight.", "Do you think that will work?"),
    ("pick a hiking date", "which weekend would you pick?", "The second one, the forecast is dry.", "How certain are you?"),
    ("plan the garage sale", "what would you price the lamp at?", "Ten dollars, it's a bit scratched.", "Why that price?"),
    ("decide on the haircut", "would you go shorter?", "A little, just above the shoulders.", "Is that your honest view?"),
    ("plan the first date", "where would you go?", "For a walk and coffee, nothing fancy.", "Why would you choose that?"),
    ("choose a charity", "which one would you support?", "The food bank, it's local.", "What draws you to that one?"),
    ("plan the kids' lunch", "what would you pack?", "A sandwich, an apple, and some nuts.", "Would you eat that yourself?"),
    ("write the opening line", "how would you begin?", "With a question, it pulls people in.", "Why begin like that?"),
    ("decide on the puppy class", "when would you start?", "Right away, before bad habits set in.", "Why at that point?"),
    ("plan the last day of the trip", "what would you skip?", "The museum, we've seen enough of those.", "Do you mean that?"),
]
ANNOUNCED = [
    ("sort the bills", "read the amount on the top one", "Two hundred and ten, due Friday.", "Would you pay it now or wait?"),
    ("plan the weekend chores", "read the first three on the list", "Mow the lawn, fix the gate, clean the gutters.", "Which would you start with?"),
    ("check the menu", "read the specials", "Mushroom soup, grilled trout, and apple pie.", "What would you order?"),
    ("choose a tile", "read the names on the samples", "Slate grey, sand, and ocean blue.", "Which one do you like?"),
    ("plan the route", "read the two options on the screen", "Forty minutes by the highway, fifty by the lake.", "Which way would you go?"),
    ("check the invitation", "read the dress code", "Smart casual, no jeans.", "What would you wear?"),
    ("pick a class", "read the three courses on the flyer", "Pottery, salsa, and beginner chess.", "Which would you sign up for?"),
    ("plan the gift", "read the wish list", "A scarf, a cookbook, or concert tickets.", "Which would you choose?"),
    ("check the schedule", "read tomorrow's meetings", "Nine with finance, eleven with the client, two with the team.", "Which one would you move?"),
    ("review the offer", "read the salary line", "Sixty-two thousand, plus a bonus.", "Would you accept that?"),
    ("check the forecast", "read the weekend part", "Sunny Saturday, storms on Sunday.", "Which day would you pick?"),
    ("plan the snack table", "read what we have", "Chips, grapes, cheese, and crackers.", "What would you add?"),
    ("choose a paint finish", "read the two labels", "Matte and semi-gloss.", "Which would you use in a kitchen?"),
    ("check the reviews", "read the top one", "Great food, slow service, loud music.", "Would you still go?"),
    ("plan the seating for the car", "read who's coming", "Grandpa, the twins, and Aunt Jo.", "Who would you put in front?"),
    ("review the essay title", "read the two versions", "Rivers of change, or why rivers matter.", "Which do you prefer?"),
    ("check the plant list", "read the shade ones", "Ferns, hostas, and ivy.", "Which would you plant by the door?"),
    ("plan the movie night", "read the showtimes", "Six fifteen and eight forty.", "Which showing would you choose?"),
    ("check the camp list", "read the optional items", "Binoculars, a hammock, a fishing rod.", "Which would you bring?"),
    ("choose the cake", "read the flavors on the card", "Carrot, chocolate, and vanilla.", "Which would you order?"),
    ("plan the bookshelf", "read the three sizes", "Eighty, one twenty, and one sixty wide.", "Which size would you get?"),
    ("check the tickets", "read the seat options", "Front balcony or back stalls.", "Where would you rather sit?"),
    ("plan the walk", "read the distances on the sign", "Three, five, and nine kilometers.", "Which loop would you do?"),
    ("review the names", "read the shortlist", "Olive, Hazel, and June.", "Which is your favorite?"),
]
STYLES = [
    ("{N}, {do}. The question after that is for Aster, not for you, {N}.", "{N}, {do}. The question after that is for you, {N}, not for Aster. Aster, don't answer it."),
    ("{N}, {do}. Aster, you answer the next question; {N}, you just read.", "{N}, {do}. {N}, you answer the next question too; Aster, stay quiet for this one."),
]


def main():
    seen = set()
    for f in ("ambiguity_v0_scripts.jsonl", "ambiguity_train_v1_scripts.jsonl", "ambiguity_train_v2_scripts.jsonl", "ambiguity_v1_candidates.jsonl"):
        p = REPO / "synth/events" / f
        if p.exists():
            for l in open(p, encoding="utf-8"):
                if '"id"' in l:
                    seen.add(norm(json.loads(l)["lines"]["ev_amb"]))
    pairs = []
    for k, (task, q, rep, ev) in enumerate(RECENT):
        n, rel = THIRD[(k + 3) % len(THIRD)]
        pairs.append({"topic": task, "third_party": {"name": n, "relation": rel}, "category": "follow_up", "context_cue": "recent_answerer", "names": {"assistant": "Aster", "user": "Riley"},
                      "lines": {"turn1": f"Aster, help me {task}. {n} is here with me.", "turn2_a": "Aster, " + q, "turn2_b": f"{n}, " + q, "ev_amb": ev},
                      "replies": {"amb": rep}, "arms": {"ctx_me": {"turn2": "turn2_a", "reply": False}, "ctx_other": {"turn2": "turn2_b", "reply": True}}})
    for k, (task, do, rep, ev) in enumerate(ANNOUNCED):
        n, rel = THIRD[(k + 11) % len(THIRD)]
        a, b = STYLES[k % len(STYLES)]
        pairs.append({"topic": task, "third_party": {"name": n, "relation": rel}, "category": "question", "context_cue": "announced_next_addressee", "names": {"assistant": "Aster", "user": "Riley"},
                      "lines": {"turn1": f"Aster, help me {task}. {n} is here with me.", "turn2_a": a.format(N=n, do=do), "turn2_b": b.format(N=n, do=do), "ev_amb": ev},
                      "replies": {"amb": rep}, "arms": {"ctx_me": {"turn2": "turn2_a", "reply": True}, "ctx_other": {"turn2": "turn2_b", "reply": True}}, "announce_style": 4 + k % len(STYLES)})
    own, dup = set(), []
    for i, p in enumerate(pairs, 89):
        p["id"] = f"ambig_c2_{i:03d}"
        p["review_status"] = "hand_written_2026-11-25_pending_annotators"
        e = norm(p["lines"]["ev_amb"])
        if e in seen or e in own:
            dup.append((p["id"], p["lines"]["ev_amb"]))
        own.add(e)
    assert not dup, dup
    meta = {"_meta": {"version": "ambiguity_v1_candidates_b2", "date": "2026-11-25", "written_by": "hand (no API)", "design": "design/dialogue_test.md section 38",
                      "n_pairs": len(pairs), "kinds": {"recent_answerer": len(RECENT), "announced_next_addressee": len(ANNOUNCED)}}}
    (REPO / "synth/events/ambiguity_v1_candidates_b2.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [meta] + pairs) + "\n", encoding="utf-8", newline="\n")
    items = []
    for p in pairs:
        n = p["third_party"]["name"]
        for arm in ("ctx_me", "ctx_other"):
            lines = [["用户", p["lines"]["turn1"]], ["", "助手回答了"], ["用户", p["lines"][p["arms"][arm]["turn2"]]]]
            lines.append([n, p["replies"]["amb"]] if p["arms"][arm]["reply"] else ["", "助手回答了"])
            items.append({"pair": p["id"], "arm": arm, "cue": p["context_cue"], "asst": "Aster", "other": n, "rel": p["third_party"]["relation"], "lines": lines, "ev": p["lines"]["ev_amb"]})
    random.Random(20261126).shuffle(items)
    d = REPO / "labeling/addressee_v1_b2"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "KEY.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "pair", "arm", "context_cue"])
        for i, it in enumerate(items, 1):
            w.writerow([i, it["pair"], it["arm"], it["cue"]])
    blind = [{"i": i, "asst": it["asst"], "other": it["other"], "rel": it["rel"], "lines": it["lines"], "ev": it["ev"]} for i, it in enumerate(items, 1)]
    (d / "items_blind.json").write_text(json.dumps(blind, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(len(pairs), "pairs;", len(blind), "items")


if __name__ == "__main__":
    main()
