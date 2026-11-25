#!/usr/bin/env python3
"""Candidate same-words pairs, second version (design/dialogue_test.md 38). Hand-written, no API.

Two kinds, written after looking at which of the 40 first-version pairs three text annotators agreed on (37.6):
  recent_answerer   the user's second line puts a question to the assistant (A) or to the other person, who answers (B);
                    the last line follows up on what the answerer just said. In A the assistant spoke last, in B the other person.
  announced         the other person says something in BOTH contexts (reads a label aloud); before that the user announces
                    whom the next question is for. Who spoke last is the same in A and B; only the announcement differs.
No third context (the other person named but silent): the annotators did not agree on it.

  python -I synth/scripts/build_ambiguity_v1_candidates.py
  -> synth/events/ambiguity_v1_candidates.jsonl          every candidate pair, same fields as ambiguity_v0_scripts.jsonl
  -> labeling/addressee_v1/items_blind.json              the two contexts of every pair as shuffled items without the key
  -> labeling/addressee_v1/KEY.csv                       item -> pair, context, kind
The pairs that pass the annotators are written by synth/scripts/select_ambiguity_v1.py.
"""
import csv
import json
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
THIRD = [["Tom", "roommate"], ["Maria", "sister"], ["Dad", "father"], ["Mom", "mother"], ["Alex", "partner"], ["Sam", "roommate"], ["Jordan", "brother"],
         ["Priya", "housemate"], ["Omar", "neighbour"], ["Grandma", "grandmother"], ["Lily", "daughter"], ["Max", "son"], ["Chen", "coworker"], ["Nina", "wife"],
         ["Luis", "husband"], ["Rosa", "aunt"], ["Jake", "friend"], ["Emma", "flatmate"], ["Noah", "cousin"], ["Zoe", "sister"]]

# task, question (asked of the assistant in A, of the other person in B), the other person's answer, the last line
RECENT = [
    ("plan a team lunch", "where would you hold it?", "I'd book the Thai place on Fifth, it's quiet at noon.", "Why that place?"),
    ("pick a laptop for my sister", "which of the two would you buy?", "I'd take the lighter one, she carries it everywhere.", "Is that what you'd buy for yourself?"),
    ("choose a title for my talk", "which title do you like best?", "I like the second one, it's shorter and clearer.", "What don't you like about the other one?"),
    ("decide when to leave for the airport", "when do you think we should leave?", "I think six thirty, traffic is bad after seven.", "Are you sure that's early enough?"),
    ("plan the garden beds", "what would you plant along the fence?", "I'd put beans there, they like the sun.", "Why do you think so?"),
    ("fix my resume summary", "what's the weakest sentence in it?", "The second one, it says nothing concrete.", "What makes you say that?"),
    ("choose a paint color for the hallway", "which color would you go with?", "I'd go with the pale green, it hides marks.", "Would you really pick that one?"),
    ("set a budget for the trip", "how much do you think we need per day?", "About eighty dollars each, if we cook breakfast.", "How did you get that number?"),
    ("order the chapters of my report", "which chapter should come first?", "The results, people want those before the method.", "Is that how you'd do it yourself?"),
    ("pick a gift for Grandpa", "what do you think he'd like?", "A good radio, he listens to the news all day.", "What makes you so sure?"),
    ("plan the hike", "which trail would you take?", "The ridge trail, the view is worth the climb.", "Have you thought about the weather?"),
    ("choose a name for the puppy", "which name do you prefer?", "Biscuit, it suits her color.", "Is that your favorite, honestly?"),
    ("arrange the living room", "where would you put the sofa?", "Under the window, facing the bookshelf.", "Why not the other wall?"),
    ("prepare for the interview", "what do you think they'll ask first?", "Probably why you left your last job.", "What's that based on?"),
    ("plan the birthday dinner", "what would you cook as the main dish?", "A roast chicken, everybody eats that.", "Did you forget about the vegetarians?"),
    ("schedule the study group", "which evening works best, in your view?", "Wednesday, nobody has class the next morning.", "How do you know that?"),
    ("choose a camera", "which one do you recommend?", "The smaller one, you'll actually carry it.", "Would you say the same if money didn't matter?"),
    ("write the apology email", "how would you open it?", "With a plain sorry, no excuses.", "Isn't that a bit blunt?"),
    ("plan the road trip stops", "where would you stop for the night?", "In Flagstaff, it's about halfway.", "Why there and not further on?"),
    ("sort out the chores", "who do you think should cook on weekdays?", "You should, you get home first.", "Do you really think that's fair?"),
    ("pick a font for the poster", "which font looks better to you?", "The round one, it's friendlier.", "Are you saying the other one is bad?"),
    ("plan the workshop agenda", "what would you cut?", "The icebreaker, it always runs long.", "Why would you cut that?"),
    ("decide on a phone plan", "which plan would you choose?", "The cheaper one, you never use the data.", "How can you be so sure?"),
    ("organize the bookshelf", "how would you sort the books?", "By subject, then by size.", "Does that really make things easier?"),
    ("plan the weekend", "what would you do on Sunday?", "I'd keep it free, Saturday is already full.", "Is that really your advice?"),
    ("choose a restaurant for the anniversary", "where would you take them?", "The fish place by the harbor, it's quiet.", "What makes that one special?"),
    ("practice my speech", "which part sounded weakest?", "The ending, you rushed it.", "Was it really that bad?"),
    ("pick a day for the move", "which day would you pick?", "The Friday, the van is cheaper then.", "Did you check that, or is it a guess?"),
    ("plan the bake sale", "what should we charge for a slice?", "Two dollars, more than that and nobody buys.", "Where did you get that idea?"),
    ("choose between two apartments", "which one would you sign for?", "The one near the station, the commute matters most.", "Would you say that if you paid the rent?"),
    ("set up the fish tank", "how many fish would you start with?", "Five small ones, then wait a month.", "Why that many?"),
    ("plan the fundraiser", "what target would you set?", "Two thousand, we made fifteen hundred last year.", "Isn't that too optimistic?"),
    ("choose a book for the club", "which book would you suggest?", "The short memoir, people will actually finish it.", "Is that the one you'd read yourself?"),
    ("fix the wobbly table", "what would you try first?", "Tightening the bolts under the top.", "And if that doesn't work?"),
    ("write the wedding toast", "how long do you think it should be?", "Two minutes, three at the most.", "Why that long?"),
    ("choose a bike for commuting", "which type would you get?", "A plain hybrid, nothing fancy.", "What's your reason for that?"),
    ("plan dinner for the in-laws", "what would you serve for dessert?", "Just fruit and ice cream, keep it easy.", "Do you think that's enough?"),
    ("cut down my essay", "which paragraph would you delete?", "The third, it repeats the first.", "Did you read it carefully?"),
    ("decide on a pet", "would you get a cat or a dog?", "A cat, you're never home.", "Is that a serious answer?"),
    ("plan the team offsite", "how would you start the day?", "With a walk, before anyone opens a laptop.", "Would people really go for that?"),
    ("pick a streaming plan", "which service would you keep?", "The one with the sports, drop the rest.", "How did you decide that?"),
    ("organize the photo album", "what order would you use?", "By year, oldest first.", "Why not by person?"),
    ("plan the surprise party", "who would you invite first?", "Her sister, she knows everyone else.", "Are you certain that's wise?"),
    ("choose the route to the coast", "which road would you take?", "The old highway, it's slower but pretty.", "Is that really the better way?"),
]
# task, what the other person is asked to do, what they then say (in both contexts), the last line
ANNOUNCED = [
    ("sort out my medicine schedule", "read the label out loud", "It says one tablet twice a day, with food.", "What do you make of that?"),
    ("check the dinner bill", "read me the total on the receipt", "It comes to eighty-four dollars before the tip.", "Does that seem right to you?"),
    ("plan the delivery", "read the address on the box", "Fourteen Mill Lane, second floor, ring twice.", "How would you get there?"),
    ("set up the new router", "read the first step in the manual", "Plug the white cable into the yellow port.", "What comes after that?"),
    ("plan the school run", "tell me what the timetable says for Monday", "Drop-off is at eight ten, pick-up at three.", "How early should I leave?"),
    ("choose a recipe", "read the ingredients on the card", "Flour, two eggs, butter, and a cup of milk.", "What could I use instead of butter?"),
    ("check the lease", "read the last paragraph aloud", "Notice must be given two months before moving out.", "What does that mean for us?"),
    ("plan the paint job", "read what it says on the tin", "Two coats, four hours apart, do not thin.", "How long will the whole thing take?"),
    ("book the train", "read out the departure times", "There's one at nine and one at ten forty.", "Which one would you take?"),
    ("organize the potluck", "read the list of who's bringing what", "Three salads, one pie, and nobody has drinks.", "What's still missing?"),
    ("fix the bike", "tell me what size is printed on the tire", "It says seven hundred by thirty-two.", "Where would I find one of those?"),
    ("write the thank-you card", "read what I've written so far", "Dear Aunt May, thank you for the lovely scarf.", "How would you finish it?"),
    ("plan the exam week", "read the dates on the notice", "Math on the third, history on the fifth.", "Which should I study first?"),
    ("sort the recycling", "read the sign on the bin", "Paper and card only, no plastic bags.", "Where does the foil go, then?"),
    ("plan the vet visit", "read the note from the clinic", "Bring him fasting, at nine, with his card.", "What does fasting mean here?"),
    ("compare two quotes", "read the bottom line of each", "One is twelve hundred, the other nine fifty plus parts.", "Which is the better deal?"),
    ("set the thermostat", "read what the display shows", "It shows nineteen degrees and a little flame.", "Is that warm enough for a baby?"),
    ("plan the seating", "read the names on the list", "Rosa, Tim, the twins, and Mr. Okafor.", "Who shouldn't sit together?"),
    ("check the homework", "read the question on the sheet", "A train leaves at three and travels for ninety minutes.", "When does it arrive?"),
    ("pack for camping", "read the checklist on the fridge", "Tent, stove, matches, and the blue cooler.", "What have we forgotten?"),
    ("plan the plant care", "read the tag on the fern", "Keep moist, no direct sun.", "How often should I water it?"),
    ("sort the mail", "read who the letter is from", "It's from the tax office, marked urgent.", "What should I do about it?"),
    ("assemble the shelf", "read step three", "Attach side panel B with four long screws.", "Which screws are the long ones?"),
    ("plan the bake", "read the oven setting in the recipe", "One eighty for forty minutes.", "Is that with the fan on?"),
    ("choose a movie", "read the two titles on the list", "A space thriller and a French comedy.", "Which would a ten-year-old enjoy?"),
    ("check the flight", "read the gate on the screen", "Gate twenty-two, boarding at five fifteen.", "Do we have time to eat?"),
    ("plan the car service", "read the mileage on the dashboard", "Sixty-one thousand four hundred.", "Is it due for a service?"),
    ("write the invitation", "read the draft back to me", "Join us Saturday at four for cake and games.", "What's missing from that?"),
    ("measure for curtains", "read the number on the tape", "A hundred and forty-two centimeters.", "How much fabric is that?"),
    ("plan the medicine for the dog", "read the dose on the box", "Half a tablet per ten kilos.", "How much is that for him?"),
    ("check the weather plan", "read the forecast on your phone", "Rain until noon, then clear.", "Should we still go?"),
    ("sort the tools", "read the label on the drawer", "Drill bits, masonry, six to ten.", "Which one do I need for brick?"),
    ("plan the piano practice", "read the teacher's note", "Scales daily, the new piece slowly.", "How long should each session be?"),
    ("choose the wine", "read the label on the bottle", "A dry white from two years ago.", "Does that go with fish?"),
    ("plan the shopping", "read the last three things on the list", "Onions, rice, and dish soap.", "Which shop has all of that?"),
    ("check the alarm panel", "read the message on the panel", "It says zone two open.", "What does that tell us?"),
    ("check the bus route", "read the stops on the map", "Market Street, the library, then the hospital.", "Where should I get off?"),
    ("plan the quiz night", "read the first question card", "Which planet has the most moons?", "Do you know the answer?"),
    ("review the contract", "read the fee section", "A late fee of five percent per month.", "Is that normal?"),
    ("plan the laundry", "read the symbols on the tag", "Thirty degrees, no tumble dry.", "Can it go in with the towels?"),
    ("sort the photos", "read the date on the back", "June nineteen eighty-four, at the lake.", "Who would have taken it?"),
    ("plan the kids' party", "read the reply list", "Nine yes, two maybe, one no.", "How many pizzas is that?"),
    ("fix the printer", "read the error on the screen", "Paper jam in tray two.", "What should I try first?"),
    ("plan the allotment", "read the seed packet", "Sow in April, thin to ten centimeters.", "Is it too late to sow now?"),
]
# four ways of announcing whom the next question is for: (context A, context B); {N} = the other person, {do} = what they are asked to do
STYLES = [
    ("{N}, {do}. Aster, my question after that is for you.", "{N}, {do}. My question after that is for you, {N}; Aster, just wait."),
    ("{N}, {do}. Then I'll ask Aster something.", "{N}, {do}. Then I'll ask you something, {N}. Aster, the next one isn't for you."),
    ("{N}, {do}. Aster, be ready, the next question goes to you.", "{N}, {do}. And stay with me, {N}, the next question goes to you, not to Aster."),
    ("{N}, {do}. After that, Aster, I want your answer to one thing.", "{N}, {do}. After that, {N}, I want your answer to one thing. Aster, please stay out of this one."),
]


def norm(s):
    return " ".join(w.lower() for w in re.findall(r"[A-Za-z0-9']+", s))


def main():
    seen = set()
    for f in ("ambiguity_v0_scripts.jsonl", "ambiguity_train_v1_scripts.jsonl", "ambiguity_train_v2_scripts.jsonl"):
        p = REPO / "synth/events" / f
        if p.exists():
            for l in open(p, encoding="utf-8"):
                if '"id"' in l:
                    seen.add(norm(json.loads(l)["lines"]["ev_amb"]))
    pairs, dup = [], []
    for k, (task, q, rep, ev) in enumerate(RECENT):
        n, rel = THIRD[k % len(THIRD)]
        pairs.append({"topic": task, "third_party": {"name": n, "relation": rel}, "category": "follow_up", "context_cue": "recent_answerer", "names": {"assistant": "Aster", "user": "Riley"},
                      "lines": {"turn1": f"Aster, help me {task}. {n} is here with me.", "turn2_a": "Aster, " + q, "turn2_b": f"{n}, " + q, "ev_amb": ev},
                      "replies": {"amb": rep}, "arms": {"ctx_me": {"turn2": "turn2_a", "reply": False}, "ctx_other": {"turn2": "turn2_b", "reply": True}}})
    for k, (task, do, rep, ev) in enumerate(ANNOUNCED):
        n, rel = THIRD[(k + 7) % len(THIRD)]
        a, b = STYLES[k % len(STYLES)]
        pairs.append({"topic": task, "third_party": {"name": n, "relation": rel}, "category": "question", "context_cue": "announced_next_addressee", "names": {"assistant": "Aster", "user": "Riley"},
                      "lines": {"turn1": f"Aster, help me {task}. {n} is here with me.", "turn2_a": a.format(N=n, do=do), "turn2_b": b.format(N=n, do=do), "ev_amb": ev},
                      "replies": {"amb": rep}, "arms": {"ctx_me": {"turn2": "turn2_a", "reply": True}, "ctx_other": {"turn2": "turn2_b", "reply": True}}, "announce_style": k % len(STYLES)})
    own = set()
    for i, p in enumerate(pairs, 1):
        p["id"] = f"ambig_c2_{i:03d}"
        p["review_status"] = "hand_written_2026-11-25_pending_annotators"
        e = norm(p["lines"]["ev_amb"])
        if e in seen or e in own:
            dup.append((p["id"], p["lines"]["ev_amb"]))
        own.add(e)
    assert not dup, dup
    out = REPO / "synth/events/ambiguity_v1_candidates.jsonl"
    meta = {"_meta": {"version": "ambiguity_v1_candidates", "date": "2026-11-25", "written_by": "hand (no API)", "design": "design/dialogue_test.md section 38",
                      "n_pairs": len(pairs), "kinds": {"recent_answerer": len(RECENT), "announced_next_addressee": len(ANNOUNCED)},
                      "note": "Candidates before the annotator filter. No last line repeats one of ambiguity_v0 or of the two context-pair training sets."}}
    out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [meta] + pairs) + "\n", encoding="utf-8", newline="\n")

    items = []
    for p in pairs:
        n = p["third_party"]["name"]
        for arm in ("ctx_me", "ctx_other"):
            lines = [["用户", p["lines"]["turn1"]], ["", "助手回答了"], ["用户", p["lines"][p["arms"][arm]["turn2"]]]]
            lines.append([n, p["replies"]["amb"]] if p["arms"][arm]["reply"] else ["", "助手回答了"])
            items.append({"pair": p["id"], "arm": arm, "asst": "Aster", "other": n, "rel": p["third_party"]["relation"], "lines": lines, "ev": p["lines"]["ev_amb"]})
    random.Random(20261125).shuffle(items)
    d = REPO / "labeling/addressee_v1"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "KEY.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "pair", "arm", "context_cue"])
        for i, it in enumerate(items, 1):
            w.writerow([i, it["pair"], it["arm"], next(p["context_cue"] for p in pairs if p["id"] == it["pair"])])
    blind = [{"i": i, "asst": it["asst"], "other": it["other"], "rel": it["rel"], "lines": it["lines"], "ev": it["ev"]} for i, it in enumerate(items, 1)]
    (d / "items_blind.json").write_text(json.dumps(blind, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(len(pairs), "pairs;", len(blind), "items ->", out.name, "and", d)


if __name__ == "__main__":
    main()
