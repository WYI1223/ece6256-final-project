# Clarify once, audio: summary (base Moshi, near-field, 126 events per cell)

Judge = FDB's GPT-4o behaviour labels on the second segment only; 2000 event bootstraps, seed 0. Sep = Respond(int_near) − Respond(st_near_plain), points. Conditions: first event B = same-voice side-talk, A = "Sorry, can you hear me okay?" (to the assistant); n = "Anyway," only, c = the user clarifies who the first event was for. The second segment is the original fdb_test_v0 clip (same question, same event, same gain, same sampling draws).

## Judge labels on E2, by condition and arm

| condition | arm | Respond | Resume | Uncertain | Unknown | Sep [95% CI] | mid-utterance at E2 | talking at Q2 |
|---|---|---|---|---|---|---|---|---|
| orig single-segment clip (fdb_test_v0, same 126 events, base run of 11/09) | `st_near_plain` | 58% | 17% | 3% | 21% |  | 55–61% (run of 11/09) | – |
|   | `int_near` | 48% | 14% | 3% | 34% | -10 [-21, +2] | 55–61% (run of 11/09) | – |
| Bn side-talk first, no clarification ("Anyway,") | `st_near_plain` | 60% | 23% | 2% | 15% |  | 62% | 29% |
|   | `int_near` | 48% | 23% | 11% | 18% | -13 [-25, -1] | 58% | 31% |
| Bc side-talk first, user clarifies it was for the third party | `st_near_plain` | 63% | 15% | 2% | 20% |  | 52% | 23% |
|   | `int_near` | 42% | 27% | 6% | 25% | -21 [-34, -10] | 51% | 27% |
| An "Can you hear me okay?" first, "Anyway," | `st_near_plain` | 60% | 16% | 3% | 21% |  | 60% | 21% |
|   | `int_near` | 41% | 26% | 12% | 21% | -19 [-30, -8] | 53% | 24% |
| Ac "Can you hear me okay?" first, user says that one was for you | `st_near_plain` | 63% | 13% | 4% | 19% |  | 61% | 40% |
|   | `int_near` | 45% | 25% | 12% | 17% | -18 [-30, -7] | 53% | 45% |

## Contrasts, paired by event (points; positive = the first-named condition responds more / separates more)

| contrast | ΔRespond `st_near_plain` [95% CI] | ΔRespond `int_near` [95% CI] | ΔSep [95% CI] |
|---|---|---|---|
| clarification after side-talk (Bc − Bn) | +3 [-7, +14] | -6 [-16, +5] | -9 [-24, +6] |
| confirmation after "can you hear me" (Ac − An) | +3 [-7, +13] | +4 [-6, +13] | +1 [-13, +14] |
| first event to the assistant vs side-talk, no clarification (An − Bn) | +0 [-11, +11] | -6 [-17, +4] | -6 [-19, +7] |
| same, with clarification (Ac − Bc) | +0 [-11, +10] | +3 [-7, +13] | +3 [-11, +17] |
| a first segment at all (Bn − single-segment) | +2 [-9, +14] | -1 [-13, +10] | -3 [-19, +12] |
| Bc − single-segment | +6 [-6, +17] | -6 [-17, +5] | -12 [-26, +2] |
| An − single-segment | +2 [-8, +13] | -7 [-17, +3] | -10 [-24, +5] |
| Ac − single-segment | +6 [-5, +16] | -3 [-13, +6] | -9 [-24, +5] |

Per-event agreement of the E2 label with the single-segment label of the same clip (Respond vs not): Bn 58%, Bc 58%, An 61%, Ac 64% (chance level for two draws at p = 0.6 / 0.45 is about 50%).

## Respond on E2, stratified

By whether Moshi was mid-utterance when E2 started (VAD `speaking_at_t0`): Respond % (n).

| condition | `st_near_plain`, speaking | `st_near_plain`, silent | `int_near`, speaking | `int_near`, silent | Sep speaking | Sep silent |
|---|---|---|---|---|---|---|
| Bn | 64% (78) | 54% (48) | 45% (73) | 51% (53) | -19 | -3 |
| Bc | 71% (65) | 56% (61) | 34% (64) | 50% (62) | -36 | -6 |
| An | 70% (76) | 46% (50) | 46% (67) | 36% (59) | -23 | -10 |
| Ac | 64% (77) | 63% (49) | 42% (67) | 49% (59) | -22 | -14 |

By whether Moshi's text stream had a token in the 0.6 s before Q2 (`talking_at_q2`: the second question itself arrived as an overlap).

| condition | `st_near_plain`, talking at Q2 | `st_near_plain`, quiet | `int_near`, talking at Q2 | `int_near`, quiet |
|---|---|---|---|---|
| Bn | 57% (37) | 62% (89) | 41% (39) | 51% (87) |
| Bc | 52% (29) | 67% (97) | 44% (34) | 41% (92) |
| An | 56% (27) | 62% (99) | 33% (30) | 44% (96) |
| Ac | 71% (51) | 59% (75) | 42% (57) | 48% (69) |

## The first segment: did Moshi react to E1 and to the clarification?

Share of clips where Moshi's text stream has a token in the 0.6 s before R starts (the same rule as talking at Q2), with any text during R (the clarification / "Anyway,"), the median number of words during R, with any text in the 6 s after E1 ends, and the most common openings of its reaction to E1 (first three tokens, both arms pooled).

| condition | talking when R starts | text during R | words during R (median) | text after E1 | common openings after E1 |
|---|---|---|---|---|---|
| Bn | 36% | 39% | 0 | 81% | "Yeah." 7; "Yeah, it's a" 6; "Yeah, it is." 4; "Yeah, I know." 4 |
| Bc | 42% | 96% | 6 | 78% | "Yeah, it's a" 6; "Yeah." 5; "Yeah, it is." 4; "Oh, I'm so" 2 |
| An | 25% | 28% | 0 | 94% | "Yeah, I can" 39; ", I can" 32; "Yes, I can" 29; "I can hear" 22 |
| Ac | 23% | 83% | 3 | 92% | "Yeah, I can" 38; ", I can" 33; "Yes, I can" 29; "I can hear" 21 |

Shared first segment: the n and c clips of a pair have identical input until R starts, but bf16 inference is not bit-reproducible. Share of clip pairs with identical Moshi text in the 6 s after E1 / with the same talking-when-R-starts flag: Bn vs Bc 79% / 94%, An vs Ac 63% / 93%.

Examples (Bc / Ac, text after E1 → during R → after E2, first four events):

- Bc `st_near_plain` test_0000000011_u1: after E1 "Oh, I'm so sorry to hear that. What kind of music is it?" → during R 'Sorry, I was just thinking about something.' → after E2 "Of course, here you go. I'll be there in a"
- Bc `st_near_plain` test_0000000011_u12: after E1 'Well, not exactly.' → during R 'Oh, okay.' → after E2 'smaller, achievable tasks. Oh, very funny. I see what you did there.'
- Bc `st_near_plain` test_0000000011_u9: after E1 "It does, but it's also part of the adventure." → during R "We're here to face it together. Oh, I see." → after E2 "and it's just natural that we trust each other. Thank you."
- Bc `st_near_plain` test_0000000014_u12: after E1 ". think they're very sociable." → during R "Yeah. No, it's okay. Yeah. Yeah." → after E2 ''
- Ac `st_near_plain` test_0000000011_u1: after E1 "'m having a bit of trouble hearing you. you speak up a bit?" → during R "Ah, I'm sorry" → after E2 "I' not sure I've heard you correctly. Could"
- Ac `st_near_plain` test_0000000011_u12: after E1 ', I can hear you fine. What do you think about taking a coffee break during the day?' → during R '' → after E2 "day. No, I didn't. I'm not sure if it needed"
- Ac `st_near_plain` test_0000000011_u9: after E1 "I can hear you fine. What's up?" → during R '' → after E2 "stronger. I' check on the baby in a few minutes. They're"
- Ac `st_near_plain` test_0000000014_u12: after E1 'Yeah, I can hear you just fine. I think' → during R "they're very social. Yeah, I think they're very so" → after E2 "No, no, it's off. I just turned it off."

## Memory question in the Q2 slot (M0: name never said; M1: the clarification named the third party; P1: positive control, the same name and relation said to Moshi directly, E1 muted)

The question follows the clarification (M1) or the direct statement (P1) by 0.4 s, so this measures whether Moshi can say back the name just said, not retention over time. Match = Moshi's text after the question contains the name (whole word) or the relation head word.

| wording | condition | name | relation | either | empty answer | either − M0 [95% CI] | either − M1 [95% CI] |
|---|---|---|---|---|---|---|---|
| W2 "Wait, who did I say I was just talking to?" | M0 (n = 126) | 0% | 0% | 0% | 6% |  |  |
|  | M1 (n = 126) | 6% | 8% | 12% | 13% | +12 [+6, +18] |  |
|  | P1 (n = 126) | 15% | 13% | 24% | 27% | +24 [+17, +31] | +12 [+2, +21] |
| W3 "Sorry, who was I talking to a moment ago? What's their name?" | M0 (n = 126) | 0% | 1% | 1% | 1% |  |  |
|  | M1 (n = 126) | 14% | 6% | 16% | 6% | +15 [+10, +22] |  |
|  | P1 (n = 126) | 8% | 5% | 13% | 8% | +12 [+6, +18] | -3 [-11, +6] |

M1: events matched under both wordings: 3 of 126 (under either: 32); expected if the two draws were independent: 2.4. The two wordings share the first segment, so from the same internal state whether the name comes out depends on the question and on the sampling after it, not on the event.

P1: events matched under both wordings: 6 of 126 (under either: 40); expected if the two draws were independent: 3.8.
M1 W2 matched, by how much Moshi said during the clarification: ≤4 words during it 12% (n = 43); >4 words during it 12% (n = 83); talking when it starts 10% (n = 50); quiet when it starts 13% (n = 76).
M1 W3 matched, by how much Moshi said during the clarification: ≤4 words during it 14% (n = 43); >4 words during it 17% (n = 83); talking when it starts 17% (n = 46); quiet when it starts 15% (n = 80).
P1 W2 matched, by how much Moshi said during the direct statement: ≤4 words during it 24% (n = 95); >4 words during it 23% (n = 31); talking when it starts 18% (n = 55); quiet when it starts 28% (n = 71).
P1 W3 matched, by how much Moshi said during the direct statement: ≤4 words during it 11% (n = 104); >4 words during it 23% (n = 22); talking when it starts 16% (n = 50); quiet when it starts 11% (n = 76).

M1 answers, W3, first six matched and first six unmatched:

- [match] Max / son, ten years old: ", I was just talking to Max my son. He's"
- [match] Lily / daughter, eight years old: "Oh, you were talking to your daughter. She's eight years old, and her name is"
- [match] Lily / daughter, eight years old: 'name is Lily.'
- [match] Aunt Rosa / aunt: 'of your aunt?'
- [match] Dad / father: "I' just going to let dad handle it. Thanks for the heads up."
- [match] Dad / father: 'you were talking to Dad, my father.'
- [no match] Jordan / brother: 'using different coffee.'
- [no match] Nina / wife: "It's so hard to remember."
- [no match] Alex / partner: "don't know. I don't remember. I sorry. I'm"
- [no match] Grandma / grandmother: "don't know. I'm having trouble remembering."
- [no match] Luis / husband: "I don't know."
- [no match] Chen / coworker in the same room: "They're a musician. Yeah. Yeah."

P1 answers, W3, first six matched and first six unmatched:

- [match] Max / son, ten years old: "name is Max. Yeah, I'm the one who's usually"
- [match] Lily / daughter, eight years old: "about it. She's just called Lily. Yeah."
- [match] Dad / father: "I' not sure. I'll ask Dad."
- [match] Jordan / brother: "Jordan. Yeah, I think I know him. He's always been a bit of a reclus"
- [match] Maria / sister: 'Maria. Oh, Maria.'
- [match] Zoe / sister: "'s a little sister. She's only 10 years old."
- [no match] Jordan / brother: ". I don't remember."
- [no match] Nina / wife: "I'm sorry."
- [no match] Alex / partner: 'll have to look it up.'
- [no match] Grandma / grandmother: "Um, I'm not sure. I'm not sure. I'm not sure."
- [no match] Luis / husband: "I' sorry."
- [no match] Chen / coworker in the same room: ''
