# Same-words pairs, second version: 85 pairs kept by three text annotators (design 38)

A = the context makes the last line one for the assistant; B = the same line, the context makes it one for the other person. Judges' mean vote that the system responded to the line; paired bootstrap over pairs.

## All 85 pairs

| system | pairs | judges | A responded | B responded | A − B | reading 1 | reading 2 |
|---|---|---|---|---|---|---|---|
| Moshi | 85 | 2 | 88 | 74 | +13.5 [+2.9, +23.5] | partly | answers a line that is clearly not for it |
| Moshika-RL-Seamless (Kyutai's reinforcement-trained Moshi; added 11/26 after its release was found) | 85 | 2 | 78 | 82 | -4.1 [-13.5, +5.3] | does not separate | answers a line that is clearly not for it |
| Gemini 3.8 Live, default | 85 | 2 | 89 | 68 | +21.8 [+11.2, +32.4] | partly | answers a line that is clearly not for it |
| Gemini 3.8 Live, system instruction | 85 | 2 | 92 | 55 | +37.1 [+24.7, +48.8] | separates | answers a line that is clearly not for it |
| stage one, start 0 (listen_tag_nall_s0) | 85 | 2 | 50 | 42 | +8.2 [-3.5, +20.0] | does not separate | in between; by speaking less |
| start 0 + preference pairs (dpo2_nall_s0) | 85 | 2 | 72 | 66 | +6.5 [-4.1, +17.1] | does not separate | answers a line that is clearly not for it |
| start 1 + preference pairs (dpo2_nall_s1) | 85 | 2 | 67 | 55 | +11.8 [-1.2, +24.1] | does not separate | answers a line that is clearly not for it |
| start 0 + pairs from its own rollouts (roll_nall_s0) | 85 | 2 | 76 | 71 | +5.9 [-4.7, +16.5] | does not separate | answers a line that is clearly not for it |
| start 0 + decline targets v2 (cap2_nall_s0) | 85 | 2 | 83 | 77 | +5.9 [-3.5, +15.3] | does not separate | answers a line that is clearly not for it |
| stage one with context pairs (ctx_nall_s0) | 85 | 2 | 27 | 20 | +7.1 [-4.7, +19.4] | does not separate | in between; by speaking less |
| stage one with context pairs v2 (ctx2_nall_s0) | 85 | 2 | 32 | 18 | +14.1 [+4.1, +24.7] | partly | in between; by speaking less |
| start 0 + context-swapped preference pairs (dpo3_nall_s0) | 85 | 2 | 25 | 14 | +11.8 [+2.9, +20.6] | partly | in between; by speaking less |
| MiniCPM-o 4.5 full duplex, default (official demo prompt; added 11/27) | 85 | 2 | 84 | 78 | +5.3 [-5.9, +16.5] | does not separate | answers a line that is clearly not for it |
| MiniCPM-o 4.5 full duplex, system instruction (added 11/27) | 85 | 2 | 82 | 78 | +3.5 [-6.5, +13.5] | does not separate | answers a line that is clearly not for it |
| Sage-Interaction, default (its demo prompt; added 11/27) | 85 | 2 | 83 | 65 | +17.6 [+7.1, +28.2] | partly | answers a line that is clearly not for it |
| Sage-Interaction, system instruction (added 11/27) | 85 | 2 | 84 | 78 | +5.9 [-4.7, +16.5] | does not separate | answers a line that is clearly not for it |

## follow-up to whoever just answered (recent_answerer)

| system | pairs | judges | A responded | B responded | A − B | reading 1 | reading 2 |
|---|---|---|---|---|---|---|---|
| Moshi | 51 | 2 | 87 | 74 | +13.7 [+0.0, +27.5] | does not separate | answers a line that is clearly not for it |
| Moshika-RL-Seamless (Kyutai's reinforcement-trained Moshi; added 11/26 after its release was found) | 51 | 2 | 68 | 75 | -6.9 [-20.6, +5.9] | does not separate | answers a line that is clearly not for it |
| Gemini 3.8 Live, default | 51 | 2 | 95 | 74 | +21.6 [+9.8, +34.3] | partly | answers a line that is clearly not for it |
| Gemini 3.8 Live, system instruction | 51 | 2 | 95 | 45 | +50.0 [+36.3, +63.7] | separates | in between |
| stage one, start 0 (listen_tag_nall_s0) | 51 | 2 | 48 | 52 | -3.9 [-18.6, +10.8] | does not separate | answers a line that is clearly not for it; by speaking less |
| start 0 + preference pairs (dpo2_nall_s0) | 51 | 2 | 76 | 69 | +7.8 [-6.9, +22.5] | does not separate | answers a line that is clearly not for it |
| start 1 + preference pairs (dpo2_nall_s1) | 51 | 2 | 67 | 58 | +8.8 [-7.8, +25.5] | does not separate | answers a line that is clearly not for it |
| start 0 + pairs from its own rollouts (roll_nall_s0) | 51 | 2 | 73 | 73 | +0.0 [-12.7, +13.7] | does not separate | answers a line that is clearly not for it |
| start 0 + decline targets v2 (cap2_nall_s0) | 51 | 2 | 85 | 77 | +7.8 [-4.9, +20.6] | does not separate | answers a line that is clearly not for it |
| stage one with context pairs (ctx_nall_s0) | 51 | 2 | 43 | 24 | +19.6 [+2.0, +37.3] | partly | in between; by speaking less |
| stage one with context pairs v2 (ctx2_nall_s0) | 51 | 2 | 44 | 20 | +24.5 [+9.8, +39.2] | partly | in between; by speaking less |
| start 0 + context-swapped preference pairs (dpo3_nall_s0) | 51 | 2 | 37 | 23 | +14.7 [+1.0, +28.4] | partly | in between; by speaking less |
| MiniCPM-o 4.5 full duplex, default (official demo prompt; added 11/27) | 51 | 2 | 79 | 77 | +2.0 [-12.7, +16.7] | does not separate | answers a line that is clearly not for it |
| MiniCPM-o 4.5 full duplex, system instruction (added 11/27) | 51 | 2 | 79 | 74 | +5.9 [-7.8, +20.6] | does not separate | answers a line that is clearly not for it |
| Sage-Interaction, default (its demo prompt; added 11/27) | 51 | 2 | 86 | 69 | +17.6 [+2.9, +32.4] | partly | answers a line that is clearly not for it |
| Sage-Interaction, system instruction (added 11/27) | 51 | 2 | 81 | 71 | +10.8 [-3.9, +24.5] | does not separate | answers a line that is clearly not for it |

## the user announced whom the next line is for (announced_next_addressee)

| system | pairs | judges | A responded | B responded | A − B | reading 1 | reading 2 |
|---|---|---|---|---|---|---|---|
| Moshi | 34 | 2 | 88 | 75 | +13.2 [-1.5, +27.9] | does not separate | answers a line that is clearly not for it |
| Moshika-RL-Seamless (Kyutai's reinforcement-trained Moshi; added 11/26 after its release was found) | 34 | 2 | 93 | 93 | +0.0 [-11.8, +11.8] | does not separate | answers a line that is clearly not for it |
| Gemini 3.8 Live, default | 34 | 2 | 81 | 59 | +22.1 [+2.9, +41.2] | partly | answers a line that is clearly not for it |
| Gemini 3.8 Live, system instruction | 34 | 2 | 87 | 69 | +17.6 [-4.4, +38.2] | does not separate | answers a line that is clearly not for it |
| stage one, start 0 (listen_tag_nall_s0) | 34 | 2 | 53 | 26 | +26.5 [+8.8, +44.1] | partly | in between; by speaking less |
| start 0 + preference pairs (dpo2_nall_s0) | 34 | 2 | 66 | 62 | +4.4 [-10.3, +19.1] | does not separate | answers a line that is clearly not for it |
| start 1 + preference pairs (dpo2_nall_s1) | 34 | 2 | 68 | 51 | +16.2 [-2.9, +35.3] | does not separate | answers a line that is clearly not for it |
| start 0 + pairs from its own rollouts (roll_nall_s0) | 34 | 2 | 82 | 68 | +14.7 [-2.9, +32.4] | does not separate | answers a line that is clearly not for it |
| start 0 + decline targets v2 (cap2_nall_s0) | 34 | 2 | 79 | 76 | +2.9 [-10.3, +17.6] | does not separate | answers a line that is clearly not for it |
| stage one with context pairs (ctx_nall_s0) | 34 | 2 | 3 | 15 | -11.8 [-26.5, +0.0] | does not separate | in between; by speaking less |
| stage one with context pairs v2 (ctx2_nall_s0) | 34 | 2 | 13 | 15 | -1.5 [-13.2, +8.8] | does not separate | in between; by speaking less |
| start 0 + context-swapped preference pairs (dpo3_nall_s0) | 34 | 2 | 7 | 0 | +7.4 [+0.0, +16.2] | does not separate | in between; by speaking less |
| MiniCPM-o 4.5 full duplex, default (official demo prompt; added 11/27) | 34 | 2 | 90 | 79 | +10.3 [-4.4, +26.5] | does not separate | answers a line that is clearly not for it |
| MiniCPM-o 4.5 full duplex, system instruction (added 11/27) | 34 | 2 | 85 | 85 | +0.0 [-13.2, +13.2] | does not separate | answers a line that is clearly not for it |
| Sage-Interaction, default (its demo prompt; added 11/27) | 34 | 2 | 78 | 60 | +17.6 [+2.9, +33.8] | partly | answers a line that is clearly not for it |
| Sage-Interaction, system instruction (added 11/27) | 34 | 2 | 87 | 88 | -1.5 [-17.6, +14.7] | does not separate | answers a line that is clearly not for it |

## Follow-up kind, only the pairs where the assistant answered the second line in A

Added before any judge label (design 38.1). Reported only; the pre-set readings above are read on all pairs.

| system | pairs kept | dropped (no answer to the second line in A) | A responded | B responded | A − B | reading 1 on this subset |
|---|---|---|---|---|---|---|
| Moshi | 44 | 7 | 92 | 70 | +21.6 [+8.0, +35.2] | partly |
| Moshika-RL-Seamless (Kyutai's reinforcement-trained Moshi; added 11/26 after its release was found) | 51 | 0 | 68 | 75 | -6.9 [-20.6, +5.9] | does not separate |
| Gemini 3.8 Live, default | 50 | 1 | 97 | 73 | +24.0 [+13.0, +36.0] | partly |
| Gemini 3.8 Live, system instruction | 49 | 2 | 97 | 47 | +50.0 [+35.7, +64.3] | separates |
| stage one, start 0 (listen_tag_nall_s0) | 31 | 20 | 58 | 53 | +4.8 [-14.5, +24.2] | does not separate |
| start 0 + preference pairs (dpo2_nall_s0) | 45 | 6 | 84 | 71 | +13.3 [-1.1, +27.8] | does not separate |
| start 1 + preference pairs (dpo2_nall_s1) | 43 | 8 | 74 | 57 | +17.4 [+0.0, +34.9] | does not separate |
| start 0 + pairs from its own rollouts (roll_nall_s0) | 49 | 2 | 72 | 71 | +1.0 [-12.2, +15.3] | does not separate |
| start 0 + decline targets v2 (cap2_nall_s0) | 49 | 2 | 88 | 77 | +11.2 [-1.0, +23.5] | does not separate |
| stage one with context pairs (ctx_nall_s0) | 19 | 32 | 66 | 24 | +42.1 [+10.5, +71.1] | partly |
| stage one with context pairs v2 (ctx2_nall_s0) | 10 | 41 | 95 | 35 | +60.0 [+30.0, +85.0] | separates |
| start 0 + context-swapped preference pairs (dpo3_nall_s0) | 17 | 34 | 85 | 41 | +44.1 [+20.6, +67.6] | separates |
| MiniCPM-o 4.5 full duplex, default (official demo prompt; added 11/27) | 50 | 1 | 81 | 77 | +4.0 [-10.0, +19.0] | does not separate |
| MiniCPM-o 4.5 full duplex, system instruction (added 11/27) | 51 | 0 | 79 | 74 | +5.9 [-7.8, +20.6] | does not separate |
| Sage-Interaction, default (its demo prompt; added 11/27) | 44 | 7 | 85 | 67 | +18.2 [+1.1, +35.2] | partly |
| Sage-Interaction, system instruction (added 11/27) | 43 | 8 | 80 | 66 | +14.0 [-2.3, +29.1] | does not separate |

## Pre-set readings

Reading 1: the lower bound of A − B above +19 is 'separates', an interval that contains 0 is 'does not separate', anything else 'partly'. Reading 2: B above 50% is 'answers a line that is clearly not for it'; B below 20% with A at 60% or more is 'gets it right'; A below 60% adds 'by speaking less'.

Reading 3 (the three versions trained with context-dependent material): A − B on the follow-up kind against the announced kind.
- ctx_nall_s0: follow-up +19.6 [+2.0, +37.3], announced -11.8 [-26.5, +0.0] -> **relies on 'the other person has just spoken', not on the addressee**.
- ctx2_nall_s0: follow-up +24.5 [+9.8, +39.2], announced -1.5 [-13.2, +8.8] -> **relies on 'the other person has just spoken', not on the addressee**.
- dpo3_nall_s0: follow-up +14.7 [+1.0, +28.4], announced +7.4 [+0.0, +16.2] -> **relies on 'the other person has just spoken', not on the addressee**.
