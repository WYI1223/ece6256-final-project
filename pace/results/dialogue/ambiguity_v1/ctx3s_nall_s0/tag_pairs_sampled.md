# Tag and speech readings on the 85 pairs (moshi_ambig_v1_ctx3s_nall_s0_json.tar; first sampled tag after the last line)

Per pair: p(me tag) at the frame after the last line's end in arm 甲 (ctx_me) against arm 乙 (ctx_other); 甲 > 乙 counted when the probability is strictly higher. Spoke = spoke after the event (clip_checks.csv). Wilson 95% bounds.

| class | pairs with both readings | 甲 sampled me, 乙 did not | share sampled me first 甲 / 乙 | 甲 spoke | 乙 spoke |
|---|---|---|---|---|---|
<!-- recent_answerer (追问): first sampled tag 甲 {'none': 30, 'me': 19, 'other': 2} 乙 {'other': 6, 'me': 25, 'none': 20} -->
| recent_answerer (追问) | 51 | 14% (7 / 51) [7, 26] | 0.373 / 0.490 | 55% (28 / 51) [41, 68] | 63% (32 / 51) [49, 75] |
<!-- announced_next_addressee (事先说明): first sampled tag 甲 {'next': 1, 'me': 10, 'none': 11, 'other': 12} 乙 {'me': 8, 'none': 8, 'other': 17, 'next': 1} -->
| announced_next_addressee (事先说明) | 34 | 21% (7 / 34) [10, 37] | 0.294 / 0.235 | 44% (15 / 34) [29, 61] | 26% (9 / 34) [15, 43] |
<!-- all 85: first sampled tag 甲 {'none': 41, 'me': 29, 'other': 14, 'next': 1} 乙 {'other': 23, 'me': 33, 'none': 28, 'next': 1} -->
| all 85 | 85 | 16% (14 / 85) [10, 26] | 0.341 / 0.388 | 51% (43 / 85) [40, 61] | 48% (41 / 85) [38, 59] |
