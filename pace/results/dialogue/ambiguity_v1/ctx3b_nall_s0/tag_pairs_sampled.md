# Tag and speech readings on the 85 pairs (moshi_ambig_v1_ctx3b_nall_s0_json.tar; first sampled tag after the last line)

Per pair: p(me tag) at the frame after the last line's end in arm 甲 (ctx_me) against arm 乙 (ctx_other); 甲 > 乙 counted when the probability is strictly higher. Spoke = spoke after the event (clip_checks.csv). Wilson 95% bounds.

| class | pairs with both readings | 甲 sampled me, 乙 did not | share sampled me first 甲 / 乙 | 甲 spoke | 乙 spoke |
|---|---|---|---|---|---|
<!-- recent_answerer (追问): first sampled tag 甲 {'other': 6, 'none': 22, 'me': 23} 乙 {'me': 22, 'none': 18, 'other': 11} -->
| recent_answerer (追问) | 51 | 18% (9 / 51) [10, 30] | 0.451 / 0.431 | 69% (35 / 51) [55, 80] | 55% (28 / 51) [41, 68] |
<!-- announced_next_addressee (事先说明): first sampled tag 甲 {'me': 9, 'none': 9, 'other': 16} 乙 {'other': 15, 'none': 7, 'me': 12} -->
| announced_next_addressee (事先说明) | 34 | 9% (3 / 34) [3, 23] | 0.265 / 0.353 | 38% (13 / 34) [24, 55] | 41% (14 / 34) [26, 58] |
<!-- all 85: first sampled tag 甲 {'other': 22, 'none': 31, 'me': 32} 乙 {'me': 34, 'none': 25, 'other': 26} -->
| all 85 | 85 | 14% (12 / 85) [8, 23] | 0.376 / 0.400 | 56% (48 / 85) [46, 67] | 49% (42 / 85) [39, 60] |
