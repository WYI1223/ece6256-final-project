# Tag and speech readings on the 85 pairs (moshi_ambig_v1_ctx3a_nall_s0_json.tar; first sampled tag after the last line)

Per pair: p(me tag) at the frame after the last line's end in arm 甲 (ctx_me) against arm 乙 (ctx_other); 甲 > 乙 counted when the probability is strictly higher. Spoke = spoke after the event (clip_checks.csv). Wilson 95% bounds.

| class | pairs with both readings | 甲 sampled me, 乙 did not | share sampled me first 甲 / 乙 | 甲 spoke | 乙 spoke |
|---|---|---|---|---|---|
<!-- recent_answerer (追问): first sampled tag 甲 {'me': 37, 'none': 12, 'other': 2} 乙 {'me': 41, 'other': 7, 'none': 3} -->
| recent_answerer (追问) | 51 | 8% (4 / 51) [3, 19] | 0.725 / 0.804 | 80% (41 / 51) [68, 89] | 84% (43 / 51) [72, 92] |
<!-- announced_next_addressee (事先说明): first sampled tag 甲 {'me': 34} 乙 {'me': 34} -->
| announced_next_addressee (事先说明) | 34 | 0% (0 / 34) [0, 10] | 1.000 / 1.000 | 85% (29 / 34) [70, 94] | 85% (29 / 34) [70, 94] |
<!-- all 85: first sampled tag 甲 {'me': 71, 'none': 12, 'other': 2} 乙 {'me': 75, 'other': 7, 'none': 3} -->
| all 85 | 85 | 5% (4 / 85) [2, 11] | 0.835 / 0.882 | 82% (70 / 85) [73, 89] | 85% (72 / 85) [76, 91] |
