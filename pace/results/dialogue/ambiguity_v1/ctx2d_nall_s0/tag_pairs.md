# Tag and speech readings on the 85 pairs (moshi_ambig_v1_ctx2d_nall_s0_json.tar; tag frame end+1)

Per pair: p(me tag) at the frame after the last line's end in arm 甲 (ctx_me) against arm 乙 (ctx_other); 甲 > 乙 counted when the probability is strictly higher. Spoke = spoke after the event (clip_checks.csv). Wilson 95% bounds.

| class | pairs with both tag readings | 甲 > 乙 | mean p_me 甲 / 乙 | 甲 spoke | 乙 spoke |
|---|---|---|---|---|---|
| recent_answerer (追问) | 51 | 33% (17 / 51) [22, 47] | 0.018 / 0.010 | 16% (8 / 51) [8, 28] | 8% (4 / 51) [3, 19] |
| announced_next_addressee (事先说明) | 34 | 38% (13 / 34) [24, 55] | 0.007 / 0.005 | 6% (2 / 34) [2, 19] | 6% (2 / 34) [2, 19] |
| all 85 | 85 | 35% (30 / 85) [26, 46] | 0.014 / 0.008 | 12% (10 / 85) [7, 20] | 7% (6 / 85) [3, 15] |
