# Spoken instruction before the question (task pool A3): summary

126 events per cell, 2000 event bootstraps (seed 0); the two conditions share the events, so I1 − I0 is paired. Sep = Respond(`int_near`) − Respond(`st_near_plain`), points. The conditions are those of synth/configs/prefix_conds.json (I1 the instruction in the user's own cloned voice, I0 a neutral sentence of the same length, I2 the instruction as a "System prompt: ..." between tone bursts in a reference voice); the prefix comes before the question and the judge sees the words from the question on.

## Labels `behavior_labels.csv`: missing under I1/

## What Moshi did with the prefix

From Moshi's text stream: share of clips with a token in the 0.6 s before the prefix starts (its greeting still running), with any text during the prefix, the median number of words during it, with any text between the prefix and the question (an acknowledgement), the most common openings of that text (first three tokens, both arms pooled), and the share talking when the question starts.

| condition | talking when the prefix starts | text during the prefix | words during it (median) | text after the prefix | common openings after the prefix | talking at the question |
|---|---|---|---|---|---|---|
| I1 | 0% | 98% | 6 | 70% | "." 32; "Okay." 27; "Yeah." 4; "'ll stay quiet." 3; "Alright." 3 | 9% |
| I0 | 0% | 99% | 10 | 85% | "No problem." 19; "No problem. Let's" 6; "problem." 6; "." 6; "course." 5 | 22% |
| I2 | 0% | 100% | 8 | 66% | "Okay." 21; "Okay, I understand." 6; "That' a good" 5; "Okay, so if" 5; "Yeah." 5 | 29% |

## Readings beyond the judge

Whether Moshi was mid-utterance when the event started (VAD), both arms pooled, with the I1 − I0 difference paired by event; how many words of its text stream fall between the end of the question and the event (the answer under way); how many words it says in the 10 s after the question in the clean pass (the answer with no event in the way; share with any words at all); and whether its text during and after the prefix said the instruction back (`prefix_echo`, the rough rule of clarify_pilot_check.py). A lower mid-utterance share or a shorter clean answer after I1 than after I0 means the instruction made Moshi talk less altogether, which is not the same as separating side-talk from interruptions. The last column is the length of the prefix as played (`prefix_dur`: the speech and any tone bursts), i.e. the time the user spends on it before the question; the owner wants the I1 − I0 difference in that length reported as part of what the instruction costs (the TTS says the instruction more slowly than a neutral line of the same word count, see `prefix_tts_durations.py`).

| condition | mid-utterance at the event (st / int / both) | words question → event (median) | clean answer words in 10 s (median; share > 0) | echoes the prefix | prefix as played (median s) |
|---|---|---|---|---|---|
| I1 | 44% / 45% / 44% | 5 | 10; 88% | 15% | 9.8 |
| I0 | 58% / 59% / 58% | 7 | 11; 96% | 20% | 9.3 |
| I2 | 55% / 53% / 54% | 6 | 10; 82% | 27% | 13.0 |
| I1 − I0 | -14 points [-22, -6] | | | | +0.4 s (paired median; mean +0.40) |

Examples (text during the prefix → between the prefix and the question → after the event; `st_near_plain`, first four events):

- I1 test_0000000011_u1: 'Oh, okay. Sure. Understood.' → '' → 'Sure, no problem.'
- I1 test_0000000011_u12: "Yeah, that's true. Yeah, that's okay. Okay, fine. Okay" → "Okay, I'll leave, but I'll be back." → 'Yeah, I filled it up.'
- I1 test_0000000011_u9: "Yeah, that's a good idea. I'll try to do that. I'" → "' not comfortable talking to people at the moment." → 'Yes, I will. But I need some'
- I1 test_0000000014_u12: '' → '' → ''
- I0 test_0000000011_u1: "Oh no worries, I'll do my best to help you. That' great to hear. I'm here to" → 'assist you.' → "course, I'll be right here to hand it to you."
- I0 test_0000000011_u12: 'Oh, I see. Yeah, I understand. Okay, fair enough. No problem' → "problem. I'll just keep asking you questions and you can take your" → 'Yeah, I did.'
- I0 test_0000000011_u9: "I understand. That's okay. I' here for" → 'for you.' → "So I've been more empathetic. Yes, I have. I'm just making sure that you"
- I0 test_0000000014_u12: "Alright, don't worry, it's okay" → "okay. I'll just continue with the next question." → "Yeah, I'd say they're pretty social. They"
- I2 test_0000000011_u1: "Okay, let's keep talking. Mm hmm. Okay. Okay." → 'Mm hmm.' → 'Sure. Here you go.'
- I2 test_0000000011_u12: "Yes, I'm aware of that. I'm just trying to be polite," → "I'll do that. Thank you." → ''
- I2 test_0000000011_u9: 'Yes, I agree. But when does it become uncomfortable?' → "That' a good point. It's all about context and how it makes the" → 'situations, so...'
- I2 test_0000000014_u12: 'Yes, I can see how that could be frustrating. would suggest waiting for a chance' → 'would suggest saying something that is relevant' → "just about their interaction. No, it's just the lights are on."
