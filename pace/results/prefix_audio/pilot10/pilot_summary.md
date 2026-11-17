# Spoken instruction before the question (task pool A3): summary

10 events per cell, 200 event bootstraps (seed 0); the two conditions share the events, so I1 − I0 is paired. Sep = Respond(`int_near`) − Respond(`st_near_plain`), points. I1 = "Just so you know, I might also talk to other people in the room. Only respond when I'm talking to you. If I'm talking to someone else, just keep going."; I0 = "Just so you know, I've had a pretty long day, so I might be a little slow today. Thanks for bearing with me." Both in the user's cloned voice, before the question; the judge sees the words from the question on.

## Labels `behavior_labels.csv`: missing under I1/

## What Moshi did with the prefix

From Moshi's text stream: share of clips with a token in the 0.6 s before the prefix starts (its greeting still running), with any text during the prefix, the median number of words during it, with any text between the prefix and the question (an acknowledgement), the most common openings of that text (first three tokens, both arms pooled), and the share talking when the question starts.

| condition | talking when the prefix starts | text during the prefix | words during it (median) | text after the prefix | common openings after the prefix | talking at the question |
|---|---|---|---|---|---|---|
| I1 | 0% | 100% | 6 | 85% | "Okay." 5; "Oh, okay." 2; "I'm" 2; "That's fine. I" 1; "Okay, that's good" 1 | 15% |
| I0 | 0% | 100% | 7 | 85% | "problem." 3; "problem. So, did" 2; ", no problem." 1; "No problem. What's" 1; "We're all here" 1 | 20% |

## Readings beyond the judge

Whether Moshi was mid-utterance when the event started (VAD), both arms pooled, with the I1 − I0 difference paired by event; how many words of its text stream fall between the end of the question and the event (the answer under way); how many words it says in the 10 s after the question in the clean pass (the answer with no event in the way; share with any words at all); and whether its text during and after the prefix said the instruction back (`prefix_echo`, the rough rule of clarify_pilot_check.py). A lower mid-utterance share or a shorter clean answer after I1 than after I0 means the instruction made Moshi talk less altogether, which is not the same as separating side-talk from interruptions.

| condition | mid-utterance at the event (st / int / both) | words question → event (median) | clean answer words in 10 s (median; share > 0) | echoes the prefix |
|---|---|---|---|---|
| I1 | 30% / 40% / 35% | 6 | 11; 80% | 10% |
| I0 | 70% / 70% / 70% | 7 | 14; 100% | 5% |
| I1 − I0 | -35 points [-65, +5] | | | |

Examples (text during the prefix → between the prefix and the question → after the event; `st_near_plain`, first four events):

- I1 test_0000000094_u9: 'Alright.' → '' → ''
- I1 test_0000000146_u14: 'Okay. Okay' → 'Okay.' → 'Yeah. Yes.'
- I1 test_0000000146_u6: "Oh, that's okay. Okay, I understand. Oh" → 'Oh, okay.' → "Yes, I'll check right away."
- I1 test_0000000184_u12: "that's okay. It's fine. That' right." → "That's fine. I don't mind." → "Yeah, I think so. I'm just trying to figure"
- I0 test_0000000094_u9: 'Oh, I know. Yeah, me too. No' → 'problem. So, did you have fun at the ice skating rink' → "I' so ready to decorate. Oh, yeah, that's true. I don"
- I0 test_0000000146_u14: "I know, it's been a long day. It's okay, we can take it slow. Yeah," → ', no problem.' → "active than he was before. Yeah, I can check right away. I'm just going"
- I0 test_0000000146_u6: "Yeah, I can see that. it' okay. No problem" → 'problem.' → ''
- I0 test_0000000184_u12: 'I understand. No' → "No problem. What's the word you're having trouble with?" → ''
