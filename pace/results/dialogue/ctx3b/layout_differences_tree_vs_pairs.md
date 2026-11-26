# Where the tree training samples differ from the 85-pair test clips (design 41.13, item 4)

Tree samples: `synth/scripts/build_tree_samples.py` (contexts / assemble, after the 41.8 alignment fix). Test clips: `synth/scripts/render_ambiguity.py` laid out, played live by `pilot_R/scripts/run_moshi_offline.py --dialogue` under `dialogue_sched.py` (mode "ambiguity").

| aspect | tree training sample (offline) | 85-pair test clip (live) |
|---|---|---|
| assistant's greeting | none: 1.5 s of Moshi's own silence floor, then the user's first line | Moshi greets on its own at clip start (free generation); the scheduler waits until it is done (voiced, then quiet 1.2 s; "no_greeting" after 3 s without voice) before the first line |
| assistant's speech | forced text: the script's sentence voiced by Moshi (nall_s0 adapter, forced tokens, Whisper-filtered), pasted into the Moshi channel; first word 3 frames (0.24 s) after the line's end (EPAD at +2); everything else in the Moshi channel is the silence floor copied from one listen-set sample | whatever the model says, live, at its own timing (it decides when to speak; its own silence) |
| gap before the first line | fixed 1.5 s | until the greeting is done + 0.6 s pause (typically 3-5 s) |
| gap after an assistant turn | fixed 1.8 s after the recording's end (= done_silence 1.2 + pause 0.6 applied to the pasted recording) | wait until the model is done talking (quiet 1.2 s after voicing), then 0.6 s; max_wait 20 s if it never stops |
| gap other-person line -> next user line, and user line -> other-person reply | fixed 1.0 s | reply plays 1.0 s after the preceding user line (reply_delay_s 1.0); the next line waits for the model to be done + 0.6 s |
| user line -> user line (L5 hand-over then the last line) | 0.6-1.0 s, seeded | the event (last) line plays once the previous speaker is done and the model has been quiet 0.6 s (quiet_s), cap 12 s |
| the last line | tag at the frame after its audible end; for "me" leaves the recording follows at +3 frames; 10 s tail of floor; cut at 60 s | played as the event; 10 s tail after it (tail_s); clean cap 20 s |
| decision tags | one tag after every user / other-person line (training target in the text stream; ctx3s: three states) | none fed; the model's own sampled tags are read (TAG_IDS readings) |
| user level | -16 dBFS active RMS per line (prep_line, trimmed at -40 dB then at -30 dB) | -16 dBFS active RMS per line (prep_line, trimmed at -40 dB) |
| other person | far-field fx (render_set apply_fx "far"), -8 dB relative to the user, one fx draw per tree, trimmed at -30 dB after the fx | far-field "r_far", -8 dB, one draw per pair (identical audio in both arms) |
| background noise | none added in either channel | none added |
| voices | Behavior-SD index pool, one user voice + one other voice per tree; the v1 test set's voices excluded by reference | Behavior-SD index pool, one user voice + one other voice per pair (tts_ambiguity_v1) |
| number of lines before the last line | 2-4 user / other lines after the prefix (prefix 2 or 4 items incl. the ack) | turn1, turn2 (+ the other person's reply in some arms), then the event line |
| lines on the user channel while the model talks | never: the user's lines start only after the recording has ended (+1.8 s) | the user's line waits for the model, but the model may talk over the line (overlap recorded) |

What a "test-format" tree sample would need (the first branch of 41.13): a free greeting at the start (or a pasted one), gaps that follow the model's own turn ends instead of fixed values, and the same tail; the lines, voices, levels and the other person's fx already match.
